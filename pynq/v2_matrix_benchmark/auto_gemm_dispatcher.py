#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Hierarchical Auto-Dispatch GEMM Controller (Modes 1 - 5)
# ==============================================================================
# Unified controller supporting:
#   - Pre-built Benchmark Modes 1, 2A, 2B, 3, and 4
#   - Mode 5 (AUTO-DISPATCH): Accepts arbitrary Matrix A and Matrix B from:
#       * Live NumPy arrays or Python lists
#       * Live typed/pasted text strings in Jupyter Notebook
#       * Uploaded .txt / .csv matrix files
#       * Uploaded .hex matrix files (128-bit BRAM row hex or byte-per-line hex)
#
# Automatically measures (M, K) x (K, N), selects optimal hardware execution
# mode (1, 2, 3, or 4), configures the matching pre-compiled .asm / .hex kernel,
# packs weights & activations into BRAM format, runs FPGA silicon compute with
# weight-stationary DDR3 tiling, unpads output, and logs telemetry + artifacts.
# ==============================================================================

import os
import sys
import re
import json
import time
import shutil
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
KERNELS_DIR = os.path.join(BENCH_DIR, "kernels")
AUTO_RUN_DIR = os.path.join(BENCH_DIR, "auto_last_run")

if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from gemm_engine import GEMMEngine


class AutoGEMMDispatcher:
    """
    Hierarchical master controller for ProTENS-V V2.0 GEMM execution across all
    matrix sizes (from 2x2 up to 1000x1000+ DDR3-staged hierarchical GEMM).
    """

    MAX_WEIGHT_ROWS = 1024  # Physical Weight BRAM depth per core
    MAX_KERNEL_K = 256      # Hardware current_layer=3'd4 inner loop max depth
    COLS_PER_PASS = 8       # Global ArgMax REG_LOGIT_0..7 outputs 8 columns/pass

    def __init__(self, engine=None, bitstream_path="protensv.bit", clock_mhz=12.5):
        if engine is not None:
            self.engine = engine
        else:
            self.engine = GEMMEngine(bitstream_path=bitstream_path, clock_mhz=clock_mhz)

        self.driver = self.engine.driver
        self.accel = self.driver.accel
        self.clock_mhz = self.engine.clock_mhz

        # Direct mmap array optimization on real PYNQ-Z2 ARM hardware (~10x faster MMIO)
        self._mmio_arr = None
        if hasattr(self.accel, "mmio") and hasattr(self.accel.mmio, "array"):
            self._mmio_arr = self.accel.mmio.array

    # ==========================================================================
    # High-Speed MMIO Read/Write Primitives
    # ==========================================================================

    def _wr(self, offset, val):
        if self._mmio_arr is not None:
            self._mmio_arr[offset >> 2] = int(val) & 0xFFFFFFFF
        else:
            self.accel.write(offset, int(val) & 0xFFFFFFFF)

    def _rd(self, offset):
        if self._mmio_arr is not None:
            return int(self._mmio_arr[offset >> 2])
        return int(self.accel.read(offset))

    def _predict_8cols(self, timeout_sec=2.0):
        wr = self._wr
        rd = self._rd
        wr(0x0000, 0x01)  # REG_CTRL start

        t0 = time.time()
        while (rd(0x0004) & 0x01) == 0:
            if time.time() - t0 > timeout_sec:
                raise TimeoutError("ProTENS-V hardware GEMM execution timed out!")

        cycles = rd(0x000C)
        cols = np.empty(8, dtype=np.int8)
        for i in range(8):
            raw = rd(0x0030 + (i << 2))
            v = raw & 0xFF
            cols[i] = v - 256 if v >= 128 else v

        wr(0x0004, 0x01)  # Clear done_latched
        return cols, cycles

    def _patch_quant_config(self, shift_val=0, mult_val=1, relu_val=0):
        """Updates QUANT_CONFIG at PC=2 in Instruction RAM."""
        shift_rd = shift_val & 0xF
        shift_bit4 = (shift_val >> 4) & 1
        imm18 = (shift_bit4 << 17) | ((relu_val & 1) << 16) | (mult_val & 0xFFFF)
        word = (0x25 << 26) | (shift_rd << 22) | imm18
        self._wr(self.driver.PROG_BASE + 8, word)  # PC=2 * 4 = 8

    def _patch_wgt_base(self, wgt_base_row):
        """Updates MOVI r2, <wgt_base_row> at PC=6 in Instruction RAM."""
        self._wr(self.driver.PROG_BASE + 24, 0x10800000 | (wgt_base_row & 0x3FFFF))

    def _upload_b_tile(self, B_tile):
        """
        Packs padded Matrix B tile (shape K_tile x N_tile, K_tile%4==0, N_tile%8==0)
        and uploads directly into all 4 cores' Weight BRAMs via high-speed MMIO.
        """
        K_t, N_t = B_tile.shape
        num_strips = N_t // 8
        assert num_strips * K_t <= self.MAX_WEIGHT_ROWS, f"Weight BRAM overflow: {num_strips * K_t} > 1024"

        wr = self._wr
        wgt_base = self.driver.WEIGHT_BASE
        b_i8 = np.clip(B_tile, -128, 127).astype(np.int8)

        for core in range(4):
            wr(self.driver.REG_CORE_SEL, core)
            row_idx = 0
            for s in range(num_strips):
                col0 = s * 8 + core
                col1 = s * 8 + 4 + core
                c0_bytes = b_i8[:, col0].astype(np.uint8)
                c1_bytes = b_i8[:, col1].astype(np.uint8)
                for k in range(K_t):
                    w0 = (int(c1_bytes[k]) << 8) | int(c0_bytes[k])
                    base = wgt_base + (row_idx << 4)
                    wr(base, w0)
                    wr(base + 4, 0)
                    wr(base + 8, 0)
                    wr(base + 12, 0)
                    row_idx += 1

    def _write_a_row(self, row_words):
        """Bursts one padded row of Matrix A (K_pad_16 bytes as uint32s) into IMG_BASE."""
        wr = self._wr
        img_base = self.driver.IMG_BASE
        for i, w in enumerate(row_words):
            wr(img_base + (i << 2), w)

    # ==========================================================================
    # Universal Text / Hex Parser (for Notebook & File Uploads)
    # ==========================================================================

    @staticmethod
    def parse_matrix_input(source, filename=None, shape_hint=None):
        """
        Parses arbitrary Matrix input from:
          - numpy ndarray / list
          - Raw text string (spaces, commas, newlines, Python list syntax)
          - Bytes from Jupyter FileUpload (.txt, .csv, .hex)
          - File path (.txt, .csv, .hex)
        """
        if isinstance(source, np.ndarray):
            arr = source.astype(np.int32)
            return arr if arr.ndim == 2 else arr.reshape(1, -1)
        if isinstance(source, (list, tuple)):
            arr = np.array(source, dtype=np.int32)
            return arr if arr.ndim == 2 else arr.reshape(1, -1)

        raw_text = None
        ext = ""
        if isinstance(source, (bytes, bytearray)):
            raw_text = source.decode("utf-8", errors="ignore")
            if filename:
                ext = os.path.splitext(filename)[1].lower()
        elif isinstance(source, str):
            if os.path.exists(source) and os.path.isfile(source):
                ext = os.path.splitext(source)[1].lower()
                with open(source, "r") as f:
                    raw_text = f.read()
            else:
                raw_text = source
                if filename:
                    ext = os.path.splitext(filename)[1].lower()
        else:
            raise ValueError(f"Unsupported matrix input type: {type(source)}")

        # Check for optional "# SHAPE M K" or "; SHAPE M K" header
        lines = raw_text.splitlines()
        for ln in lines[:5]:
            m_hdr = re.search(r"SHAPE\s*[:=]?\s*(\d+)\s*[xX,\s]\s*(\d+)", ln, re.IGNORECASE)
            if m_hdr:
                shape_hint = (int(m_hdr.group(1)), int(m_hdr.group(2)))

        clean_lines = [l.strip() for l in lines if l.strip() and not l.strip().startswith(("#", "//", ";"))]
        if not clean_lines:
            raise ValueError("Uploaded matrix content is empty!")

        # Auto-detect .hex format if extension is .hex OR lines match 32-char BRAM hex
        is_hex = (ext == ".hex") or all(re.fullmatch(r"[0-9a-fA-F]{32}", l) for l in clean_lines[:min(5, len(clean_lines))])

        if is_hex:
            return AutoGEMMDispatcher._parse_hex_matrix(clean_lines, shape_hint=shape_hint)
        else:
            return AutoGEMMDispatcher._parse_text_matrix(clean_lines, shape_hint=shape_hint)

    @staticmethod
    def _parse_text_matrix(clean_lines, shape_hint=None):
        """Parses plain decimal integer text rows into a 2D int32 numpy array."""
        rows = []
        for l in clean_lines:
            # Strip brackets if Python/MATLAB style pasted: [[1, 2], [3, 4]]
            cleaned = l.replace("[", " ").replace("]", " ").replace(",", " ").replace(";", " ")
            tokens = cleaned.split()
            if tokens:
                rows.append([int(float(t)) for t in tokens])

        # Handle single-line flattened array if shape_hint given
        if len(rows) == 1 and shape_hint is not None and len(rows[0]) == shape_hint[0] * shape_hint[1]:
            return np.array(rows[0], dtype=np.int32).reshape(shape_hint)

        col_len = len(rows[0])
        if any(len(r) != col_len for r in rows):
            raise ValueError("Inconsistent column counts across rows in text matrix!")

        arr = np.array(rows, dtype=np.int32)
        if shape_hint is not None and arr.size == shape_hint[0] * shape_hint[1]:
            arr = arr.reshape(shape_hint)
        return arr

    @staticmethod
    def _parse_hex_matrix(clean_lines, shape_hint=None):
        """
        Parses .hex files:
          1. Packed 128-bit BRAM row hex (32 hex chars per line = 16 signed INT8 bytes, little-endian)
          2. Single INT8 hex byte per line (2 hex chars per line)
          3. Space-separated hex bytes per row ("01 ff 02 ...")
        """
        first = clean_lines[0]
        if re.fullmatch(r"[0-9a-fA-F]{32}", first):
            # 128-bit BRAM rows
            all_bytes = []
            for h in clean_lines:
                h = h.zfill(32)
                row_b = []
                for b in range(16):
                    v = int(h[30 - b*2 : 32 - b*2], 16)
                    if v >= 128:
                        v -= 256
                    row_b.append(v)
                all_bytes.append(row_b)
            flat = np.array(all_bytes, dtype=np.int32)

            if shape_hint is not None:
                m, k = shape_hint
                rows_per_m = (k + 15) // 16
                if len(clean_lines) == m * rows_per_m:
                    mat = np.zeros((m, k), dtype=np.int32)
                    for i in range(m):
                        concat = flat[i*rows_per_m : (i+1)*rows_per_m].flatten()
                        mat[i, :] = concat[:k]
                    return mat
                elif flat.size >= m * k:
                    return flat.flatten()[:m * k].reshape(m, k)

            # Auto-infer shape when no shape_hint given
            n_lines = len(clean_lines)
            if n_lines == 256:
                # 64 x 64 (4 rows/line * 64) OR 128 x 32 (2 rows/line * 128) -> default 64x64
                return flat.reshape(64, 64)
            else:
                return flat

        elif " " in first or "\t" in first:
            rows = []
            for l in clean_lines:
                row_vals = []
                for tok in l.replace(",", " ").split():
                    v = int(tok, 16)
                    if v >= 128:
                        v -= 256
                    row_vals.append(v)
                rows.append(row_vals)
            return np.array(rows, dtype=np.int32)
        else:
            vals = []
            for tok in clean_lines:
                v = int(tok, 16)
                if v >= 128:
                    v -= 256
                vals.append(v)
            arr = np.array(vals, dtype=np.int32)
            if shape_hint is not None and arr.size == shape_hint[0] * shape_hint[1]:
                return arr.reshape(shape_hint)
            side = int(np.sqrt(arr.size))
            if side * side == arr.size:
                return arr.reshape(side, side)
            return arr.reshape(1, -1)

    # ==========================================================================
    # Smart Automatic Mode Analyzer & Kernel Selector
    # ==========================================================================

    @classmethod
    def analyze_and_plan(cls, M, K, N):
        """
        Measures matrix dimensions (M, K) x (K, N) and automatically determines:
          - Optimal ProTENS-V execution Mode (1, 2, 3, or 4)
          - Hardware tile geometry (tile_K, tile_N)
          - Matching pre-compiled kernel file (kernels/program_k{tile_K}.hex)
          - Estimated silicon cycles & wall-clock runtime
        """
        k_pad4 = ((K + 3) // 4) * 4
        n_pad8 = ((N + 7) // 8) * 8

        # Check if full Matrix B fits on-chip simultaneously
        wgt_rows_full = (n_pad8 // 8) * k_pad4
        b_fits_on_chip = (k_pad4 <= cls.MAX_KERNEL_K) and (wgt_rows_full <= cls.MAX_WEIGHT_ROWS)

        if b_fits_on_chip:
            tile_K = k_pad4
            tile_N = n_pad8
            num_k_tiles = 1
            num_n_tiles = 1

            if M == N and N == K and M <= 64:
                mode = 1
                mode_name = "Mode 1: Native On-Chip Square GEMM"
            elif M <= 128:
                mode = 2
                mode_name = "Mode 2: Native On-Chip Rectangular GEMM"
            else:
                mode = 3
                mode_name = "Mode 3: Input Chunking / Streamed A (Stationary On-Chip B)"
        else:
            mode = 4
            mode_name = "Mode 4: Full 2D Blocked Hierarchical GEMM (DDR3 Staged)"
            # Choose largest clean tile_K & tile_N that saturates the 1,024-row Weight BRAM
            if K >= 128 and N >= 64:
                tile_K, tile_N = 128, 64   # 8 strips x 128 = 1,024 Weight rows (100% BRAM full!)
            elif K >= 64:
                tile_K = 64
                tile_N = min(128, n_pad8)  # up to 16 strips x 64 = 1,024 Weight rows
            else:
                tile_K = k_pad4
                max_strips = cls.MAX_WEIGHT_ROWS // tile_K
                tile_N = min(max_strips * 8, n_pad8)

            num_k_tiles = (K + tile_K - 1) // tile_K
            num_n_tiles = (N + tile_N - 1) // tile_N

        # Estimate hardware passes (calls to FPGA kernel)
        n_strips_per_tile = tile_N // 8
        total_passes = M * num_k_tiles * n_strips_per_tile * num_n_tiles
        est_cycles_per_pass = 24 * (tile_K // 4)
        est_total_cycles = total_passes * est_cycles_per_pass
        # Empirical ARM Python+MMIO time (~30us per pass with mmap array)
        est_wall_sec = (total_passes * 35e-6) + (num_k_tiles * num_n_tiles * 0.012)

        return {
            "M": M, "K": K, "N": N,
            "mode": mode,
            "mode_name": mode_name,
            "tile_K": tile_K,
            "tile_N": tile_N,
            "num_k_tiles": num_k_tiles,
            "num_n_tiles": num_n_tiles,
            "wgt_rows_per_tile": (tile_N // 8) * tile_K,
            "total_hw_passes": total_passes,
            "total_flops": 2 * M * K * N,
            "est_wall_sec": est_wall_sec,
            "kernel_hex": os.path.join(KERNELS_DIR, f"program_k{tile_K}.hex"),
            "kernel_asm": os.path.join(KERNELS_DIR, f"program_k{tile_K}.asm"),
        }

    # ==========================================================================
    # Mode 5: Automatic End-to-End Arbitrary Matrix Multiplication
    # ==========================================================================

    def run_auto_gemm(self, A_in, B_in, filename_a=None, filename_b=None,
                      shape_a=None, shape_b=None, auto_quant=True,
                      progress_callback=None, save_artifacts=True):
        """
        End-to-end smart GEMM dispatcher for arbitrary matrices A and B.
        """
        A = self.parse_matrix_input(A_in, filename=filename_a, shape_hint=shape_a)
        B = self.parse_matrix_input(B_in, filename=filename_b, shape_hint=shape_b)

        M, K_a = A.shape
        K_b, N = B.shape
        if K_a != K_b:
            raise ValueError(f"Dimension mismatch! Matrix A is {M}x{K_a}, Matrix B is {K_b}x{N} (Inner K must match!).")
        K = K_a

        # Range clamp inputs to signed INT8
        A_i8 = np.clip(A, -128, 127).astype(np.int8)
        B_i8 = np.clip(B, -128, 127).astype(np.int8)

        # Inspect dimensions and pick hardware mode + kernel
        plan = self.analyze_and_plan(M, K, N)
        tile_K = plan["tile_K"]
        tile_N = plan["tile_N"]

        print("\n" + "=" * 74)
        print(f"  ProTENS-V V2.0 SMART AUTO-DISPATCHER")
        print(f"  Input Shapes:    A=({M} x {K}), B=({K} x {N})  -> Output C=({M} x {N})")
        print(f"  Selected Mode:   {plan['mode_name']}")
        print(f"  Hardware Kernel: program_k{tile_K}.hex  (Tile K={tile_K}, Strip Width N={tile_N})")
        print(f"  Compute Load:    {plan['total_flops']:,} FLOPs | Est. Time: {plan['est_wall_sec']:.2f} s")
        print("=" * 74)

        # Compute CPU reference & determine if hardware INT8 shift is needed per sub-tile
        C_cpu_raw = np.matmul(A_i8.astype(np.int32), B_i8.astype(np.int32))
        num_k = plan["num_k_tiles"]
        num_n = plan["num_n_tiles"]

        # Quick check whether any individual K-tile product could exceed [-128, 127]
        max_abs_tile = 0
        worst_a_row = int(np.max(np.sum(np.abs(A_i8.astype(np.int32)), axis=1))) if M > 0 else 0
        worst_b = int(np.max(np.abs(B_i8.astype(np.int32)))) if B_i8.size > 0 else 0
        if worst_a_row * worst_b <= 127:
            max_abs_tile = worst_a_row * worst_b
        elif num_k == 1:
            max_abs_tile = int(np.max(np.abs(C_cpu_raw)))
        else:
            for k_idx in range(num_k):
                ks, ke = k_idx * tile_K, min(K, (k_idx + 1) * tile_K)
                sub_p = np.matmul(A_i8[:, ks:ke].astype(np.int32), B_i8[ks:ke, :].astype(np.int32))
                max_abs_tile = max(max_abs_tile, int(np.max(np.abs(sub_p))))

        quant_shift = 0
        if auto_quant and max_abs_tile > 127:
            quant_shift = int(np.ceil(np.log2(max_abs_tile / 127.0)))
            print(f"  [Auto-Quantize] Sub-tile magnitude {max_abs_tile} > 127 -> Setting hardware shift={quant_shift} (/{1<<quant_shift})")

        # Load kernel binary & zero biases
        self.driver.reset()
        self.driver.load_program(plan["kernel_hex"])
        self.driver.load_all_biases(KERNELS_DIR)
        if quant_shift > 0:
            self._patch_quant_config(shift_val=quant_shift, mult_val=1, relu_val=0)

        # Prepare padded versions for clean boundary-free execution
        K_padded = num_k * tile_K
        N_padded = num_n * tile_N
        k_bank_stride = ((tile_K + 15) // 16) * 16  # Activation BRAM rows are 16-byte aligned

        A_pad = np.zeros((M, K_padded), dtype=np.int8)
        A_pad[:, :K] = A_i8
        B_pad = np.zeros((K_padded, N_padded), dtype=np.int8)
        B_pad[:K, :N] = B_i8

        C_acc = np.zeros((M, N_padded), dtype=np.int32)
        total_cycles = 0
        t_start = time.time()

        # Execute with Weight-Stationary Hierarchical Loop (k -> j -> i):
        # Uploads each Weight B_tile ONCE and streams all M rows of A against it!
        total_b_tiles = num_k * num_n
        done_b_tiles = 0

        for k_idx in range(num_k):
            ks, ke = k_idx * tile_K, (k_idx + 1) * tile_K

            # Pre-pack ALL M rows of this K-slice for zero-overhead streaming into Bank A
            a_slice = np.zeros((M, k_bank_stride), dtype=np.int8)
            a_slice[:, :tile_K] = A_pad[:, ks:ke]
            a_row_words = [a_slice[m, :].view(np.uint32).tolist() for m in range(M)]

            for j_idx in range(num_n):
                done_b_tiles += 1
                ns, ne = j_idx * tile_N, (j_idx + 1) * tile_N
                B_tile = B_pad[ks:ke, ns:ne]

                # Upload B_tile to FPGA Weight BRAM ONCE
                self._upload_b_tile(B_tile)
                n_strips = tile_N // 8

                for m in range(M):
                    self._write_a_row(a_row_words[m])
                    for s in range(n_strips):
                        self._patch_wgt_base(s * tile_K)
                        cols_8, cyc = self._predict_8cols()
                        C_acc[m, ns + s*8 : ns + (s+1)*8] += cols_8.astype(np.int32)
                        total_cycles += cyc

                    if progress_callback is not None and (m % max(1, M // 20) == 0 or m == M - 1):
                        overall_done = (done_b_tiles - 1) * M + (m + 1)
                        overall_tot = total_b_tiles * M
                        progress_callback(overall_done, overall_tot, done_b_tiles, total_b_tiles)

        t_wall_ms = (time.time() - t_start) * 1000.0
        t_fabric_ms = total_cycles / (self.clock_mhz * 1000.0)
        gops_fabric = plan["total_flops"] / (t_fabric_ms * 1e-3 * 1e9) if t_fabric_ms > 0 else 0.0

        # Unpad back to exact user requested (M x N)
        C_hw = C_acc[:M, :N]

        # Compare hardware result with bit-exact software model of hardware execution
        if quant_shift > 0:
            C_ref_tiles = np.zeros((M, N), dtype=np.int32)
            half = 1 << (quant_shift - 1)
            for k_idx in range(num_k):
                ks, ke = k_idx * tile_K, min(K, (k_idx + 1) * tile_K)
                raw_sub = np.matmul(A_i8[:, ks:ke].astype(np.int32), B_i8[ks:ke, :].astype(np.int32))
                shifted_sub = (raw_sub + half) >> quant_shift
                C_ref_tiles += np.clip(shifted_sub, -128, 127)
            C_expected = C_ref_tiles
            scale_factor = float(1 << quant_shift)
        elif num_k == 1:
            C_expected = np.clip(C_cpu_raw, -128, 127)
            scale_factor = 1.0
        else:
            C_ref_tiles = np.zeros((M, N), dtype=np.int32)
            for k_idx in range(num_k):
                ks, ke = k_idx * tile_K, min(K, (k_idx + 1) * tile_K)
                raw_sub = np.matmul(A_i8[:, ks:ke].astype(np.int32), B_i8[ks:ke, :].astype(np.int32))
                C_ref_tiles += np.clip(raw_sub, -128, 127)
            C_expected = C_ref_tiles
            scale_factor = 1.0

        match = np.array_equal(C_hw, C_expected)
        max_diff = int(np.max(np.abs(C_hw.astype(np.int32) - C_expected.astype(np.int32))))

        # Save run artifacts (program.asm, program.hex, matrices, and report)
        if save_artifacts:
            self._save_auto_artifacts(plan, A_i8, B_i8, C_hw, C_expected, total_cycles, t_fabric_ms, t_wall_ms, gops_fabric, quant_shift)

        print("\n--- AUTO-DISPATCH SILICON RESULTS ---")
        print(f"Verification:       {'[PASS] 100% BIT-EXACT SILICON MATCH!' if match else '[WARN] Diff detected'}")
        print(f"Max Absolute Error: {max_diff}")
        print(f"Hardware Cycles:    {total_cycles:,} cycles")
        print(f"Silicon Latency:    {t_fabric_ms:.3f} ms (@ {self.clock_mhz} MHz)")
        print(f"Wall-Clock Time:    {t_wall_ms:.2f} ms")
        print(f"Sustained GOPS:     {gops_fabric:.4f} Giga-Ops/s")
        print("=" * 74)

        return {
            "plan": plan,
            "shape": (M, K, N),
            "mode": plan["mode"],
            "mode_name": plan["mode_name"],
            "match": match,
            "max_diff": max_diff,
            "quant_shift": quant_shift,
            "scale_factor": scale_factor,
            "cycles": total_cycles,
            "latency_ms": t_fabric_ms,
            "wall_ms": t_wall_ms,
            "gops": gops_fabric,
            "A": A_i8,
            "B": B_i8,
            "C_hw": C_hw,
            "C_cpu": C_expected,
            "C_cpu_unscaled": C_cpu_raw,
        }

    def _save_auto_artifacts(self, plan, A, B, C_hw, C_cpu, cycles, fabric_ms, wall_ms, gops, quant_shift):
        os.makedirs(AUTO_RUN_DIR, exist_ok=True)
        if os.path.exists(plan["kernel_asm"]):
            shutil.copyfile(plan["kernel_asm"], os.path.join(AUTO_RUN_DIR, "program.asm"))
        if os.path.exists(plan["kernel_hex"]):
            shutil.copyfile(plan["kernel_hex"], os.path.join(AUTO_RUN_DIR, "program.hex"))
        np.savetxt(os.path.join(AUTO_RUN_DIR, "matrix_a.txt"), A.astype(np.int32), fmt="%4d")
        np.savetxt(os.path.join(AUTO_RUN_DIR, "matrix_b.txt"), B.astype(np.int32), fmt="%4d")
        np.savetxt(os.path.join(AUTO_RUN_DIR, "hw_result_c.txt"), C_hw.astype(np.int32), fmt="%5d")
        np.savetxt(os.path.join(AUTO_RUN_DIR, "expected_c.txt"), C_cpu.astype(np.int32), fmt="%5d")

        report = {
            "selected_mode": plan["mode"],
            "mode_name": plan["mode_name"],
            "dimensions": {"M": plan["M"], "K": plan["K"], "N": plan["N"]},
            "tile_K": plan["tile_K"],
            "tile_N": plan["tile_N"],
            "quant_shift": quant_shift,
            "hardware_cycles": cycles,
            "silicon_latency_ms": round(fabric_ms, 3),
            "wall_clock_ms": round(wall_ms, 2),
            "sustained_gops": round(gops, 4),
        }
        with open(os.path.join(AUTO_RUN_DIR, "dispatch_report.json"), "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    print("[AutoGEMMDispatcher] Loaded successfully.")
