#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Standalone Pre-Compiled GEMM Hardware Execution Engine
# ==============================================================================
# Runs on PYNQ-Z2 (ARM Cortex-A9 + Zynq XC7Z020 PL) with ZERO external compiler
# dependencies. Uses pre-compiled per-mode assembly kernels (.asm -> .hex),
# pre-packed Weight/Bias BRAM hex files, and/or user-editable text matrices
# (matrix_a.txt, matrix_b.txt).
#
# Output Readback Architecture:
#   Uses Global ArgMax physical registers REG_LOGIT_0..7 (0x0030..0x004C)
#   to read 8 INT8 columns per hardware pass across all 4 cores (2 cols/core)
#   with 100% bit-exact precision and zero debug-port lockup.
# ==============================================================================

import os
import sys
import json
import time
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
PYNQ_DIR = os.path.abspath(os.path.join(BENCH_DIR, ".."))

if PYNQ_DIR not in sys.path:
    sys.path.insert(0, PYNQ_DIR)

from protensv_driver import ProTENSVDriver


class GEMMEngine:
    """
    Standalone hardware GEMM driver for ProTENS-V V2.0 on PYNQ-Z2.
    Supports both pre-built hex packages and live text-file matrix inputs.
    """

    def __init__(self, bitstream_path="protensv.bit", clock_mhz=12.5):
        self.clock_mhz = float(clock_mhz)

        if not os.path.exists(bitstream_path):
            alt_path = os.path.join(PYNQ_DIR, bitstream_path)
            if os.path.exists(alt_path):
                bitstream_path = alt_path

        print(f"[GEMMEngine] Initializing ProTENS-V hardware overlay at {self.clock_mhz} MHz...")
        self.driver = ProTENSVDriver(bitstream_path=bitstream_path, clock_mhz=self.clock_mhz)
        self.accel = self.driver.accel

    # ==========================================================================
    # Fast Low-Overhead Hardware Trigger & AXI Helpers
    # ==========================================================================

    def predict_8cols_fast(self, timeout_sec=1.0):
        """
        Triggers hardware systolic pass and polls completion tightly without
        Linux scheduler sleep penalties on microsecond kernels.
        Reads 8 signed INT8 output columns from REG_LOGIT_0..7 (0x0030..0x004C)
        along with physical hardware cycle counter REG_CYCLES (0x000C).
        """
        self.accel.write(self.driver.REG_CTRL, 0x01)

        t0 = time.time()
        while (self.accel.read(self.driver.REG_STATUS) & 0x01) == 0:
            if time.time() - t0 > timeout_sec:
                raise TimeoutError("ProTENS-V GEMM kernel timed out!")

        cycles = self.accel.read(self.driver.REG_CYCLES)
        cols = np.empty(8, dtype=np.int8)
        for i in range(8):
            raw = self.accel.read(self.driver.REG_LOGIT_BASE + (i * 4))
            val = raw & 0xFF
            cols[i] = val - 256 if val >= 128 else val

        # Clear done_latched flag
        self.accel.write(self.driver.REG_STATUS, 0x01)
        return cols, int(cycles)

    def patch_wgt_base(self, wgt_base_row, patch_pc=6, base_word=0x10800000):
        """
        Updates MOVI r2, <wgt_base_row> instruction word in on-chip Instruction RAM
        via 1 single AXI write (< 2 microseconds).
        """
        instr_word = base_word | (int(wgt_base_row) & 0x3FFFF)
        self.accel.write(self.driver.PROG_BASE + (patch_pc * 4), instr_word)

    def write_act_row_words(self, words_u32):
        """Writes packed uint32 words of one A-row into Activation BRAM Bank A (0x1000)."""
        img_base = self.driver.IMG_BASE
        write_fn = self.accel.write
        for i, w in enumerate(words_u32):
            write_fn(img_base + (i * 4), int(w))

    def upload_weight_matrix_direct(self, B):
        """
        Directly packs a numpy Matrix B (shape K x N, N % 8 == 0) in memory and
        writes it into all 4 cores' Weight BRAMs via AXI. Used for tiled DDR3
        blocks or custom user-edited matrix_b.txt files.
        """
        K, N = B.shape
        num_strips = N // 8
        weight_base = self.driver.WEIGHT_BASE
        write_fn = self.accel.write
        b_i8 = np.clip(B, -128, 127).astype(np.int8)

        for core in range(4):
            write_fn(self.driver.REG_CORE_SEL, core)
            row_idx = 0
            for s in range(num_strips):
                col0 = s * 8 + core
                col1 = s * 8 + 4 + core
                for k in range(K):
                    b0 = int(b_i8[k, col0]) & 0xFF
                    b1 = int(b_i8[k, col1]) & 0xFF
                    w0 = (b1 << 8) | b0
                    base = weight_base + (row_idx * 16)
                    write_fn(base + 0, w0)
                    write_fn(base + 4, 0)
                    write_fn(base + 8, 0)
                    write_fn(base + 12, 0)  # Commit 128-bit weight row
                    row_idx += 1

    # ==========================================================================
    # Hex / Text File Parsing Helpers
    # ==========================================================================

    @staticmethod
    def load_matrix_txt(path):
        """Loads a 2D integer matrix from a space/comma-delimited text file."""
        return np.loadtxt(path, dtype=np.int32)

    @staticmethod
    def load_a_hex_as_row_words(hex_path, rows_per_a):
        """
        Reads matrix_a.hex (or chunkN_a.hex) and returns a list where entry m is
        the pre-formatted uint32 word array to burst into IMG_BASE for row m.
        """
        with open(hex_path, "r") as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("//")]

        num_a_rows = len(lines) // rows_per_a
        row_words_list = []
        for m in range(num_a_rows):
            words = []
            for r in range(rows_per_a):
                h = lines[m * rows_per_a + r].zfill(32)
                words.append(int(h[24:32], 16))
                words.append(int(h[16:24], 16))
                words.append(int(h[8:16], 16))
                words.append(int(h[0:8], 16))
            row_words_list.append(words)
        return row_words_list

    @staticmethod
    def pack_a_matrix_as_row_words(A):
        """Packs an in-memory Matrix A (M x K, K % 16 == 0) into IMG_BASE uint32 arrays."""
        A_i8 = np.clip(A, -128, 127).astype(np.int8)
        M, K = A_i8.shape
        return [A_i8[m, :].view(np.uint32).tolist() for m in range(M)]

    # ==========================================================================
    # Core On-Chip Kernel Runner (Arbitrary M x K x N with stationary Weight B)
    # ==========================================================================

    def execute_stationary_b_gemm(self, a_row_words_list, K, N, patch_pc=6, base_word=0x10800000):
        """
        Executes C = A x B on hardware assuming program.hex, weights B (K x N),
        and zero biases are already loaded in FPGA BRAM.
        """
        M = len(a_row_words_list)
        num_strips = N // 8
        C_hw = np.zeros((M, N), dtype=np.int8)
        total_cycles = 0

        for m in range(M):
            # Upload dense packed Row m of Matrix A into Bank A rows 0..(K/16 - 1)
            self.write_act_row_words(a_row_words_list[m])

            # Compute all N/8 strips for this row without re-uploading Row m!
            for s in range(num_strips):
                self.patch_wgt_base(s * K, patch_pc=patch_pc, base_word=base_word)
                cols_8, cyc = self.predict_8cols_fast()
                C_hw[m, s*8 : (s+1)*8] = cols_8
                total_cycles += cyc

        return C_hw, total_cycles

    # ==========================================================================
    # Standalone Package Runners (Modes 1, 2A, 2B, 3, 4)
    # ==========================================================================

    def run_package(self, folder_name, from_txt=False):
        """
        Executes any of the pre-built GEMM benchmark packages:
          - 'mode1_square_64x64'
          - 'mode2a_rect_128x32x64'
          - 'mode2b_rect_32x128x32'
          - 'mode3_chunk_256x64'
          - 'mode4_blocked_256x256'
        """
        pkg_dir = os.path.join(BENCH_DIR, folder_name)
        if not os.path.exists(pkg_dir):
            raise FileNotFoundError(f"Benchmark package not found: {pkg_dir}")

        with open(os.path.join(pkg_dir, "config.json"), "r") as f:
            cfg = json.load(f)

        M, K, N = cfg["M"], cfg["K"], cfg["N"]
        patch_pc = cfg.get("wgt_patch_pc", 6)
        base_word = int(cfg.get("wgt_patch_base_word", "0x10800000"), 16)

        print("\n" + "=" * 72)
        print(f"  ProTENS-V V2.0 GEMM BENCHMARK: {folder_name}")
        print(f"  Dimensions: ({M} x {K}) x ({K} x {N}) -> ({M} x {N})")
        print(f"  Input Source: {'Custom Text Files (matrix_a.txt / matrix_b.txt)' if from_txt else 'Pre-Compiled Hex Package'}")
        print("=" * 72)

        # Load human-readable A, B, and compute expected C
        A = self.load_matrix_txt(os.path.join(pkg_dir, "matrix_a.txt"))
        B = self.load_matrix_txt(os.path.join(pkg_dir, "matrix_b.txt"))

        golden_path = os.path.join(pkg_dir, "golden_c.txt")
        if not from_txt and os.path.exists(golden_path):
            C_cpu = self.load_matrix_txt(golden_path)
        else:
            C_cpu = np.matmul(A.astype(np.int32), B.astype(np.int32))
        C_cpu_int8 = np.clip(C_cpu, -128, 127).astype(np.int8)

        total_ops = 2 * M * K * N
        print(f"Total Arithmetic Ops: {total_ops:,} FLOPs ({total_ops // 2:,} MACs)")

        # Initialize hardware microcode & zero biases ONCE
        self.driver.reset()
        self.driver.load_program(os.path.join(pkg_dir, "program.hex"))
        self.driver.load_all_biases(pkg_dir)

        t_start = time.time()
        total_cycles = 0

        # ------------------------------------------------------------------
        # Mode 4: Hierarchical 2D Blocked GEMM (DDR3 Staging of 64x64 tiles)
        # ------------------------------------------------------------------
        if cfg.get("tile_mode", False):
            tile_sz = cfg["kernel_K"]  # 64
            num_m = M // tile_sz
            num_k = K // tile_sz
            num_n = N // tile_sz
            total_tiles = num_m * num_k * num_n

            C_acc = np.zeros((M, N), dtype=np.int32)
            tile_idx = 0

            for i in range(num_m):
                m_s, m_e = i * tile_sz, (i + 1) * tile_sz
                for j in range(num_n):
                    n_s, n_e = j * tile_sz, (j + 1) * tile_sz
                    for k in range(num_k):
                        tile_idx += 1
                        k_s, k_e = k * tile_sz, (k + 1) * tile_sz
                        A_sub = A[m_s:m_e, k_s:k_e]
                        B_sub = B[k_s:k_e, n_s:n_e]

                        if tile_idx % 8 == 1 or tile_idx == total_tiles:
                            print(f"  -> Executing DDR3 Block Tile {tile_idx}/{total_tiles} [A({i},{k}) x B({k},{j})]...")

                        self.upload_weight_matrix_direct(B_sub)
                        a_rows = self.pack_a_matrix_as_row_words(A_sub)
                        C_sub, cyc = self.execute_stationary_b_gemm(a_rows, tile_sz, tile_sz, patch_pc, base_word)
                        C_acc[m_s:m_e, n_s:n_e] += C_sub.astype(np.int32)
                        total_cycles += cyc

            C_hw = np.clip(C_acc, -128, 127).astype(np.int8)

        # ------------------------------------------------------------------
        # Mode 3: Input Chunking (Streamed input chunks through stationary B)
        # ------------------------------------------------------------------
        elif cfg.get("chunk_rows") is not None:
            chunk_rows = cfg["chunk_rows"]
            num_chunks = M // chunk_rows
            if from_txt:
                self.upload_weight_matrix_direct(B)
            else:
                self.driver.load_all_weights(pkg_dir)

            C_hw = np.zeros((M, N), dtype=np.int8)
            rows_per_a = K // 16
            for c in range(num_chunks):
                print(f"  -> Streaming Input Chunk {c+1}/{num_chunks} ({chunk_rows} rows)...")
                if from_txt:
                    a_rows = self.pack_a_matrix_as_row_words(A[c*chunk_rows:(c+1)*chunk_rows, :])
                else:
                    chunk_hex = os.path.join(pkg_dir, f"chunk{c}_a.hex")
                    a_rows = self.load_a_hex_as_row_words(chunk_hex, rows_per_a)

                C_chunk, cyc = self.execute_stationary_b_gemm(a_rows, K, N, patch_pc, base_word)
                C_hw[c*chunk_rows:(c+1)*chunk_rows, :] = C_chunk
                total_cycles += cyc

        # ------------------------------------------------------------------
        # Modes 1, 2A, 2B: Full On-Chip Stationary B GEMM
        # ------------------------------------------------------------------
        else:
            if from_txt:
                self.upload_weight_matrix_direct(B)
                a_rows = self.pack_a_matrix_as_row_words(A)
            else:
                self.driver.load_all_weights(pkg_dir)
                a_rows = self.load_a_hex_as_row_words(os.path.join(pkg_dir, "matrix_a.hex"), K // 16)

            C_hw, total_cycles = self.execute_stationary_b_gemm(a_rows, K, N, patch_pc, base_word)

        t_wall_ms = (time.time() - t_start) * 1000.0
        t_fabric_ms = total_cycles / (self.clock_mhz * 1000.0)
        gops_fabric = total_ops / (t_fabric_ms * 1e-3 * 1e9)

        # Save hardware result matrix to readable text file
        np.savetxt(os.path.join(pkg_dir, "hw_result_c.txt"), C_hw.astype(np.int32), fmt="%4d")

        # Verify against golden reference
        match = np.array_equal(C_hw, C_cpu_int8)
        max_diff = int(np.max(np.abs(C_hw.astype(np.int32) - C_cpu_int8.astype(np.int32))))

        print("\n--- SILICON BENCHMARK TELEMETRY ---")
        print(f"Verification:       {'[PASS] 100% BIT-EXACT SILICON MATCH!' if match else '[FAIL] Mismatch'}")
        print(f"Max Absolute Error: {max_diff}")
        print(f"Hardware Cycles:    {total_cycles:,} cycles")
        print(f"Silicon Latency:    {t_fabric_ms:.3f} ms (@ {self.clock_mhz} MHz)")
        print(f"Wall-Clock Time:    {t_wall_ms:.2f} ms (incl. AXI transfers)")
        print(f"Sustained GOPS:     {gops_fabric:.4f} Giga-Ops/s (on-chip compute)")
        print("=" * 72)

        return {
            "name": folder_name,
            "shape": (M, K, N),
            "match": match,
            "max_diff": max_diff,
            "cycles": total_cycles,
            "latency_ms": t_fabric_ms,
            "wall_ms": t_wall_ms,
            "gops": gops_fabric,
            "C_hw": C_hw,
            "C_cpu": C_cpu_int8
        }


if __name__ == "__main__":
    print("[GEMMEngine] Standalone GEMM Driver ready.")
