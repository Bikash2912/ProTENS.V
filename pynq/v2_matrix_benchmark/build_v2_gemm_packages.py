#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: PC-Side GEMM Package Builder
# ==============================================================================
# Generates complete, standalone, self-contained PYNQ-Z2 deployment packages
# for all 4 GEMM Benchmark Modes:
#   - mode1_square_64x64      : 64 x 64 x 64 Native Square GEMM
#   - mode2a_rect_128x32x64   : 128 x 32 x 64 Rectangular (Tall x Wide)
#   - mode2b_rect_32x128x32   : 32 x 128 x 32 Rectangular (Deep K=128)
#   - mode3_chunk_256x64      : 256 x 64 x 64 Input-Streamed Chunking
#   - mode4_blocked_256x256   : 256 x 256 x 256 Full 2D Blocked DDR3 GEMM
#
# Each folder receives:
#   - program.asm             (Dedicated micro-ISA assembly for its K depth)
#   - program.hex             (Pre-compiled machine code <= 1024 words)
#   - matrix_a.txt            (Human-readable integer Matrix A)
#   - matrix_b.txt            (Human-readable integer Matrix B)
#   - golden_c.txt            (Expected integer Matrix C = A x B)
#   - matrix_a.hex            (Hardware Activation BRAM rows, when B fits on-chip)
#   - weights_core0..3.hex    (Pre-packed Weight BRAM hex files)
#   - bias_core0..3.hex       (Zero-initialized 512-bit Bias BRAM hex files)
#   - config.json             (Metadata & MOVI patch PC index)
# ==============================================================================

import os
import sys
import json
import subprocess
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
COMPILER_DIR = os.path.abspath(os.path.join(BENCH_DIR, "..", "..", "compiler"))
ASM_PY = os.path.join(COMPILER_DIR, "asm.py")


def generate_asm_source(K, name):
    """Generates a dedicated GEMM assembly program for inner dimension K."""
    assert K % 4 == 0 and K <= 256, f"K={K} must be a multiple of 4 and <= 256"
    k_chunks = K // 4
    asm = f"""; =============================================================================
; ProTENS-V V2.0 - GEMM Kernel Assembly: {name}
; Inner Depth K = {K} ({k_chunks} K-chunks of 4)
; Architecture: 4 cores x 2 columns/core = 8 columns/pass via LOGIT_0..7
; =============================================================================
.slot 0

    MASK_SET      0xFFFF      ; Enable all 16 lanes
    SET_PRECISION 0           ; INT8 precision mode
    QUANT_CONFIG  0, 1, 0     ; shift=0, M0=1, relu=0 (exact signed integer math)

    ; Act AGU: count=64 activates hardware FC1 dense-row mode (current_layer=3'd4)
    ; Reads up to 256 elements (16 rows x 16 bytes) densely from Bank A rows 0..15
    MOVI r0, 0
    MOVI r1, 4
    AGU_CONFIG 0, r0, r1, 64

    ; Weight AGU: r2 holds starting Weight BRAM row for the 8-col strip (PC = 6)
    ; Host patches PC=6 imm18 with (strip_idx * {K}) in 1 AXI write!
    MOVI r2, 0
    AGU_CONFIG 1, r2, r1, 0

    SYS_CLEAR 0               ; Pre-load zero bias row 0 into PE accumulators

    MOVI r6, {k_chunks}       ; Loop counter = {K} / 4 = {k_chunks}
gemm_k_loop:
    SYS_LOAD_AGU 0, 4         ; Load 4 A-elements + 4x4 weights across 4 cores
    SYS_START                 ; Systolic MAC pass
    AGU_ADV 0                 ; Advance A quarter/row pointer
    AGU_ADV 1                 ; Advance Wgt BRAM row += 4
    LOOP r6, gemm_k_loop

    SYS_DRAIN 0x10000         ; Bit 16 = PUBLISH -> LOGIT_0..7 (8 cols), NO toggle
    HALT
"""
    return asm.strip() + "\n"


def compile_asm_to_trimmed_hex(asm_path, hex_path):
    """Compiles .asm via compiler/asm.py and trims trailing unused zero lines."""
    temp_hex = hex_path + ".tmp"
    res = subprocess.run([sys.executable, ASM_PY, asm_path, "-o", temp_hex],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Assembler failed on {asm_path}:\n{res.stderr}")

    with open(temp_hex, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    os.remove(temp_hex)

    # Find last non-zero instruction word
    last_nz = 0
    for idx, line in enumerate(lines[:1024]):
        if int(line, 16) != 0:
            last_nz = idx

    # Keep through last instruction + 2 safety NOPs (well under 1024)
    trimmed = lines[:min(last_nz + 3, 1024)]

    # Verify PC=6 is MOVI r2, 0 (opcode 0x04, rd=2 -> 0x10800000)
    if int(trimmed[6], 16) != 0x10800000:
        raise RuntimeError(f"Expected MOVI r2, 0 (0x10800000) at PC=6, got {trimmed[6]}")

    with open(hex_path, "w") as f:
        f.write("\n".join(trimmed) + "\n")

    return len(trimmed)


def write_matrix_txt(path, mat):
    """Writes a 2D integer matrix to a human-readable space-delimited text file."""
    np.savetxt(path, mat.astype(np.int32), fmt="%4d")


def pack_matrix_a_to_hex(A, hex_path):
    """
    Packs all M rows of Matrix A (M x K, K multiple of 16) into BRAM Activation format.
    Each row of A occupies (K // 16) lines of 32 hex chars (16 bytes, little-endian).
    """
    M, K = A.shape
    assert K % 16 == 0, f"K={K} must be a multiple of 16"
    rows_per_a = K // 16
    lines = []

    for m in range(M):
        for r in range(rows_per_a):
            chunk = A[m, r*16 : (r+1)*16]
            # Byte 0 is rightmost 2 hex chars
            byte_strs = []
            for val in reversed(chunk):
                v = int(val)
                if v < 0:
                    v += 256
                byte_strs.append(f"{v & 0xFF:02x}")
            lines.append("".join(byte_strs))

    with open(hex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


def pack_matrix_b_to_weight_hex(B, out_dir):
    """
    Packs Matrix B (K x N) across the 4 cores in 8-column strips for LOGIT_0..7.
    For each 8-column strip (cols s*8 .. s*8 + 7):
      - Core c (0..3) takes Global Col (s*8 + c)     into PE Col 0 (byte 0 -> LOGIT_c)
      - Core c (0..3) takes Global Col (s*8 + 4 + c) into PE Col 1 (byte 1 -> LOGIT_{4+c})
      - Bytes 2..15 = 0
    Weight rows for strip s live at [s*K .. (s+1)*K - 1] in each core's Weight BRAM.
    """
    K, N = B.shape
    assert N % 8 == 0, f"N={N} must be a multiple of 8"
    num_strips = N // 8
    assert num_strips * K <= 1024, f"Weight BRAM overflow: {num_strips * K} > 1024 rows!"

    for core in range(4):
        lines = []
        for s in range(num_strips):
            col0 = s * 8 + core
            col1 = s * 8 + 4 + core
            for k in range(K):
                b0 = int(B[k, col0])
                b1 = int(B[k, col1])
                b0 = (b0 + 256) if b0 < 0 else b0
                b1 = (b1 + 256) if b1 < 0 else b1
                # Little-endian 128-bit row: [0..0, b1, b0]
                hex_line = ("00" * 14) + f"{b1 & 0xFF:02x}{b0 & 0xFF:02x}"
                lines.append(hex_line)

        with open(os.path.join(out_dir, f"weights_core{core}.hex"), "w") as f:
            f.write("\n".join(lines) + "\n")


def write_zero_biases(out_dir, num_rows=1):
    """Writes zero 512-bit bias hex files for all 4 cores."""
    zero_row = "0" * 128
    for core in range(4):
        with open(os.path.join(out_dir, f"bias_core{core}.hex"), "w") as f:
            for _ in range(num_rows):
                f.write(zero_row + "\n")


def build_package(folder_name, M, K, N, seed_a, seed_b, val_range=(-2, 3),
                  tile_mode=False, chunk_rows=None):
    pkg_dir = os.path.join(BENCH_DIR, folder_name)
    os.makedirs(pkg_dir, exist_ok=True)
    print(f"\n[Builder] Generating {folder_name} (M={M}, K={K}, N={N})...")

    # 1. Generate deterministic integer matrices
    rng_a = np.random.RandomState(seed_a)
    rng_b = np.random.RandomState(seed_b)
    A = rng_a.randint(val_range[0], val_range[1], size=(M, K), dtype=np.int8)
    B = rng_b.randint(val_range[0], val_range[1], size=(K, N), dtype=np.int8)
    C_golden = np.matmul(A.astype(np.int32), B.astype(np.int32))

    c_min, c_max = int(C_golden.min()), int(C_golden.max())
    if c_min < -128 or c_max > 127:
        raise ValueError(f"Golden C range [{c_min}, {c_max}] exceeds signed INT8!")

    # 2. Write human-readable text files
    write_matrix_txt(os.path.join(pkg_dir, "matrix_a.txt"), A)
    write_matrix_txt(os.path.join(pkg_dir, "matrix_b.txt"), B)
    write_matrix_txt(os.path.join(pkg_dir, "golden_c.txt"), C_golden)

    # 3. Generate & compile dedicated assembly program
    kernel_k = 64 if tile_mode else K
    asm_src = generate_asm_source(kernel_k, folder_name)
    asm_path = os.path.join(pkg_dir, "program.asm")
    hex_path = os.path.join(pkg_dir, "program.hex")
    with open(asm_path, "w") as f:
        f.write(asm_src)
    num_instr = compile_asm_to_trimmed_hex(asm_path, hex_path)

    # 4. Generate zero biases
    write_zero_biases(pkg_dir, num_rows=1)

    # 5. Generate hex files for Matrix A and Weights B
    if chunk_rows is not None:
        # Mode 3: generate split chunk hex files + single stationary B weights
        num_chunks = M // chunk_rows
        for c in range(num_chunks):
            pack_matrix_a_to_hex(A[c*chunk_rows:(c+1)*chunk_rows, :],
                                 os.path.join(pkg_dir, f"chunk{c}_a.hex"))
        pack_matrix_b_to_weight_hex(B, pkg_dir)
    elif not tile_mode:
        # Modes 1 & 2: single full matrix_a.hex and weights_core0..3.hex
        pack_matrix_a_to_hex(A, os.path.join(pkg_dir, "matrix_a.hex"))
        pack_matrix_b_to_weight_hex(B, pkg_dir)
    else:
        # Mode 4 (256x256x256): Generate sample 64x64 tile 0 weights + all matrices in .txt
        pack_matrix_a_to_hex(A[:64, :64], os.path.join(pkg_dir, "tile0_a.hex"))
        pack_matrix_b_to_weight_hex(B[:64, :64], pkg_dir)

    # 6. Write config.json
    cfg = {
        "name": folder_name,
        "M": M,
        "K": K,
        "N": N,
        "kernel_K": kernel_k,
        "wgt_patch_pc": 6,
        "wgt_patch_base_word": "0x10800000",
        "num_instructions": num_instr,
        "golden_range": [c_min, c_max],
        "tile_mode": tile_mode,
        "chunk_rows": chunk_rows
    }
    with open(os.path.join(pkg_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"  -> Created {folder_name}: {num_instr} instructions, C range [{c_min}, {c_max}] (INT8 exact!)")


def main():
    print("=" * 72)
    print("  ProTENS-V V2.0: Building Pre-Compiled Standalone GEMM Packages")
    print("=" * 72)

    # Mode 1: Max Native Square (64 x 64 x 64) -> range [-2, 2], max sum < 128
    build_package("mode1_square_64x64", M=64, K=64, N=64, seed_a=101, seed_b=202, val_range=(-2, 3))

    # Mode 2A: Max Native Rectangular (Tall x Wide: 128 x 32 x 64) -> [-3, 3]
    build_package("mode2a_rect_128x32x64", M=128, K=32, N=64, seed_a=303, seed_b=404, val_range=(-3, 4))

    # Mode 2B: Max Native Rectangular (Wide x Tall / Deep K: 32 x 128 x 32) -> [-1, 1]
    build_package("mode2b_rect_32x128x32", M=32, K=128, N=32, seed_a=505, seed_b=606, val_range=(-1, 2))

    # Mode 3: Input Chunking (256 x 64 x 64, streamed in 4 chunks of 64 rows)
    build_package("mode3_chunk_256x64", M=256, K=64, N=64, seed_a=707, seed_b=808, val_range=(-2, 3),
                  chunk_rows=64)

    # Mode 4: Full 2D Blocked DDR3 Hierarchical GEMM (256 x 256 x 256)
    # Using [-1, 1] with balanced distribution so 256-deep accumulations fit cleanly in INT8 [-128, 127]
    build_package("mode4_blocked_256x256", M=256, K=256, N=256, seed_a=909, seed_b=1010, val_range=(-1, 2),
                  tile_mode=True)

    # Pre-compiled Kernels Library (for arbitrary user matrices across all K depths 4..256)
    kernels_dir = os.path.join(BENCH_DIR, "kernels")
    os.makedirs(kernels_dir, exist_ok=True)
    write_zero_biases(kernels_dir, num_rows=1)
    k_depths = list(range(4, 260, 4))  # 4, 8, 12, ..., 256 (all 64 possible hardware chunk depths)
    print(f"\n[Builder] Generating {len(k_depths)} pre-compiled assembly/hex kernels in kernels/...")
    for k_val in k_depths:
        asm_src = generate_asm_source(k_val, f"gemm_k{k_val}")
        asm_p = os.path.join(kernels_dir, f"program_k{k_val}.asm")
        hex_p = os.path.join(kernels_dir, f"program_k{k_val}.hex")
        with open(asm_p, "w") as f:
            f.write(asm_src)
        compile_asm_to_trimmed_hex(asm_p, hex_p)
    print(f"  -> Built all {len(k_depths)} kernels (K=4..256)!")

    print("\n" + "=" * 72)
    print("  ALL STANDALONE PACKAGES & KERNELS BUILT SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    main()
