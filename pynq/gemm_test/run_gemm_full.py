#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Full 2x2 Matrix Multiplication (GEMM) - All 4 Elements
# ==============================================================================
# Computes the complete 2x2 matrix product C = A x B on FPGA silicon:
#
#   A = [[2, 3],
#        [1, 4]]
#   B = [[5, 6],
#        [7, 8]]
#
#   Expected Full Result C = A x B:
#     C[0,0] = 2*5 + 3*7 = 31
#     C[0,1] = 2*6 + 3*8 = 36
#     C[1,0] = 1*5 + 4*7 = 33
#     C[1,1] = 1*6 + 4*8 = 38
# ==============================================================================

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(".."))
from protensv_driver import ProTENSVDriver

def run_full_gemm():
    print("=" * 65)
    print("  ProTENS-V V2.0: Complete 2x2 Matrix Multiplication on FPGA")
    print("=" * 65)

    model_dir = os.path.dirname(os.path.abspath(__file__))
    bit_path = "../protensv.bit" if os.path.exists("../protensv.bit") else "protensv.bit"

    driver = ProTENSVDriver(bit_path, clock_mhz=12.5)
    print(f"Loading GEMM model weights and micro-instructions...")
    driver.load_model(model_dir)

    A = np.array([[2, 3], [1, 4]], dtype=np.int32)
    B = np.array([[5, 6], [7, 8]], dtype=np.int32)
    expected_C = np.dot(A, B)

    print("\nExpected Mathematical Result C = A x B:")
    print(expected_C)

    # --------------------------------------------------------------------------
    # PASS 1: Multiply Row 0 of A ([2, 3]) with Matrix B
    # --------------------------------------------------------------------------
    print("\n[Pass 1/2] Computing Row 0 of Matrix C (Row 0 of A x B)...")
    buf1 = np.zeros(3136, dtype=np.int8)
    buf1[0]  = 2  # k=0: A[0,0]
    buf1[16] = 3  # k=1: A[0,1]
    words1 = buf1.view(np.uint32)
    for i in range(16):
        driver.accel.write(driver.IMG_BASE + (i * 4), int(words1[i]))

    res1 = driver.predict()
    c00 = res1['logits'][3]
    c01 = res1['logits'][7]
    print(f"  -> Hardware Logits: Logit 3 = {c00}, Logit 7 = {c01}")
    print(f"  -> Computed C[0,0] = {c00} (Expected: 31)")
    print(f"  -> Computed C[0,1] = {c01} (Expected: 36)")

    # --------------------------------------------------------------------------
    # PASS 2: Multiply Row 1 of A ([1, 4]) with Matrix B
    # --------------------------------------------------------------------------
    print("\n[Pass 2/2] Computing Row 1 of Matrix C (Row 1 of A x B)...")
    buf2 = np.zeros(3136, dtype=np.int8)
    buf2[0]  = 1  # k=0: A[1,0]
    buf2[16] = 4  # k=1: A[1,1]
    words2 = buf2.view(np.uint32)
    for i in range(16):
        driver.accel.write(driver.IMG_BASE + (i * 4), int(words2[i]))

    res2 = driver.predict()
    c10 = res2['logits'][3]
    c11 = res2['logits'][7]
    print(f"  -> Hardware Logits: Logit 3 = {c10}, Logit 7 = {c11}")
    print(f"  -> Computed C[1,0] = {c10} (Expected: 33)")
    print(f"  -> Computed C[1,1] = {c11} (Expected: 38)")

    # --------------------------------------------------------------------------
    # COMBINE ALL 4 RESULTS INTO THE FULL 2x2 MATRIX
    # --------------------------------------------------------------------------
    final_hw_matrix = np.array([
        [c00, c01],
        [c10, c11]
    ], dtype=np.int32)

    print("\n" + "=" * 65)
    print("  FINAL COMBINED 2x2 HARDWARE MATRIX RESULT:")
    print("=" * 65)
    print(final_hw_matrix)
    print("=" * 65)

    if np.array_equal(final_hw_matrix, expected_C):
        print(">>> 100% BIT-EXACT MATCH! ALL 4 ENTRIES [31, 36, 33, 38] VERIFIED! <<<")
    else:
        print(">>> MISMATCH: Hardware does not match CPU reference <<<")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    run_full_gemm()
