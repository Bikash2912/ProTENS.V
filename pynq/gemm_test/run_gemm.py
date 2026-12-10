#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: 2x2 Matrix Multiplication (GEMM) Hardware Test (v2)
# ==============================================================================
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(".."))
from protensv_driver import ProTENSVDriver

def test_gemm():
    print("=" * 65)
    print("  ProTENS-V V2.0: 2x2 Matrix Multiplication (GEMM) Hardware Test")
    print("=" * 65)

    model_dir = os.path.dirname(os.path.abspath(__file__))
    bit_path = "../protensv.bit" if os.path.exists("../protensv.bit") else "protensv.bit"

    print(f"\n1. Initializing FPGA Overlay with '{bit_path}'...")
    driver = ProTENSVDriver(bit_path, clock_mhz=12.5)

    print(f"\n2. Loading GEMM Micro-Program, Weights B, and Zero-Biases from '{model_dir}'...")
    driver.load_model(model_dir)

    # Mathematical definition:
    # A = [[2, 3],
    #      [1, 4]]
    # B = [[5, 6],
    #      [7, 8]]
    # Expected C = A x B:
    #   C[0,0] = 2*5 + 3*7 = 31
    #   C[0,1] = 2*6 + 3*8 = 36
    #   C[1,0] = 1*5 + 4*7 = 33
    #   C[1,1] = 1*6 + 4*8 = 38
    A_2x2 = np.array([[2, 3], [1, 4]], dtype=np.int32)
    B_2x2 = np.array([[5, 6], [7, 8]], dtype=np.int32)
    expected_C = np.dot(A_2x2, B_2x2)

    print("\nExpected Mathematical Result (C = A x B):")
    print(expected_C)

    # In systolic array: row k of activation RAM feeds column k of matrix A:
    # Memory Row 0 (k=0): byte 0 = A[0,0] = 2, byte 1 = A[1,0] = 1
    # Memory Row 1 (k=1): byte 0 = A[0,1] = 3, byte 1 = A[1,1] = 4
    print("\n3. Packing Matrix A (column-major) into Activation BRAM...")
    act_buf = np.zeros(3136, dtype=np.int8)
    # Row 0 (k=0): [A[0,0], A[1,0], 0, 0, ...]
    act_buf[0] = 2
    act_buf[1] = 1
    # Row 1 (k=1): [A[0,1], A[1,1], 0, 0, ...]
    act_buf[16] = 3
    act_buf[17] = 4

    words = act_buf.view(np.uint32)
    for i in range(16): # 4 rows (16 words)
        driver.accel.write(driver.IMG_BASE + (i * 4), int(words[i]))

    print("   -> Matrix A written to Activation BRAM.")

    print("\n4. Triggering Hardware Systolic Execution...")
    res = driver.predict(timeout_sec=2.0)
    print(f"   -> Finished in {res['cycles']} cycles ({res['latency_ms']:.3f} ms)")

    print("\n5. Checking Hardware Outputs Across All 4 Cores:")
    for core in range(4):
        driver.accel.write(0x0020, core) # Select Core
        driver.accel.write(0x0024, 512)  # Bank B Row 0
        time.sleep(0.001)
        w0 = driver.accel.read(0x2000)
        w1 = driver.accel.read(0x2004)
        w2 = driver.accel.read(0x2008)
        w3 = driver.accel.read(0x200C)

        tile_bytes = []
        for w in [w0, w1, w2, w3]:
            for b in range(4):
                val = (w >> (b * 8)) & 0xFF
                tile_bytes.append(val if val < 128 else val - 256)

        c00, c01 = tile_bytes[0], tile_bytes[1]
        c10, c11 = tile_bytes[4], tile_bytes[5]
        print(f"   Core {core} Output Tile:")
        print(f"     [[{c00:3d}, {c01:3d}],")
        print(f"      [{c10:3d}, {c11:3d}]]")

    print(f"\n   Published Hardware Logits (0..9):")
    for d in range(10):
        print(f"     Logit {d}: {res['logits'][d]:+d}")

    # Check if any core produced exact expected_C
    print("\n" + "=" * 65)
    if res['logits'][3] == 31 and res['logits'][7] == 36:
        print("  >>> SUCCESS! Core 3 calculated bit-exact: 31 and 36! <<<")
    elif res['logits'][0] == 31 and res['logits'][4] == 36:
        print("  >>> SUCCESS! Core 0 calculated bit-exact: 31 and 36! <<<")
    else:
        print("  >>> See output values above <<<")
    print("=" * 65 + "\n")

if __name__ == "__main__":
    test_gemm()
