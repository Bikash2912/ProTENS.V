#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Mode 2 - Maximum Native Rectangular GEMM (2A & 2B)
# ==============================================================================
import os
import sys
import argparse

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from gemm_engine import GEMMEngine


def main():
    parser = argparse.ArgumentParser(description="Mode 2: Rectangular GEMM Benchmarks")
    parser.add_argument("--from-txt", action="store_true",
                        help="Read and pack custom integers directly from matrix_a.txt & matrix_b.txt")
    args = parser.parse_args()

    engine = GEMMEngine()

    print("\n--- Mode 2A: Tall x Wide (128 x 32 x 64) ---")
    res_a = engine.run_package("mode2a_rect_128x32x64", from_txt=args.from_txt)

    print("\n--- Mode 2B: Deep Dot-Product (32 x 128 x 32) ---")
    res_b = engine.run_package("mode2b_rect_32x128x32", from_txt=args.from_txt)

    if res_a["match"] and res_b["match"]:
        print("\n>>> MODE 2 PASSED: BOTH RECTANGULAR SHAPES 100% BIT-EXACT! <<<")
    else:
        print("\n>>> MODE 2 FAILED: Numerical mismatch detected. <<<")


if __name__ == "__main__":
    main()
