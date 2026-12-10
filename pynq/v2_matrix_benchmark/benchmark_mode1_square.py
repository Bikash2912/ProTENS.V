#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Mode 1 - Maximum Native Square GEMM (64 x 64 x 64)
# ==============================================================================
import os
import sys
import argparse

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from gemm_engine import GEMMEngine


def main():
    parser = argparse.ArgumentParser(description="Mode 1: 64x64x64 Native Square GEMM")
    parser.add_argument("--from-txt", action="store_true",
                        help="Read and pack custom integers directly from matrix_a.txt & matrix_b.txt")
    args = parser.parse_args()

    engine = GEMMEngine()
    res = engine.run_package("mode1_square_64x64", from_txt=args.from_txt)
    if res["match"]:
        print("\n>>> MODE 1 PASSED: 100% BIT-EXACT SILICON MATCH! <<<")
    else:
        print("\n>>> MODE 1 FAILED: Numerical mismatch detected. <<<")


if __name__ == "__main__":
    main()
