#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Mode 4 - 2D Blocked Hierarchical GEMM (256 x 256 x 256 DDR3)
# ==============================================================================
import os
import sys
import argparse

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from gemm_engine import GEMMEngine


def main():
    parser = argparse.ArgumentParser(description="Mode 4: 256x256x256 Blocked DDR3 GEMM")
    parser.add_argument("--from-txt", action="store_true",
                        help="Read custom matrices from matrix_a.txt & matrix_b.txt")
    args = parser.parse_args()

    engine = GEMMEngine()
    res = engine.run_package("mode4_blocked_256x256", from_txt=args.from_txt)

    if res["match"]:
        print("\n>>> MODE 4 PASSED: 256x256x256 HIERARCHICAL GEMM 100% BIT-EXACT! <<<")
    else:
        print("\n>>> MODE 4 FAILED: Numerical mismatch detected. <<<")


if __name__ == "__main__":
    main()
