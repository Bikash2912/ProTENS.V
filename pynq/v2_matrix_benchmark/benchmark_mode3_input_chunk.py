#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Mode 3 - Input Chunking / Streaming GEMM (256 x 64 x 64)
# ==============================================================================
import os
import sys
import argparse

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from gemm_engine import GEMMEngine


def main():
    parser = argparse.ArgumentParser(description="Mode 3: Input Chunking GEMM")
    parser.add_argument("--from-txt", action="store_true",
                        help="Read and pack custom integers directly from matrix_a.txt & matrix_b.txt")
    args = parser.parse_args()

    engine = GEMMEngine()
    res = engine.run_package("mode3_chunk_256x64", from_txt=args.from_txt)

    if res["match"]:
        print("\n>>> MODE 3 PASSED: STREAMED 256x64 MATRIX 100% BIT-EXACT! <<<")
    else:
        print("\n>>> MODE 3 FAILED: Numerical mismatch detected. <<<")


if __name__ == "__main__":
    main()
