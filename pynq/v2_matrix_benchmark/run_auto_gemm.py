#!/usr/bin/env python3
# ==============================================================================
# ProTENS-V V2.0: Hierarchical CLI Runner for Auto-GEMM (Modes 1 - 5)
# ==============================================================================
# Examples:
#   python3 run_auto_gemm.py --a mode1_square_64x64/matrix_a.txt --b mode1_square_64x64/matrix_b.txt
#   python3 run_auto_gemm.py --a mode1_square_64x64/matrix_a.hex --b custom_b.txt --shape-a 64x64
#   python3 run_auto_gemm.py --size 300 64 64
#   python3 run_auto_gemm.py --size 1000 1000 1000
# ==============================================================================
import os
import sys
import argparse
import numpy as np

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

from auto_gemm_dispatcher import AutoGEMMDispatcher


def parse_shape(s):
    if not s:
        return None
    parts = s.lower().replace("x", " ").replace(",", " ").split()
    return (int(parts[0]), int(parts[1])) if len(parts) == 2 else None


def main():
    ap = argparse.ArgumentParser(description="ProTENS-V V2.0 Hierarchical Auto-GEMM CLI")
    ap.add_argument("--a", help="Path to Matrix A file (.txt, .csv, or .hex)")
    ap.add_argument("--b", help="Path to Matrix B file (.txt, .csv, or .hex)")
    ap.add_argument("--shape-a", help="Optional explicit shape M x K for raw .hex Matrix A (e.g. 64x64)")
    ap.add_argument("--shape-b", help="Optional explicit shape K x N for raw .hex Matrix B (e.g. 64x64)")
    ap.add_argument("--size", nargs=3, type=int, metavar=("M", "K", "N"),
                    help="Generate random test matrices of shape (M x K) x (K x N) and run")
    ap.add_argument("--no-quant", action="store_true", help="Disable auto right-shift scaling when dot product > 127")
    args = ap.parse_args()

    disp = AutoGEMMDispatcher(clock_mhz=12.5)

    if args.a and args.b:
        res = disp.run_auto_gemm(
            args.a, args.b,
            shape_a=parse_shape(args.shape_a),
            shape_b=parse_shape(args.shape_b),
            auto_quant=not args.no_quant
        )
    elif args.size:
        M, K, N = args.size
        rng = np.random.RandomState(2026)
        A = rng.randint(-1, 2, size=(M, K), dtype=np.int8)
        B = rng.randint(-1, 2, size=(K, N), dtype=np.int8)
        res = disp.run_auto_gemm(A, B, auto_quant=not args.no_quant)
    else:
        ap.print_help()
        return

    print(f"\nArtifacts saved to: {os.path.join(BENCH_DIR, 'auto_last_run')}")
    print(f"Final Match Status: {'PASS (BIT-EXACT)' if res['match'] else 'DIFF DETECTED'}")


if __name__ == "__main__":
    main()
