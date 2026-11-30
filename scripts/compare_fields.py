"""Compare the final fields of two runs point by point.

Usage: python scripts/compare_fields.py RUN_A RUN_B [--tol 1e-14]
Exit code 0 if every variable agrees within the tolerance.
"""
import argparse
import sys

import numpy as np

from fields import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=float, default=1e-14)
    args = ap.parse_args()
    ha, fa = load(args.a)
    hb, fb = load(args.b)
    if ha["step"] != hb["step"]:
        print(f"different final steps: {ha['step']} vs {hb['step']}")
        return 1
    worst = 0.0
    for v in fa:
        diff = np.max(np.abs(fa[v] - fb[v]))
        scale = max(np.max(np.abs(fa[v])), 1e-300)
        worst = max(worst, diff)
        print(f"  {v:8s} max |diff| = {diff:.3e}   (max |value| = {scale:.3e})")
    ok = worst <= args.tol
    print("MATCH" if ok else "DIFFERENT", f"(largest difference {worst:.3e}, tolerance {args.tol:.0e})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
