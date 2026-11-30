"""Convergence check from the final line of norms.csv of runs at increasing resolution.

Usage: python scripts/convergence.py COLUMN RUN_COARSE RUN_MEDIUM RUN_FINE ...
Prints the error of each run and the ratio between neighbours. For a
fourth-order method each halving of dx should divide the error by about 16.
"""
import csv
import math
import sys


def final_value(run_dir, column):
    with open(f"{run_dir}/norms.csv") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1][column]), float(rows[-1]["time"])


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 1
    col, runs = sys.argv[1], sys.argv[2:]
    errs = []
    for r in runs:
        e, t = final_value(r, col)
        errs.append(e)
        print(f"  {r:40s} t={t:.4f}  {col} = {e:.4e}")
    orders = []
    for a, b in zip(errs, errs[1:]):
        ratio = a / b
        orders.append(math.log2(ratio))
        print(f"  ratio {ratio:8.3f}  -> order {math.log2(ratio):.2f}")
    return 0 if all(o > 3.5 for o in orders) else 1


if __name__ == "__main__":
    sys.exit(main())
