"""Convergence order from the final line of norms.csv of runs at different resolutions.

Usage: python scripts/convergence.py COLUMN RUN_COARSE RUN_FINER ... [--min-order 3.8] [--max-order 4.2]

The grid spacing of each run is read from its log.txt, so the runs do not
have to halve dx. Between neighbouring runs it prints
    order = log(e_coarse / e_fine) / log(dx_coarse / dx_fine)
For a fourth-order method each halving of dx divides the error by about 16
(order 4). The exit code is 0 if every order lies in [min-order, max-order].
"""
import argparse
import csv
import math
import re
import sys


def final_value(run_dir, column):
    with open(f"{run_dir}/norms.csv") as f:
        rows = list(csv.DictReader(f))
    return float(rows[-1][column]), float(rows[-1]["time"])


def grid_dx(run_dir):
    with open(f"{run_dir}/log.txt") as f:
        for line in f:
            m = re.search(r"\bdx ([0-9.eE+-]+),", line)
            if m:
                return float(m.group(1))
    raise ValueError(f"no dx in {run_dir}/log.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("column")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--min-order", type=float, default=3.8)   # ratio 14 per halving
    ap.add_argument("--max-order", type=float, default=4.2)   # ratio 18 per halving
    args = ap.parse_args()
    if len(args.runs) < 2:
        ap.error("need at least two runs")

    errs, dxs = [], []
    for r in args.runs:
        e, t = final_value(r, args.column)
        dx = grid_dx(r)
        errs.append(e)
        dxs.append(dx)
        print(f"  {r:40s} dx={dx:.6g} t={t:.4f}  {args.column} = {e:.4e}")
    ok = True
    for (e1, d1), (e2, d2) in zip(zip(errs, dxs), zip(errs[1:], dxs[1:])):
        order = math.log(e1 / e2) / math.log(d1 / d2)
        good = args.min_order <= order <= args.max_order
        ok = ok and good
        print(f"  ratio {e1 / e2:8.3f}  -> order {order:.2f}  {'ok' if good else 'OUTSIDE'} "
              f"[{args.min_order}, {args.max_order}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
