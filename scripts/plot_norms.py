"""Plot norms from one or more runs against time (log scale).

Usage: python scripts/plot_norms.py RUN_DIR [RUN_DIR ...] --cols H_L2 M1_L2 [--out plot.png]
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--cols", nargs="+", default=["H_L2"])
    ap.add_argument("--out", default="norms.png")
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for run in args.runs:
        with open(f"{run}/norms.csv") as f:
            rows = list(csv.DictReader(f))
        t = [float(r["time"]) for r in rows]
        for c in args.cols:
            ax.semilogy(t, [abs(float(r[c])) for r in rows], label=f"{run.rstrip('/').split('/')[-1]}: {c}")
    ax.set_xlabel("time")
    ax.set_ylabel("norm")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
