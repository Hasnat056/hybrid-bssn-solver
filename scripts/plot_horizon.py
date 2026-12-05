"""Plot apparent-horizon surfaces from horizon.csv.

Usage: python scripts/plot_horizon.py RUN_DIR [--out horizon.png]
       python scripts/plot_horizon.py runs/head_on --out runs/head_on/horizon.png

Panels:
  1. Irreducible mass M_irr(t) per surface, with the error band
     M_irr +- err_M (err_M is the quadrature of the three reported
     error components — see src/physics/bssn/horizon.h — propagated
     through R and M = R/2).
  2. Areal radius R(t) per surface, with the error band R +- err_R.

The common horizon is the surface named "chi": the first time it
appears is the common-horizon formation time, printed on the figure
and to stdout. For the head-on run the README reference numbers are:
two horizons of ~0.53-0.56 each before the merger, a common horizon
near t = 11 M with mass ~0.97-0.99, punctures meeting at ~20-25 M.
After that the README mass drifts down to ~0.86 by t = 28 M, which
is numerical error from the small box and the coarse grid — if the
in-code finder shows the same drift, that is the same error, not a
new one; check whether the error bands cover it.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_horizon(run_dir):
    with open(f"{run_dir}/horizon.csv") as f:
        rows = list(csv.DictReader(f))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory containing horizon.csv")
    ap.add_argument("--out", default="horizon.png")
    args = ap.parse_args()
    rows = read_horizon(args.run)
    if not rows:
        print("no horizon surfaces in horizon.csv (empty file or no crossing found)")
        return
    surfaces = sorted({r["surface"] for r in rows})
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    common_t = None
    for s in surfaces:
        sel = [r for r in rows if r["surface"] == s]
        t = np.array([float(r["time"]) for r in sel])
        mirr = np.array([float(r["M_irr"]) for r in sel])
        em = np.array([float(r["err_M"]) for r in sel])
        R = np.array([float(r["R"]) for r in sel])
        eR = np.array([float(r["err_R"]) for r in sel])
        label = f"{s} ({sel[0]['method']})"
        axes[0].plot(t, mirr, label=label)
        axes[0].fill_between(t, mirr - em, mirr + em, alpha=0.25)
        axes[1].plot(t, R, label=label)
        axes[1].fill_between(t, R - eR, R + eR, alpha=0.25)
        if s == "chi" and common_t is None and len(t):
            common_t = t[0]
    axes[0].set_ylabel("M_irr")
    axes[0].set_title(f"Apparent horizons, {args.run}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("R (areal radius)")
    axes[1].set_xlabel("time (M)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    if common_t is not None:
        axes[0].axvline(common_t, color="k", linestyle="--", alpha=0.5)
        axes[0].text(common_t, axes[0].get_ylim()[1], f" common horizon t={common_t:g} M",
                     fontsize=8, verticalalignment="top")
        print(f"common horizon first appears at t = {common_t:g} M")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
