"""Plot Psi4 modes from psi4.csv, and the strain from double integration.

Usage: python scripts/plot_psi4.py RUN_DIR [--mode 2,0] [--radii 4 5 6]
           [--out psi4.png] [--no-strain]
       python scripts/plot_psi4.py runs/head_on --mode 2,0

Panels (for the chosen (l, m) mode, one curve per extraction radius):
  1. Re Psi4_lm vs time.
  2. |Psi4_lm| vs time (log scale).
  3. Re h_lm vs time, where h is the strain from double time integration
     of Psi4 (see below).

Strain, and why it is approximate
---------------------------------
Psi4 = d^2/dt^2 (h_+ - i h_x) for an outgoing wave (see psi4.h), so the
strain is in principle the double time integral of Psi4. In practice
the two integration constants are unknown and any constant offset or
slow drift in Psi4 integrates into a large spurious drift in h. This
script does the simplest thing that is honest about that: it removes
the mean of Psi4, integrates twice with the trapezoidal rule, and
removes a best-fit straight line after each integration. That is enough
to see the merger burst and the ringdown shape, but it is NOT a
publication-quality strain: for that, use fixed-frequency integration
(Reisswig & Pollney, Class. Quantum Grav. 28, 195015 (2011)) or
Cauchy-characteristic extraction, and check the result is stable
across extraction radii. The strain panel is labelled "approximate"
in the figure for exactly this reason.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_psi4(run_dir):
    with open(f"{run_dir}/psi4.csv") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["time"]) for r in rows])
    return t, rows


def mode_series(rows, radius, l, m):
    re = f"psi4_r{radius:.2f}_l{l}m{m}_re"
    im = f"psi4_r{radius:.2f}_l{l}m{m}_im"
    vals = np.array([complex(float(r[re]), float(r[im])) for r in rows])
    return vals


def strain_approx(t, psi):
    """Double trapezoidal integral of psi, with linear detrending.

    Removes the mean first (a constant offset would integrate into a
    linear drift), then after each integration removes the best-fit
    straight line. See the module docstring: approximate only.
    """
    y = psi - psi.mean()
    hdot = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    hdot = hdot - np.polyval(np.polyfit(t, hdot, 1), t)
    h = np.concatenate([[0.0], np.cumsum(0.5 * (hdot[1:] + hdot[:-1]) * np.diff(t))])
    h = h - np.polyval(np.polyfit(t, h, 1), t)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory containing psi4.csv")
    ap.add_argument("--mode", default="2,0", help="l,m mode, e.g. 2,0 (default)")
    ap.add_argument("--radii", nargs="+", type=float, default=None,
                    help="extraction radii to plot (default: all in psi4.csv)")
    ap.add_argument("--out", default="psi4.png")
    ap.add_argument("--no-strain", action="store_true", help="skip the strain panel")
    args = ap.parse_args()
    l, m = (int(v) for v in args.mode.split(","))
    t, rows = read_psi4(args.run)
    if args.radii is None:
        radii = sorted({float(c.split("_")[1][1:]) for c in rows[0] if c.startswith("psi4_r")})
    else:
        radii = args.radii

    n_panels = 2 if args.no_strain else 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.2 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    for r in radii:
        psi = mode_series(rows, r, l, m)
        label = f"r = {r:g} M"
        axes[0].plot(t, psi.real, label=label)
        axes[1].semilogy(t, np.abs(psi), label=label)
        if not args.no_strain:
            h = strain_approx(t, psi)
            axes[-1].plot(t, h.real, label=label)
    axes[0].set_ylabel(f"Re Psi4_{l}{m}")
    axes[0].set_title(f"Psi4 (l={l}, m={m}), {args.run} — strain panel is approximate, see plot_psi4.py")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel(f"|Psi4_{l}{m}|")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    if not args.no_strain:
        axes[-1].set_ylabel(f"Re h_{l}{m} (approx.)")
        axes[-1].grid(True, alpha=0.3)
        axes[-1].legend(fontsize=8)
    axes[-1].set_xlabel("time (M)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
