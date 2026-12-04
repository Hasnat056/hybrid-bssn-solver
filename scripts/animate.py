"""Make an animation (GIF or MP4) from the field files of one run.

The run must save fields during the time loop (out_every > 0).

Two kinds of picture:
  line   one variable along x (middle of y and z). For the gauge wave the
         exact answer is drawn as well, so you can see the solver follows it.
  slice  colour map of one variable on the middle z plane.

Usage:
  python scripts/animate.py RUN_DIR --mode line  --var alpha --out wave.gif
  python scripts/animate.py RUN_DIR --mode slice --var alpha --out slice.gif
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fields import load  # noqa: E402


def steps_in(run_dir):
    files = glob.glob(os.path.join(run_dir, "fields_*_r0000.bin"))
    return sorted(int(os.path.basename(f).split("_")[1]) for f in files)


def read_params(run_dir):
    """Reads the 'parameters:' block of log.txt into a dict of strings."""
    p, inside = {}, False
    with open(os.path.join(run_dir, "log.txt")) as f:
        for line in f:
            if line.startswith("parameters:"):
                inside = True
                continue
            if inside:
                if "=" not in line:
                    break
                k, v = line.split("=", 1)
                p[k.strip()] = v.strip()
    return p


def exact_alpha(x, t, prm):
    """Lapse of the gauge wave along x (direction (1,0,0) only)."""
    amp = float(prm.get("gw_amp", 0.01))
    d = float(prm.get("gw_d", 1.0))
    return np.sqrt(1 - amp * np.sin(2 * np.pi * (x - t) / d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mode", choices=["line", "slice"], default="line")
    ap.add_argument("--var", default="alpha")
    ap.add_argument("--out", default="simulation.gif")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    steps = steps_in(args.run)
    if len(steps) < 2:
        sys.exit("need several saved steps: run with out_every > 0")
    prm = read_params(args.run)
    gauge_1d = prm.get("bssn_test") == "gauge_wave" and prm.get("gw_dir", "1 0 0").split() == ["1", "0", "0"]

    frames = []
    for s in steps:
        h, f = load(args.run, s)
        frames.append((h["time"], f[args.var]))
    h = load(args.run, steps[0])[0]
    gx, gy, gz = h["gn"]
    x = h["lo"][0] + np.arange(gx) * h["dx"][0]
    y = h["lo"][1] + np.arange(gy) * h["dx"][1]
    lo = min(a.min() for _, a in frames)
    hi = max(a.max() for _, a in frames)
    pad = 0.1 * (hi - lo) if hi > lo else 1e-12

    fig, ax = plt.subplots(figsize=(7, 4.2))
    title = ax.set_title("placeholder so tight_layout leaves room")
    if args.mode == "line":
        (sim,) = ax.plot([], [], "o", ms=3.5, color="tab:blue", label="solver")
        if gauge_1d and args.var == "alpha":
            (ex,) = ax.plot([], [], "-", lw=1.2, color="tab:red", label="exact answer")
        else:
            ex = None
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("x")
        ax.set_ylabel(args.var)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")
        xf = np.linspace(x[0], x[-1], 400)

        def draw(i):
            t, a = frames[i]
            sim.set_data(x, a[gz // 2, gy // 2, :])
            if ex is not None:
                ex.set_data(xf, exact_alpha(xf, t, prm))
            title.set_text(f"{args.var} at t = {t:.3f}")
            return sim, title
    else:
        img = ax.imshow(frames[0][1][gz // 2], origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                        extent=[x[0], x[-1], y[0], y[-1]], interpolation="bilinear")
        fig.colorbar(img, ax=ax, label=args.var)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        def draw(i):
            t, a = frames[i]
            img.set_data(a[gz // 2])
            title.set_text(f"{args.var} on the middle z plane, t = {t:.3f}")
            return img, title

    fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    writer = FFMpegWriter(fps=args.fps) if args.out.endswith(".mp4") else PillowWriter(fps=args.fps)
    anim.save(args.out, writer=writer, dpi=110)
    print(f"wrote {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
