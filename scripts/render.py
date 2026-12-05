"""Presentation-quality pictures and movies of a black hole run.

The run must save fields during the time loop (out_every > 0). Two styles:

  slice  the lapse on the middle z plane as a colour map, with contour lines
         and the shift vector drawn as arrows (the usual figure in papers)
  sheet  the lapse on the same plane drawn as a 3D surface ("rubber sheet"),
         with the camera turning slowly

The output follows the file name: .mp4 for a movie, .png for one picture
(the step given by --step, default the last one).

Usage:
  python scripts/render.py runs/ac8 --style slice --out lapse_slice.mp4
  python scripts/render.py runs/ac8 --style sheet --out lapse_sheet.mp4
  python scripts/render.py runs/ac8 --style slice --step 400 --out t25.png
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402

# Use the ffmpeg that comes with the imageio-ffmpeg package when the system has none (macOS).
import shutil  # noqa: E402
if shutil.which("ffmpeg") is None:
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

sys.path.insert(0, os.path.dirname(__file__))
from fields import load, punctures, saved_steps  # noqa: E402

CMAP = "inferno"
CONTOURS = np.arange(0.1, 1.0, 0.1)


def middle_plane(run_dir, step):
    """Lapse and shift (x, y parts) on the z plane closest to the middle."""
    h, f = load(run_dir, step)
    k = h["gn"][2] // 2
    return h["time"], f["alpha"][k], f["beta1"][k], f["beta2"][k]


def coords(run_dir):
    h, _ = load(run_dir, saved_steps(run_dir)[0])
    x = h["lo"][0] + np.arange(h["gn"][0]) * h["dx"][0]
    y = h["lo"][1] + np.arange(h["gn"][1]) * h["dx"][1]
    return np.meshgrid(x, y)  # arrays indexed [j, i] like the plane


def puncture_xy(run_dir):
    """A function t -> list of (x, y) of the tracked punctures at time t."""
    try:
        times, xyz = punctures(run_dir)
    except (OSError, ValueError):
        return lambda t: [(0.0, 0.0)]
    if xyz.shape[1] == 0:
        return lambda t: [(0.0, 0.0)]
    return lambda t: [tuple(xyz[np.argmin(abs(times - t)), q, :2]) for q in range(xyz.shape[1])]


def slice_figure(X, Y, where, title):
    """Returns the figure and a draw(t, alpha, bx, by) function. where(t)
    gives the puncture positions to mark."""
    fig, ax = plt.subplots(figsize=(7.2, 6))
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=CMAP), ax=ax, label=r"lapse $\alpha$")
    every = max(1, X.shape[0] // 16)  # about 16 arrows across

    def draw(t, a, bx, by):
        ax.clear()
        ax.pcolormesh(X, Y, a, cmap=CMAP, vmin=0, vmax=1, shading="gouraud")
        cs = ax.contour(X, Y, a, levels=CONTOURS, colors="white", linewidths=0.6, alpha=0.8)
        ax.clabel(cs, cs.levels[::2], fontsize=7, fmt="%.1f")
        s = (slice(every // 2, None, every), slice(every // 2, None, every))
        ax.quiver(X[s], Y[s], bx[s], by[s], color="cyan", scale=4, width=0.003)
        for px, py in where(t):
            ax.plot(px, py, "+", color="white", ms=8)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x\,/\,M$")
        ax.set_ylabel(r"$y\,/\,M$")
        ax.set_title(rf"{title}, lapse and shift on $z \approx 0$,  $t = {t:5.1f}\,M$")

    return fig, draw


def sheet_figure(X, Y, nframes):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")

    def draw(t, a, bx, by, i=0):
        ax.clear()
        ax.plot_surface(X, Y, a, cmap=CMAP, vmin=0, vmax=1, rstride=1, cstride=1, linewidth=0, antialiased=True)
        ax.contour(X, Y, a, levels=CONTOURS, zdir="z", offset=0, cmap=CMAP, vmin=0, vmax=1, linewidths=0.8)
        ax.set_zlim(0, 1)
        ax.set_xlabel(r"$x\,/\,M$")
        ax.set_ylabel(r"$y\,/\,M$")
        ax.set_zlabel(r"$\alpha$")
        ax.view_init(elev=28, azim=-60 + 90 * i / max(1, nframes - 1))
        ax.set_title(rf"Collapse of the lapse around a black hole,  $t = {t:5.1f}\,M$")

    return fig, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--style", choices=["slice", "sheet"], default="slice")
    ap.add_argument("--out", default="lapse.mp4")
    ap.add_argument("--step", type=int, help="for a .png: which saved step (default the last)")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    steps = saved_steps(args.run)
    if not steps:
        sys.exit("no field files: run with out_every > 0")
    X, Y = coords(args.run)
    where = puncture_xy(args.run)
    title = "Single black hole" if len(where(0.0)) == 1 else "Two black holes, head-on"

    if args.out.endswith(".png"):
        step = args.step if args.step is not None else steps[-1]
        fig, draw = slice_figure(X, Y, where, title) if args.style == "slice" else sheet_figure(X, Y, 1)
        draw(*middle_plane(args.run, step))
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print(f"wrote {args.out} (step {step})")
        return

    frames = [middle_plane(args.run, s) for s in steps]
    if args.style == "slice":
        fig, draw = slice_figure(X, Y, where, title)
        anim = FuncAnimation(fig, lambda i: draw(*frames[i]), frames=len(frames))
    else:
        fig, draw = sheet_figure(X, Y, len(frames))
        anim = FuncAnimation(fig, lambda i: draw(*frames[i], i=i), frames=len(frames))
    anim.save(args.out, writer=FFMpegWriter(fps=args.fps, bitrate=4000), dpi=150)
    print(f"wrote {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
