"""Renders movie frames while the simulation is still running, then deletes
each snapshot, so a run that saves very often never fills the disk.

For every saved step it loads the fields once, finds the horizon(s) once and
writes three pictures: the 3D shells and sheet scenes (render3d.py) and the
2D slice (render.py). A snapshot counts as finished when a later one exists
or the solver has written its last log line. When the run is over the
pictures are joined into one .mp4 per scene.

Usage (start it next to the solver, same out_dir):
  python scripts/render_stream.py runs/head_on runs/visuals/head_on_frames --delete --fps 30
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyvista as pv  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import render  # noqa: E402
import render3d  # noqa: E402
from fields import load, saved_steps  # noqa: E402

SCENES = ["shells", "sheet", "slice"]


def run_finished(run):
    """The solver writes 'time loop ...' as its last log line."""
    try:
        with open(os.path.join(run, "log.txt")) as f:
            return "time loop" in f.read()
    except OSError:
        return False


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def make_movie(frames, scene, out, fps):
    # pad to even sizes, which H.264 needs (matplotlib pictures can be odd)
    cmd = [ffmpeg(), "-loglevel", "error", "-y", "-framerate", str(fps),
           "-i", os.path.join(frames, f"{scene}_%05d.png"),
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out]
    subprocess.run(cmd, check=True)
    print(f"wrote {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("frames", help="folder for the pictures; the movies go next to it")
    ap.add_argument("--delete", action="store_true", help="delete each snapshot once it is drawn")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.frames, exist_ok=True)

    plotter = pv.Plotter(off_screen=True, window_size=render3d.SIZE)
    fig = draw_slice = None
    # norms.csv grows while the solver runs, so the puncture track is re-read
    # for every frame; the slice figure asks for positions through this holder.
    track = {"where": None}
    done, index, t0 = set(), 0, time.time()

    while True:
        finished = run_finished(args.run)
        steps = [s for s in saved_steps(args.run) if s not in done]
        ready = steps if finished else steps[:-1]  # the newest file may still be being written
        for s in ready:
            h, f = load(args.run, s)
            if fig is None:  # set up the 2D figure once, from the first snapshot
                X, Y = render.coords(args.run)
                first = render.puncture_xy(args.run)
                title = "Single black hole" if len(first(0.0)) == 1 else "Two black holes, head-on"
                fig, draw_slice = render.slice_figure(X, Y, lambda t: track["where"](t), title)
            track["where"] = render.puncture_xy(args.run)
            g = render3d.grid(h, f)
            hor = render3d.horizons(h, f, g)
            for scene in ("shells", "sheet"):
                render3d.draw(plotter, h, f, g, hor, scene)
                plotter.screenshot(os.path.join(args.frames, f"{scene}_{index:05d}.png"))
            k = h["gn"][2] // 2
            draw_slice(h["time"], f["alpha"][k], f["beta1"][k], f["beta2"][k])
            fig.savefig(os.path.join(args.frames, f"slice_{index:05d}.png"), dpi=150)
            if args.delete:
                for path in glob.glob(os.path.join(args.run, f"fields_{s:06d}_r*.bin")):
                    os.remove(path)
            done.add(s)
            index += 1
            if index % 20 == 0:
                print(f"{index} frames, t = {h['time']:.2f}, {time.time() - t0:.0f} s", flush=True)
        if finished and not [s for s in saved_steps(args.run) if s not in done]:
            break
        if not ready:
            time.sleep(2)

    plotter.close()
    plt.close(fig)
    base = os.path.dirname(os.path.abspath(args.frames))
    name = os.path.basename(os.path.normpath(args.frames)).replace("_frames", "")
    for scene in SCENES:
        make_movie(args.frames, scene, os.path.join(base, f"{name}_{scene}.mp4"), args.fps)
    print(f"done: {index} frames in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
