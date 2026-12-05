"""3D renderings of a black hole run with PyVista (VTK, the engine behind ParaView).

Two scenes, each as one picture (.png) or a movie over all saved steps (.mp4):

  shells  surfaces of equal lapse around the hole(s) with a quarter cut away,
          the apparent horizon(s) in black, and the lapse on the floor
  sheet   the lapse on the middle plane drawn as a glossy surface (height =
          lapse), with the horizon(s) drawn in cyan where they cut the plane

Usage:
  python scripts/render3d.py runs/ac8 --scene shells --out shells.png --step 400
  python scripts/render3d.py runs/ac8 --scene sheet  --out sheet.mp4
"""
import argparse
import os
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, os.path.dirname(__file__))
from fields import load, saved_steps  # noqa: E402
from horizon import find_surfaces, surface_masses  # noqa: E402

CMAP = "inferno"
SIZE = (1920, 1080)
# lapse values of the shells, and how opaque each is (inner shells more solid)
SHELLS = [(0.2, 0.95), (0.35, 0.7), (0.5, 0.45), (0.65, 0.3), (0.8, 0.18)]
CONTOURS = [0.2, 0.35, 0.5, 0.65, 0.8]
BAR = dict(title="lapse", n_labels=6, color="white", vertical=True, position_x=0.9, position_y=0.25,
           height=0.5, width=0.03, title_font_size=18, label_font_size=14, fmt="%.1f")


def grid(h, f):
    g = pv.ImageData(dimensions=h["gn"], spacing=h["dx"], origin=h["lo"])
    for v in ["alpha", "chi", "gt11", "gt12", "gt13", "gt22", "gt23", "gt33"]:
        if v in f:
            g.point_data[v] = f[v].ravel()  # [k, j, i] in C order is VTK's x-fastest order
    return g


def horizons(h, f, g):
    """(surface mesh, chi level, masses) of the apparent horizons, or (None, None, [])."""
    if "At11" not in f:
        return None, None, []
    c_h = find_surfaces(h, f)
    if c_h is None:
        return None, None, []
    surf = g.contour([c_h], scalars="chi")
    return surf, c_h, surface_masses(surf, c_h, g)


def caption(p, t, masses):
    p.add_text(f"t = {t:5.1f} M", position="upper_right", font_size=18, color="white")
    if len(masses) == 1:
        text = f"apparent horizon, mass {masses[0]:.2f} M"
    elif masses:
        text = f"{len(masses)} apparent horizons, masses " + ", ".join(f"{m:.2f}" for m in masses) + " M"
    else:
        return
    p.add_text(text, position="lower_left", font_size=12, color="lightgray")


def horizon_surface(p, surf):
    surf = surf.extract_surface(algorithm="dataset_surface").triangulate().smooth_taubin(n_iter=30)
    p.add_mesh(surf, color="black", specular=0.9, specular_power=60, smooth_shading=True)


def shells(p, h, f, g, hor):
    lo, hi = h["lo"], [h["lo"][d] + (h["gn"][d] - 1) * h["dx"][d] for d in range(3)]
    for level, opacity in SHELLS:
        iso = g.contour([level], scalars="alpha")
        if iso.n_points == 0:  # this lapse value is not reached yet (early times)
            continue
        iso = iso.smooth_taubin(n_iter=30)
        iso = iso.clip_box([lo[0], hi[0], lo[1], 0, 0, hi[2]], invert=True)  # cut the quarter facing the camera (all x, so both holes show)
        p.add_mesh(iso, scalars="alpha", cmap=CMAP, clim=[0, 1], smooth_shading=True, specular=0.6,
                   specular_power=30, opacity=opacity, show_scalar_bar=False)
    floor = g.slice(normal="z", origin=(0, 0, 0)).translate((0, 0, lo[2]), inplace=False)
    p.add_mesh(floor, scalars="alpha", cmap=CMAP, clim=[0, 1], ambient=0.2, diffuse=0.6, scalar_bar_args=BAR)
    p.add_mesh(floor.contour(CONTOURS, scalars="alpha"), color="white", line_width=1.5, opacity=0.6)
    if hor[0] is not None:
        horizon_surface(p, hor[0])
    p.add_mesh(pv.Box(bounds=[lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]), style="wireframe",
               color="gray", opacity=0.3)
    p.camera_position = [(17, -20, 11), (0, 0, -1.5), (0, 0, 1)]


def sheet(p, h, f, g, hor):
    half = 6.0  # show [-6M, 6M]^2, the part where the lapse changes
    plane = g.slice(normal="z", origin=(0, 0, 0)).clip_box([-half, half, -half, half, -1, 1], invert=False)
    plane = plane.extract_surface(algorithm="dataset_surface").triangulate()
    scale = 6.0  # lapse 0..1 drawn as height 0..6 M
    surf = plane.warp_by_scalar("alpha", factor=scale).subdivide(2, "linear").smooth_taubin(n_iter=20)
    p.add_mesh(surf, scalars="alpha", cmap=CMAP, clim=[0, 1], smooth_shading=True, specular=0.5,
               specular_power=25, scalar_bar_args=BAR)
    lines = plane.contour(CONTOURS, scalars="alpha").warp_by_scalar("alpha", factor=scale)
    p.add_mesh(lines.translate((0, 0, 0.03), inplace=False), color="white", line_width=1.5, opacity=0.7)
    if hor[1] is not None:  # where the horizon cuts the plane, lifted onto the surface
        ring = plane.contour([hor[1]], scalars="chi").warp_by_scalar("alpha", factor=scale)
        p.add_mesh(ring.translate((0, 0, 0.05), inplace=False), color="cyan", line_width=4)
    p.camera_position = [(13, -16, 15), (0, 0, 1.5), (0, 0, 1)]


def render(p, run, step, scene):
    h, f = load(run, step)
    g = grid(h, f)
    draw(p, h, f, g, horizons(h, f, g), scene)


def draw(p, h, f, g, hor, scene):
    """Draws one scene from fields that are already loaded (used by render_stream.py)."""
    p.clear()
    p.set_background("black", top="#1a1a2e")
    (shells if scene == "shells" else sheet)(p, h, f, g, hor)
    caption(p, h["time"], hor[2])
    p.enable_anti_aliasing("ssaa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--scene", choices=["shells", "sheet"], default="shells")
    ap.add_argument("--out", default="bh.png")
    ap.add_argument("--step", type=int, help="for a .png: which saved step (default the last)")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    steps = saved_steps(args.run)
    if not steps:
        sys.exit("no field files: run with out_every > 0")
    p = pv.Plotter(off_screen=True, window_size=SIZE)
    if args.out.endswith(".png"):
        step = args.step if args.step is not None else steps[-1]
        render(p, args.run, step, args.scene)
        p.screenshot(args.out)
        print(f"wrote {args.out} (step {step})")
    else:
        p.open_movie(args.out, framerate=args.fps, quality=9)
        for s in steps:
            render(p, args.run, s, args.scene)
            p.write_frame()
        print(f"wrote {args.out} ({len(steps)} frames)")
    p.close()


if __name__ == "__main__":
    main()
