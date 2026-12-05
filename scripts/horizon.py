"""Apparent horizons from the saved BSSN fields.

find(): one non-spinning black hole at the origin (coordinate spheres).
find_surfaces(): any number of equal holes, also during a merger (levels of chi).

The single-hole method:

For one black hole at the origin everything is spherically symmetric, so the
horizon is a coordinate sphere r = r_h. On the sphere of radius r the
expansion of outgoing light rays is

    Theta = D_i s^i - K + K_ij s^i s^j,     s^i = gamma^ij d_j r / |d r|,

and the horizon is the outermost sphere with Theta = 0. Theta is computed on
the grid with numpy (2nd-order differences, enough for a picture), averaged
over thin shells, and the zero is found by linear interpolation.

Check: the areal radius of the horizon, R = sqrt(area / 4 pi), must be 2M.

Usage:
  python scripts/horizon.py RUN_DIR [--step S]     prints r_h and R for each saved step
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from fields import load, saved_steps  # noqa: E402

SYM = [(0, 0, "11"), (0, 1, "12"), (0, 2, "13"), (1, 1, "22"), (1, 2, "23"), (2, 2, "33")]


def sym3(f, name):
    """3x3 symmetric tensor field [a, b, k, j, i] from the six saved components."""
    m = np.empty((3, 3) + f[name + "11"].shape)
    for a, b, s in SYM:
        m[a, b] = m[b, a] = f[name + s]
    return m


def expansion(h, f):
    """Theta on the grid, and the radius r of each point."""
    n, lo, dx = h["gn"], h["lo"], h["dx"]
    x = [lo[d] + np.arange(n[d]) * dx[d] for d in range(3)]
    Z, Y, X = np.meshgrid(x[2], x[1], x[0], indexing="ij")
    pos = np.stack([X, Y, Z])
    r = np.sqrt((pos**2).sum(0))

    chi = f["chi"]
    gam = sym3(f, "gt") / chi  # physical metric
    K = f["trK"]
    Kij = (sym3(f, "At") + sym3(f, "gt") * K / 3) / chi
    ginv = np.linalg.inv(np.moveaxis(gam, (0, 1), (-2, -1)))
    ginv = np.moveaxis(ginv, (-2, -1), (0, 1))
    sqrtg = np.sqrt(np.linalg.det(np.moveaxis(gam, (0, 1), (-2, -1))))

    dr = pos / np.maximum(r, 1e-12)  # d_j r
    s_up = np.einsum("ab...,b...->a...", ginv, dr)
    s_up /= np.sqrt(np.einsum("a...,a...->...", s_up, dr))

    # D_i s^i = (1/sqrt g) d_i (sqrt g s^i); arrays are [k, j, i] so axis 2 - d is direction d
    div = sum(np.gradient(sqrtg * s_up[d], dx[d], axis=2 - d) for d in range(3)) / sqrtg
    theta = div - K + np.einsum("ab...,a...,b...->...", Kij, s_up, s_up)
    return theta, r, chi


def find(h, f, rmax=3.0):
    """Returns (r_h, R_areal) or (None, None) if no horizon is found inside rmax."""
    theta, r, chi = expansion(h, f)
    width = h["dx"][0] / 2
    edges = np.arange(width, rmax, width)
    rs, ts, cs = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if m.any():
            rs.append(r[m].mean())
            ts.append(theta[m].mean())
            cs.append(chi[m].mean())
    rs, ts, cs = map(np.array, (rs, ts, cs))
    cross = np.where((ts[:-1] < 0) & (ts[1:] >= 0))[0]  # trapped inside, untrapped outside
    if len(cross) == 0:
        return None, None
    i = cross[-1]
    w = -ts[i] / (ts[i + 1] - ts[i])
    r_h = rs[i] + w * (rs[i + 1] - rs[i])
    chi_h = cs[i] + w * (cs[i + 1] - cs[i])
    return r_h, r_h / np.sqrt(chi_h)  # areal radius of a nearly conformally flat sphere



def find_surfaces(h, f, chi_max=0.7, width=0.005):
    """Apparent horizons of one or more black holes, as a level of chi.

    Same idea as find(), but the trial surfaces are the surfaces chi = c
    instead of coordinate spheres, so they follow the holes wherever they
    are: around each hole they are small closed blobs, and once the holes are
    close a level of chi wraps around both (a peanut shape). The outward
    normal is s^i = gamma^ij d_j chi / |d chi|, Theta is averaged over thin
    chi shells, and the outermost level where Theta goes from negative to
    positive is the horizon. Assumes all holes have the same mass, so one
    level fits all of them (true for our head-on runs).

    Returns c_h, or None if no trapped surface is found.
    """
    dx = h["dx"]
    chi = f["chi"]
    gt = sym3(f, "gt")
    gam = gt / chi
    K = f["trK"]
    Kij = (sym3(f, "At") + gt * K / 3) / chi
    gam_m = np.moveaxis(gam, (0, 1), (-2, -1))
    ginv = np.moveaxis(np.linalg.inv(gam_m), (-2, -1), (0, 1))
    sqrtg = np.sqrt(np.linalg.det(gam_m))
    dchi = np.stack([np.gradient(chi, dx[d], axis=2 - d) for d in range(3)])
    s_up = np.einsum("ab...,b...->a...", ginv, dchi)
    s_up /= np.sqrt(np.maximum(np.einsum("a...,a...->...", s_up, dchi), 1e-300))
    div = sum(np.gradient(sqrtg * s_up[d], dx[d], axis=2 - d) for d in range(3)) / sqrtg
    theta = div - K + np.einsum("ab...,a...,b...->...", Kij, s_up, s_up)

    # leave out the outer layers, where the one-sided differences are poor
    inner = (slice(2, -2),) * 3
    c, th = chi[inner].ravel(), theta[inner].ravel()
    edges = np.arange(width, chi_max, width)
    idx = np.digitize(c, edges)
    cs, ts = [], []
    for b in range(1, len(edges)):
        m = idx == b
        if m.sum() > 20:
            cs.append(c[m].mean())
            ts.append(np.median(th[m]))  # median: robust to the few noisy points near the punctures
    cs, ts = np.array(cs), np.array(ts)
    cross = np.where((ts[:-1] < 0) & (ts[1:] >= 0))[0]
    if len(cross) == 0:
        return None
    i = cross[-1]
    return cs[i] - ts[i] * (cs[i + 1] - cs[i]) / (ts[i + 1] - ts[i])


def surface_masses(surf, c_h, grid):
    """Mass of each closed piece of the horizon surface (a PyVista mesh of
    chi = c_h): M = sqrt(A / 16 pi). The physical area of a small flat
    triangle with unit normal n and flat area dA is
        dA_phys = sqrt(det gamma) sqrt(gamma^ij n_i n_j) dA = sqrt(gt^ij n_i n_j) dA / chi,
    using gamma = gt / chi and det gt = 1. grid must carry the six gt
    components as point data (they are interpolated to the triangles).
    Returns one mass per piece, sorted by the x of the piece's centre."""
    out = []
    for piece in surf.connectivity().split_bodies():
        piece = piece.extract_surface(algorithm="dataset_surface").triangulate()
        piece = piece.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=True)
        n = piece.cell_data["Normals"]
        area = piece.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
        at = piece.cell_centers().sample(grid)
        g = np.empty((len(n), 3, 3))
        for a, b, sfx in SYM:
            g[:, a, b] = g[:, b, a] = at.point_data["gt" + sfx]
        w = np.sqrt(np.einsum("ci,cij,cj->c", n, np.linalg.inv(g), n))
        out.append((piece.center[0], np.sqrt((area * w).sum() / c_h / (16 * np.pi))))
    return [m for _, m in sorted(out)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--step", type=int)
    args = ap.parse_args()
    steps = [args.step] if args.step is not None else saved_steps(args.run)
    print("step      t     r_h    R_areal")
    for s in steps:
        h, f = load(args.run, s)
        r_h, R = find(h, f)
        if r_h is None:
            print(f"{s:5d} {h['time']:7.2f}   no horizon found")
        else:
            print(f"{s:5d} {h['time']:7.2f}  {r_h:6.3f}  {R:6.3f}")


if __name__ == "__main__":
    main()
