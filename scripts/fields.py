"""Read the per-rank field files written by the solver and join them into global arrays."""
import glob
import json
import os

import numpy as np


def read_rank_file(path):
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        data = np.frombuffer(f.read(), dtype=np.float64)
    nx, ny, nz = header["n"]
    data = data.reshape(len(header["vars"]), nz, ny, nx)
    return header, data


def last_step(run_dir):
    files = glob.glob(os.path.join(run_dir, "fields_*_r0000.bin"))
    if not files:
        raise FileNotFoundError(f"no field files in {run_dir}")
    return max(int(os.path.basename(f).split("_")[1]) for f in files)


def load(run_dir, step=None):
    """Returns (header of rank 0, dict var -> global array indexed [k, j, i])."""
    if step is None:
        step = last_step(run_dir)
    files = sorted(glob.glob(os.path.join(run_dir, f"fields_{step:06d}_r*.bin")))
    out, h0 = None, None
    for path in files:
        h, d = read_rank_file(path)
        if out is None:
            h0 = h
            gx, gy, gz = h["gn"]
            out = {v: np.full((gz, gy, gx), np.nan) for v in h["vars"]}
        ox, oy, oz = h["off"]
        nx, ny, nz = h["n"]
        for q, v in enumerate(h["vars"]):
            out[v][oz:oz + nz, oy:oy + ny, ox:ox + nx] = d[q]
    for v, a in out.items():
        if np.isnan(a).any():
            raise ValueError(f"{run_dir}: variable {v} has missing points (missing rank files?)")
    return h0, out
