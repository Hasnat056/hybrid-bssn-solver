"""Read the per-rank field files written by the solver and join them into global arrays."""
import glob
import json
import os

import numpy as np


def read_rank_file(path):
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        data = np.frombuffer(f.read(), dtype=np.dtype(header.get("dtype", "f8"))).astype(np.float64)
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


def punctures(run_dir):
    """Tracked puncture positions from norms.csv: (times, xyz) with xyz of
    shape [n_times, n_punctures, 3]. n_punctures is 0 if nothing was tracked."""
    # invalid_raise=False skips a half-written last line while the solver is running
    d = np.genfromtxt(os.path.join(run_dir, "norms.csv"), delimiter=",", names=True, invalid_raise=False)
    q = 0
    while f"p{q}_x" in d.dtype.names:
        q += 1
    xyz = np.stack([np.stack([d[f"p{a}_{c}"] for c in "xyz"], -1) for a in range(q)], 1) if q else np.zeros((len(d), 0, 3))
    return d["time"], xyz


def saved_steps(run_dir):
    """Sorted list of the steps that have field files."""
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
