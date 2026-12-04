"""Speedup S(p) = T(1)/T(p) and efficiency E(p) = S(p)/p from the timing runs.

Usage: python scripts/speedup.py runs/scaling
T(p) is the slowest rank's time loop; T(1) is the serial build.
Writes runs/scaling/speedup.csv and prints a table.
"""
import csv
import os
import sys


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    loop = max(float(r["loop_s"]) for r in rows)
    wait = sum(float(r.get("halo_wait_s", 0)) for r in rows) / len(rows)
    halo = sum(float(r["halo_s"]) for r in rows) / len(rows)
    return loop, halo, wait, int(rows[0]["ranks"]), int(rows[0]["threads"])


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/scaling"
    out = []
    for n in sorted(os.listdir(root), key=lambda s: int(s) if s.isdigit() else 0):
        d = os.path.join(root, n)
        if not n.isdigit() or not os.path.isdir(d):
            continue
        t1, *_ = read(os.path.join(d, "serial", "timings.csv"))
        print(f"\nGrid {n}^3   T(1) = {t1:.2f} s (serial build)")
        print(f"  {'ranks x threads':>15} {'p':>3} {'T(p) s':>8} {'S(p)':>6} {'E(p)':>6} {'halo %':>7} {'wait %':>7}")
        cfgs = [c for c in os.listdir(d) if c != "serial"]
        cfgs.sort(key=lambda c: (int(c.split("x")[0]) * int(c.split("x")[1]), c))
        for c in cfgs:
            tp, halo, wait, r, t = read(os.path.join(d, c, "timings.csv"))
            p = r * t
            s = t1 / tp
            print(f"  {c:>15} {p:3d} {tp:8.2f} {s:6.2f} {s / p:6.2f} {100 * halo / tp:6.1f}% {100 * wait / tp:6.1f}%")
            out.append(dict(grid=n, ranks=r, threads=t, p=p, T1=round(t1, 4), Tp=round(tp, 4),
                            speedup=round(s, 3), efficiency=round(s / p, 3),
                            halo_frac=round(halo / tp, 3), wait_frac=round(wait / tp, 3)))
    if out:
        with open(os.path.join(root, "speedup.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"\nwrote {os.path.join(root, 'speedup.csv')}")


if __name__ == "__main__":
    main()
