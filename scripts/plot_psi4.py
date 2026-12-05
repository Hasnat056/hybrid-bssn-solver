"""Plot Psi4 modes from psi4.csv, the strain, and the extrapolated waveform.

Usage: python scripts/plot_psi4.py RUN_DIR [--mode 2,0] [--radii 4 5 6]
           [--out psi4.png] [--strain ffi|approx|none] [--f0 F0]
           [--extrapolate] [--extrap-out FILE]
       python scripts/plot_psi4.py runs/head_on --mode 2,0

Panels (for the chosen (l, m) mode, one curve per extraction radius):
  1. Re Psi4_lm vs time.
  2. |Psi4_lm| vs time (log scale).
  3. Re h_lm vs time, where h is the strain (see below).
  4. (only with --extrapolate) r * Psi4_lm vs time at each radius,
     plus the value extrapolated to r -> infinity (see below).

Strain: fixed-frequency integration (FFI)
------------------------------------------
Psi4 = d^2/dt^2 (h_+ - i h_x) for an outgoing wave (see psi4.h), so the
strain is in principle the double time integral of Psi4. The default
method here is fixed-frequency integration (Reisswig & Pollney,
Class. Quantum Grav. 28, 195015 (2011)): take the FFT of Psi4, divide
by -(2 pi f)^2, and transform back, but with the low frequencies
handled by a cutoff f0:

    H(f) = -Psi4(f) / (2 pi f)^2        for |f| >= f0
    H(f) = -Psi4(f) / (2 pi f0)^2       for |f| <  f0

so that the (unknown, unphysical) low-frequency content of Psi4 --
offsets, drifts, and the leakage of the finite window -- is not
amplified by 1/f^2 into a large spurious drift in h. The old double
trapezoidal integration is still available as --strain approx (it
removes the mean, integrates twice, and detrends after each step);
it is kept only for comparison, and its panel is labelled
"approximate".

Choosing f0: it must sit below the lowest physical frequency in the
signal and above the drift/noise floor. The default is data-driven:
f0 = 0.2 * f_peak, where f_peak is the frequency of the largest
non-DC Fourier component of Psi4. For a head-on merger that puts f0
well below the ringdown frequency (~0.07/M for M = 1) and above the
slow drift. The choice matters: check the result is stable by
re-running with --f0 twice and half the default and comparing the
strain. FFI also needs a long, uniformly sampled series: the time
grid in psi4.csv comes from diag_every, so a coarse diag_every (or a
short t_end) limits the frequencies FFI can see, and the ends of the
series carry edge effects -- do not trust the first and last few
percent of the strain curve. Non-uniform time sampling aborts with
an error, because the FFT assumes uniform dt.

Extrapolation to infinity
-------------------------
At finite radius r, r * Psi4_lm(r) differs from its asymptotic value
by powers of 1/r. With two or more extraction radii this script fits,
at each time,

    r * Psi4_lm(r) = a0 + a1/r            (2 radii: linear fit)
    r * Psi4_lm(r) = a0 + a1/r + a2/r^2   (3+ radii: quadratic fit)

and reports a0 = (r * Psi4_lm) at r -> infinity. With exactly 3 radii
the quadratic fit interpolates (no residual); with more radii it is a
least-squares fit, and the spread of the finite-radius curves around
the extrapolated one is the honest measure of the extrapolation
error. The extrapolated curve is the one to quote as the waveform;
the finite-radius curves are shown with it for comparison.
--extrap-out writes the extrapolated (r * Psi4)_inf series to a CSV
(columns: time, re, im) so it can be used downstream.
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
    straight line. Approximate only; kept for comparison with FFI.
    """
    y = psi - psi.mean()
    hdot = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    hdot = hdot - np.polyval(np.polyfit(t, hdot, 1), t)
    h = np.concatenate([[0.0], np.cumsum(0.5 * (hdot[1:] + hdot[:-1]) * np.diff(t))])
    h = h - np.polyval(np.polyfit(t, h, 1), t)
    return h


def strain_ffi(t, psi, f0=None):
    """Fixed-frequency integration of Psi4 -> strain (Reisswig & Pollney).

    Returns (h, f0_used). Requires uniformly sampled t (raises
    ValueError otherwise) and a non-constant series (a zero spectrum
    raises ValueError). The series is linearly detrended first, so a
    slow drift does not leak into the lowest Fourier bins; the FFI
    cutoff then caps the 1/f^2 amplification below f0. Default
    f0 = 0.2 * f_peak, where f_peak is the largest non-DC Fourier
    component of Psi4 (see the module docstring).
    """
    t = np.asarray(t, dtype=float)
    psi = np.asarray(psi, dtype=complex)
    dt = np.diff(t)
    if len(t) < 8:
        raise ValueError("FFI needs at least 8 samples")
    if not np.allclose(dt, dt[0], rtol=1e-6, atol=0.0):
        raise ValueError("FFI needs uniformly sampled time (psi4.csv times are not uniform)")
    n = len(t)
    # Linear detrend (complex polyfit: one fit for the complex series).
    psi = psi - np.polyval(np.polyfit(t, psi, 1), t)
    spec = np.fft.fft(psi)
    freq = np.fft.fftfreq(n, dt[0])
    if f0 is None:
        mag = np.abs(spec)
        mag[freq == 0] = 0.0
        f_peak = abs(freq[np.argmax(mag)])
        if f_peak <= 0:
            raise ValueError("FFI: Psi4 spectrum is zero (or constant); cannot choose f0")
        f0 = 0.2 * f_peak
    if not (f0 > 0) or not np.isfinite(f0):
        raise ValueError(f"FFI cutoff f0 must be positive and finite, got {f0}")
    w = 2.0 * np.pi * np.maximum(np.abs(freq), f0)
    h = np.fft.ifft(-spec / w**2)
    return h, f0


def extrapolate_psi4(radii, series):
    """Extrapolate r*Psi4 to r -> infinity from several radii.

    radii: extraction radii (at least 2, distinct). series: one complex
    Psi4 time series per radius, all on the same times. Fits
    r*Psi4(r) = a0 + a1/r (+ a2/r^2 if >= 3 radii) at each time and
    returns a0, i.e. (r*Psi4) at infinity, as a complex array. With
    exactly deg+1 radii the fit interpolates; with more it is least
    squares (numpy polyfit). Raises ValueError for < 2 radii or
    duplicate radii.
    """
    radii = np.asarray(radii, dtype=float)
    if len(radii) < 2:
        raise ValueError("extrapolation needs at least 2 extraction radii")
    if len(np.unique(radii)) != len(radii):
        raise ValueError("extrapolation needs distinct extraction radii")
    y = np.array([r * s for r, s in zip(radii, series)])  # (nradii, ntimes)
    deg = 2 if len(radii) >= 3 else 1
    coeffs = np.polyfit(1.0 / radii, y, deg)
    return coeffs[-1]  # a0, the r -> infinity value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory containing psi4.csv")
    ap.add_argument("--mode", default="2,0", help="l,m mode, e.g. 2,0 (default)")
    ap.add_argument("--radii", nargs="+", type=float, default=None,
                    help="extraction radii to plot (default: all in psi4.csv)")
    ap.add_argument("--out", default="psi4.png")
    ap.add_argument("--strain", choices=["ffi", "approx", "none"], default="ffi",
                    help="strain method: ffi (default), approx (old double integral), none")
    ap.add_argument("--no-strain", action="store_true", help="skip the strain panel (same as --strain none)")
    ap.add_argument("--f0", type=float, default=None,
                    help="FFI low-frequency cutoff (default: 0.2 * peak frequency of Psi4)")
    ap.add_argument("--extrapolate", action="store_true",
                    help="add a panel with r*Psi4 at each radius and the r -> infinity extrapolation")
    ap.add_argument("--extrap-out", default=None,
                    help="write the extrapolated (r*Psi4)_inf series to this CSV file")
    args = ap.parse_args()
    if args.no_strain:
        args.strain = "none"
    l, m = (int(v) for v in args.mode.split(","))
    t, rows = read_psi4(args.run)
    if args.radii is None:
        radii = sorted({float(c.split("_")[1][1:]) for c in rows[0] if c.startswith("psi4_r")})
    else:
        radii = args.radii

    series = {r: mode_series(rows, r, l, m) for r in radii}
    extrap = None
    if args.extrapolate or args.extrap_out:
        extrap = extrapolate_psi4(radii, [series[r] for r in radii])
    if args.extrap_out:
        with open(args.extrap_out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "re", "im"])
            for ti, v in zip(t, extrap):
                w.writerow([f"{ti:.12g}", f"{v.real:.12g}", f"{v.imag:.12g}"])
        print(f"wrote {args.extrap_out}")

    n_panels = 2
    if args.strain != "none":
        n_panels += 1
    if args.extrapolate:
        n_panels += 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.2 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    ax_i = 0
    for r in radii:
        psi = series[r]
        label = f"r = {r:g} M"
        axes[0].plot(t, psi.real, label=label)
        axes[1].semilogy(t, np.abs(psi), label=label)
    axes[0].set_ylabel(f"Re Psi4_{l}{m}")
    axes[0].set_title(f"Psi4 (l={l}, m={m}), {args.run}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel(f"|Psi4_{l}{m}|")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    ax_i = 2
    strain_label = ""
    if args.strain != "none":
        f0_used = None
        for r in radii:
            psi = series[r]
            if args.strain == "ffi":
                h, f0_used = strain_ffi(t, psi, args.f0)
            else:
                h = strain_approx(t, psi)
            axes[ax_i].plot(t, h.real, label=f"r = {r:g} M")
        if args.strain == "ffi":
            strain_label = f"FFI, f0 = {f0_used:.4g}/M"
            axes[ax_i].set_ylabel(f"Re h_{l}{m} (FFI)")
        else:
            strain_label = "approximate double integral"
            axes[ax_i].set_ylabel(f"Re h_{l}{m} (approx.)")
        axes[ax_i].grid(True, alpha=0.3)
        axes[ax_i].legend(fontsize=8)
        ax_i += 1
    if args.extrapolate:
        for r in radii:
            axes[ax_i].plot(t, (r * series[r]).real, label=f"r = {r:g} M", alpha=0.6)
        axes[ax_i].plot(t, extrap.real, label="r -> inf", color="black", linewidth=1.5)
        axes[ax_i].set_ylabel(f"Re (r Psi4_{l}{m})")
        axes[ax_i].grid(True, alpha=0.3)
        axes[ax_i].legend(fontsize=8)
        ax_i += 1
    axes[-1].set_xlabel("time (M)")
    if strain_label:
        fig.suptitle(f"strain: {strain_label}", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
