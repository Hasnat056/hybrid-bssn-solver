"""Tests for scripts/plot_psi4.py (FFI strain and 1/r extrapolation).

NOTE: written, not run (build-only scope, 2026-12-05; the user verifies).
Run with: python -m pytest scripts/test_plot_psi4.py -v
(or: python scripts/test_plot_psi4.py)

Tolerances: the exact-recovery checks (sinusoid FFI, extrapolation of
polynomial-in-1/r data) are identities, so their tolerances are tight
(1e-6 relative). The drift-contrast check compares the FFI strain
against the approximate double integral on a signal with a slow ramp
added; its thresholds (FFI error < 0.05, approx error > 0.2) are
order-of-magnitude expectations from the construction -- tighten or
loosen them once the first run shows what the two methods actually
return, and do not tune them to hide a real failure.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_psi4 import extrapolate_psi4, strain_approx, strain_ffi  # noqa: E402


def _sinusoid():
    # Integer number of cycles in the window, so the FFT bins are exact:
    # f = 0.075/M, T = 40 M, 3 cycles, dt = 0.02 M.
    t = np.arange(0.0, 40.0 + 1e-12, 0.02)
    w = 2.0 * np.pi * 0.075
    psi = -w * w * np.exp(1j * w * t)  # Psi4 = d^2/dt^2 exp(i w t)
    h_true = np.exp(1j * w * t)
    return t, w, psi, h_true


def _middle(x, frac=0.2):
    n = len(x)
    k = int(n * frac)
    return x[k:n - k]


def test_ffi_recovers_sinusoid():
    t, w, psi, h_true = _sinusoid()
    h, f0 = strain_ffi(t, psi)
    assert f0 == 0.2 * 0.075, f"f0 default must be 0.2 * f_peak, got {f0}"
    err = np.max(np.abs(_middle(h - h_true))) / np.max(np.abs(h_true))
    assert err < 1e-6, f"FFI sinusoid recovery error {err}"


def test_ffi_explicit_f0():
    t, w, psi, h_true = _sinusoid()
    h, f0 = strain_ffi(t, psi, f0=0.01)
    assert f0 == 0.01
    err = np.max(np.abs(_middle(h - h_true))) / np.max(np.abs(h_true))
    assert err < 1e-6, f"FFI with explicit f0 recovery error {err}"


def test_ffi_rejects_nonuniform_time():
    t, w, psi, h_true = _sinusoid()
    t2 = t.copy()
    t2[100] += 1e-3
    try:
        strain_ffi(t2, psi)
    except ValueError:
        return
    raise AssertionError("FFI must reject non-uniform time sampling")


def test_ffi_suppresses_drift_where_approx_does_not():
    t, w, psi, h_true = _sinusoid()
    # Slow ramp added to Psi4: double integration turns it into a
    # large drift in the strain. FFI removes it exactly (the ramp is
    # linear, and strain_ffi linearly detrends before the FFT), while
    # the approximate method's two detrending steps only partly remove
    # it and must show a visible drift.
    psi_ramp = psi + 3e-4 * t
    h_ffi, _ = strain_ffi(t, psi_ramp)
    h_apx = strain_approx(t, psi_ramp)
    mid = slice(int(0.2 * len(t)), int(0.8 * len(t)))
    err_ffi = np.max(np.abs(h_ffi[mid] - h_true[mid]))
    err_apx = np.max(np.abs(h_apx[mid] - h_true[mid]))
    assert err_ffi < 0.05, f"FFI drift-suppression error {err_ffi}"
    assert err_apx > 0.2, f"approx method should drift on a ramp, error only {err_apx}"


def test_extrapolation_quadratic_exact():
    # r*Psi4 = a0 + a1/r + a2/r^2 with known time-dependent coefficients.
    t = np.linspace(0.0, 10.0, 101)
    a0 = np.exp(1j * 0.5 * t)
    a1 = 0.5 * np.exp(1j * 0.5 * t)
    a2 = 0.2 * np.exp(1j * 0.5 * t)
    radii = [8.0, 9.0, 10.0]
    series = [(a0 + a1 / r + a2 / r**2) / r for r in radii]
    got = extrapolate_psi4(radii, series)
    assert np.max(np.abs(got - a0)) < 1e-10, "quadratic 1/r extrapolation must recover a0 exactly"


def test_extrapolation_linear_exact_two_radii():
    t = np.linspace(0.0, 10.0, 101)
    a0 = np.exp(1j * 0.5 * t)
    a1 = 0.5 * np.exp(1j * 0.5 * t)
    radii = [8.0, 9.0]
    series = [(a0 + a1 / r) / r for r in radii]
    got = extrapolate_psi4(radii, series)
    assert np.max(np.abs(got - a0)) < 1e-10, "linear 1/r extrapolation must recover a0 exactly"


def test_extrapolation_rejects_one_radius():
    t = np.linspace(0.0, 10.0, 11)
    try:
        extrapolate_psi4([8.0], [np.zeros(11, dtype=complex)])
    except ValueError:
        return
    raise AssertionError("extrapolation must reject a single radius")


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all plot_psi4 tests passed")
