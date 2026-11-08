"""Tests for the hydrophobic-belt energy (docs/pore_opening_plan.tex, T1)."""

import math

import numpy as np
import pytest

from membrane.belt import (belt_energy, belt_energy_small_x_limit, bessel_ratio,
                           sigma_h_kT_per_nm2)


def _reference_bessel(x, M=2048):
    """I_0 and I_1 from the periodic integral representation
    I_n(x) = (1/2pi) int exp(x cos t) cos(n t) dt; the trapezoid rule on a
    periodic integrand converges exponentially, so this is an independent
    reference that does not use the power series."""
    t = 2 * np.pi * np.arange(M) / M
    w = np.exp(np.multiply.outer(x, np.cos(t)))
    I0 = w.mean(axis=1)
    I1 = (w * np.cos(t)).mean(axis=1)
    return I0, I1


def test_sigma_h_matches_plan_value():
    assert sigma_h_kT_per_nm2(36.0, 293.0) == pytest.approx(8.9, abs=0.05)


@pytest.mark.parametrize("x", [1e-3, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])
def test_ratio_matches_integral_reference(x):
    I0, I1 = _reference_bessel(np.array([x]))
    assert bessel_ratio(x) == pytest.approx(I1[0] / I0[0], rel=1e-12, abs=1e-14)


def test_ratio_on_dense_grid():
    xs = np.linspace(1e-3, 20.0, 400)
    I0, I1 = _reference_bessel(xs)
    np.testing.assert_allclose(bessel_ratio(xs), I1 / I0, rtol=1e-11, atol=1e-13)


def test_small_x_limit():
    x = 1e-3
    f = bessel_ratio(x)
    assert f == pytest.approx(x / 2 - x**3 / 16, rel=1e-9)


def test_large_x_limit():
    x = 20.0
    f = bessel_ratio(x)
    assert f == pytest.approx(1 - 1 / (2 * x), abs=2e-3)


def test_small_r_energy_limit():
    sigma, L, r = 8.9, 0.7, 0.01
    W, _, _ = belt_energy(L, r, sigma, 1.0)
    assert W == pytest.approx(belt_energy_small_x_limit(L, r, sigma, 1.0), rel=1e-3)


def test_large_r_energy_limit():
    sigma, L, r = 8.9, 0.7, 60.0
    W, _, _ = belt_energy(L, r, sigma, 1.0)
    assert W == pytest.approx(4 * math.pi * r * L * sigma, rel=1e-2)


@pytest.mark.parametrize("L, r", [(0.3, 0.5), (1.0, 1.0), (0.5, 2.0), (2.0, 3.5)])
def test_derivatives_match_finite_differences(L, r):
    sigma, xi = 8.9, 1.0
    h = 1e-6
    W, dWdL, dWdr = belt_energy(L, r, sigma, xi)
    Wl, _, _ = belt_energy(L + h, r, sigma, xi)
    Wm, _, _ = belt_energy(L - h, r, sigma, xi)
    Wr, _, _ = belt_energy(L, r + h, sigma, xi)
    Wrm, _, _ = belt_energy(L, r - h, sigma, xi)
    assert dWdL == pytest.approx((Wl - Wm) / (2 * h), rel=1e-6, abs=1e-8)
    assert dWdr == pytest.approx((Wr - Wrm) / (2 * h), rel=1e-6, abs=1e-8)


def test_ratio_derivative_identity():
    xs = np.linspace(0.05, 20.0, 200)
    h = 1e-6
    f = bessel_ratio(xs)
    fp_fd = (bessel_ratio(xs + h) - bessel_ratio(xs - h)) / (2 * h)
    fp = 1 - f / xs - f * f
    np.testing.assert_allclose(fp, fp_fd, rtol=1e-6, atol=1e-8)


def test_energy_is_nonnegative_and_monotone_in_L():
    W = [belt_energy(L, 1.5, 8.9, 1.0)[0] for L in (0.0, 0.2, 0.5, 1.0)]
    assert W[0] == 0.0
    assert all(b > a for a, b in zip(W, W[1:]))
