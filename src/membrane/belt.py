"""Hydrophobic-belt (pore-opening) energy W_h(L, r) = 4 pi r L sigma_h f(r/xi_h).

f(x) = I_1(x) / I_0(x) is evaluated by its exact power series (no fit).
Units: lengths in nm, energies in kT, sigma_h in kT/nm^2.
See docs/pore_opening_plan.tex, section "Энергия".
"""

from __future__ import annotations

import math

import numpy as np

K_BOLTZMANN = 1.380649e-23  # J/K
# Akimov et al. (2017): 36 mN/m line-free edge tension scale of the belt.
SIGMA_H_MN_PER_M = 36.0
XI_H_NM = 1.0
TEMPERATURE_K = 293.0


def sigma_h_kT_per_nm2(sigma_mN_per_m: float = SIGMA_H_MN_PER_M, temperature_K: float = TEMPERATURE_K) -> float:
    """Convert sigma_h from mN/m to kT/nm^2 at temperature T."""
    kT = K_BOLTZMANN * temperature_K  # J
    return sigma_mN_per_m * 1e-3 * 1e-18 / kT


def _bessel_series(x: np.ndarray, terms: int = 120):
    """I_0(x) and I_1(x) from their power series, summed term by term.

    The series converges for all x; for x <= 20 about 60 terms suffice, and
    `terms` leaves margin. Terms are built by recurrence to avoid factorials.
    """
    x = np.asarray(x, float)
    q = (x * x) / 4.0
    t0 = np.ones_like(x)              # (x^2/4)^k / (k!)^2
    I0 = np.ones_like(x)
    # I_1 term: (x/2)^(2k+1) / (k! (k+1)!) = (x/2) * t1_k, with t1_k = q^k / (k! (k+1)!)
    t1 = np.ones_like(x)
    I1 = np.ones_like(x) * 0.5 * x
    for k in range(1, terms):
        t0 = t0 * q / (k * k)
        t1 = t1 * q / (k * (k + 1))
        I0 = I0 + t0
        I1 = I1 + 0.5 * x * t1
    return I0, I1


def bessel_ratio(x):
    """f(x) = I_1(x)/I_0(x) and f'(x) = 1 - f/x - f^2 (x > 0; f(0) = 0)."""
    x = np.asarray(x, float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    if np.any(x < 0):
        raise ValueError("bessel_ratio is defined here for x >= 0")
    I0, I1 = _bessel_series(x)
    f = np.where(x > 0, I1 / I0, 0.0)
    return float(f[0]) if scalar else f


def belt_energy(L, r, sigma_h: float, xi_h: float = XI_H_NM):
    """Return (W_h, dW_h/dL, dW_h/dr) for the belt of half-height L and radius r.

    W_h = 4 pi r L sigma_h f(r/xi_h); dW/dL = 4 pi r sigma_h f;
    dW/dr = 4 pi L sigma_h x (1 - f^2), x = r/xi_h.
    """
    if L < 0 or r < 0:
        raise ValueError("L and r must be non-negative")
    x = r / xi_h
    f = bessel_ratio(x)
    W = 4 * math.pi * r * L * sigma_h * f
    dW_dL = 4 * math.pi * r * sigma_h * f
    dW_dr = 4 * math.pi * L * sigma_h * x * (1 - f * f)
    return W, dW_dL, dW_dr


def belt_energy_small_x_limit(L, r, sigma_h: float, xi_h: float = XI_H_NM) -> float:
    """Leading small-x limit 2 pi sigma_h r^2 L / xi_h (used only in tests)."""
    return 2 * math.pi * sigma_h * r * r * L / xi_h


def belt_position_energy(X, top_ids, bottom_ids, sigma_h: float, xi_h: float = XI_H_NM):
    """Belt energy as a function of the edge-ring positions (plan: L_eff, rbar).

    L_eff = (zbar_top - zbar_bottom)/2 (no assumed symmetry), rbar = mean
    radius over all ring nodes. W = W_h(L_eff, rbar) with the analytic
    partials of `belt_energy`; returns (W, dW/dX) with dW/dX of shape (n, 3)
    for the ring nodes (zero elsewhere, as a full-size array over X).
    """
    X = np.asarray(X, float)
    top = np.asarray(top_ids, dtype=int)
    bot = np.asarray(bottom_ids, dtype=int)
    allid = np.concatenate((top, bot))
    P = X[allid]
    N_t, N_b, N = len(top), len(bot), len(allid)
    L_eff = 0.5 * (X[top, 2].mean() - X[bot, 2].mean())
    rho = np.hypot(P[:, 0], P[:, 1])
    rbar = float(rho.mean())
    grad = np.zeros_like(X)
    if L_eff <= 0.0:
        # Inverted belt (the two rings crossed): no belt energy, no belt force.
        # The mid-surface contact keeps such states from being minimal.
        return 0.0, grad, {"L_eff": float(L_eff), "rbar": rbar}
    W, dW_dL, dW_dr = belt_energy(L_eff, rbar, sigma_h, xi_h)
    # dL_eff/dz_i = +1/(2 N_top) on top, -1/(2 N_bottom) on bottom
    grad[top, 2] += dW_dL / (2 * N_t)
    grad[bot, 2] -= dW_dL / (2 * N_b)
    # drbar/dx_i = (x_i, y_i)/(rho_i N)
    safe = np.where(rho > 0, rho, 1.0)
    g_xy = (dW_dr / N) * P[:, :2] / safe[:, None]
    grad[allid, 0] += g_xy[:, 0]
    grad[allid, 1] += g_xy[:, 1]
    return float(W), grad, {"L_eff": float(L_eff), "rbar": rbar}
