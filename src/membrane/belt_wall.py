"""Belt-wall exclusion: tail ends may not enter the water cylinder rho < r.

The constraint holds at every z (the wall is the whole cylinder, not only the
belt height |z| < L): Phi(Y) = max(0, r - rho(Y)) = 0 for every tail end Y.
L enters the shape problem through the monolayer edge boundary condition
z = +-L and the volume incompressibility, not through this constraint (see
docs/pore_opening_plan.tex, section "Стенка пояса").

Inequality augmented Lagrangian (multiplier lam >= 0, penalty rho_pen):
    E = weight/(2 rho_pen) * (max(0, lam + rho_pen Phi)^2 - lam^2),
    dE/dPhi = weight * max(0, lam + rho_pen Phi),
    lam_new = max(0, lam + rho_pen Phi).
Pure penalty (fallback): E = weight * k/2 * Phi^2.
Energies are in kT, lengths in nm.
"""

from __future__ import annotations

import numpy as np


def penetration(Y, r: float):
    """Phi = max(0, r - rho) per tail end and dPhi/dY (zero where Phi = 0).

    At rho = 0 (the axis) the direction is undefined; there dPhi/dY is set to
    zero, which only affects a tail exactly on the axis.
    """
    Y = np.asarray(Y, float)
    rho = np.hypot(Y[:, 0], Y[:, 1])
    Phi = np.maximum(0.0, r - rho)
    dPhi = np.zeros_like(Y)
    active = (Phi > 0) & (rho > 0)
    safe = np.where(active, rho, 1.0)
    dPhi[:, 0] = np.where(active, -Y[:, 0] / safe, 0.0)
    dPhi[:, 1] = np.where(active, -Y[:, 1] / safe, 0.0)
    return Phi, dPhi


def wall_al(Y, r: float, lam, rho_pen: float, weight):
    """Inequality augmented-Lagrangian energy of the wall exclusion.

    Returns (E, dE/dY, lam_new): E summed over tails, gradient per tail,
    and the multiplier update max(0, lam + rho_pen Phi).
    """
    Phi, dPhi = penetration(Y, r)
    lam = np.broadcast_to(np.asarray(lam, float), Phi.shape)
    weight = np.broadcast_to(np.asarray(weight, float), Phi.shape)
    s = np.maximum(0.0, lam + rho_pen * Phi)
    E = float(np.sum(weight / (2 * rho_pen) * (s * s - lam * lam)))
    grad = (weight * s)[:, None] * dPhi
    return E, grad, s


def wall_penalty(Y, r: float, k: float, weight):
    """Pure quadratic penalty (fallback): E = weight k/2 Phi^2 and dE/dY."""
    Phi, dPhi = penetration(Y, r)
    weight = np.broadcast_to(np.asarray(weight, float), Phi.shape)
    E = float(np.sum(weight * k / 2 * Phi * Phi))
    grad = (weight * k * Phi)[:, None] * dPhi
    return E, grad


def penalty_force_bound(force: float, k: float) -> float:
    """Penetration depth delta rho ~ F/k and energy error ~ F^2/(2k) (plan T6)."""
    return force * force / (2 * k)
