"""Tests for the belt-wall exclusion (tail ends outside the cylinder rho >= r)."""

import json
import math
from pathlib import Path

import numpy as np

from membrane.belt_wall import penetration, wall_al, wall_penalty
from membrane.functional import energy_and_gradient
from membrane.geometry import compute_fields, far_field_alpha, generate_pore


def _fd_grad(fun, Y, eps=1e-6):
    g = np.zeros_like(Y)
    for i in range(Y.shape[0]):
        for j in range(3):
            Yp, Ym = Y.copy(), Y.copy()
            Yp[i, j] += eps
            Ym[i, j] -= eps
            g[i, j] = (fun(Yp) - fun(Ym)) / (2 * eps)
    return g


def test_penetration_zero_outside_and_linear_inside():
    r = 2.0
    Y = np.array([[2.5, 0.0, 0.3], [0.0, 1.2, -0.4], [1.0, 1.0, 0.0]])
    Phi, dPhi = penetration(Y, r)
    rho = np.hypot(Y[:, 0], Y[:, 1])
    np.testing.assert_allclose(Phi, np.maximum(0, r - rho))
    assert Phi[0] == 0 and np.all(dPhi[0] == 0)
    np.testing.assert_allclose(dPhi[1], [0.0, -1.0, 0.0], atol=1e-12)


def test_penetration_is_on_wall_at_rho_equals_r():
    Phi, _ = penetration(np.array([[2.0, 0.0, 5.0]]), 2.0)
    assert Phi[0] == 0


def test_al_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(40, 3)) * 1.5
    r, rho_pen, lam = 1.8, 50.0, rng.uniform(0, 0.5, size=40)
    weight = rng.uniform(0.5, 1.5, size=40)
    fun = lambda Yq: wall_al(Yq, r, lam, rho_pen, weight)[0]
    _, grad, _ = wall_al(Y, r, lam, rho_pen, weight)
    np.testing.assert_allclose(grad, _fd_grad(fun, Y), rtol=1e-5, atol=1e-6)


def test_al_multiplier_update_is_projected():
    Y = np.array([[0.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    E, grad, lam_new = wall_al(Y, 2.0, np.array([0.0, 0.0]), 100.0, np.ones(2))
    assert lam_new[1] == 0.0          # outside: no force
    assert lam_new[0] == 100.0 * 1.5  # inside: lam + rho Phi
    assert E > 0 and grad[1].tolist() == [0.0, 0.0, 0.0]


def test_al_is_zero_when_inactive_and_lam_zero():
    Y = np.array([[3.0, 1.0, 0.2]])
    E, grad, lam_new = wall_al(Y, 2.0, 0.0, 10.0, 1.0)
    assert E == 0.0 and np.all(grad == 0) and lam_new[0] == 0.0


def test_penalty_gradient_matches_finite_differences():
    rng = np.random.default_rng(5)
    Y = rng.normal(size=(30, 3))
    fun = lambda Yq: wall_penalty(Yq, 1.0, 20.0, 1.0)[0]
    _, grad = wall_penalty(Y, 1.0, 20.0, 1.0)
    np.testing.assert_allclose(grad, _fd_grad(fun, Y), rtol=1e-5, atol=1e-6)


def test_functional_wall_directional_derivative():
    path = Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                 "rim_meridional_intervals": 8,
                                 "azimuthal_intervals": 16}
    mesh, state = generate_pore(config)
    _, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    X0, n0, A0 = arrays["X"], arrays["n"], arrays["A0"]
    flat = 2 * math.pi * config["geometry"]["outer_radius"] ** 2
    rng = np.random.default_rng(7)
    X = X0 + 0.01 * rng.normal(size=X0.shape)
    n = n0 + 0.01 * rng.normal(size=n0.shape)
    dX, dn = rng.normal(size=X.shape), rng.normal(size=n.shape)
    dX /= np.linalg.norm(dX)
    dn /= np.linalg.norm(dn)
    # Rim tail ends of this mesh sit at rho >= 3.5 nm; r = 4 nm makes the wall active.
    wall = dict(r=4.0, lam=np.full(len(X), 0.3), rho=50.0, weight=1.0)

    def evaluate(t):
        return energy_and_gradient(config, mesh, X + t * dX, n + t * dn, A0, X0, flat, wall=wall)

    energy, gx, gn, fields = evaluate(0.0)
    assert energy["wall"] > 0
    assert fields["wall_phi_max"] > 0
    eps = 1e-5
    fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
    analytic = float(np.sum(gx * dX) + np.sum(gn * dn))
    assert abs(fd - analytic) <= 1e-5 * max(1.0, abs(fd))
