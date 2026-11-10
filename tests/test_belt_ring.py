"""Edge-ring constraints in the energy: directional derivative of the total
energy (mu-term, ring AL, W_h(L_eff, rbar)) on the belt mesh."""

import json
import math
from pathlib import Path

import numpy as np

from membrane.formats import read_json
from membrane.functional import energy_and_gradient
from membrane.geometry import compute_fields, generate_pore

ROOT = Path(__file__).resolve().parents[1]


def _setup(L=0.8, r=2.0):
    config = read_json(ROOT / "examples" / "belt_pore.json")
    config["geometry"]["belt_half_height"] = L
    config["geometry"]["pore_radius"] = r
    config["mesh_resolution"] = {"flat_meridional_intervals": 4, "rim_meridional_intervals": 6,
                                 "azimuthal_intervals": 12}
    mesh, state = generate_pore(config)
    _, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    ids = {name: i for i, name in enumerate(mesh["vertices"])}
    groups = {g["id"]: g for g in mesh["groups"]}
    top = [ids[v] for v in groups["belt_top"]["vertex_ids"]]
    bottom = [ids[v] for v in groups["belt_bottom"]["vertex_ids"]]
    flat = 2 * math.pi * config["geometry"]["outer_radius"] ** 2
    return config, mesh, arrays, top, bottom, flat


def test_ring_terms_directional_derivative():
    config, mesh, arrays, top, bottom, flat = _setup()
    X0, n0, A0 = arrays["X"], arrays["n"], arrays["A0"]
    rng = np.random.default_rng(4)
    X = X0 + 0.01 * rng.normal(size=X0.shape)
    n = n0.copy()
    # Push some ring nodes inside the radius to activate the AL term.
    ids = top + bottom
    ring = dict(top=top, bottom=bottom, r=config["geometry"]["pore_radius"], sigma_h=8.9, xi_h=1.0,
                mu=0.3, lam=np.full(len(X), 0.2), rho_pen=50.0)
    X[ids[:4], :2] *= 0.97
    dX = rng.normal(size=X.shape)
    dX /= np.linalg.norm(dX)
    dn = np.zeros_like(n)

    def evaluate(t):
        return energy_and_gradient(config, mesh, X + t * dX, n, A0, X0, flat, ring=ring)

    energy, gx, gn, fields = evaluate(0.0)
    assert energy["ring_wall"] > 0
    assert np.isclose(fields["ring_rbar"], np.mean(np.hypot(X[ids, 0], X[ids, 1])))
    eps = 1e-6
    fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
    analytic = float(np.sum(gx * dX))
    assert abs(fd - analytic) <= 1e-5 * max(1.0, abs(fd))
