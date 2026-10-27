"""Prototype: tail-end contact on a free mid surface M + lipid reservoir scale s.

Run: uv run python development/experiments/contact_proto.py [nf nr na] [out.npz]
"""

import json
import os
import math
import sys
import time

import numpy as np

from membrane.formats import ValidationError
from membrane.functional import energy_and_gradient
from membrane.geometry import generate_pore
from membrane.midplane import Midplane, generate_midplane
from membrane.optimizer import ReducedProblem, _run_masked, physical_energy


class ContactProblem(ReducedProblem):
    def __init__(self, config, mesh, reference, initial, midplane):
        super().__init__(config, mesh, reference, initial, None)
        self.mid = midplane
        self.nw = len(midplane.P0)
        W = np.zeros(len(self.X0))
        for k in range(3):
            np.add.at(W, self.faces[:, k], self.A0 / 3)
        self.W0 = W
        self.lam = np.zeros(len(self.X0))
        # log(s) curvature ~ K_a * total area; scale it to O(1).
        self.s_scale = math.sqrt(config["material"]["K_a"] * self.A0.sum())

    def pack(self, X, n, w=None, log_s=0.0):
        w = np.zeros(self.nw) if w is None else w
        return np.concatenate((super().pack(X, n), w, [log_s * self.s_scale]))

    def split(self, v):
        return v[self.na:self.na + self.nw], float(v[-1]) / self.s_scale

    def evaluate(self, variables, stage):
        X, n, tangent, norms = self.unpack(variables)
        w, log_s = self.split(variables)
        name, mesh_weight, rho = stage
        cfg = self.config
        contact = dict(midplane=self.mid, w=w, lam=self.lam, rho=rho, weight=self.W0,
                       m_stiffness=cfg["numerics"].get("midplane_stiffness", 0.01))
        energy, gx, gn, fields = energy_and_gradient(
            cfg, self.mesh, X, n, self.A0, self.X0, self.reference["A_flat"],
            mesh_weight, self.mesh_reference, math.exp(log_s), contact)
        hmin = cfg["numerics"]["h_min"]
        if np.any(fields["h"] <= hmin):
            raise ValidationError("Trial thickness violates h_min")
        x = X[self.faces]
        length2 = np.sum((x - np.roll(x, -1, axis=1))**2, axis=2)
        quality = np.minimum(4 * np.sqrt(3) * fields["A"] / np.sum(length2, axis=1), 1)
        if np.min(quality) < cfg["tolerances"]["min_triangle_quality"]:
            raise ValidationError("Trial mesh quality below threshold")
        torque = gn - np.sum(gn * n, axis=1)[:, None] * n
        grad_n = torque[self.free_n] / norms[:, None]
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        reduced = np.concatenate((gx[self.free_x], grad_c, grad_n.ravel(),
                                  fields["grad_w"], [fields["dF_dlog_s"] / self.s_scale]))
        force = np.linalg.norm(np.where(self.free_x, gx, 0), axis=1)
        if self.nc:
            force[self.cyl_ids] = np.abs(grad_c) / self.cyl_radius
        diag = {"force_max": float(np.max(force)),
                "director_torque_max": float(np.max(np.linalg.norm(torque[self.free_n], axis=1))),
                "gap_max": float(np.max(np.abs(fields["gap"]))),
                "quality_min": float(np.min(quality)),
                "h_min": float(np.min(fields["h"])),
                "alpha_min": float(np.min(fields["alpha"])),
                "alpha_max": float(np.max(fields["alpha"])),
                "log_s": log_s, "gap": fields["gap"],
                "Yz_max": float(np.max(np.abs((X + fields["h"][:, None] * n)[:, 2]))),
                "w_max": float(np.max(np.abs(w)))}
        return energy, reduced, diag, X, n


def run(res=(10, 16, 48), out=None, stages=((1.0, 10.0), (1.0, 100.0), (0.3, 100.0), (0.1, 100.0)),
        outer=6, iters=200, gap_tol=0.02):
    cfg = json.load(open("examples/reference_pore.json"))
    cfg["numerics"]["midplane_stiffness"] = float(os.environ.get("MID_K", "1.0"))
    cfg["mesh_resolution"] = dict(zip(("flat_meridional_intervals", "rim_meridional_intervals",
                                       "azimuthal_intervals"), res))
    mesh, state = generate_pore(cfg)
    reference = {"A_flat": 2 * math.pi * cfg["geometry"]["outer_radius"] ** 2}
    mid = Midplane(*generate_midplane(cfg))
    prob = ContactProblem(cfg, mesh, reference, state, mid)
    v = prob.pack(prob.X0, prob.n0)
    t0 = time.time()
    history = []
    for mesh_weight, rho in stages:
        for k in range(outer):
            stage = ("s", mesh_weight, rho)
            e, g, d, _, _ = prob.evaluate(v, stage)
            v, e, g, d, acc, reason = _run_masked(prob, v, e, g, d, history, stage, iters, None, None)
            gap = d["gap"]
            print(f"w={mesh_weight} rho={rho} outer={k} acc={acc} E_phys={physical_energy(e):.2f} "
                  f"contact={e['contact']:.3f} mesh={e['mesh']:.3f} gap={d['gap_max']:.4f} "
                  f"F={d['force_max']:.3g} T={d['director_torque_max']:.3g} q={d['quality_min']:.3f} "
                  f"hmin={d['h_min']:.3f} a=[{d['alpha_min']:.3f},{d['alpha_max']:.3f}] "
                  f"logs={d['log_s']:.4f} Yz={d['Yz_max']:.3f} wmax={d['w_max']:.3f} t={time.time() - t0:.0f}s | {reason[:60]}", flush=True)
            if acc == 0:
                break
            prob.lam = prob.lam + rho * gap
            if d["gap_max"] < gap_tol and acc < iters:
                break
    X, n, _, _ = prob.unpack(v)
    w, log_s = prob.split(v)
    if out:
        np.savez(out, X=X, n=n, w=w, log_s=log_s, lam=prob.lam, faces=prob.faces,
                 h=prob.evaluate(v, stage)[2]["h_min"])
    return prob, v


if __name__ == "__main__":
    res = tuple(int(a) for a in sys.argv[1:4]) if len(sys.argv) >= 4 else (10, 16, 48)
    run(res, sys.argv[4] if len(sys.argv) > 4 else None)
