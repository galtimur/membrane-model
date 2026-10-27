"""Asymmetric check: frame shifted by d in z while the throat stays at z = 0.

The mid surface must bend from z = d far away to ~0 at the pore; comparing
midplane_bending values bounds the bias of the M regularization.

uv run python development/experiments/asymmetric.py D KAPPA_M [nf nr na]
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from membrane.cli import frame_area
from membrane.formats import read_json
from membrane.geometry import compute_fields, generate_pore
from membrane.midplane import Midplane, generate_midplane
from membrane.optimizer import STAGES, ReducedProblem, _advance_stage, _stage_params, physical_energy


def main(d, kappa, res=(20, 32, 96)):
    root = Path(__file__).resolve().parents[2]
    config = read_json(root / "examples" / "reference_pore.json")
    config["mesh_resolution"] = dict(zip(("flat_meridional_intervals", "rim_meridional_intervals",
                                          "azimuthal_intervals"), res))
    config["numerics"]["midplane_bending"] = kappa
    config["tolerances"].update(force=0.01, director_torque=0.01, contact_gap=0.002)
    mesh, state = generate_pore(config)
    radius = config["geometry"]["pore_radius"]
    join = radius + config["geometry_init"]["rim_radial_extent"]
    for v in state["vertices"]:
        r = math.hypot(v["X"][0], v["X"][1])
        v["X"][2] += d * min(1.0, max(0.0, (r - radius) / (join - radius)))
    _, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    reference = {"A_flat": frame_area(mesh, state)}
    problem = ReducedProblem(config, mesh, reference, state, Midplane(*generate_midplane(config, z_mid=d)))
    variables = problem.pack(arrays["X"], arrays["n"])
    for index in range(len(STAGES)):
        stage = _stage_params(config, index)
        X, n, _, _ = problem.unpack(variables)
        variables = problem.pack(X, n, *problem.unpack_extra(variables))
        variables, energy, _, diagnostic, reason = _advance_stage(problem, variables, stage, [], 300, None, None)
    w, s = problem.unpack_extra(variables)
    P = problem.midplane.P0
    r = np.hypot(P[:, 0], P[:, 1])
    profile = {f"{rr:.1f}": float(np.mean(P[np.abs(r - rr) < 0.01, 2] + w[np.abs(r - rr) < 0.01]))
               for rr in np.unique(np.round(r, 1))[:8]}
    print(json.dumps({"d": d, "kappa_M": kappa, "E_phys": physical_energy(energy),
                      "midplane_energy": energy["midplane"], "reason": reason[:80],
                      "force": diagnostic["force_max"], "gap": diagnostic["contact_gap_max"],
                      "s": s, "M_z_by_radius": profile}), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(float(args[0]), float(args[1]), tuple(int(a) for a in args[2:5]) if len(args) >= 5 else (20, 32, 96))
