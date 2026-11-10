"""Fixed-path scan (plan variant A): E_c(L, r) for a list of belt half-heights
at fixed edge radius r, one independent solve per point.

Usage: python fixed_path.py OUT_JSON R L1 L2 ...
Each point regenerates the initial state (the edge rings sit at z = +-L), so
the points are not continuations of each other; the result stores the
physical energy, its components and the convergence status.
"""

import copy
import os
import json
import sys
import tempfile
from pathlib import Path

from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve

ROOT = Path(__file__).resolve().parents[3]


def config_for(r: float, L: float) -> dict:
    config = read_json(ROOT / "examples" / "belt_pore.json")
    config = copy.deepcopy(config)
    config["geometry"]["pore_radius"] = r
    config["geometry"]["belt_half_height"] = L
    config["numerics"]["belt"]["radius"] = r
    for rule in config["boundary_conditions"]:
        if rule["type"] == "fix_cylindrical":
            rule["radius"] = r
            rule["axial_coordinate"] = L if rule["group"] == "belt_top" else -L
    if os.environ.get("THICKNESS_LAW"):
        config["numerics"]["thickness_law"] = os.environ["THICKNESS_LAW"]
    if os.environ.get("NO_WALL"):
        config["numerics"].pop("belt", None)
    if os.environ.get("SEED_RADIUS"):
        config["geometry_init"]["seed_radius"] = float(os.environ["SEED_RADIUS"])
    config["output_directory"] = "run"
    return config


def point(r: float, L: float) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "config.json"
        write_json(source, config_for(r, L))
        result = solve(init(source), max_iterations_per_stage=int(os.environ.get("MAX_ITER", "150")))
    final = result["states"][-1]
    energy, diag = final["energy"], final["diagnostics"]
    return {"r": r, "L": L, "status": result["status"], "stop_reason": result.get("stop_reason"),
            "F_phys": physical_energy(energy), "energy": energy,
            "force_max": diag["force_max"], "contact_gap_max": diag.get("contact_gap_max"),
            "wall_gap_max": diag.get("wall_gap_max"), "stage": final["stage"]}


if __name__ == "__main__":
    out, r, Ls = Path(sys.argv[1]), float(sys.argv[2]), [float(v) for v in sys.argv[3:]]
    rows = []
    for L in Ls:
        row = point(r, L)
        rows.append(row)
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        print(f"r={r} L={L} {row['status']} F_phys={row['F_phys']:.3f} belt={row['energy'].get('belt', 0):.3f}", flush=True)
