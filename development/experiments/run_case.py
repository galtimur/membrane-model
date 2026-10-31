"""Run one solver case through the package API with config overrides.

uv run python development/experiments/run_case.py OUT_DIR '{"mesh_resolution": {...}, ...}'
Overrides are merged one level deep into examples/reference_pore.json (or
into examples/<_base>, e.g. "_base": "reference_tube_pore.json").
Prints one JSON summary line of the final state.
"""

import json
import sys
from pathlib import Path

from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve


def main(out, overrides, iterations=300):
    root = Path(__file__).resolve().parents[2]
    config = read_json(root / "examples" / overrides.pop("_base", "reference_pore.json"))
    for key, value in overrides.items():
        if isinstance(value, dict):
            config[key].update(value)
        else:
            config[key] = value
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    config["output_directory"] = "run"
    write_json(out / "config.json", config)
    run = init(out / "config.json", force=True)
    result = solve(run, max_iterations_per_stage=iterations, trace_iterations=True)
    final = result["states"][-1]
    summary = {"out": str(out), "status": result["status"], "reason": result["stop_reason"][:120],
               "E_phys": physical_energy(final["energy"]),
               **{k: final["energy"][k] for k in ("membrane_excess", "stretch", "tension", "mesh", "midplane")},
               **{k: final["diagnostics"][k] for k in ("force_max", "director_torque_max",
                                                       "contact_gap_max", "lipid_scale",
                                                       "triangle_quality_min", "thickness_margin_min")}}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {},
         int(sys.argv[3]) if len(sys.argv) > 3 else 300)
