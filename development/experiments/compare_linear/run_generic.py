"""run_generic.py OUT BASE_CONFIG 'overrides-json' ITER  (membrane imported from PYTHONPATH)."""
import json, sys
from pathlib import Path
import membrane
from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve

def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v

out, base, ov, iters = Path(sys.argv[1]).resolve(), sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4])
config = read_json(Path(base))
rp = ov.pop("_rp", None)
merge(config, ov)
if rp is not None:
    if "pore_radius" in config["geometry"]:
        config["geometry"]["pore_radius"] = rp
        for r in config["boundary_conditions"]:
            if r["type"] == "fix_cylindrical":
                r["radius"] = rp
    else:
        config["geometry"]["pore"]["radius"] = rp
out.mkdir(parents=True, exist_ok=True)
config["output_directory"] = "run"
write_json(out / "config.json", config)
run = init(out / "config.json", force=True)
result = solve(run, max_iterations_per_stage=iters, trace_iterations=True)
final = result["states"][-1]
print(json.dumps({"out": str(out), "package": membrane.__file__, "status": result["status"],
                  "reason": result["stop_reason"][:200], "E_phys": physical_energy(final["energy"]),
                  "energy": final["energy"], "diagnostics": final["diagnostics"]}), flush=True)
