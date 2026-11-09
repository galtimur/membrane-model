"""Branch check for the fixed-path points: solve, then report the diagnostics
that distinguish branches (tail folds, thickness margin, contact/wall gaps)."""
import json, os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import write_json
from membrane.optimizer import solve
from fixed_path import config_for

r = float(sys.argv[1])
rows = {}
for L in [float(v) for v in sys.argv[2:]]:
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "config.json"
        write_json(source, config_for(r, L))
        res = solve(init(source), max_iterations_per_stage=int(os.environ.get("MAX_ITER", "400")))
    f = res["states"][-1]
    d = f["diagnostics"]
    rows[L] = {"status": res["status"], "stage": f["stage"],
               "F_phys": f["energy"]["total"] - f["energy"].get("contact", 0) - f["energy"].get("midplane", 0) - f["energy"].get("mesh", 0) - f["energy"].get("wall", 0),
               "tail_fold_count": d.get("tail_fold_count"), "tail_fold_area": d.get("tail_fold_area"),
               "thickness_margin_min": d.get("thickness_margin_min"),
               "contact_gap_max": d.get("contact_gap_max"), "force_max": d.get("force_max"),
               "self_intersections": d.get("self_intersections")}
    print(L, rows[L], flush=True)
print(json.dumps(rows, indent=2))
