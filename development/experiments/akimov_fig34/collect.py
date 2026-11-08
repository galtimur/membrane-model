"""collect.py RUN_DIR : collect the per-point 3D JSON files (run_point.py output) into data/results.json.

RUN_DIR is the directory with the per-point files $OUT/<tag>.json (7.8 GB, not part of the repo)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
if len(sys.argv) != 2:
    sys.exit(__doc__)
RUN = Path(sys.argv[1])
rows = []
for f in sorted(RUN.glob("*.json")):
    if f.name == "results.json":
        continue
    d = json.load(open(f))
    dg = d.get("diag", {})
    e = d.get("energy", {})
    rows.append({"tag": d["tag"], "lipid": d["lipid"], "law": d["law"], "r": d["r"], "extra": d.get("extra", {}),
                 "status": d["status"], "reason": d.get("reason", ""), "E": d.get("E"),
                 "splay_tilt": e.get("membrane_excess"), "stretch": e.get("stretch"), "tail_bend": e.get("tail_bend"),
                 "mesh": e.get("mesh"), "gap": dg.get("contact_gap_max"), "folds": dg.get("tail_fold_count"),
                 "quality": dg.get("triangle_quality_min"), "force": dg.get("force_max"), "s": dg.get("lipid_scale"),
                 "time_s": d["time_s"]})
(HERE / "data").mkdir(exist_ok=True)
json.dump(rows, open(HERE / "data" / "results.json", "w"), indent=1)
bad = [r for r in rows if r["status"] != "converged"]
print(len(rows), "points,", len(bad), "not converged")
for r in bad:
    print("  ", r["tag"], r["status"], r["reason"][:90])
