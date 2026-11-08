"""collect.py [RESULT_DIR] -> results.json: one row per finished point."""
import glob, json, sys
from pathlib import Path
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/akimov34")
rows = []
for f in sorted(OUT.glob("*.json")):
    if f.name in ("results.json",):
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
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
bad = [r for r in rows if r["status"] != "converged"]
print(len(rows), "points,", len(bad), "not converged")
for r in bad:
    print("  ", r["tag"], r["status"], r["reason"][:90])
