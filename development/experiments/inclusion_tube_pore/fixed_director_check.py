"""fixed_director_check.py -- dH = 0 with the director FIXED vertical at the inclusion wall (DOPC, dA0 measure).

A flat membrane has F = 0 in the reference of AGENTS.md.  With the director free at the wall the dH = 0 inclusion
has F < 0 (scan); with the director fixed along -+z at the wall it must vanish.  Output: data/inclusion_fixed_director_dh0.csv
"""
import csv, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from inclusion import build
WORK = Path("/tmp/itp/fixdir")


def job(a):
    law, r = a
    d = WORK / f"{law}_r{r}"
    c = build("DOPC", law, r, 0.0, d, na=96, first=0.1, last=1.0)
    for g, nz in (("inclusion_top", -1.0), ("inclusion_bottom", 1.0)):
        c["boundary_conditions"].append({"type": "fix_director", "group": g, "vector": [0.0, 0.0, nz]})
    c["tolerances"].update(force=0.003, director_torque=0.003)
    json.dump(c, open(d / "cfg.json", "w"), indent=1)
    subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                   env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    row = json.load(open(d / "row.json")); e = row["states"][-1]["energy"]
    return dict(law=law, r_inc=r, status=row["status"], F_fixed=e["membrane_excess"] + e["stretch"] + e["tension"] + e.get("tail_bend", 0.0))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(job, [(l, r) for l in ("linear", "curved") for r in (2.0, 5.0)]))
    free = {(x["law"], float(x["r_inc"])): float(x["F_phys"]) for x in csv.DictReader(open(HERE / "data/inclusion_DOPC_tight.csv")) if x["dh"] == "0.0"}
    for x in rows:
        x["F_free"] = free[(x["law"], x["r_inc"])]
    with open(HERE / "data/inclusion_fixed_director_dh0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(rows)
