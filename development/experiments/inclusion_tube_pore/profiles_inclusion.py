"""profiles_inclusion.py -- profiles (top sheet, azimuth 0) of selected inclusion points for the report.

Re-runs the points with the scan settings (mesh 96/0.1/1.0, tolerance 0.003) and keeps the run directory.
Writes report_inclusion/data/profile_<law>_dh<dH>_r<r>.dat: rho z h [angle_deg]  (angle between tail chord e and director n).
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from inclusion import build

MESH = dict(na=96, first=0.1, last=1.0)
OUT = HERE / "report_inclusion" / "data"
WORK = Path("/tmp/itp/prof")


def go(a):
    law, dh, r = a
    d = WORK / f"{law}_dh{dh}_r{r}"
    if not (d / "run").exists():
        c = build("DOPC", law, r, dh, d, **MESH)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    traj = json.load(open(d / "run/trajectory.json"))
    st = json.load(open(d / "run" / traj["states"][-1]["state_file"]))
    rows = []
    for v in st["vertices"]:
        vid = v["id"]
        if vid.startswith("t") and vid.endswith("_0000"):
            X, n = np.array(v["X"]), np.array(v["n"])
            ang = np.nan
            if "Y" in v:
                e = np.array(v["Y"]) - X
                e /= np.linalg.norm(e)
                ang = np.degrees(np.arccos(np.clip(e @ n, -1, 1)))
            rows.append((np.hypot(X[0], X[1]), X[2], v["h"], ang, np.degrees(np.arctan2(n[0], -n[2]))))
    rows.sort()
    np.savetxt(OUT / f"profile_{law}_dh{dh}_r{r}.dat", np.array(rows), header="rho z h angle_tail_deg tilt_dir_deg", comments="")
    return a, len(rows), traj["status"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(law, dh, 2.0) for law in ("linear", "curved") for dh in (-0.6, 0.0, 0.6)]
    with ThreadPoolExecutor(6) as ex:
        for x in ex.map(go, jobs):
            print(x, flush=True)
