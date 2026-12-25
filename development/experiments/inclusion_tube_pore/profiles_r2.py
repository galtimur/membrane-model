"""profiles_r2.py -- 3D profiles (top monolayer, azimuth 0) at r_inc = 2 nm, dH = +-0.4, both laws.

Reruns four points with the scan settings (the scan does not keep the states).
Output: report_inclusion/data/profile4_<law>_dh<dH>.dat (rho z alpha J_n).
"""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from inclusion import build

WORK = Path("/tmp/itp/r2")


def job(a):
    law, dh = a
    d = WORK / f"{law}_dh{dh}"
    if not (d / "row.json").exists():
        c = build("DOPC", law, 2.0, dh, d, na=96, first=0.1, last=1.0)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    acc = accept(states, min_quality_of(d))
    run = d / "run"
    traj = json.load(open(run / "trajectory.json"))
    entry = [s for s in traj["states"] if s["stage"] == acc["state"]][-1]
    pos = {v["id"]: v for v in json.load(open(run / entry["state_file"]))["vertices"]}
    ring = {int(v[1:5]): pos[v] for v in pos if v.startswith("t") and v.endswith("_0000")}
    rows = sorted((float(np.hypot(*ring[k]["X"][:2])), ring[k]["X"][2], ring[k]["alpha"], ring[k]["J_n_lump"]) for k in ring)
    with open(HERE / "report_inclusion" / "data" / f"profile4_{law}_dh{dh}.dat", "w") as f:
        f.write("rho z alpha J\n")
        for r in rows:
            f.write(" ".join(f"{x:.6g}" for x in r) + "\n")
    return law, dh, row.get("status"), acc["accepted"], acc["F_phys"]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        for x in ex.map(job, [(l, dh) for l in ("linear", "curved") for dh in (-0.4, 0.4)]):
            print(x, flush=True)
