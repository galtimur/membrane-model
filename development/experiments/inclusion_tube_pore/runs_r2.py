"""runs_r2.py -- 3D states at r_inc = 2 nm kept for the analysis of curved vs linear (report section "curved vs linear").

Runs (scan settings, cold start, states kept in /tmp/itp/r2/<tag>/run):
  * both laws x all seven dH  (component split splay / tilt, profiles, volume checks);
  * curved, dH = +0.6 with k_b = 6.5, 26, 130, 1300 kT/nm^2 and dH = -0.6 with k_b = 130, 1300
    (tail freedom vs the exact prism-volume law).
Prints one line per run; the analysis is in analyse_r2.py.
"""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from inclusion import build

WORK = Path("/tmp/itp/r2")
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
KB = [(0.6, 6.5), (0.6, 26.0), (0.6, 130.0), (0.6, 1300.0), (-0.6, 130.0), (-0.6, 1300.0)]


def tag_of(law, dh, kb=None):
    return f"{law}_dh{dh}" + ("" if kb is None else f"_kb{kb:g}")


def job(a):
    law, dh, kb = a
    d = WORK / tag_of(law, dh, kb)
    if not (d / "row.json").exists():
        c = build("DOPC", law, 2.0, dh, d, na=96, first=0.1, last=1.0)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        if kb is not None:
            c["numerics"]["tail_bend"] = kb
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500" if kb is None else "3000"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    acc = accept(states, min_quality_of(d)) if states else {"accepted": False, "F_phys": None, "state": None}
    return tag_of(law, dh, kb), row.get("status"), acc["accepted"], acc.get("state"), acc.get("F_phys")


if __name__ == "__main__":
    jobs = [(l, dh, None) for l in ("linear", "curved") for dh in DH] + [("curved", dh, kb) for dh, kb in KB]
    with ProcessPoolExecutor(len(jobs)) as ex:
        for x in ex.map(job, jobs):
            print(x, flush=True)
