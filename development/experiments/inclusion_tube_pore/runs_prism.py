"""runs_prism.py -- r_inc = 2 nm, law "prism" (director = chord of the tail, no k_b) versus linear / curved.

Same settings as runs_r2.py (na=96, cold start, force tolerance 0.003).  States in /tmp/itp/prism/<tag>/run.
Extra: J0 = 0, dH = 0 flat-membrane control (F must vanish).
"""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from inclusion import build

WORK = Path("/tmp/itp/prism")
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]


def tag_of(law, dh, J0=None, kv=None, kb=None):
    return (f"{law}_dh{dh}" + ("" if J0 is None else f"_J0{J0:g}") + ("" if kv is None else f"_kv{kv:g}")
            + ("" if kb is None else f"_kb{kb:g}"))


def job(a):
    law, dh, J0, kv, kb = (list(a) + [None] * 5)[:5]
    d = WORK / tag_of(law, dh, J0, kv, kb)
    if not (d / "row.json").exists():
        c = build("DOPC", law, 2.0, dh, d, na=96, first=0.1, last=1.0, J0=J0)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        if kv is not None:
            c["numerics"]["face_volume_stiffness"] = kv
        if kb is not None:
            c["numerics"]["tail_bend"] = kb
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "3000" if kb else "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    acc = accept(states, min_quality_of(d)) if states else {"accepted": False, "F_phys": None, "state": None}
    return tag_of(law, dh, J0, kv, kb), row.get("status"), row.get("time_s"), acc["accepted"], acc.get("state"), acc.get("F_phys")


if __name__ == "__main__":
    jobs = [("prism", dh, None) for dh in DH] + [("prism", 0.0, 0.0), ("linear", 0.0, 0.0)]
    if "fill" in sys.argv[1:]:   # complete the comparison: prism kv=100 and curved k_b=1300 at the remaining dH
        jobs = [("prism", dh, None, 100.0) for dh in (-0.4, -0.2, 0.2)] \
            + [("curved", dh, None, None, 1300.0) for dh in (-0.4, -0.2, 0.0, 0.2, 0.4)]
    elif "kv" in sys.argv[1:]:   # regularized: face-volume stiffness scan
        jobs = [("prism", dh, None, kv) for dh in (0.4, 0.6) for kv in (10.0, 100.0, 1000.0)] \
            + [("prism", 0.0, None, 100.0), ("prism", -0.6, None, 100.0)]
    with ProcessPoolExecutor(min(len(jobs), 8)) as ex:
        for x in ex.map(job, jobs):
            print(x, flush=True)
