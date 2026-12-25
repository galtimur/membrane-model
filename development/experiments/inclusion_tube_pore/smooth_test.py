"""smooth_test.py -- which parameter of the fallback set matters for flat-pore curved convergence (DOPC, sigma=0).

Variants (numerics overrides on top of flat_pore.build, rim_radial_extent 2.0, tolerance 0.003):
  A0 original: focus_min 0.1, contact_rho 100, tail_smoothing 0
  A1 only tail_smoothing 0.1
  A2 only focus_min 0.01
  A3 only contact_rho 1000
  A4 focus_min 0.01 + contact_rho 1000 (no smoothing)
  E<eps> tail_smoothing = eps on top of A4 (eps = 0.3, 0.03; eps = 0 is A4)
for r_p in (3.0, 4.0).  Output: /tmp/itp/smooth/<tag>/row.json, summary printed by summarize().
"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from flat_pore import build
from membrane.formats import write_json

WORK = Path("/tmp/itp/smooth")
VARIANTS = {
    "A0": dict(focus_min=0.1, contact_rho=100.0, tail_smoothing=0.0),
    "A1": dict(focus_min=0.1, contact_rho=100.0, tail_smoothing=0.1),
    "A2": dict(focus_min=0.01, contact_rho=100.0, tail_smoothing=0.0),
    "A3": dict(focus_min=0.1, contact_rho=1000.0, tail_smoothing=0.0),
    "A4": dict(focus_min=0.01, contact_rho=1000.0, tail_smoothing=0.0),
    "E0.3": dict(focus_min=0.01, contact_rho=1000.0, tail_smoothing=0.3),
    "E0.03": dict(focus_min=0.01, contact_rho=1000.0, tail_smoothing=0.03),
}


def make(tag, rp):
    d = WORK / f"{tag}_rp{rp}"
    d.mkdir(parents=True, exist_ok=True)
    c = build("DOPC", "curved", rp, 0.0)
    c["geometry_init"]["rim_radial_extent"] = 2.0
    c["tolerances"].update(force=0.003, director_torque=0.003)
    c["numerics"].update(VARIANTS[tag])
    write_json(d / "cfg.json", c)
    return d


def go(job):
    tag, rp = job
    d = make(tag, rp)
    if not (d / "row.json").exists():
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    return job


def summarize():
    from common.accept import accept, load_states, min_quality_of
    for rp in (3.0, 4.0):
        for tag in VARIANTS:
            d = WORK / f"{tag}_rp{rp}"
            if not (d / "row.json").exists():
                print(tag, rp, "missing"); continue
            st, row = load_states(d)
            a = accept(st, min_quality_of(d))
            e = st[-1]["energy"] if st else {}
            print(tag, rp, row["status"], "accepted" if a["accepted"] else "rejected",
                  round(a["F_phys"], 2) if a.get("F_phys") is not None else None,
                  "smooth", round(e.get("tail_smooth", 0.0), 3), "| " + (row.get("reason") or "")[:70], flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize()
    else:
        jobs = [(t, rp) for rp in (3.0, 4.0) for t in VARIANTS]
        with ThreadPoolExecutor(14) as ex:
            for j in ex.map(go, jobs):
                print("done", j, flush=True)
