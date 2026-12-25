"""convergence_inclusion.py [workers] -- mesh and R_out convergence of the inclusion scan (DOPC, dA0 measure).

Points: strong deformation (2, +0.4), (1, -0.4), (3, +0.6); weak chains (5, -0.2), (5, 0); smallest radius (0.5, +0.6), (0.5, -0.6), (0.5, 0); both laws.
Variants against the scan baseline (na=96, first=0.1, last=1.0, R_out=25):
  azim192 : na = 192
  radial  : first = 0.05, last = 0.5
  rout40  : R_out = 40
Force/torque tolerance 0.003 as in the scan.  Baselines are taken from data/inclusion_DOPC_tight.csv.
Output: data/inclusion_DOPC_convergence.csv (CONV_COLLECT_ONLY=1: only collect finished runs, do not start new ones)
"""
import csv, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from inclusion import build

WORK = Path("/tmp/itp/conv")
POINTS = [(2.0, 0.4), (1.0, -0.4), (3.0, 0.6), (5.0, -0.2), (5.0, 0.0), (0.5, 0.6), (0.5, -0.6), (0.5, 0.0)]
BASE = dict(na=96, first=0.1, last=1.0, R_out=25.0)
VARIANTS = {"azim192": dict(na=192), "radial": dict(first=0.05, last=0.5), "rout40": dict(R_out=40.0)}


def run(job):
    law, r, dh, name = job
    kw = {**BASE, **VARIANTS[name]}
    d = WORK / f"{law}_r{r}_dh{dh}_{name}"
    if not (d / "row.json").exists():
        if os.environ.get("CONV_COLLECT_ONLY"):
            return dict(law=law, r_inc=r, dh=dh, variant=name, accepted=False, F_phys=None, status="not finished", time_s=None)
        c = build("DOPC", law, r, dh, d, **kw)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    a = accept(states, min_quality_of(d)) if states else {"accepted": False, "F_phys": None}
    return dict(law=law, r_inc=r, dh=dh, variant=name, accepted=a["accepted"], F_phys=a.get("F_phys"),
                status=row.get("status"), time_s=row.get("time_s"))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    jobs = [(law, r, dh, v) for law in ("linear", "curved") for r, dh in POINTS for v in VARIANTS]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run, jobs))
    base = {(x["law"], float(x["r_inc"]), float(x["dh"])): float(x["F_phys"])
            for x in csv.DictReader(open(HERE / "data" / "inclusion_DOPC_tight.csv"))}
    for x in rows:
        x["F_base"] = base[(x["law"], x["r_inc"], x["dh"])]
        x["diff"] = None if x["F_phys"] is None else x["F_phys"] - x["F_base"]
    out = HERE / "data" / "inclusion_DOPC_convergence.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for x in rows:
        print(x["law"], x["r_inc"], x["dh"], x["variant"], x["accepted"], x["F_phys"], x["diff"], flush=True)
