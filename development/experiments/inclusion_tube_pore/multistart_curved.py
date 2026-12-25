"""multistart_curved.py [workers] -- branch selection for `curved` (DOPC, dA0 measure, free director).

Different initial profiles (decay length of z(rho) = h0 + (H/2 - h0) exp(-s/lambda) (1 - s/L)^2, lambda = 0.7, 1.5, 3.0 nm)
for all 70 scan points, plus r_inc = 1.9, 1.8, 1.7, 1.6 nm at dH = 0 (two minima seen with dA weights, PILOTS.md).
lambda = 1.5 is the scan itself.  Output: data/inclusion_DOPC_curved_multistart.csv
"""
import csv, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from inclusion import build

WORK = Path("/tmp/itp/multi")
MESH = dict(na=96, first=0.1, last=1.0)
R_INC = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
DECAYS = [0.7, 1.5, 3.0]


def run(job):
    r, dh, decay = job
    d = WORK / f"curved_r{r}_dh{dh}_lam{decay}"
    if not (d / "row.json").exists():
        c = build("DOPC", "curved", r, dh, d, decay=decay, **MESH)
        c["tolerances"].update(force=0.003, director_torque=0.003)
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    a = accept(states, min_quality_of(d)) if states else {"accepted": False, "F_phys": None}
    subprocess.run(["rm", "-rf", str(d / "run")])
    return dict(law="curved", r_inc=r, dh=dh, decay=decay, accepted=a["accepted"], F_phys=a.get("F_phys"),
                status=row.get("status"), time_s=row.get("time_s"))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    jobs = [(r, dh, lam) for r in R_INC for dh in DH for lam in DECAYS]
    jobs += [(r, 0.0, lam) for r in (1.9, 1.8, 1.7, 1.6) for lam in DECAYS]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run, jobs))
    out = HERE / "data" / "inclusion_DOPC_curved_multistart.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows))
