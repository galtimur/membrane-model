"""scan_flat.py OUT_CSV [workers] -- flat hydrophilic pore (task 2, plane): lipid x law x sigma_m, r_p descending.

Chains: DOPC/POPC/DMPC `curved`, DOPC `linear`; sigma_m = 0 and sigma_m(R) = B/R^2 for R = 3, 5, 7, 9.
A chain stops at the first r_p that fails the soft criterion after one retry with fallback numerics.
Tolerance 0.003 (see PILOTS.md), rim_radial_extent 2.0.
"""
import csv, json, subprocess, sys, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from common.lipids import sigma_tube
from flat_pore import build

R_P = [5.0, 4.0, 3.5, 3.0, 2.5, 2.0, 1.75, 1.5, 1.25, 1.0, 0.9, 0.8, 0.7, 0.6]
RTUBE = [None, 3, 5, 7, 9]          # None: sigma_m = 0
WORK = Path("/tmp/itp/scan_flat")
TOL = 0.003
FALLBACK = {"contact_rho": 1000.0, "focus_min": 0.01, "tail_smoothing": 0.1}


def run_point(lipid, law, sigma, rt, rp, fallback=False):
    tag = f"{lipid}_{law}_R{rt}_rp{rp}{'_fb' if fallback else ''}"
    d = WORK / tag
    if not (d / "row.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        c = build(lipid, law, rp, sigma)
        c["geometry_init"]["rim_radial_extent"] = 2.0
        c["tolerances"].update(force=TOL, director_torque=TOL)
        if fallback:
            c["numerics"].update({k: v for k, v in FALLBACK.items() if law == "curved" or k == "contact_rho"})
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"], capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    a = accept(states, min_quality_of(d)) if states else {"accepted": False, "reason": row.get("reason", "")[:80]}
    return d, row, a, states


def chain(args):
    lipid, law, rt = args
    sigma = 0.0 if rt is None else sigma_tube(lipid, rt)
    out = []
    for rp in R_P:
        for fb in (False, True):
            d, row, a, states = run_point(lipid, law, sigma, rt, rp, fb)
            if a["accepted"]:
                break
        e = states[-1]["energy"] if states else {}
        out.append({"lipid": lipid, "law": law, "R_tube": rt, "sigma_m": sigma, "r_p": rp, "accepted": a["accepted"],
                    "fallback": fb, "F_phys": a.get("F_phys"), "reliable": a.get("reliable"), "status": row.get("status"),
                    "reason": a.get("reason", ""),
                    **{k: e.get(k) for k in ("membrane_excess", "stretch", "tension", "tail_bend", "mesh", "tail_smooth", "midplane")}})
        if not a["accepted"]:
            break
        subprocess.run(["rm", "-rf", str(d / "run")])
    return out


if __name__ == "__main__":
    csv_path = Path(sys.argv[1]); workers = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    jobs = [(l, "curved", rt) for l in ("DOPC", "POPC", "DMPC") for rt in RTUBE] + [("DOPC", "linear", rt) for rt in RTUBE]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(chain, jobs):
            rows += res
            print(res[0]["lipid"], res[0]["law"], res[0]["R_tube"], [(x["r_p"], round(x["F_phys"], 2) if x["F_phys"] is not None else None) for x in res], flush=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
