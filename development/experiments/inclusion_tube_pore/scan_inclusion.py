"""scan_inclusion.py LIPID OUT_CSV [workers] -- inclusion scan (task 1): H-2h0 x law, r_inc descending.

For every (law, dH) a chain over r_inc from large to small; the chain stops at the first point that fails the
soft criterion even after one retry with the fallback numerics (plan 0.2).  Chains run in parallel.
"""
import csv, json, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of, f_phys
from inclusion import build

R_INC = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
WORK = Path("/tmp/itp/scan_incl_tight")
TOL = 0.003      # force/torque tolerance: 0.03 leaves ~0.7 kT of energy drift in weak chains (plan 0.2 note)
MESH = dict(na=96, first=0.1, last=1.0)     # fine mesh: the default (64, 0.2, 2.0) is off by ~1 kT at small energies
FALLBACK = {"contact_rho": 1000.0, "focus_min": 0.01, "tail_smoothing": 0.1}


def run_point(lipid, law, r, dh, fallback=False):
    tag = f"{lipid}_{law}_r{r}_dh{dh}{'_fb' if fallback else ''}"
    d = WORK / tag
    if not (d / "row.json").exists():
        c = build(lipid, law, r, dh, d, **MESH)
        c["tolerances"].update(force=TOL, director_torque=TOL)
        json.dump(c, open(d / "cfg.json", "w"), indent=1)
        if fallback:
            c["numerics"].update({k: v for k, v in FALLBACK.items() if law == "curved" or k == "contact_rho"})
            json.dump(c, open(d / "cfg.json", "w"), indent=1)
        subprocess.run([sys.executable, str(HERE / "common/run_config.py"), str(d), "1500"],
                       capture_output=True, env={**__import__("os").environ, "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    states, row = load_states(d)
    a = accept(states, min_quality_of(d)) if states else {"accepted": False, "reason": row.get("reason", "")[:80]}
    return tag, d, row, a, states


def chain(args):
    lipid, law, dh = args
    out = []
    for r in R_INC:
        for fb in (False, True):
            tag, d, row, a, states = run_point(lipid, law, r, dh, fb)
            if a["accepted"]:
                break
        e = states[-1]["energy"] if states else {}
        out.append({"lipid": lipid, "law": law, "dh": dh, "r_inc": r, "accepted": a["accepted"], "fallback": fb,
                    "F_phys": a.get("F_phys"), "state": a.get("state"), "reliable": a.get("reliable"),
                    "status": row.get("status"), "reason": a.get("reason", ""),
                    **{k: e.get(k) for k in ("membrane_excess", "stretch", "tail_bend", "mesh", "tail_smooth", "midplane")}})
        if not a["accepted"]:
            break
        # drop the heavy run directory of accepted points (energies are kept in the CSV / row.json)
        subprocess.run(["rm", "-rf", str(d / "run")])
    return out


if __name__ == "__main__":
    lipid, csv_path = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 14
    jobs = [(lipid, law, dh) for law in ("linear", "curved") for dh in DH]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(chain, jobs):
            rows += res
            print(res[0]["law"], res[0]["dh"], [(x["r_inc"], round(x["F_phys"], 2) if x["F_phys"] is not None else None) for x in res], flush=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
