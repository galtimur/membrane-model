"""run_point.py TAG LIPID LAW R_NM [key=value overrides ...]   (env OUT: scratch output directory)

One point of W(r_p): flat pore, throat radius pinned (fix_cylindrical), sigma_m = 0.
Lipids/parameters: replication_plan/parameters.json.  Output: $OUT/<TAG>/ (run dir)
and one JSON line in $OUT/<TAG>.json.  Overrides: dotted keys, e.g. numerics.tail_bend=20,
mesh_resolution.azimuthal_intervals=192, geometry.outer_radius=12.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve

ROOT = Path(__file__).resolve().parents[3]
PARAMS = json.load(open(ROOT / "replication_plan" / "parameters.json"))["lipids"]
OUT = Path(os.environ["OUT"]) if "OUT" in os.environ else None  # scratch directory, required (GBs; not in the repo)


def build(lipid, law, r, extra):
    c = read_json(ROOT / "examples" / "reference_pore.json")
    if lipid.startswith("ref"):          # ref, ref+0.1, ref-0.1
        p = dict(PARAMS["reference"]); p["J0_nm-1"] = float(lipid[3:] or 0.0)
    else:
        p = PARAMS[lipid]
    h = p["h_nm"]
    c["material"].update(B=p["B_kT"], k_t=9.66, K_a=p["K_a_kT_nm2"], J0=p["J0_nm-1"], h0=h, sigma_m=0.0)
    c["geometry"].update(pore_radius=r, far_field_half_spacing=h)
    c["numerics"]["midplane_spacing"] = h
    for b in c["boundary_conditions"]:
        if b["type"] == "fix_cylindrical":
            b["radius"] = r
    c["numerics"]["thickness_law"] = law
    if law == "curved":
        c["numerics"].update(tail_bend=3 * p["B_kT"] / h ** 2, focus_min=0.01, tail_smoothing=0.1, contact_rho=1000.0)
    else:
        c["numerics"]["contact_rho"] = 100.0
    for k, v in extra.items():
        d = c
        *path, last = k.split(".")
        for q in path:
            d = d[q]
        d[last] = v
    return c


def main():
    if OUT is None or len(sys.argv) < 5:
        sys.exit("usage: OUT=/scratch/dir python run_point.py TAG LIPID LAW R_NM [key=value ...]\n" + __doc__)
    tag, lipid, law, r = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    extra = {}
    iters = 300
    for a in sys.argv[5:]:
        k, v = a.split("=", 1)
        if k == "iters":
            iters = int(v); continue
        extra[k] = json.loads(v)
    cfg = build(lipid, law, r, extra)
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    cfg["output_directory"] = "run"
    write_json(d / "config.json", cfg)
    t0 = time.time()
    row = {"tag": tag, "lipid": lipid, "law": law, "r": r, "extra": extra}
    try:
        run = init(d / "config.json", force=True)
        res = solve(run, max_iterations_per_stage=iters, trace_iterations=True)
        f = res["states"][-1]
        row.update(status=res["status"], reason=res["stop_reason"][:200], E=physical_energy(f["energy"]),
                   energy=f["energy"], diag=f["diagnostics"])
    except Exception as e:  # noqa
        row.update(status="error", reason=repr(e)[:300])
    row["time_s"] = time.time() - t0
    (OUT / f"{tag}.json").write_text(json.dumps(row))
    print(json.dumps({k: row.get(k) for k in ("tag", "status", "E", "time_s")}), flush=True)


if __name__ == "__main__":
    main()
