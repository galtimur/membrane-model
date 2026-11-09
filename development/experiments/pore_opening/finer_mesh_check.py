"""Mesh check of the r=2.0 nm scan: L points on a finer mesh (14/24/64).

Usage: python finer_mesh_check.py OUT_JSON R L1 L2 ...   (MAX_ITER env, default 400)
"""
import json, os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import write_json
from membrane.optimizer import physical_energy, solve
from fixed_path import config_for

out, r = Path(sys.argv[1]), float(sys.argv[2])
rows = []
for L in [float(v) for v in sys.argv[3:]]:
    config = config_for(r, L)
    nf, nr, na = (int(v) for v in os.environ.get("MESH", "14/24/64").split("/"))
    config["mesh_resolution"] = {"flat_meridional_intervals": nf, "rim_meridional_intervals": nr,
                                 "azimuthal_intervals": na}
    if os.environ.get("CONTACT_MAX_OUTER"):
        config["numerics"]["contact_max_outer"] = int(os.environ["CONTACT_MAX_OUTER"])
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "config.json"
        write_json(source, config)
        res = solve(init(source), max_iterations_per_stage=int(os.environ.get("MAX_ITER", "400")))
    f = res["states"][-1]
    row = {"r": r, "L": L, "mesh": os.environ.get("MESH", "14/24/64"), "status": res["status"],
           "stop_reason": res.get("stop_reason"), "F_phys": physical_energy(f["energy"]),
           "energy": f["energy"], "force_max": f["diagnostics"]["force_max"]}
    rows.append(row)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"r={r} L={L} {row['status']} F_phys={row['F_phys']:.3f} mesh={f['energy'].get('mesh', 0):.3f} membrane={f['energy']['membrane_excess']:.3f}", flush=True)
