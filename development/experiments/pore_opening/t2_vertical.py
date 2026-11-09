"""T2 start: r=delta hole cut from a flat bilayer, vertical director seed, sigma_m=0."""
import json, os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import write_json
from membrane.optimizer import physical_energy, solve
from fixed_path import config_for

out = []
for L in [float(v) for v in sys.argv[2:]]:
    r = float(sys.argv[1])
    c = config_for(r, L)
    c["geometry_init"]["seed"] = "vertical"
    c["material"]["sigma_m"] = 0.0
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "c.json"; write_json(src, c)
        res = solve(init(src), max_iterations_per_stage=int(os.environ.get("MAX_ITER", "400")))
    e = res["states"][-1]["energy"]
    row = {"delta": r, "L": L, "status": res["status"], "F_phys": physical_energy(e), "energy": e}
    out.append(row)
    print(f"delta={r} L={L} {res['status']} F_phys={row['F_phys']:.4f} membrane={e['membrane_excess']:.4f} stretch={e['stretch']:.4f} belt={e.get('belt',0):.4f}", flush=True)
    Path(f"/tmp/t2_vertical_{r}.json").write_text(json.dumps(out, indent=2))
