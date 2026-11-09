import json, os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import write_json
from membrane.optimizer import physical_energy, solve
from fixed_path import config_for
r = float(sys.argv[1]); rows = []
for L in [float(v) for v in sys.argv[2:]]:
    c = config_for(r, L); c["numerics"]["contact_max_outer"] = 12
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "c.json"; write_json(src, c)
        res = solve(init(src), max_iterations_per_stage=400)
    f = res["states"][-1]
    rows.append({"r": r, "L": L, "status": res["status"], "F_phys": physical_energy(f["energy"]), "energy": f["energy"]})
    print(f"r={r} L={L} {res['status']} F_phys={rows[-1]['F_phys']:.3f}", flush=True)
    Path("/tmp/coarse_outer12.json").write_text(json.dumps(rows, indent=2))
