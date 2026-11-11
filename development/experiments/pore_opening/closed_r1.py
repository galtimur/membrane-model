"""Closed pore at fixed radius r (no belt, no L): reference scheme, convergence study."""
import os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import solve, physical_energy

ROOT = Path(__file__).resolve().parents[3]
r = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
c = read_json(ROOT / "examples" / "reference_pore.json")
c["geometry"]["pore_radius"] = r
for b in c["boundary_conditions"]:
    if b["type"] == "fix_cylindrical":
        b["radius"] = r
c["mesh_resolution"] = {"flat_meridional_intervals": 10, "rim_meridional_intervals": 16, "azimuthal_intervals": 48}
c["material"]["sigma_m"] = 0.0
c["numerics"]["contact_max_outer"] = 6
c["output_directory"] = "run"
with tempfile.TemporaryDirectory() as t:
    src = Path(t) / "c.json"
    write_json(src, c)
    d = init(src)
    res = solve(d, max_iterations_per_stage=int(os.environ.get("MAX_ITER", "400")))
    print("RESULT", res["status"], res.get("stop_reason"), flush=True)
    for s in res["states"]:
        if not s.get("energy") or not s.get("diagnostics"):
            continue
        g = s["diagnostics"]
        print("state", s["stage"], s["iteration"], "F_phys", round(physical_energy(s["energy"]), 4),
              "force", round(g["force_max"], 4), "gap", round(g.get("contact_gap_max", float("nan")), 4), flush=True)
