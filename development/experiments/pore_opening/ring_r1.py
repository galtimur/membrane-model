"""Ring mode at r=1.0 nm: convergence study. L is free; rbar = r is the BC."""
import json, os, sys, tempfile
from pathlib import Path
from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import solve, physical_energy

ROOT = Path(__file__).resolve().parents[3]
r = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
L0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
c = read_json(ROOT / "examples" / "belt_ring.json")
c["geometry"]["pore_radius"] = r
c["geometry"]["belt_half_height"] = L0
c["numerics"]["belt"]["radius"] = r
c["mesh_resolution"] = {"flat_meridional_intervals": 10, "rim_meridional_intervals": 16, "azimuthal_intervals": 48}
c["geometry_init"]["seed"] = "interpolated"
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
              "L_eff", round(g.get("ring_L_eff", float("nan")), 4), "rbar_gap", g.get("ring_rbar_gap"),
              "ring_gap", g.get("ring_gap_max"), "force", round(g["force_max"], 4), flush=True)
