"""Collect /tmp/exact/cmp runs into cmp.json and plots."""
import json, sys
from pathlib import Path
import numpy as np
from membrane.formats import read_json
from membrane.geometry import compute_fields
from membrane.curved_tails import prism_volume, tail_jacobian
from membrane.optimizer import physical_energy
R = Path("/tmp/exact/cmp")
rows = {}
for log in sorted(R.glob("*.log")):
    name = log.stem
    lines = [l for l in log.read_text().splitlines() if l.startswith("{")]
    if not lines:
        rows[name] = {"status": "error"}; continue
    d = json.loads(lines[-1])
    run = R / name / "run"
    traj = read_json(run / "trajectory.json"); cfg = read_json(run / "config.json"); mesh = read_json(run / "mesh.json")
    st = read_json(run / traj["states"][-1]["state_file"])
    init = read_json(run / traj["states"][0]["state_file"])
    X0 = {v["id"]: v["X"] for v in init["vertices"]}
    _, a = compute_fields(mesh, st, cfg["material"]["h0"], cfg["material"],
                          np.array([X0[k] for k in mesh["vertices"]]))
    F, X, Y = a["faces"], a["X"], a["Y"]
    V = prism_volume(X[F], Y[F])[0]; Vnom = a["A0"] * cfg["material"]["h0"]
    r = tail_jacobian(X[F], Y[F])[0]
    e = d["energy"]
    rows[name] = {"status": d["status"], "E": d["E_phys"], "splay_tilt": e["membrane_excess"], "stretch": e["stretch"],
                  "tension": e["tension"], "bend": e.get("tail_bend", 0.0), "mesh": e["mesh"],
                  "gap": d["diagnostics"]["contact_gap_max"], "deficit": float(Vnom.sum() - V.sum()),
                  "inverted": int(np.sum(r < 0)), "h_max": float(a["h"].max()), "reason": d["reason"][:100]}
json.dump(rows, open("/tmp/exact/cmp.json", "w"), indent=1)
for k, v in rows.items():
    print(k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "reason"})
