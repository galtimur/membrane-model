"""Soft acceptance criterion of the plan (development/plan_inclusion_tube_pore.md, section 0.2).

    accept(states, tolerances, ...) -> dict   (states: list of {stage, energy, diagnostics})
    python accept.py DIR [DIR ...]            (DIR has row.json, or is a run directory with trajectory.json)

The run status (strict convergence) is NOT used.  A state counts if
  1. F_phys of the last two stored states (`tighten`, `mesh_relax`) differs by < dE_tol (0.2 kT);
     if mesh_relax degraded the mesh, the state after `tighten` is used when it passes the other checks;
  2. contact_gap_max <= gap_tol (0.05 nm);
  3. thickness margin >= 0, triangle quality >= tolerances.min_triangle_quality, tail fold count not growing;
  4. kappa_M part (`midplane`) < 0.1 kT, E_mesh < 1 kT (else the point is flagged `reliable=False`
     but still accepted), tail_smooth < 0.1 kT.
  The tail_variance regularization is NOT checked by its own energy: its influence is judged by
  |F_phys(k) - F_phys(k=0)| < 0.1 kT between runs (AGENTS.md: influence on the physical energy).
"""
import json
import sys
from pathlib import Path

DE_TOL, GAP_TOL, KAPPA_M_TOL, MESH_TOL, SMOOTH_TOL = 0.2, 0.05, 0.1, 1.0, 0.1


def f_phys(e):
    return e["membrane_excess"] + e["stretch"] + e["tension"] + e.get("tail_bend", 0.0)


def _checks(state, prev, min_quality):
    e, d = state["energy"], state["diagnostics"]
    out = {
        "contact_gap": d.get("contact_gap_max", 0.0) <= GAP_TOL,
        "thickness": d.get("thickness_margin_min", 0.0) >= 0.0,
        "quality": d.get("triangle_quality_min", 1.0) >= min_quality,
        "kappa_M": abs(e.get("midplane", 0.0)) < KAPPA_M_TOL,
        "tail_smooth": abs(e.get("tail_smooth", 0.0)) < SMOOTH_TOL,
    }
    if prev is not None and d.get("tail_fold_count") is not None and prev["diagnostics"].get("tail_fold_count") is not None:
        out["folds_not_growing"] = d["tail_fold_count"] <= prev["diagnostics"]["tail_fold_count"]
    return out


def accept(states, min_quality=0.05, dE_tol=DE_TOL):
    stored = [s for s in states if s.get("energy")]
    result = {"accepted": False, "state": None, "F_phys": None, "dE_last": None, "checks": {}, "reliable": None}
    if len(stored) < 2:
        result["reason"] = "fewer than two stored states"
        return result
    # candidates: last state first, then the one before (mesh_relax may have degraded the mesh)
    for idx in (len(stored) - 1, len(stored) - 2):
        if idx < 1:
            continue
        s, prev = stored[idx], stored[idx - 1]
        checks = _checks(s, prev, min_quality)
        dE = abs(f_phys(s["energy"]) - f_phys(prev["energy"]))
        checks["energy_stable"] = dE < dE_tol
        if all(checks.values()):
            result.update(accepted=True, state=s["stage"], F_phys=f_phys(s["energy"]), dE_last=dE, checks=checks,
                          reliable=abs(s["energy"].get("mesh", 0.0)) < MESH_TOL,
                          E_mesh=s["energy"].get("mesh"), E_kappa_M=s["energy"].get("midplane"),
                          R_throat=s["diagnostics"].get("throat_tube_radius"), force_max=s["diagnostics"].get("force_max"),
                          fv_dev=s["diagnostics"].get("face_volume_dev_max"), E_fv=s["energy"].get("face_volume"))
            return result
        if idx == len(stored) - 1:
            result.update(state=s["stage"], F_phys=f_phys(s["energy"]), dE_last=dE, checks=checks)
    result["reason"] = "failed: " + ", ".join(k for k, v in result["checks"].items() if not v)
    return result


def load_states(path):
    path = Path(path)
    if (path / "row.json").exists():
        row = json.loads((path / "row.json").read_text())
        return row.get("states", []), row
    t = json.loads((path / "trajectory.json").read_text())
    return t["states"], {"status": t.get("status"), "reason": t.get("stop_reason")}


def min_quality_of(path):
    for name in ("config.json", "run/config.json"):
        f = Path(path) / name
        if f.exists():
            return json.loads(f.read_text())["tolerances"]["min_triangle_quality"]
    return 0.05


if __name__ == "__main__":
    for p in sys.argv[1:]:
        states, row = load_states(p)
        r = accept(states, min_quality_of(p))
        print(p, "ACCEPT" if r["accepted"] else "REJECT", json.dumps({k: v for k, v in r.items() if k != "accepted"}))
