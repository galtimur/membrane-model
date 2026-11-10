"""Continuation in L at fixed hole radius r (plan variant A, first stage).

Start: flat bilayer with a hole (L = h0 - a little, vertical director seed).
Each next L warm-starts from the converged state of the previous L: the edge
rings move to z = +-L, everything else (positions, directors, midplane,
multipliers, lipid scales) is kept. The reference area A_flat is that of the
first (L0) state and is not changed along the path.

Usage: python continuation.py OUT_JSON R L0 L1 L2 ...   (MAX_ITER env, default 400)
"""
import copy, json, os, sys, tempfile
from pathlib import Path

from membrane import cli
from membrane.formats import read_json
from membrane.optimizer import physical_energy, solve
from fixed_path import config_for

out = Path(sys.argv[1])
r = float(sys.argv[2])
Ls = [float(v) for v in sys.argv[3:]]
work = Path(tempfile.mkdtemp(prefix="cont_"))
max_it = int(os.environ.get("MAX_ITER", "400"))

orig_generate, orig_reference = cli.generate_mesh, cli.reference_area
A_flat0 = {"value": None}


_counter = iter(range(10**6))
warm_L = {"value": None}


def run_step(L, warm_state, k):
    run_id = next(_counter)
    config = config_for(r, L)
    config["geometry_init"]["seed"] = os.environ.get("SEED", "vertical")
    config["material"]["sigma_m"] = 0.0
    config["output_directory"] = f"run_{run_id:03d}"
    src = work / f"cfg_{run_id:03d}.json"
    src.write_text(json.dumps(config), encoding="utf-8")
    mesh_new, state_gen = orig_generate(config, work)
    if warm_state is None:
        state = state_gen
        cli.reference_area = orig_reference
    else:
        state = copy.deepcopy(warm_state)
        state["state_id"] = "initial"
        # Computed fields are recomputed from the geometry; keeping them would be "stale".
        for v in state["vertices"]:
            for key in ("J_n_lump", "alpha", "h", "Y", "tilt_norm"):
                v.pop(key, None)
        for t in state["triangles"]:
            for key in ("area", "N", "J_n", "alpha", "quality"):
                t.pop(key, None)
        # Option (a): the edge moves by dL and the deformation is spread over the
        # transition rings with weight (1 - i/nr)^2 (ring i counted from the edge,
        # nr = rim_meridional_intervals), so no single ring is squeezed.
        nr = config["mesh_resolution"]["rim_meridional_intervals"]
        dL = L - warm_L["value"]
        for v in state["vertices"]:
            side, i = v["id"][0], int(v["id"][1:5])
            w = max(0.0, 1.0 - i / nr) ** 2 if i <= nr else 0.0
            sign = 1.0 if side == "t" else -1.0
            v["X"][2] = v["X"][2] + sign * dL * w
        cli.reference_area = lambda cfg, m, s: A_flat0["value"]
    cli.generate_mesh = lambda cfg, base=None: (mesh_new, state)
    try:
        d = cli.init(src)
    finally:
        cli.generate_mesh = orig_generate
        cli.reference_area = orig_reference
    res = solve(d, max_iterations_per_stage=max_it)
    final = read_json(d / res["states"][-1]["state_file"])
    e = res["states"][-1]["energy"]
    # Diagnostic: tail ends inside the water cylinder rho < r (no wall constraint if NO_WALL).
    import numpy as np
    from membrane.geometry import compute_fields
    mesh_d = read_json(d / "mesh.json")
    state_d = read_json(d / res["states"][-1]["state_file"])
    _, arr = compute_fields(mesh_d, state_d, config["material"]["h0"], config["material"])
    rho_Y = np.hypot(arr["Y"][:, 0], arr["Y"][:, 1])
    inside = rho_Y < r
    depth = float(np.max(r - rho_Y[inside])) if np.any(inside) else 0.0
    row = {"r": r, "L": L, "step": k, "tails_inside": int(np.sum(inside)), "max_depth_inside": depth, "status": res["status"], "stop_reason": res.get("stop_reason"),
           "F_phys": physical_energy(e), "energy": e,
           "force_max": res["states"][-1]["diagnostics"]["force_max"],
           "tail_fold_count": res["states"][-1]["diagnostics"].get("tail_fold_count")}
    return row, final


def advance(L_from, warm, L_to, k, depth=0):
    """Solve at L_to from the warm state of L_from. If the warm start is not
    valid (mesh quality, thickness) or does not converge, bisect the step."""
    warm_L["value"] = L_from
    try:
        row, final = run_step(L_to, warm, k)
        if row["status"] != "converged":
            raise RuntimeError(f"{row['status']}: {row['stop_reason']}")
        return row, final
    except Exception as exc:  # validation or convergence failure
        if depth >= 4:
            raise
        mid = 0.5 * (L_from + L_to)
        print(f"  bisect {L_from:.3f} -> {L_to:.3f} ({type(exc).__name__}: {str(exc)[:70]}) via {mid:.3f}", flush=True)
        _, warm_mid = advance(L_from, warm, mid, k * 100 + depth + 1, depth + 1)
        return advance(mid, warm_mid, L_to, k * 100 + depth + 1, depth + 1)


rows, warm = [], None
L_prev = Ls[0]
for k, L in enumerate(Ls):
    if k == 0:
        row, warm = run_step(L, None, k)
        if row["status"] != "converged":
            raise SystemExit(f"start state at L={L} not converged: {row['stop_reason']}")
        A_flat0["value"] = read_json(work / "run_000" / "reference.json")["A_flat"]
    else:
        row, warm = advance(L_prev, warm, L, k)
    rows.append(row)
    L_prev = L
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"r={r} L={L} {row['status']} inside={row['tails_inside']} depth={row['max_depth_inside']:.3f} folds={row['tail_fold_count']} F_phys={row['F_phys']:.4f} membrane={row['energy']['membrane_excess']:.4f} stretch={row['energy']['stretch']:.4f} belt={row['energy'].get('belt', 0):.4f}", flush=True)
