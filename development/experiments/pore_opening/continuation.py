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


def run_step(L, warm_state, k):
    run_id = next(_counter)
    config = config_for(r, L)
    config["geometry_init"]["seed"] = "vertical"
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
        z = {"belt_top": L, "belt_bottom": -L}
        groups = {g["id"]: g for g in mesh_new["groups"]}
        edge = {vid: z[name] for name in z for vid in groups[name]["vertex_ids"]}
        for v in state["vertices"]:
            if v["id"] in edge:
                v["X"][2] = edge[v["id"]]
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
    row = {"r": r, "L": L, "step": k, "status": res["status"], "stop_reason": res.get("stop_reason"),
           "F_phys": physical_energy(e), "energy": e,
           "force_max": res["states"][-1]["diagnostics"]["force_max"]}
    return row, final


def advance(L_from, warm, L_to, k, depth=0):
    """Solve at L_to from the warm state of L_from. If the warm start is not
    valid (mesh quality, thickness) or does not converge, bisect the step."""
    try:
        row, final = run_step(L_to, warm, k)
        if row["status"] != "converged":
            raise RuntimeError(row["status"])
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
        A_flat0["value"] = read_json(work / "run_000" / "reference.json")["A_flat"]
    else:
        row, warm = advance(L_prev, warm, L, k)
    rows.append(row)
    L_prev = L
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"r={r} L={L} {row['status']} F_phys={row['F_phys']:.4f} membrane={row['energy']['membrane_excess']:.4f} stretch={row['energy']['stretch']:.4f} belt={row['energy'].get('belt', 0):.4f}", flush=True)
