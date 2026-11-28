"""Trajectory in r (HANDOFF "План траектории").

open   : ring mode (numerics.belt.ring). L is free (L_eff), rbar = r by mu,
         rho_i >= r by AL. Warm start from the previous converged r: the ring
         nodes (and transition rings, weight (1 - i/nr)^2) move radially by dr.
         Bisection in r on failure (depth <= 4). Stops when L_eff < L_CLOSE
         (belt closed) and reports the closure radius.
closed : reference scheme without belt (reference_pore.json, fix_cylindrical
         radius r), each r from scratch.

Usage: python trajectory.py OUT_JSON MODE
Env:   GRID   comma list of r (default: plan grid 0.05..3.0)
       L0     initial belt half height (default h0 = 1.5)
       L_CLOSE closure threshold on L_eff (default 0.05)
       MAX_ITER iterations per stage (default 400)
"""
import copy, json, os, sys, tempfile
from pathlib import Path

import numpy as np

from membrane import cli
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve

ROOT = Path(__file__).resolve().parents[3]
out = Path(sys.argv[1])
mode = sys.argv[2]
assert mode in ("open", "closed")
MAX_IT = int(os.environ.get("MAX_ITER", "400"))
MAX_DEPTH = int(os.environ.get("MAX_DEPTH", "8"))
L_CLOSE = float(os.environ.get("L_CLOSE", "0.05"))
_m = [int(v) for v in os.environ.get("MESH", "10,16,48").split(",")]  # flat, rim, azimuthal
MESH = {"flat_meridional_intervals": _m[0], "rim_meridional_intervals": _m[1], "azimuthal_intervals": _m[2]}
NR = MESH["rim_meridional_intervals"]


def plan_grid():
    # user-specified grid (coarse; bisection refines failing steps)
    return [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.5, 3.0]


GRID = [float(v) for v in os.environ["GRID"].split(",")] if os.environ.get("GRID") else plan_grid()

work = Path(tempfile.mkdtemp(prefix=f"traj_{mode}_"))
orig_generate = cli.generate_mesh
orig_reference = cli.reference_area
counter = iter(range(10**6))
rows = []


def open_config(r, L0):
    c = read_json(ROOT / "examples" / "belt_ring.json")
    c["geometry"]["pore_radius"] = r
    c["geometry"]["belt_half_height"] = L0
    c["numerics"]["belt"]["radius"] = r
    c["numerics"]["belt"]["ring"] = True
    c["material"]["sigma_m"] = 0.0
    c["geometry_init"]["seed"] = "interpolated"
    c["mesh_resolution"] = dict(MESH)
    return c


def closed_config(r):
    c = read_json(ROOT / "examples" / "reference_pore.json")
    c["geometry"]["pore_radius"] = r
    for b in c["boundary_conditions"]:
        if b["type"] == "fix_cylindrical":
            b["radius"] = r
    c["mesh_resolution"] = dict(MESH)
    c["material"]["sigma_m"] = 0.0
    c["numerics"]["contact_max_outer"] = 6
    if os.environ.get("THICKNESS_LAW"):
        c["numerics"]["thickness_law"] = os.environ["THICKNESS_LAW"]
    return c


WARM = os.environ.get("WARM", "mult")  # "mult": radial scale (r_new/r_old)^w; "add": radial shift dr*w


def shift_warm(state, r_old, r_new):
    """Carry the state from r_old to r_new: edge ring (i=0) lands on r_new, transition
    rings (weight w = (1 - i/nr)^2) move by the same fraction of the change."""
    dr = r_new - r_old
    state = copy.deepcopy(state)
    state["state_id"] = "initial"
    # M^0 depends on r (vertex count changes), so the midplane heights are not carried over.
    state.pop("midplane_w", None)
    for v in state["vertices"]:
        for key in ("J_n_lump", "alpha", "h", "Y", "tilt_norm"):
            v.pop(key, None)
    for t in state["triangles"]:
        for key in ("area", "N", "J_n", "alpha", "quality"):
            t.pop(key, None)
    for v in state["vertices"]:
        i = int(v["id"][1:5])
        if i > NR:
            continue
        w = (1.0 - i / NR) ** 2
        x, y = v["X"][0], v["X"][1]
        rho = float(np.hypot(x, y))
        if rho < 1e-12:
            continue
        if WARM == "mult":
            s = (r_new / r_old) ** w
        else:
            s = 1.0 + dr * w / rho
        v["X"][0], v["X"][1] = x * s, y * s
    return state


def run_open(r, warm, step_id):
    """Solve ring mode at r. warm = (state, r_old) or None for a cold start."""
    config = open_config(r, float(os.environ.get("L0", "1.5")))
    config["output_directory"] = f"run_{next(counter):03d}"
    src = work / f"cfg_{step_id}.json"
    write_json(src, config)
    mesh_new, state_gen = orig_generate(config, work)
    state = state_gen
    if warm is not None:
        state = shift_warm(warm[0], warm[1], r)
    cli.generate_mesh = lambda cfg, base=None: (mesh_new, state)
    try:
        d = cli.init(src)
    finally:
        cli.generate_mesh = orig_generate
    res = solve(d, max_iterations_per_stage=MAX_IT)
    last = res["states"][-1]
    diag = last["diagnostics"]
    energy = last["energy"]
    final = read_json(d / last["state_file"])
    row = {"branch": "open", "r": r, "status": res["status"], "stop_reason": res.get("stop_reason"),
           "F_phys": physical_energy(energy), "energy": energy,
           "L_eff": diag.get("ring_L_eff"), "ring_rbar_gap": diag.get("ring_rbar_gap"),
           "ring_gap_max": diag.get("ring_gap_max"), "force_max": diag.get("force_max"),
           "tail_fold_count": diag.get("tail_fold_count"), "contact_gap_max": diag.get("contact_gap_max")}
    return row, final


def run_closed(r):
    config = closed_config(r)
    config["output_directory"] = f"run_{next(counter):03d}"
    # the case directory must outlive this function: solve() reads it afterwards
    t = Path(tempfile.mkdtemp(dir=work))
    src = t / "c.json"
    write_json(src, config)
    return cli.init(src)


def log_row(row):
    rows.append(row)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    if row["branch"] == "open":
        e = row["energy"]
        fphys = "None" if row["F_phys"] is None else f"{row['F_phys']:.4f}"
        print(f"OPEN r={row['r']:.4f} {row['status']} F_phys={fphys} "
              f"L_eff={row['L_eff']} rbar_gap={row['ring_rbar_gap']} ring_gap={row['ring_gap_max']} "
              f"force={row['force_max']} folds={row['tail_fold_count']} "
              f"membrane={e.get('membrane_excess')} stretch={e.get('stretch')} belt={e.get('belt')} "
              f"stop={row['stop_reason']}", flush=True)
    else:
        print(f"CLOSED r={row['r']:.4f} {row['status']} F_phys={row['F_phys']} stop={row['stop_reason']}", flush=True)


def advance(r_from, warm, r_to, k, depth=0):
    """Open-branch step from r_from (warm state) to r_to. Bisect on failure."""
    try:
        row, final = run_open(r_to, (warm, r_from), k)
    except Exception as exc:  # warm state invalid (e.g. thickness < h_min) -> bisect
        row = {"branch": "open", "r": r_to, "status": "error", "stop_reason": f"{type(exc).__name__}: {str(exc)[:160]}",
               "F_phys": None, "energy": {}, "L_eff": None, "ring_rbar_gap": None, "ring_gap_max": None,
               "force_max": None, "tail_fold_count": None, "contact_gap_max": None}
        final = None
    # Admissible only if converged AND no tail folds (folds = non-physical overlap of tails).
    ok = row["status"] == "converged" and row["L_eff"] is not None and not row["tail_fold_count"]
    if ok:
        row["depth"] = depth
        log_row(row)
        return row, final
    row["depth"] = depth
    log_row(row)
    if depth >= MAX_DEPTH:
        raise RuntimeError(f"open step failed at r={r_to}: {row['status']} {row['stop_reason']}")
    mid = round(0.5 * (r_from + r_to), 5)
    print(f"  bisect r {r_from} -> {r_to} via {mid}", flush=True)
    _, warm_mid = advance(r_from, warm, mid, k * 100 + depth + 1, depth + 1)
    return advance(mid, warm_mid, r_to, k * 100 + depth + 1, depth + 1)


def run_open_cold_path():
    """WARM=none: every r from the generator (no warm start, no bisection)."""
    for k, r in enumerate(GRID):
        try:
            row, _ = run_open(r, None, k)
        except Exception as exc:
            row = {"branch": "open", "r": r, "status": "error", "stop_reason": f"{type(exc).__name__}: {str(exc)[:160]}",
                   "F_phys": None, "energy": {}, "L_eff": None, "ring_rbar_gap": None, "ring_gap_max": None,
                   "force_max": None, "tail_fold_count": None, "contact_gap_max": None}
        row["depth"] = 0
        log_row(row)
        # closure only from a converged point; a failed state with L_eff ~ 0 is not evidence
        if row["status"] == "converged" and row["L_eff"] is not None and row["L_eff"] < L_CLOSE:
            print(f"CLOSURE at r={r}: L_eff={row['L_eff']} < {L_CLOSE}", flush=True)
            return
    print("cold open path finished on grid", flush=True)


def run_open_path():
    if os.environ.get("WARM") == "none":
        return run_open_cold_path()
    warm, r_prev = None, None
    for k, r in enumerate(GRID):
        if warm is None:
            row, final = run_open(r, None, k)
            row["depth"] = 0
            log_row(row)
            if row["status"] != "converged":
                print(f"cold start at r={r} not converged: {row['stop_reason']}; stop", flush=True)
                return
        else:
            row, final = advance(r_prev, warm, r, k)
        warm, r_prev = final, r
        if row["L_eff"] is not None and row["L_eff"] < L_CLOSE:
            print(f"CLOSURE at r={r}: L_eff={row['L_eff']} < {L_CLOSE}; open branch ends", flush=True)
            return
    print("open path finished on grid", flush=True)


def run_closed_path():
    for r in GRID:
        try:
            d = run_closed(r)
            res = solve(d, max_iterations_per_stage=MAX_IT)
            last = res["states"][-1]
            row = {"branch": "closed", "r": r, "status": res["status"], "stop_reason": res.get("stop_reason"),
                   "F_phys": physical_energy(last["energy"]), "energy": last["energy"],
                   "force_max": last["diagnostics"].get("force_max")}
        except Exception as exc:
            row = {"branch": "closed", "r": r, "status": "error", "stop_reason": f"{type(exc).__name__}: {str(exc)[:200]}",
                   "F_phys": None, "energy": {}}
        log_row(row)


if mode == "open":
    run_open_path()
else:
    run_closed_path()
