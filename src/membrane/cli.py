"""Command line entry point for initialization and validation."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .diagnostics import initial_diagnostics
from .formats import ValidationError, read_json, relative_path, validate_schema, write_json
from .geometry import compute_fields, generate_mesh
from .midplane import Midplane, generate_reference_midplane, midplane_document, midplane_from_tail_ends
from .optimizer import STAGES, _success, load_midplane, physical_energy, reset_run, solve
from .validation import validate_config, validate_midplane, validate_state
from .viewer import serve


def frame_area(mesh: dict, state: dict) -> float:
    """Area of the flat reference with the same (polygonal) frame: sum of the
    vector areas of the outer boundary loops. Using the circle's 2*pi*R^2
    instead charges sigma_m for the inscribed polygon's area deficit."""
    X = {v["id"]: v["X"] for v in state["vertices"]}
    total = 0.0
    for group in mesh["groups"]:
        if group["kind"] == "boundary":
            p = [X[a] for a, _ in group["edge_vertex_ids"]]
            q = [X[b] for _, b in group["edge_vertex_ids"]]
            total += float(np.linalg.norm(np.cross(p, q).sum(axis=0))) / 2
    return total


def reference_area(config: dict, mesh: dict, state: dict) -> float:
    """A_flat of a generated mesh: the flat frame of a pore. A tube has no
    flat counterpart, so its reference is 0: stretch and tension are then
    absolute (F_sigma = sigma_m a0 N), comparable between tube radii and with
    a tube carrying a pore."""
    if config["initialization"]["mode"] == "generate_pore":
        return frame_area(mesh, state)
    return 0.0


def format_lipid_scale(s) -> str:
    return f"{s:.5f}" if isinstance(s, (int, float)) else "[" + ", ".join(f"{v:.5f}" for v in s) + "]"


def tube_ring_radius(mesh: dict, state: dict, group_id: str) -> float | None:
    """Mean distance from the tube axis (z) of a boundary ring's nodes, e.g.
    outer_leaflet_top/inner_leaflet_top from generate_tube (geometry.py)."""
    group = next((g for g in mesh["groups"] if g["id"] == group_id), None)
    if group is None:
        return None
    X = {v["id"]: v["X"] for v in state["vertices"]}
    points = [X[i] for i in group["vertex_ids"]]
    return sum(np.hypot(p[0], p[1]) for p in points) / len(points)


def prepare(config_path: Path):
    config_path = config_path.resolve()
    config = read_json(config_path)
    validate_config(config, config_path.parent)
    generated = config["initialization"]["mode"] != "import"
    if generated:
        mesh, state = generate_mesh(config, config_path.parent)
        A_flat = reference_area(config, mesh, state)
    else:
        setup = config["initialization"]
        mesh = read_json(relative_path(config_path.parent, setup["mesh_file"]))
        state = read_json(relative_path(config_path.parent, setup["state_file"]))
        validate_schema(state, "state")
        A_flat = setup["A_flat"]
    validate_schema(mesh, "mesh")
    state = copy.deepcopy(state)
    state["state_id"] = "initial"
    if generated:
        midplane = midplane_document(*generate_reference_midplane(config, config_path.parent), mesh["mesh_id"])
    else:
        midplane = read_json(relative_path(config_path.parent, config["initialization"]["midplane_file"]))
    validate_midplane(mesh, midplane)
    computed, arrays = validate_state(config, mesh, state)
    reference = {
        "format": "membrane.reference", "version": 3, "mesh_id": mesh["mesh_id"],
        "initial_state_id": "initial", "A_flat": A_flat,
    }
    validate_schema(reference, "reference")
    return config, mesh, computed, reference, arrays, midplane


def init(config_path: Path, force: bool = False) -> Path:
    config, mesh, state, reference, arrays, midplane = prepare(config_path)
    output = relative_path(config_path.resolve().parent, config["output_directory"])
    if output == config_path.resolve().parent or config_path.resolve().is_relative_to(output):
        raise ValidationError("output_directory cannot contain the input configuration")
    if output.exists():
        if not force:
            raise ValidationError(f"Output directory exists: {output}; use --force to replace a previous run")
        if not (output / "trajectory.json").is_file():
            raise ValidationError(f"--force only replaces a recognized membrane run: {output}")
        # Recognize the run by its manifest format only, so a run written by
        # an older schema can still be replaced.
        if read_json(output / "trajectory.json").get("format") != "membrane.trajectory":
            raise ValidationError(f"--force only replaces a recognized membrane run: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    snapshot = copy.deepcopy(config)
    snapshot["output_directory"] = "."
    if snapshot["initialization"]["mode"] == "import":
        snapshot["initialization"]["mesh_file"] = "mesh.json"
        snapshot["initialization"]["state_file"] = "states/initial.json"
        snapshot["initialization"]["midplane_file"] = "midplane.json"
    diagnostic = initial_diagnostics(config, state, arrays, mesh, Midplane.from_document(midplane))
    trajectory = {
        "format": "membrane.trajectory", "version": 3, "mesh_id": mesh["mesh_id"],
        "config_file": "config.json", "mesh_file": "mesh.json", "reference_file": "reference.json",
        "midplane_file": "midplane.json",
        "states": [{"state_id": "initial", "state_file": "states/initial.json", "stage": "initial",
                    "iteration": 0, "energy": None, "diagnostics": diagnostic}],
        "status": "initialized", "stop_reason": None,
    }
    for kind, data in (("config", snapshot), ("mesh", mesh), ("state", state),
                       ("reference", reference), ("trajectory", trajectory), ("midplane", midplane)):
        validate_schema(data, kind)
    write_json(output / "config.json", snapshot)
    write_json(output / "mesh.json", mesh)
    write_json(output / "states" / "initial.json", state)
    write_json(output / "reference.json", reference)
    write_json(output / "midplane.json", midplane)
    write_json(output / "trajectory.json", trajectory)
    return output


def build_midplane(config_path: Path, out: Path, state_path: Path | None = None) -> str:
    """Write a reference mid surface fitted to the tail ends of a state.

    The mesh and state come from the configuration (generated pore or
    imported files); `state_path` overrides the state, e.g. to rebuild M0 for
    a deformed checkpoint. Spacing is numerics.midplane_spacing.
    """
    config_path = config_path.resolve()
    config = read_json(config_path)
    validate_schema(config, "config")
    if config["initialization"]["mode"] == "generate_tube":
        raise ValidationError("midplane fits a plane; the tube's cylindrical M0 is generated by init")
    if config["initialization"]["mode"] == "generate_pore":
        mesh, state = generate_mesh(config)
    else:
        setup = config["initialization"]
        mesh = read_json(relative_path(config_path.parent, setup["mesh_file"]))
        state = read_json(relative_path(config_path.parent, setup["state_file"]))
    if state_path is not None:
        state = read_json(state_path)
    validate_schema(mesh, "mesh")
    _, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    P, faces = midplane_from_tail_ends(arrays["Y"], config["numerics"]["midplane_spacing"])
    document = midplane_document(P, faces, mesh["mesh_id"])
    validate_midplane(mesh, document)
    _, b = Midplane(P, faces).locate(arrays["Y"])
    outside = int(np.sum(b.min(axis=1) < -1e-9))
    if outside:
        raise ValidationError(f"{outside} tail end(s) project outside the fitted mid surface")
    write_json(out, document)
    return f"Mid surface: {len(P)} vertices, {len(faces)} triangles -> {out}"


def validate_run(directory: Path) -> str:
    directory = directory.resolve()
    trajectory = read_json(directory / "trajectory.json")
    validate_schema(trajectory, "trajectory")
    config_path = relative_path(directory, trajectory["config_file"])
    config = read_json(config_path)
    validate_config(config, config_path.parent)
    mesh = read_json(relative_path(directory, trajectory["mesh_file"]))
    reference = read_json(relative_path(directory, trajectory["reference_file"]))
    if mesh["mesh_id"] != trajectory["mesh_id"] or reference["mesh_id"] != mesh["mesh_id"]:
        raise ValidationError("Run mesh_id mismatch")
    if reference["initial_state_id"] != trajectory["states"][0]["state_id"]:
        raise ValidationError("reference.initial_state_id does not match first trajectory state")
    load_midplane(directory, trajectory, mesh)
    state_ids = [entry["state_id"] for entry in trajectory["states"]]
    if len(set(state_ids)) != len(state_ids):
        raise ValidationError("Trajectory repeats state_id")
    first_entry = trajectory["states"][0]
    if first_entry["stage"] != "initial" or first_entry["iteration"] != 0 or first_entry["energy"] is not None:
        raise ValidationError("First trajectory entry must be the unoptimized initial state")
    first = read_json(relative_path(directory, trajectory["states"][0]["state_file"]))
    initial_positions = {v["id"]: v["X"] for v in first["vertices"]}
    for entry in trajectory["states"]:
        state = read_json(relative_path(directory, entry["state_file"]))
        if state["state_id"] != entry["state_id"]:
            raise ValidationError(f"Trajectory state_id mismatch in {entry['state_file']}")
        validate_state(config, mesh, state, reference, initial_positions)
    if trajectory["status"] in ("converged", "failed", "interrupted") and not trajectory["stop_reason"]:
        raise ValidationError("Terminal status requires stop_reason")
    if trajectory["status"] in ("initialized", "running") and trajectory["stop_reason"] is not None:
        raise ValidationError("Nonterminal status requires null stop_reason")
    if trajectory["status"] == "converged" and not _success(config, trajectory["states"][-1]["diagnostics"]):
        raise ValidationError("Converged status contradicts the stored final tolerances")
    if trajectory.get("kkt", {}).get("status") == "converged" and trajectory["states"][-1]["stage"] != "mesh_relax":
        raise ValidationError("KKT convergence requires the final continuation stage")
    return f"Valid run: {directory} ({len(trajectory['states'])} state(s), status={trajectory['status']})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="membrane")
    sub = parser.add_subparsers(dest="command", required=True)
    p_init = sub.add_parser("init", help="generate and write an admissible initial state")
    p_init.add_argument("config", type=Path)
    p_init.add_argument("--force", action="store_true", help="replace an existing membrane run")
    p_validate = sub.add_parser("validate", help="validate a config or run directory")
    p_validate.add_argument("path", type=Path)
    for name in ("solve", "resume"):
        p = sub.add_parser(name, help="run or continue the staged 3D optimization")
        p.add_argument("path", type=Path)
        p.add_argument("--max-iterations-per-stage", type=int, default=100)
        if name == "solve":
            p.add_argument("--force", action="store_true",
                           help="discard existing checkpoints and restart from the initial state")
        p.add_argument("--trace-iterations", action="store_true",
                       help="append per-iteration energy, step and KKT diagnostics to optimizer_trace.jsonl")
    p_mid = sub.add_parser("midplane", help="fit a reference mid surface to the tail ends of a state")
    p_mid.add_argument("config", type=Path)
    p_mid.add_argument("--out", type=Path, required=True, help="output membrane.midplane file")
    p_mid.add_argument("--state", type=Path, help="state to fit instead of the configuration's initial one")
    p_view = sub.add_parser("view", help="open a read-only local 3D viewer")
    p_view.add_argument("path", type=Path, help="initialized run directory")
    p_view.add_argument("--port", type=int, default=8765)
    p_view.add_argument("--no-browser", action="store_true", help="print the URL without opening a browser")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            print(f"Initialized: {init(args.config, args.force)}")
        elif args.command == "validate":
            if args.path.is_dir():
                print(validate_run(args.path))
            else:
                config, mesh, state, reference, arrays, _ = prepare(args.path)
                print(f"Valid initial input: {len(mesh['vertices'])} vertices, {len(mesh['triangles'])} triangles; "
                      f"minimum thickness={arrays['h'].min():.6g} nm")
        elif args.command == "midplane":
            print(build_midplane(args.config, args.out, args.state))
        elif args.command == "view":
            if not 0 <= args.port <= 65535:
                raise ValidationError("--port must be between 0 and 65535")
            serve(args.path, args.port, not args.no_browser)
        elif args.command in ("solve", "resume"):
            if args.command == "solve" and args.force:
                reset_run(args.path)
            started = time.monotonic()
            names = [s[0] for s in STAGES]
            live = sys.stderr.isatty()
            last = {"stage": None, "len": 0}
            trajectory_doc = read_json(Path(args.path) / "trajectory.json")
            run_config = read_json(relative_path(Path(args.path), trajectory_doc["config_file"]))
            is_tube = run_config["initialization"]["mode"] == "generate_tube"
            tube_length = run_config["geometry"]["tube_length"] if is_tube else None
            tube_mesh = read_json(relative_path(Path(args.path), trajectory_doc["mesh_file"])) if is_tube else None

            def clock():
                s = int(time.monotonic() - started)
                return f"{s // 60:d}:{s % 60:02d}"

            def end_line():
                if live and last["len"]:
                    sys.stderr.write("\r" + " " * last["len"] + "\r")
                    last["len"] = 0

            def iteration_progress(stage, iteration, variables, energy, gradient, diagnostic, problem):
                if stage != last["stage"]:
                    last["stage"] = stage
                    last.pop("F", None)
                    end_line()
                    print(f"[{clock()}] stage {names.index(stage) + 1}/{len(names)}: {stage}",
                          file=sys.stderr, flush=True)
                total = args.max_iterations_per_stage
                tol = problem.config["tolerances"]
                dF = energy["total"] - last.get("F", energy["total"])
                last["F"] = energy["total"]
                text = (f"  [{'#' * (20 * iteration // total):<20}] {iteration}/{total} "
                        f"F={energy['total']:.6g} kT F_phys={physical_energy(energy):.6g} kT dF={dF:+.2e} "
                        f"force/tol={diagnostic['force_max'] / tol['force']:.3g} "
                        f"torque/tol={diagnostic['director_torque_max'] / tol['director_torque']:.3g} "
                        f"[{clock()}]")
                if live:
                    sys.stderr.write("\r" + text.ljust(last["len"]))
                    sys.stderr.flush()
                    last["len"] = len(text)
                elif iteration % 10 == 0 or iteration == total:
                    print(text, file=sys.stderr, flush=True)

            def stage_progress(stage, diagnostic, energy):
                end_line()
                per_length, radii = "", ""
                if tube_length:
                    per_length = f", F/L={energy['total'] / tube_length:.6g} kT/nm"
                    latest = read_json(Path(args.path) / "trajectory.json")
                    state = read_json(relative_path(Path(args.path), latest["states"][-1]["state_file"]))
                    outer = tube_ring_radius(tube_mesh, state, "outer_leaflet_top")
                    inner = tube_ring_radius(tube_mesh, state, "inner_leaflet_top")
                    radii = f", R_out={outer:.4g} nm, R_in={inner:.4g} nm"
                print(f"[{clock()}] {stage} done: F={energy['total']:.6g} kT, "
                      f"F_phys={physical_energy(energy):.6g} kT{per_length}{radii}, "
                      f"force={diagnostic['force_max']:.4g}, "
                      f"torque={diagnostic['director_torque_max']:.4g}, "
                      f"gap={diagnostic['contact_gap_max']:.3g} nm, s={format_lipid_scale(diagnostic['lipid_scale'])}, "
                      f"intersection_depth={diagnostic['intersection_depth_max']:.3g}, "
                      f"tail_folds={diagnostic['tail_fold_count']}", flush=True)
            result = solve(args.path, args.max_iterations_per_stage,
                           args.command == "resume", stage_progress,
                           iteration_observer=iteration_progress,
                           trace_iterations=args.trace_iterations)
            print(f"strict={result['status']}, KKT={result.get('kkt', {}).get('status', 'not_evaluated')}: "
                  f"{result['stop_reason']} ({len(result['states'])} states)")
            if result["status"] != "converged":
                return 1
        else:
            raise ValidationError(f"membrane {args.command} is scheduled for a later implementation stage")
        return 0
    except (ValidationError, OSError, KeyError, IndexError) as exc:
        print(f"membrane: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
