"""Command line entry point for initialization and validation."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import shutil
import sys
import time

from .diagnostics import initial_diagnostics
from .formats import ValidationError, read_json, relative_path, validate_schema, write_json
from .geometry import generate_pore, generate_pressure_closure
from .optimizer import STAGES, _success, reset_run, solve
from .validation import validate_config, validate_pressure_closure, validate_state
from .viewer import serve


def prepare(config_path: Path):
    config_path = config_path.resolve()
    config = read_json(config_path)
    validate_config(config, config_path.parent)
    if config["initialization"]["mode"] == "generate_pore":
        mesh, state = generate_pore(config)
        A_flat = 2 * math.pi * config["geometry"]["outer_radius"] ** 2
    else:
        setup = config["initialization"]
        mesh = read_json(relative_path(config_path.parent, setup["mesh_file"]))
        state = read_json(relative_path(config_path.parent, setup["state_file"]))
        validate_schema(state, "state")
        A_flat = setup["A_flat"]
    validate_schema(mesh, "mesh")
    state = copy.deepcopy(state)
    state["state_id"] = "initial"
    pressure_closure = None
    closure_mesh_file = config["loads"]["pressure"]["closure_mesh_file"]
    if closure_mesh_file:
        if config["initialization"]["mode"] == "generate_pore":
            pressure_closure = generate_pressure_closure(mesh, config)
        else:
            pressure_closure = read_json(relative_path(config_path.parent, closure_mesh_file))
        validate_pressure_closure(mesh, state, config["material"]["h0"], pressure_closure)
    computed, arrays, q_ref = validate_state(config, mesh, state)
    reference = {
        "format": "membrane.reference", "version": 2, "mesh_id": mesh["mesh_id"],
        "initial_state_id": "initial", "A_flat": A_flat,
        "q_ref": [{"triangle_id": name, "values": values.tolist()}
                  for name, values in zip(arrays["triangle_ids"], q_ref)],
    }
    validate_schema(reference, "reference")
    return config, mesh, computed, reference, arrays, pressure_closure


def init(config_path: Path, force: bool = False) -> Path:
    config, mesh, state, reference, arrays, pressure_closure = prepare(config_path)
    output = relative_path(config_path.resolve().parent, config["output_directory"])
    if output == config_path.resolve().parent or config_path.resolve().is_relative_to(output):
        raise ValidationError("output_directory cannot contain the input configuration")
    if output.exists():
        if not force:
            raise ValidationError(f"Output directory exists: {output}; use --force to replace a previous run")
        if not (output / "trajectory.json").is_file():
            raise ValidationError(f"--force only replaces a recognized membrane run: {output}")
        old = read_json(output / "trajectory.json")
        validate_schema(old, "trajectory")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    snapshot = copy.deepcopy(config)
    snapshot["output_directory"] = "."
    if snapshot["initialization"]["mode"] == "import":
        snapshot["initialization"]["mesh_file"] = "mesh.json"
        snapshot["initialization"]["state_file"] = "states/initial.json"
    if pressure_closure is not None:
        snapshot["loads"]["pressure"]["closure_mesh_file"] = "pressure_closure.json"
    diagnostic = initial_diagnostics(config, state, arrays)
    trajectory = {
        "format": "membrane.trajectory", "version": 2, "mesh_id": mesh["mesh_id"],
        "config_file": "config.json", "mesh_file": "mesh.json", "reference_file": "reference.json",
        "states": [{"state_id": "initial", "state_file": "states/initial.json", "stage": "initial",
                    "iteration": 0, "energy": None, "diagnostics": diagnostic}],
        "status": "initialized", "stop_reason": None,
    }
    for kind, data in (("config", snapshot), ("mesh", mesh), ("state", state),
                       ("reference", reference), ("trajectory", trajectory)):
        validate_schema(data, kind)
    if pressure_closure is not None:
        validate_schema(pressure_closure, "pressure_closure")
    write_json(output / "config.json", snapshot)
    write_json(output / "mesh.json", mesh)
    write_json(output / "states" / "initial.json", state)
    write_json(output / "reference.json", reference)
    if pressure_closure is not None:
        write_json(output / "pressure_closure.json", pressure_closure)
    write_json(output / "trajectory.json", trajectory)
    return output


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
    closure_mesh_file = config["loads"]["pressure"]["closure_mesh_file"]
    if closure_mesh_file:
        pressure_closure = read_json(relative_path(directory, closure_mesh_file))
        initial = read_json(relative_path(directory, trajectory["states"][0]["state_file"]))
        validate_pressure_closure(mesh, initial, config["material"]["h0"], pressure_closure)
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
        p = sub.add_parser(name, help="run or continue six-stage 3D optimization")
        p.add_argument("path", type=Path)
        p.add_argument("--max-iterations-per-stage", type=int, default=100)
        if name == "solve":
            p.add_argument("--force", action="store_true",
                           help="discard existing checkpoints and restart from the initial state")
        p.add_argument("--trace-iterations", action="store_true",
                       help="append per-iteration energy, step and KKT diagnostics to optimizer_trace.jsonl")
        p.add_argument("--active-method", choices=("legacy", "sqp", "adaptive"), default="legacy",
                       help="terminal-Jacobian search direction; sqp and adaptive are experimental")
        p.add_argument("--active-window", type=float, default=1e-5,
                       help="terminal-ratio window used for SQP directions (default: 1e-5)")
        p.add_argument("--step-selection", choices=("energy", "equilibrium"),
                       default="energy",
                       help="choose minimum objective or lower KKT residual within an energy band")
        p.add_argument("--energy-window", type=float, default=0.1,
                       help="energy band in kT for equilibrium step selection (default: 0.1)")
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
                        f"F={energy['total']:.6g} kT dF={dF:+.2e} "
                        f"force/tol={diagnostic['force_max'] / tol['force']:.3g} "
                        f"torque/tol={diagnostic['director_torque_max'] / tol['director_torque']:.3g} "
                        f"alpha/tol={diagnostic['stretch_residual_max'] / tol['stretch_residual']:.3g} "
                        f"[{clock()}]")
                if live:
                    sys.stderr.write("\r" + text.ljust(last["len"]))
                    sys.stderr.flush()
                    last["len"] = len(text)
                elif iteration % 10 == 0 or iteration == total:
                    print(text, file=sys.stderr, flush=True)

            def stage_progress(stage, diagnostic, energy):
                end_line()
                print(f"[{clock()}] {stage} done: F={energy['total']:.6g} kT, "
                      f"force={diagnostic['force_max']:.4g}, "
                      f"torque={diagnostic['director_torque_max']:.4g}, "
                      f"alpha={diagnostic['stretch_residual_max']:.4g}, "
                      f"gap={diagnostic['closure_gap_max']}", flush=True)
            result = solve(args.path, args.max_iterations_per_stage,
                           args.command == "resume", stage_progress,
                           iteration_observer=iteration_progress,
                           trace_iterations=args.trace_iterations,
                           active_method=args.active_method,
                           active_window=args.active_window,
                           step_selection=args.step_selection,
                           energy_window=args.energy_window)
            print(f"strict={result['status']}, KKT={result.get('kkt', {}).get('status', 'not_evaluated')}: "
                  f"{result['stop_reason']} ({len(result['states'])} states)")
        else:
            raise ValidationError(f"membrane {args.command} is scheduled for a later implementation stage")
        return 0
    except (ValidationError, OSError, KeyError, IndexError) as exc:
        print(f"membrane: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
