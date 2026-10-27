"""Constrained director normalization, admissible line search and L-BFGS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .closure import Closure
from .formats import ValidationError, read_json, relative_path, validate_schema, write_json
from .functional import energy_and_gradient, _geometry, mesh_regularization_reference
from .geometry import reference_face_areas, terminal_face_triangles
from .validation import validate_config, validate_pressure_closure, validate_state


STAGES = (("local", 1.0),
          ("closure", 0.75),
          ("mesh_relax", 0.1))
MAX_FORCE_GROWTH_FACTOR = 4.0
MAX_FORCE_GROWTH_ABSOLUTE = 5.0  # kT/nm; numerical line-search safeguard
MAX_STAGE_BISECTIONS = 5  # cap on continuation-parameter halvings within one named stage
# Per-vertex line-search step cap, as a fraction of the vertex's local edge
# length, to make surface self-tunnelling in one step implausible cheaply.
CFL_STEP_FRACTION = 0.1


class ReducedProblem:
    def __init__(self, config, mesh, reference, initial, pressure_closure=None):
        self.config, self.mesh, self.reference = config, mesh, reference
        self.ids = {name: i for i, name in enumerate(mesh["vertices"])}
        self.faces = np.asarray([[self.ids[name] for name in tri["vertex_ids"]]
                                 for tri in mesh["triangles"]], dtype=int)
        self.cap_extra_X = np.zeros((0, 3))
        self.cap_faces = np.zeros((0, 3), dtype=int)
        if pressure_closure is not None:
            extra_ids = {v["id"]: len(mesh["vertices"]) + i
                        for i, v in enumerate(pressure_closure["extra_vertices"])}
            self.cap_extra_X = np.asarray([v["X"] for v in pressure_closure["extra_vertices"]], float).reshape(-1, 3)
            combined_ids = {**self.ids, **extra_ids}
            self.cap_faces = np.asarray([[combined_ids[name] for name in tri["vertex_ids"]]
                                         for tri in pressure_closure["triangles"]], dtype=int)
        self.X0 = np.asarray([v["X"] for v in initial["vertices"]], float)
        self.n0 = np.asarray([v["n"] for v in initial["vertices"]], float)
        self.h0 = config["material"]["h0"]
        self.mesh_reference = mesh_regularization_reference(self.faces, self.X0)
        self.groups = {g["id"]: g for g in mesh["groups"]}
        self.free_x = np.ones_like(self.X0, dtype=bool)
        self.fixed_n = np.zeros(len(self.X0), dtype=bool)
        self.fixed_n_values = self.n0.copy()
        cylindrical = {}
        for rule in config["boundary_conditions"]:
            vertices = [self.ids[name] for name in self.groups[rule["group"]].get("vertex_ids", [])]
            if rule["type"] == "fix_position":
                for i in vertices:
                    for name in rule["components"]:
                        self.free_x[i, "xyz".index(name)] = False
            elif rule["type"] == "fix_director":
                self.fixed_n[vertices] = True
                self.fixed_n_values[vertices] = rule["vector"]
            elif rule["type"] == "fix_cylindrical":
                for i in vertices:
                    if i in cylindrical:
                        raise ValidationError("Overlapping cylindrical constraints")
                    cylindrical[i] = rule
        self.cyl_ids = np.asarray(sorted(cylindrical), dtype=int)
        self.cyl_center = []
        self.cyl_axis = []
        self.cyl_e1 = []
        self.cyl_e2 = []
        self.cyl_radius = []
        self.cyl_axial = []
        for i in self.cyl_ids:
            if not np.all(self.free_x[i]):
                raise ValidationError(f"Partial Cartesian fixing with cylindrical rule is unsupported at {mesh['vertices'][i]}")
            rule = cylindrical[i]
            center, axis = np.asarray(rule["center"]), np.asarray(rule["axis"])
            radial = self.X0[i] - center - np.dot(self.X0[i] - center, axis) * axis
            radial /= np.linalg.norm(radial)
            self.cyl_center.append(center)
            self.cyl_axis.append(axis)
            self.cyl_e1.append(radial)
            self.cyl_e2.append(np.cross(axis, radial))
            self.cyl_radius.append(rule["radius"])
            self.cyl_axial.append(rule["axial_coordinate"])
        for key in ("cyl_center", "cyl_axis", "cyl_e1", "cyl_e2", "cyl_radius", "cyl_axial"):
            setattr(self, key, np.asarray(getattr(self, key)))
        self.free_x[self.cyl_ids] = False
        self.free_n = ~self.fixed_n
        self.nx = int(np.sum(self.free_x))
        self.nc = len(self.cyl_ids)
        self.na = self.nx + self.nc + 3 * int(np.sum(self.free_n))
        self.A0 = reference_face_areas(self.X0, self.faces, config["material"])
        self.closure = Closure(self.faces, self.X0, config["numerics"]["ell_excl"])
        # The discretized throat is already pinched close to self-contact at
        # any admissible reference state (by design: that is what "closure"
        # means), so `intersection_depth` is nonzero even there. The hard
        # gate below (see `_self_intersecting`) tracks growth past this
        # baseline rather than an absolute "pairs == 0" bound.
        fields0 = _geometry(self.X0, self.n0, self.faces, self.h0, self.A0)
        tri0 = terminal_face_triangles(self.X0, self.n0, fields0["h"], self.faces)
        _, self.baseline_intersection_depth = self.closure.intersection_depth(tri0)
        # Per-vertex local edge-length scale for the CFL-style step cap: the
        # shortest incident edge at the reference mesh, below which a single
        # line-search step is cheaply implausible without a BVH query.
        edges = np.concatenate([self.faces[:, (a, b)] for a, b in ((0, 1), (1, 2), (2, 0))])
        edges = np.sort(edges, axis=1)
        lengths = np.linalg.norm(self.X0[edges[:, 0]] - self.X0[edges[:, 1]], axis=1)
        self.vertex_scale = np.full(len(self.X0), np.inf)
        np.minimum.at(self.vertex_scale, edges[:, 0], lengths)
        np.minimum.at(self.vertex_scale, edges[:, 1], lengths)

    def pack(self, X, n):
        angles = np.zeros(self.nc)
        if self.nc:
            displacement = X[self.cyl_ids] - self.cyl_center - self.cyl_axial[:, None] * self.cyl_axis
            angles = np.arctan2(np.sum(displacement * self.cyl_e2, axis=1),
                                np.sum(displacement * self.cyl_e1, axis=1))
        return np.concatenate((X[self.free_x], angles, n[self.free_n].ravel()))

    def unpack(self, variables):
        X = self.X0.copy()
        X[self.free_x] = variables[:self.nx]
        phi = variables[self.nx:self.nx + self.nc]
        tangent = np.empty((0, 3))
        if self.nc:
            c, s = np.cos(phi), np.sin(phi)
            radial = c[:, None] * self.cyl_e1 + s[:, None] * self.cyl_e2
            tangent = self.cyl_radius[:, None] * (-s[:, None] * self.cyl_e1 + c[:, None] * self.cyl_e2)
            X[self.cyl_ids] = self.cyl_center + self.cyl_axial[:, None] * self.cyl_axis + self.cyl_radius[:, None] * radial
        raw = variables[self.nx + self.nc:self.na].reshape((-1, 3))
        norms = np.linalg.norm(raw, axis=1)
        if np.any(norms < 1e-10):
            raise ValidationError("Trial director has near-zero length")
        n = self.fixed_n_values.copy()
        n[self.free_n] = raw / norms[:, None]
        return X, n, tangent, norms

    def reduce_gradient(self, variables, gx, gn):
        _, n, tangent, norms = self.unpack(variables)
        torque = gn - np.sum(gn * n, axis=1)[:, None] * n
        grad_n = torque[self.free_n] / norms[:, None]
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        return np.concatenate((gx[self.free_x], grad_c, grad_n.ravel()))

    def evaluate(self, variables, stage):
        X, n, tangent, norms = self.unpack(variables)
        name, mesh_weight, closure_lambda, closure_rho = stage
        cfg = self.config
        energy, gx, gn, fields = energy_and_gradient(
            cfg, self.mesh, X, n, self.A0, self.X0, self.reference["A_flat"],
            mesh_weight * cfg["numerics"].get("mesh_regularization_scale", 1.0),
            self.mesh_reference, closure_lambda, closure_rho,
            self.cap_extra_X, self.cap_faces)
        hmin = cfg["numerics"]["h_min"]
        if np.any(fields["h"] <= hmin):
            raise ValidationError("Trial thickness violates h_min")
        x = X[self.faces]
        length2 = np.sum((x - np.roll(x, -1, axis=1))**2, axis=2)
        quality = np.minimum(4 * np.sqrt(3) * fields["A"] / np.sum(length2, axis=1), 1)
        if np.min(quality) < cfg["tolerances"]["min_triangle_quality"]:
            raise ValidationError("Trial mesh quality below threshold")
        torque = gn - np.sum(gn * n, axis=1)[:, None] * n
        grad_n = torque[self.free_n] / norms[:, None]
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        reduced = np.concatenate((gx[self.free_x], grad_c, grad_n.ravel()))
        reduced_x = np.where(self.free_x, gx, 0)
        force = np.linalg.norm(reduced_x, axis=1)
        if self.nc:
            force[self.cyl_ids] = np.abs(grad_c) / self.cyl_radius
        diagnostics = {
            "force_max": float(np.max(force)),
            "director_torque_max": float(np.max(np.linalg.norm(torque[self.free_n], axis=1), initial=0)),
            "director_unit_max": float(np.max(np.abs(np.linalg.norm(n, axis=1) - 1))),
            "boundary_position_max": 0.0, "boundary_director_angle_max": 0.0,
            "boundary_radius_max": 0.0,
            "thickness_margin_min": float(np.min(fields["h"]) - hmin),
            "triangle_quality_min": float(np.min(quality)),
            "self_intersections": None,
            "intersection_depth_max": None,
            "closure_lambda": closure_lambda,
            "closure_rho": closure_rho,
            "closure_volume": fields.get("volume"),
        }
        return energy, reduced, diagnostics, X, n


def _lbfgs_apply(vector, history):
    """Apply the positive L-BFGS inverse-Hessian approximation."""
    q = vector.copy()
    alpha = []
    for s, y, rho in reversed(history):
        a = rho * np.dot(s, q)
        alpha.append(a)
        q -= a * y
    if history:
        s, y, _ = history[-1]
        q *= np.dot(s, y) / np.dot(y, y)
    for (s, y, rho), a in zip(history, reversed(alpha)):
        q += s * (a - rho * np.dot(y, q))
    return q


def _lbfgs_direction(gradient, history):
    return -_lbfgs_apply(gradient, history)


def _kkt_diagnostics(problem, variables, gradient, diagnostic):
    """Stationarity residuals, evaluated over all variables."""
    _, _, _, director_norms = problem.unpack(variables)
    force = np.zeros_like(problem.X0)
    force[problem.free_x] = gradient[:problem.nx]
    force_norm = np.linalg.norm(force, axis=1)
    if problem.nc:
        force_norm[problem.cyl_ids] = (np.abs(gradient[problem.nx:problem.nx + problem.nc])
                                       / problem.cyl_radius)
    torque = gradient[problem.nx + problem.nc:problem.na].reshape((-1, 3)) * director_norms[:, None]
    force_max = float(np.max(force_norm, initial=0))
    torque_max = float(np.max(np.linalg.norm(torque, axis=1), initial=0))
    adjusted = dict(diagnostic, force_max=force_max, director_torque_max=torque_max)
    status = "converged" if _success(problem.config, adjusted) else "failed"
    return {"status": status, "force_max": force_max, "director_torque_max": torque_max}


def _success(config, diagnostic):
    t = config["tolerances"]
    checks = (("force_max", "force"), ("director_torque_max", "director_torque"),
              ("director_unit_max", "director_unit"), ("boundary_position_max", "boundary_position"),
              ("boundary_director_angle_max", "boundary_director_angle"),
              ("boundary_radius_max", "boundary_radius"))
    volume = diagnostic.get("closure_volume")
    return (all(diagnostic[a] is not None and diagnostic[a] <= t[b] for a, b in checks)
            and diagnostic["thickness_margin_min"] >= t["thickness_margin"]
            and diagnostic["triangle_quality_min"] >= t["min_triangle_quality"]
            and (volume is None or abs(volume) <= t["closure_volume"]))


def _unmet_tolerances(config, diagnostic):
    t = config["tolerances"]
    result = []
    for metric, tolerance in (("force_max", "force"), ("director_torque_max", "director_torque")):
        value = diagnostic.get(metric)
        if value is not None and value > t[tolerance]:
            result.append(f"{metric}={value:.4g}>{t[tolerance]:.4g}")
    for metric, tolerance in (("thickness_margin_min", "thickness_margin"),
                              ("triangle_quality_min", "min_triangle_quality")):
        value = diagnostic.get(metric)
        if value is not None and value < t[tolerance]:
            result.append(f"{metric}={value:.4g}<{t[tolerance]:.4g}")
    volume = diagnostic.get("closure_volume")
    if volume is not None and abs(volume) > t["closure_volume"]:
        result.append(f"closure_volume={volume:.4g}, tol={t['closure_volume']:.4g}")
    return result


def _append_trace(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def physical_energy(energy):
    """Energy of the shape with the closure device (P*V) and mesh term removed."""
    return (energy["membrane_excess"] + energy["stretch"] + energy["tension"]
            + energy["boundary"] + energy["external"])


def _trace_metrics(problem, variables, gradient, energy, diagnostic):
    kkt = _kkt_diagnostics(problem, variables, gradient, diagnostic)
    return {"energy_total": energy["total"],
            "energy_physical": physical_energy(energy),
            "force_max": diagnostic["force_max"],
            "director_torque_max": diagnostic["director_torque_max"],
            "closure_lambda": diagnostic.get("closure_lambda"),
            "closure_rho": diagnostic.get("closure_rho"),
            "closure_volume": diagnostic.get("closure_volume"),
            "kkt_status": kkt["status"],
            "kkt_force_max": kkt["force_max"],
            "kkt_director_torque_max": kkt["director_torque_max"]}


def _checkpoint(directory, trajectory, problem, variables, stage):
    energy, _, diagnostic, X, n = problem.evaluate(variables, stage)
    state_id = f"step{len(trajectory['states']):06d}"
    bare = {"format": "membrane.state", "version": 2, "mesh_id": problem.mesh["mesh_id"],
            "state_id": state_id,
            "vertices": [{"id": name, "X": X[i].tolist(), "n": n[i].tolist()}
                         for i, name in enumerate(problem.mesh["vertices"])]}
    state, arrays = validate_state(problem.config, problem.mesh, bare,
                                   problem.reference,
                                   {name: problem.X0[i] for name, i in problem.ids.items()})
    tri = terminal_face_triangles(arrays["X"], arrays["n"], arrays["h"], arrays["faces"])
    pairs, depth = problem.closure.intersection_depth(tri)
    diagnostic["self_intersections"] = pairs
    diagnostic["intersection_depth_max"] = depth
    entry = {"state_id": state_id, "state_file": f"states/{state_id}.json",
             "stage": stage[0], "iteration": len(trajectory["states"]),
             "energy": energy, "diagnostics": diagnostic}
    validate_schema(entry, "trajectory_entry")
    write_json(directory / entry["state_file"], state)
    trajectory["states"].append(entry)
    trajectory["status"] = "running"
    trajectory["stop_reason"] = None
    trajectory.pop("kkt", None)
    write_json(directory / "trajectory.json", trajectory)
    return diagnostic


def _run_at_params(problem, variables, energy, gradient, diagnostic, history, stage,
                    max_iterations_per_stage, trace_path, iteration_observer):
    """Run the L-BFGS/Armijo loop at one fixed continuation-parameter point (`stage`).

    Returns the updated (variables, energy, gradient, diagnostic), the number of
    accepted iterations, and the stop reason.
    """
    return _run_masked(problem, variables, energy, gradient, diagnostic, history, stage,
                       max_iterations_per_stage, trace_path, iteration_observer)


def _run_masked(problem, variables, energy, gradient, diagnostic, history, stage,
                max_iterations_per_stage, trace_path, iteration_observer):
    """L-BFGS/Armijo loop over all variables."""
    accepted_count = 0
    reason = "iteration_limit"
    for iteration in range(max_iterations_per_stage):
        if stage[0] == "mesh_relax" and _success(problem.config, diagnostic):
            reason = "all_tolerances_satisfied"
            break
        direction = _lbfgs_direction(gradient, history)
        direction_type = "lbfgs"
        slope = float(np.dot(gradient, direction))
        if not np.isfinite(slope) or slope >= -1e-16:
            direction, slope = -gradient, -float(np.dot(gradient, gradient))
            direction_type = "steepest"
            history.clear()
        if slope >= -1e-16:
            reason = "zero_search_direction_before_convergence"
            break
        best = None
        rejection = "Armijo decrease not attained"
        evaluations = 0
        prev_X, _, _, _ = problem.unpack(variables)
        step_size = 1.0
        for _ in range(32):
            trial = variables + step_size * direction
            evaluations += 1
            try:
                trial_X, _, _, _ = problem.unpack(trial)
                step = np.linalg.norm(trial_X - prev_X, axis=1)
                if np.any(step > CFL_STEP_FRACTION * problem.vertex_scale):
                    raise ValidationError("Trial step exceeds local CFL displacement cap")
                trial_energy, trial_grad, trial_diag, _, _ = problem.evaluate(trial, stage)
                controlled_force = (stage[0] != "mesh_relax" or
                                    trial_diag["force_max"] <=
                                    max(MAX_FORCE_GROWTH_FACTOR * diagnostic["force_max"],
                                        diagnostic["force_max"] + MAX_FORCE_GROWTH_ABSOLUTE))
                if (controlled_force and
                        trial_energy["total"] <= energy["total"] + 1e-4 * step_size * slope):
                    best = (trial_energy["total"], trial, trial_energy,
                           trial_grad, trial_diag, step_size, direction_type)
                    break
                if not controlled_force:
                    rejection = "force growth above numerical safeguard"
            except ValidationError as exc:
                rejection = str(exc)
            step_size *= 0.5
        if best is None:
            reason = f"line_search_failed at {stage[0]} iteration {iteration + 1}: {rejection}"
            if trace_path is not None:
                _append_trace(trace_path, {"event": "line_search_failed", "stage": stage[0],
                                           "stage_iteration": iteration + 1,
                                           "evaluations": evaluations, "reason": rejection})
            break
        _, trial, trial_energy, trial_grad, trial_diag, step_size, direction_type = best
        if trace_path is not None:
            old_X, old_n, _, _ = problem.unpack(variables)
            new_X, new_n, _, _ = problem.unpack(trial)
            angle_cosine = np.clip(np.sum(old_n * new_n, axis=1), -1, 1)
            step_details = {
                "alpha": step_size, "direction_type": direction_type,
                "line_search_evaluations": evaluations,
                "reduced_step_norm": float(np.linalg.norm(trial - variables)),
                "max_position_step_nm": float(np.max(np.linalg.norm(new_X - old_X, axis=1))),
                "max_director_step_rad": float(np.max(np.arccos(angle_cosine))),
                "energy_change": trial_energy["total"] - energy["total"],
            }
        step = trial - variables
        y = trial_grad - gradient
        ys = float(np.dot(y, step))
        if direction_type == "steepest":
            history.clear()
        if ys > 1e-12 * np.linalg.norm(y) * np.linalg.norm(step):
            history.append((step, y, 1 / ys))
            if len(history) > 10:
                history.pop(0)
        variables, energy, gradient, diagnostic = trial, trial_energy, trial_grad, trial_diag
        accepted_count += 1
        if iteration_observer is not None:
            iteration_observer(stage[0], iteration + 1, variables, energy,
                               gradient, diagnostic, problem)
        if trace_path is not None:
            _append_trace(trace_path, {"event": "iteration", "stage": stage[0],
                                       "stage_iteration": iteration + 1,
                                       **step_details,
                                       **_trace_metrics(problem, variables, gradient,
                                                        energy, diagnostic)})
    return variables, energy, gradient, diagnostic, accepted_count, reason


def _self_intersecting(problem, variables):
    """True if transverse intersection depth has grown past the mesh's
    pre-existing baseline (see `ReducedProblem.baseline_intersection_depth`)
    by more than one contact-tolerance length `delta`."""
    X, n, _, _ = problem.unpack(variables)
    fields = _geometry(X, n, problem.faces, problem.h0, problem.A0)
    tri = terminal_face_triangles(X, n, fields["h"], problem.faces)
    _, depth = problem.closure.intersection_depth(tri)
    margin = problem.config["numerics"]["delta"]
    return depth > problem.baseline_intersection_depth + margin


def _advance_stage(problem, variables, name, start_params, target_params,
                    max_iterations_per_stage, trace_path, iteration_observer,
                    max_bisections=MAX_STAGE_BISECTIONS):
    """Advance to a named stage's target continuation parameters.

    Jumps straight to `target_params` first, matching the direct behavior used
    when there is no feasibility wall. If that jump accepts zero iterations
    (the state is pinned against an admissibility boundary), or lands on a
    self-intersecting surface (checked exactly, independent of which closure
    mechanism is active), bisect: retry at the midpoint between the
    last-reached parameters and the target, and keep halving the remaining
    gap on stalls, up to `max_bisections` times, so a genuinely infeasible
    target still terminates with the usual line_search_failed outcome instead
    of looping forever.
    """
    pending = [target_params]
    current_params = start_params
    energy = gradient = diagnostic = None
    reason = "iteration_limit"
    while pending:
        candidate = pending[-1]
        stage = (name,) + candidate
        energy, gradient, diagnostic, _, _ = problem.evaluate(variables, stage)
        trial_variables, trial_energy, trial_gradient, trial_diagnostic, accepted_count, trial_reason = (
            _run_at_params(problem, variables, energy, gradient, diagnostic, [], stage,
                          max_iterations_per_stage, trace_path, iteration_observer))
        if accepted_count > 0 and _self_intersecting(problem, trial_variables):
            reason = f"self_intersection_detected at {name} params {candidate}"
        elif accepted_count > 0:
            variables, energy, gradient, diagnostic, reason = (
                trial_variables, trial_energy, trial_gradient, trial_diagnostic, trial_reason)
            current_params = candidate
            pending.pop()
            continue
        else:
            reason = trial_reason
        if len(pending) > max_bisections:
            break
        midpoint = tuple((a + b) / 2 for a, b in zip(current_params, candidate))
        if midpoint == current_params or midpoint == candidate:
            break
        pending.append(midpoint)
    return variables, energy, gradient, diagnostic, reason


def _advance_closure_stage(problem, variables, name, mesh_weight,
                            max_iterations_per_stage, trace_path, iteration_observer):
    """Augmented-Lagrangian outer loop enforcing V_free = 0 (the hydrophobic
    free volume between monolayers), rather than a fixed-pressure load.

    Each outer iteration runs the inner L-BFGS/Armijo solve at fixed
    (lambda_, rho), reads the converged V_free off the result, and updates
    lambda_ += rho * V_free; rho grows geometrically whenever |V_free| fails
    to shrink by at least 4x since the previous outer iteration. Stops when
    |V_free| <= tolerance, the inner solve stalls, or self-intersection grows
    past baseline (checked exactly, same gate as `_advance_stage`).
    """
    if not len(problem.cap_faces):
        # No pressure-closure mesh configured: this is just another
        # continuation point at (lambda_, rho) = (0, 0), equivalent to a
        # second "local" relax at the stage's own mesh_weight.
        stage = (name, mesh_weight, 0.0, 0.0)
        energy, gradient, diagnostic, _, _ = problem.evaluate(variables, stage)
        variables, energy, gradient, diagnostic, _, reason = _run_at_params(
            problem, variables, energy, gradient, diagnostic, [], stage,
            max_iterations_per_stage, trace_path, iteration_observer)
        return variables, energy, gradient, diagnostic, reason, 0.0, 0.0
    numerics = problem.config["numerics"]
    rho = numerics["closure_rho0"]
    rho_growth = numerics["closure_rho_growth"]
    max_outer = numerics["closure_max_outer"]
    volume_tol = problem.config["tolerances"]["closure_volume"]
    lambda_ = 0.0
    energy = gradient = diagnostic = None
    reason = "iteration_limit"
    previous_abs_volume = None
    for outer in range(max_outer):
        stage = (name, mesh_weight, lambda_, rho)
        energy, gradient, diagnostic, _, _ = problem.evaluate(variables, stage)
        trial_variables, trial_energy, trial_gradient, trial_diagnostic, accepted_count, trial_reason = (
            _run_at_params(problem, variables, energy, gradient, diagnostic, [], stage,
                          max_iterations_per_stage, trace_path, iteration_observer))
        if accepted_count == 0:
            reason = trial_reason
            break
        if _self_intersecting(problem, trial_variables):
            reason = f"self_intersection_detected at {name} outer {outer + 1}"
            break
        variables, energy, gradient, diagnostic, reason = (
            trial_variables, trial_energy, trial_gradient, trial_diagnostic, trial_reason)
        V_free = diagnostic["closure_volume"]
        if trace_path is not None:
            _append_trace(trace_path, {"event": "closure_outer", "stage": name,
                                       "outer_iteration": outer + 1,
                                       "closure_lambda": lambda_, "closure_rho": rho,
                                       "closure_volume": V_free})
        if abs(V_free) <= volume_tol:
            reason = "all_tolerances_satisfied"
            break
        if previous_abs_volume is not None and abs(V_free) > previous_abs_volume / 4:
            rho *= rho_growth
        previous_abs_volume = abs(V_free)
        lambda_ += rho * V_free
    return variables, energy, gradient, diagnostic, reason, lambda_, rho


def _solve(directory: Path, max_iterations_per_stage: int = 100, resume: bool = False,
           progress=None, trace_iterations: bool = False, iteration_observer=None):
    """Run the continuation stages and atomically checkpoint each stage."""
    directory = Path(directory).resolve()
    if max_iterations_per_stage < 1:
        raise ValidationError("max_iterations_per_stage must be positive")
    trajectory = read_json(directory / "trajectory.json")
    validate_schema(trajectory, "trajectory")
    if trajectory["status"] != "initialized" and not resume:
        raise ValidationError("Run already started; use membrane resume")
    config = read_json(relative_path(directory, trajectory["config_file"]))
    mesh = read_json(relative_path(directory, trajectory["mesh_file"]))
    reference = read_json(relative_path(directory, trajectory["reference_file"]))
    initial = read_json(relative_path(directory, trajectory["states"][0]["state_file"]))
    latest = read_json(relative_path(directory, trajectory["states"][-1]["state_file"]))
    validate_config(config, directory)
    validate_schema(mesh, "mesh")
    validate_schema(reference, "reference")
    initial_positions = {v["id"]: v["X"] for v in initial["vertices"]}
    validate_state(config, mesh, initial, reference, initial_positions)
    if latest["state_id"] != initial["state_id"]:
        validate_state(config, mesh, latest, reference, initial_positions)
    pressure_closure = None
    closure_mesh_file = config["loads"]["pressure"]["closure_mesh_file"]
    if closure_mesh_file:
        pressure_closure = read_json(relative_path(directory, closure_mesh_file))
        validate_pressure_closure(mesh, initial, config["material"], pressure_closure)
    problem = ReducedProblem(config, mesh, reference, initial, pressure_closure)
    X = np.asarray([v["X"] for v in latest["vertices"]], float)
    n = np.asarray([v["n"] for v in latest["vertices"]], float)
    variables = problem.pack(X, n)
    if trajectory["status"] == "converged":
        return trajectory
    trace_path = directory / "optimizer_trace.jsonl" if trace_iterations else None
    if trace_path is not None:
        _append_trace(trace_path, {"event": "run_start", "resume": resume,
                                   "from_state": trajectory["states"][-1]["state_id"],
                                   "max_iterations_per_stage": max_iterations_per_stage})
    previous = trajectory["states"][-1]["stage"]
    # An interruption is recorded after the last durable stage checkpoint.
    # Continue with the following stage, just as for a run left marked running.
    completed_stage = trajectory["status"] in ("running", "interrupted")
    start = 0 if previous == "initial" else min(
        next(i for i, s in enumerate(STAGES) if s[0] == previous) + completed_stage,
        len(STAGES) - 1)
    reason = "iteration_limit"
    last_diagnostics = trajectory["states"][-1]["diagnostics"]
    closure_lambda = last_diagnostics.get("closure_lambda") or 0.0
    closure_rho = last_diagnostics.get("closure_rho") or 0.0
    previous_mesh_weight = STAGES[start - 1][1] if start > 0 else STAGES[start][1]
    for name, mesh_weight in STAGES[start:]:
        if name == "local":
            closure_lambda, closure_rho = 0.0, 0.0
        full_stage = (name, mesh_weight, closure_lambda, closure_rho)
        try:
            energy, gradient, diagnostic, _, _ = problem.evaluate(variables, full_stage)
        except ValidationError as exc:
            reason = f"inadmissible_checkpoint: {exc}"
            break
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_start", "stage": name,
                                       "stage_iteration": 0,
                                       **_trace_metrics(problem, variables, gradient,
                                                        energy, diagnostic)})
        if name == "closure":
            variables, energy, gradient, diagnostic, reason, closure_lambda, closure_rho = (
                _advance_closure_stage(problem, variables, name, mesh_weight,
                                       max_iterations_per_stage, trace_path, iteration_observer))
        else:
            start_params = (previous_mesh_weight, closure_lambda, closure_rho)
            target_params = (mesh_weight, closure_lambda, closure_rho)
            variables, energy, gradient, diagnostic, reason = _advance_stage(
                problem, variables, name, start_params, target_params,
                max_iterations_per_stage, trace_path, iteration_observer)
        previous_mesh_weight = mesh_weight
        try:
            diagnostic = _checkpoint(directory, trajectory, problem, variables,
                                     (name, mesh_weight, closure_lambda, closure_rho))
        except ValidationError as exc:
            reason = f"checkpoint_validation_failed: {exc}"
            break
        if progress is not None:
            progress(name, diagnostic, trajectory["states"][-1]["energy"])
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_end", "stage": name,
                                       "state_id": trajectory["states"][-1]["state_id"]})
        if name == "mesh_relax" and _success(config, diagnostic):
            reason = "all_tolerances_satisfied"
            break
    trajectory["status"] = "converged" if reason == "all_tolerances_satisfied" else "failed"
    if trajectory["states"][-1]["stage"] == "mesh_relax":
        final_stage = (STAGES[-1][0], STAGES[-1][1], closure_lambda, closure_rho)
        _, gradient, _, _, _ = problem.evaluate(variables, final_stage)
        trajectory["kkt"] = _kkt_diagnostics(problem, variables, gradient,
                                              trajectory["states"][-1]["diagnostics"])
    else:
        trajectory["kkt"] = {"status": "not_evaluated", "force_max": None,
                             "director_torque_max": None}
    if trajectory["status"] == "failed":
        unmet = _unmet_tolerances(config, trajectory["states"][-1]["diagnostics"])
        if unmet:
            reason += "; unmet: " + ", ".join(unmet)
    trajectory["stop_reason"] = reason
    write_json(directory / "trajectory.json", trajectory)
    if trace_path is not None:
        _append_trace(trace_path, {"event": "run_end", "strict_status": trajectory["status"],
                                   "kkt_status": trajectory["kkt"]["status"],
                                   "reason": reason})
    return trajectory


def reset_run(directory: Path) -> None:
    """Discard stage checkpoints and the optimizer trace, keeping the initial state."""
    directory = Path(directory).resolve()
    trajectory = read_json(directory / "trajectory.json")
    validate_schema(trajectory, "trajectory")
    initial = trajectory["states"][0]
    for entry in trajectory["states"][1:]:
        (directory / entry["state_file"]).unlink(missing_ok=True)
    (directory / "optimizer_trace.jsonl").unlink(missing_ok=True)
    trajectory["states"] = [initial]
    trajectory["status"] = "initialized"
    trajectory["stop_reason"] = None
    trajectory.pop("kkt", None)
    write_json(directory / "trajectory.json", trajectory)


def solve(directory: Path, max_iterations_per_stage: int = 100, resume: bool = False,
          progress=None, trace_iterations: bool = False, iteration_observer=None):
    """Run optimization and mark a user interruption for a later resume."""
    try:
        return _solve(directory, max_iterations_per_stage, resume, progress,
                      trace_iterations, iteration_observer)
    except KeyboardInterrupt:
        directory = Path(directory).resolve()
        trajectory = read_json(directory / "trajectory.json")
        trajectory["status"] = "interrupted"
        trajectory["stop_reason"] = "keyboard_interrupt; resume from last stage checkpoint"
        write_json(directory / "trajectory.json", trajectory)
        return trajectory
