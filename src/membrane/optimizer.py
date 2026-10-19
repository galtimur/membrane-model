"""Constrained director normalization, admissible line search and L-BFGS."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

from .closure import Closure
from .constraints import certificate, wedge_polynomials
from .formats import ValidationError, read_json, relative_path, validate_schema, write_json
from .functional import (energy_and_gradient, terminal_ratio_gradient, _geometry,
                         mesh_regularization_reference)
from .geometry import compute_fields
from .validation import validate_config, validate_pressure_closure, validate_state


STAGES = (("local", 0.0, 2.0, 1.0),
          ("alpha_closure", 0.2, 2.0, 1.0),
          ("closure_soft", 0.2, 2.0, 1.0),
          ("closure_mid", 0.5, 1.5, 0.75),
          ("closure_target", 1.0, 1.0, 0.5),
          ("mesh_relax", 1.0, 1.0, 0.1))
MAX_FORCE_GROWTH_FACTOR = 4.0
MAX_FORCE_GROWTH_ABSOLUTE = 5.0  # kT/nm; numerical line-search safeguard
MAX_STAGE_BISECTIONS = 5  # cap on continuation-parameter halvings within one named stage
# Per-vertex line-search step cap, as a fraction of the vertex's local edge
# length, to make surface self-tunnelling in one step implausible cheaply.
CFL_STEP_FRACTION = 0.1
# Stages that freeze X and n and relax the tail closure through alpha alone.
ALPHA_ONLY_STAGES = ("alpha_closure",)


class ReducedProblem:
    def __init__(self, config, mesh, reference, initial, pressure_closure=None):
        self.config, self.mesh, self.reference = config, mesh, reference
        self.ids = {name: i for i, name in enumerate(mesh["vertices"])}
        self.faces = np.asarray([[self.ids[name] for name in tri["vertex_ids"]]
                                 for tri in mesh["triangles"]], dtype=int)
        self.pressure_value = config["loads"]["pressure"]["value"]
        self.cap_extra_X = np.zeros((0, 3))
        self.cap_faces = np.zeros((0, 3), dtype=int)
        if pressure_closure is not None:
            extra_ids = {v["id"]: len(mesh["vertices"]) + i
                        for i, v in enumerate(pressure_closure["extra_vertices"])}
            self.cap_extra_X = np.asarray([v["X"] for v in pressure_closure["extra_vertices"]], float)
            combined_ids = {**self.ids, **extra_ids}
            self.cap_faces = np.asarray([[combined_ids[name] for name in tri["vertex_ids"]]
                                         for tri in pressure_closure["triangles"]], dtype=int)
        incident = [[] for _ in mesh["vertices"]]
        for t, face in enumerate(self.faces):
            for vertex in face:
                incident[vertex].append(t)
        self.terminal_stencils = [np.unique(np.concatenate(
            [incident[vertex] for vertex in face])) for face in self.faces]
        self.X0 = np.asarray([v["X"] for v in initial["vertices"]], float)
        self.n0 = np.asarray([v["n"] for v in initial["vertices"]], float)
        self.h0 = config["material"]["h0"]
        self.mesh_reference = mesh_regularization_reference(self.faces, self.X0)
        q_by_id = {item["triangle_id"]: item["values"] for item in reference["q_ref"]}
        self.q_ref = np.asarray([q_by_id[t["id"]] for t in mesh["triangles"]], float)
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
        # Area strains are packed as the thickness shift h0*alpha (nm), so
        # their reduced gradient is a nodal force in kT/nm like dF/dX.
        self.na = self.nx + self.nc + 3 * int(np.sum(self.free_n))
        self.closure = Closure(self.faces, self.X0, config["numerics"]["ell_excl"])
        # The discretized throat is already pinched close to self-contact at
        # any admissible reference state (by design: that is what "closure"
        # means), so `intersection_depth` is nonzero even there. The hard
        # gate below (see `_self_intersecting`) tracks growth past this
        # baseline rather than an absolute "pairs == 0" bound.
        alpha0 = np.asarray([v["alpha"] for v in initial["vertices"]], float)
        fields0 = _geometry(self.X0, self.n0, alpha0, self.faces, self.h0)
        _, self.baseline_intersection_depth = self.closure.intersection_depth(fields0["Y"])
        # Per-vertex local edge-length scale for the CFL-style step cap: the
        # shortest incident edge at the reference mesh, below which a single
        # line-search step is cheaply implausible without a BVH query.
        edges = np.concatenate([self.faces[:, (a, b)] for a, b in ((0, 1), (1, 2), (2, 0))])
        edges = np.sort(edges, axis=1)
        lengths = np.linalg.norm(self.X0[edges[:, 0]] - self.X0[edges[:, 1]], axis=1)
        self.vertex_scale = np.full(len(self.X0), np.inf)
        np.minimum.at(self.vertex_scale, edges[:, 0], lengths)
        np.minimum.at(self.vertex_scale, edges[:, 1], lengths)
        # Mask of variables moved by the current stage; None frees all of them.
        self.variable_mask = None

    def stage_mask(self, stage, size):
        if stage[0] not in ALPHA_ONLY_STAGES:
            return None
        mask = np.zeros(size)
        mask[self.na:] = 1
        return mask

    def pack(self, X, n, alpha):
        angles = np.zeros(self.nc)
        if self.nc:
            displacement = X[self.cyl_ids] - self.cyl_center - self.cyl_axial[:, None] * self.cyl_axis
            angles = np.arctan2(np.sum(displacement * self.cyl_e2, axis=1),
                                np.sum(displacement * self.cyl_e1, axis=1))
        return np.concatenate((X[self.free_x], angles, n[self.free_n].ravel(),
                               self.h0 * np.asarray(alpha, float)))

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
        alpha = variables[self.na:] / self.h0
        if np.any(alpha <= -1):
            raise ValidationError("Trial area strain alpha must exceed -1")
        return X, n, alpha, tangent, norms

    def reduce_gradient(self, variables, gx, gn, galpha):
        _, n, _, tangent, norms = self.unpack(variables)
        torque = gn - np.sum(gn * n, axis=1)[:, None] * n
        grad_n = torque[self.free_n] / norms[:, None]
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        return np.concatenate((gx[self.free_x], grad_c, grad_n.ravel(), galpha / self.h0))

    def stretch_residual(self, galpha, fields):
        """Estimated nodal area-strain error |dF/dalpha_i| / (K_a M_i)."""
        M = fields["W"] / 3
        return float(np.max(np.abs(galpha) / (self.config["material"]["K_a"] * M)))

    def evaluate(self, variables, stage):
        X, n, alpha, tangent, norms = self.unpack(variables)
        name, closure_factor, delta_factor, mesh_weight = stage
        cfg = self.config
        energy, gx, gn, galpha, fields = energy_and_gradient(
            cfg, self.mesh, X, n, alpha, self.X0, self.reference["A_flat"],
            self.closure, cfg["numerics"]["k_c"] * closure_factor,
            cfg["numerics"]["delta"] * delta_factor,
            mesh_weight * cfg["numerics"].get("mesh_regularization_scale", 1.0),
            self.mesh_reference, self.pressure_value * closure_factor,
            self.cap_extra_X, self.cap_faces)
        hmin = cfg["numerics"]["h_min"]
        if np.any(fields["h"] <= hmin):
            raise ValidationError("Trial thickness violates h_min")
        _, wedge, terminal = certificate(X, fields["Y"], self.faces, self.q_ref,
                                          cfg["numerics"]["epsilon_q"],
                                          [t["id"] for t in self.mesh["triangles"]])
        x = X[self.faces]
        length2 = np.sum((x - np.roll(x, -1, axis=1))**2, axis=2)
        quality = np.minimum(4 * np.sqrt(3) * fields["A"] / np.sum(length2, axis=1), 1)
        if np.min(quality) < cfg["tolerances"]["min_triangle_quality"]:
            raise ValidationError("Trial mesh quality below threshold")
        torque = gn - np.sum(gn * n, axis=1)[:, None] * n
        grad_n = torque[self.free_n] / norms[:, None]
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        reduced = np.concatenate((gx[self.free_x], grad_c, grad_n.ravel(), galpha / self.h0))
        reduced_x = np.where(self.free_x, gx, 0)
        force = np.linalg.norm(reduced_x, axis=1)
        if self.nc:
            force[self.cyl_ids] = np.abs(grad_c) / self.cyl_radius
        diagnostics = {
            "force_max": float(np.max(force)),
            "director_torque_max": float(np.max(np.linalg.norm(torque[self.free_n], axis=1), initial=0)),
            "stretch_residual_max": self.stretch_residual(galpha, fields),
            "director_unit_max": float(np.max(np.abs(np.linalg.norm(n, axis=1) - 1))),
            "boundary_position_max": 0.0, "boundary_director_angle_max": 0.0,
            "boundary_radius_max": 0.0,
            "closure_gap_max": (None if cfg["numerics"]["k_c"] == 0 or closure_factor == 0
                               else float(np.max(np.maximum(fields["gaps"] - cfg["numerics"]["delta"] * delta_factor, 0)))),
            "thickness_margin_min": float(np.min(fields["h"]) - hmin),
            "wedge_min_ratio": float(np.min(wedge)),
            "terminal_ratio_margin_min": float(np.min(terminal) - cfg["numerics"]["epsilon_q"]),
            "triangle_quality_min": float(np.min(quality)),
            "self_intersections": None,
            "intersection_depth_max": None,
        }
        return energy, reduced, diagnostics, X, n, alpha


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


def _terminal_ratio_state(problem, variables):
    X, n, alpha, _, _ = problem.unpack(variables)
    fields = _geometry(X, n, alpha, problem.faces, problem.config["material"]["h0"])
    a, b, c = wedge_polynomials(X, fields["Y"], problem.faces)
    ratio = (a + b + c) / problem.q_ref
    return X, n, alpha, fields, ratio


def _terminal_normals_for_indices(problem, variables, X, n, alpha, fields, ratio, indices):
    normals, margins = [], []
    kept = []
    epsilon = problem.config["numerics"]["epsilon_q"]
    for t, i in indices:
        gx, gn, galpha = terminal_ratio_gradient(
            problem.config, problem.faces, X, n, alpha, problem.q_ref[t, i], int(t), int(i),
            geometry=fields, incident_faces=problem.terminal_stencils[t])
        reduced = problem.reduce_gradient(variables, gx, gn, galpha)
        if problem.variable_mask is not None:
            reduced = reduced * problem.variable_mask
        if np.dot(reduced, reduced) > 1e-20:
            normals.append(reduced)
            margins.append(float(ratio[t, i] - epsilon))
            kept.append((int(t), int(i)))
    return normals, margins, kept


def _active_normals(problem, variables, limit=None, margin_window=1e-5):
    """Linearizations of terminal-ratio constraints near their bound."""
    X, n, alpha, fields, ratio = _terminal_ratio_state(problem, variables)
    epsilon = problem.config["numerics"]["epsilon_q"]
    candidates = np.argwhere(ratio <= epsilon + margin_window)
    total = len(candidates)
    if limit is None and total > 512:
        return [], [], total
    if limit is not None and len(candidates) > limit:
        candidates = candidates[np.argsort(ratio[candidates[:, 0], candidates[:, 1]])[:limit]]
    normals, margins, _ = _terminal_normals_for_indices(
        problem, variables, X, n, alpha, fields, ratio, candidates)
    return normals, margins, total


@njit(cache=True)
def _dual_multipliers(gram, rhs, max_sweeps=2000):
    """Coordinate solution of the nonnegative dual projection problem."""
    multipliers = np.zeros(len(rhs))
    response = np.zeros(len(rhs))
    for _ in range(max_sweeps):
        largest_change = 0.0
        for i in range(len(rhs)):
            updated = max(0.0, multipliers[i] + (rhs[i] - response[i]) / gram[i, i])
            change = updated - multipliers[i]
            if abs(change) > 0:
                multipliers[i] = updated
                response += change * gram[:, i]
                largest_change = max(largest_change, abs(change))
        if largest_change < 1e-10:
            break
    return multipliers


def _normal_matrix(normals, gradient):
    matrix = np.asarray(normals)
    columns = np.flatnonzero(np.any(matrix, axis=0))
    compact = matrix[:, columns]
    return matrix, compact @ compact.T, compact @ gradient[columns]


def _active_directions(problem, variables, gradient, history, margin_window=1e-5):
    """Solve the active QP in the L-BFGS metric, with a steepest fallback."""
    normals, _, count = _active_normals(problem, variables, limit=128,
                                        margin_window=margin_window)
    if not normals or count > 128:
        return []
    matrix, gram, rhs = _normal_matrix(normals, gradient)
    if count > 64:
        # Highly redundant near-active sets make the inverse-metric dual
        # inaccurate. Retain the established inward Euclidean projection.
        for inward in (1e-5 * np.linalg.norm(gradient), 0.0):
            targets = inward * np.sqrt(np.diag(gram))
            direction = -gradient + matrix.T @ _dual_multipliers(gram, rhs + targets)
            if np.dot(gradient, direction) < -1e-14:
                return [(direction, "active_steepest")]
        return []
    return _cone_directions(gradient, history, matrix, gram, rhs)


def _adaptive_active_directions(problem, variables, gradient, history,
                                margin_window=1e-5, max_updates=6,
                                max_constraints=128):
    """Grow the SQP working set with constraints violated by full trial steps."""
    X, n, alpha, fields, ratio = _terminal_ratio_state(problem, variables)
    epsilon = problem.config["numerics"]["epsilon_q"]
    margins = ratio - epsilon
    active = {tuple(map(int, index)) for index in
              np.argwhere(margins <= margin_window)}
    if not active:
        return []
    candidates = []
    for _ in range(max_updates):
        ordered = sorted(active, key=lambda index: margins[index])[:max_constraints]
        normals, local_margins, kept = _terminal_normals_for_indices(
            problem, variables, X, n, alpha, fields, ratio, ordered)
        if not normals:
            return []
        matrix, gram, rhs = _normal_matrix(normals, gradient)
        candidates = _cone_directions(
            gradient, history, matrix, gram, rhs,
            lower_bounds=1e-8 - np.asarray(local_margins),
            max_direction_norm=1.0)
        if not candidates:
            return []
        threatened = set()
        predicted = {}
        for direction, _ in candidates:
            try:
                _, _, _, _, trial_ratio = _terminal_ratio_state(
                    problem, variables + direction)
            except ValidationError:
                continue
            violated = np.argwhere(trial_ratio < epsilon + 1e-10)
            for index in violated:
                key = tuple(map(int, index))
                if key not in active:
                    threatened.add(key)
                    predicted[key] = min(predicted.get(key, float("inf")),
                                         float(trial_ratio[key]))
        if not threatened:
            return [(direction, f"adaptive_{label}")
                    for direction, label in candidates]
        slots = max(0, max_constraints - len(ordered))
        if slots == 0:
            break
        active.update(sorted(threatened,
                             key=lambda index: predicted[index])[:slots])
    return [(direction, f"adaptive_{label}")
            for direction, label in candidates]


def _legacy_active_direction(problem, variables, gradient):
    """Established Euclidean inward projection for default continuation."""
    normals, _, _ = _active_normals(problem, variables, limit=512)
    if not normals:
        return None
    matrix, gram, rhs = _normal_matrix(normals, gradient)
    for inward in (1e-5 * np.linalg.norm(gradient), 0.0):
        targets = inward * np.sqrt(np.diag(gram))
        direction = -gradient + matrix.T @ _dual_multipliers(gram, rhs + targets)
        if np.dot(gradient, direction) < -1e-14:
            return direction
    return None


def _cone_directions(gradient, history, matrix, gram, rhs, lower_bounds=None,
                    max_direction_norm=0.2):
    """Project inverse-Hessian steps into linearized constraint half-spaces."""
    hinv_grad = _lbfgs_apply(gradient, history)
    hinv_normals = np.asarray([_lbfgs_apply(row, history) for row in matrix])
    metric_gram = matrix @ hinv_normals.T
    metric_gram = (metric_gram + metric_gram.T) / 2
    metric_rhs = matrix @ hinv_grad
    scale = np.linalg.norm(gradient)
    lower_bounds = (np.zeros(len(rhs)) if lower_bounds is None
                    else np.asarray(lower_bounds, dtype=float))
    candidates = []
    for label, base, responses, local_gram, local_rhs in (
            ("active_sqp", -hinv_grad, hinv_normals, metric_gram, metric_rhs),
            ("active_steepest", -gradient, matrix, gram, rhs)):
        for inward in (1e-5 * scale, 0.0):
            targets = lower_bounds + inward * np.sqrt(np.diag(gram))
            multipliers = _dual_multipliers(local_gram, local_rhs + targets)
            direction = base + responses.T @ multipliers
            slope = float(np.dot(gradient, direction))
            violation = targets - matrix @ direction
            if (slope < -1e-14 and
                    np.max(violation, initial=0) <= 1e-8 * max(1.0, np.linalg.norm(base))):
                size = np.linalg.norm(direction)
                if max_direction_norm is not None and size > max_direction_norm:
                    direction *= max_direction_norm / size
                    violation = targets - matrix @ direction
                    if np.max(violation, initial=0) > 1e-8 * max(1.0, np.linalg.norm(base)):
                        continue
                if not any(np.dot(direction, prior) >=
                           (1 - 1e-7) * np.linalg.norm(direction) * np.linalg.norm(prior)
                           for prior, _ in candidates):
                    candidates.append((direction, label))
                break
    return candidates


def _kkt_diagnostics(problem, variables, gradient, diagnostic):
    """Approximate nonnegative multipliers and projected force/torque norms."""
    # Stationarity is always judged over all variables, even inside a
    # stage that moves only some of them.
    mask, problem.variable_mask = problem.variable_mask, None
    try:
        return _kkt_unmasked(problem, variables, gradient, diagnostic)
    finally:
        problem.variable_mask = mask


def _kkt_unmasked(problem, variables, gradient, diagnostic):
    normals, margins, count = _active_normals(problem, variables)
    if count > 512:
        return {"status": "not_evaluated", "force_max": None,
                "director_torque_max": None, "stretch_residual_max": None,
                "active_terminal_constraints": count,
                "complementarity_max": None}
    if normals:
        matrix, gram, rhs = _normal_matrix(normals, gradient)
        multipliers = _dual_multipliers(gram, rhs)
        residual = gradient - matrix.T @ multipliers
        complementarity = float(np.max(np.abs(multipliers * np.asarray(margins)), initial=0))
    else:
        residual = gradient.copy()
        complementarity = 0.0
    force = np.zeros_like(problem.X0)
    force[problem.free_x] = residual[:problem.nx]
    force_norm = np.linalg.norm(force, axis=1)
    if problem.nc:
        force_norm[problem.cyl_ids] = (np.abs(residual[problem.nx:problem.nx + problem.nc])
                                       / problem.cyl_radius)
    X, n, alpha, _, director_norms = problem.unpack(variables)
    torque = residual[problem.nx + problem.nc:problem.na].reshape((-1, 3)) * director_norms[:, None]
    force_max = float(np.max(force_norm, initial=0))
    torque_max = float(np.max(np.linalg.norm(torque, axis=1), initial=0))
    fields = _geometry(X, n, alpha, problem.faces, problem.h0)
    stretch_max = problem.stretch_residual(problem.h0 * residual[problem.na:], fields)
    t = problem.config["tolerances"]
    adjusted = dict(diagnostic, force_max=force_max, director_torque_max=torque_max,
                    stretch_residual_max=stretch_max)
    primal = _success(problem.config, adjusted)
    status = "converged" if (primal and complementarity <= 1e-6) else "failed"
    return {"status": status, "force_max": force_max,
            "director_torque_max": torque_max,
            "stretch_residual_max": stretch_max,
            "active_terminal_constraints": count,
            "complementarity_max": complementarity}


def _success(config, diagnostic):
    t = config["tolerances"]
    checks = (("force_max", "force"), ("director_torque_max", "director_torque"),
              ("stretch_residual_max", "stretch_residual"),
              ("director_unit_max", "director_unit"), ("boundary_position_max", "boundary_position"),
              ("boundary_director_angle_max", "boundary_director_angle"),
              ("boundary_radius_max", "boundary_radius"))
    # closure_gap_max is None whenever the attraction mechanism isn't the
    # active closure driver (k_c == 0, or mid-stage with closure_factor == 0),
    # in which case this tolerance doesn't apply.
    closure_gap = diagnostic["closure_gap_max"]
    return (all(diagnostic[a] is not None and diagnostic[a] <= t[b] for a, b in checks)
            and (closure_gap is None or closure_gap <= t["closure_gap"])
            and diagnostic["thickness_margin_min"] >= t["thickness_margin"]
            and diagnostic["wedge_min_ratio"] >= t["wedge_min_ratio"]
            and diagnostic["terminal_ratio_margin_min"] >= t["terminal_ratio_margin"]
            and diagnostic["triangle_quality_min"] >= t["min_triangle_quality"])


def _unmet_tolerances(config, diagnostic):
    t = config["tolerances"]
    result = []
    for metric, tolerance in (("force_max", "force"), ("director_torque_max", "director_torque"),
                              ("stretch_residual_max", "stretch_residual"),
                              ("closure_gap_max", "closure_gap")):
        value = diagnostic.get(metric)
        if value is not None and value > t[tolerance]:
            result.append(f"{metric}={value:.4g}>{t[tolerance]:.4g}")
    for metric, tolerance in (("thickness_margin_min", "thickness_margin"),
                              ("wedge_min_ratio", "wedge_min_ratio"),
                              ("terminal_ratio_margin_min", "terminal_ratio_margin"),
                              ("triangle_quality_min", "min_triangle_quality")):
        value = diagnostic.get(metric)
        if value is not None and value < t[tolerance]:
            result.append(f"{metric}={value:.4g}<{t[tolerance]:.4g}")
    return result


def _append_trace(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _trace_metrics(problem, variables, gradient, energy, diagnostic):
    kkt = _kkt_diagnostics(problem, variables, gradient, diagnostic)
    return {"energy_total": energy["total"],
            "energy_physical": (energy["membrane_excess"] + energy["stretch"]
                                + energy["tension"] + energy["boundary"]
                                + energy["external"]),
            "force_max": diagnostic["force_max"],
            "director_torque_max": diagnostic["director_torque_max"],
            "stretch_residual_max": diagnostic["stretch_residual_max"],
            "closure_gap_max": diagnostic["closure_gap_max"],
            "terminal_ratio_margin_min": diagnostic["terminal_ratio_margin_min"],
            "active_terminal_constraints": kkt["active_terminal_constraints"],
            "kkt_status": kkt["status"],
            "kkt_force_max": kkt["force_max"],
            "kkt_director_torque_max": kkt["director_torque_max"],
            "kkt_stretch_residual_max": kkt["stretch_residual_max"],
            "kkt_complementarity_max": kkt["complementarity_max"]}


def _equilibrium_score(problem, candidate):
    """Worst normalized KKT residual for an admissible trial state."""
    _, trial, _, _, diagnostic, _, _, full_gradient = candidate
    kkt = _kkt_diagnostics(problem, trial, full_gradient, diagnostic)
    force = kkt["force_max"]
    torque = kkt["director_torque_max"]
    stretch = kkt["stretch_residual_max"]
    if force is None or torque is None or stretch is None:
        force = diagnostic["force_max"]
        torque = diagnostic["director_torque_max"]
        stretch = diagnostic["stretch_residual_max"]
    tolerances = problem.config["tolerances"]
    return max(force / tolerances["force"],
               torque / tolerances["director_torque"],
               stretch / tolerances["stretch_residual"])


def _choose_candidate(problem, candidates, step_selection, energy_window):
    """Choose a lower-residual step within an allowed objective difference."""
    energy_best = min(candidate[0] for candidate in candidates)
    if step_selection == "energy" or len(candidates) == 1:
        return min(candidates, key=lambda candidate: candidate[0]), energy_best
    eligible = [candidate for candidate in candidates
                if candidate[0] <= energy_best + energy_window + 1e-12]
    return min(eligible, key=lambda candidate: (
        _equilibrium_score(problem, candidate), candidate[0])), energy_best


def _checkpoint(directory, trajectory, problem, variables, stage):
    energy, _, diagnostic, X, n, alpha = problem.evaluate(variables, stage)
    state_id = f"step{len(trajectory['states']):06d}"
    bare = {"format": "membrane.state", "version": 2, "mesh_id": problem.mesh["mesh_id"],
            "state_id": state_id,
            "vertices": [{"id": name, "X": X[i].tolist(), "n": n[i].tolist(),
                          "alpha": float(alpha[i])}
                         for i, name in enumerate(problem.mesh["vertices"])]}
    state, arrays, _ = validate_state(problem.config, problem.mesh, bare,
                                 problem.reference,
                                 {name: problem.X0[i] for name, i in problem.ids.items()})
    attraction_active = problem.config["numerics"]["k_c"] > 0 and stage[1] > 0
    if attraction_active:
        dense = problem.closure.gap_diagnostics(
            arrays["Y"], arrays["area"], problem.config["numerics"]["delta"] * stage[2])
        diagnostic["closure_gap_quantiles"] = dense["gap_quantiles"]
        diagnostic["closure_far_fraction"] = dense["far_fraction"]
    else:
        diagnostic["closure_gap_quantiles"] = None
        diagnostic["closure_far_fraction"] = None
    pairs, depth = problem.closure.intersection_depth(arrays["Y"])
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
                    max_iterations_per_stage, trace_path, active_method, active_window,
                    step_selection, energy_window, iteration_observer):
    """Run the L-BFGS/Armijo loop at one fixed continuation-parameter point (`stage`).

    Returns the updated (variables, energy, gradient, diagnostic), the number of
    accepted iterations, and the stop reason.
    """
    mask = problem.stage_mask(stage, len(variables))
    problem.variable_mask = mask
    try:
        return _run_masked(problem, variables, energy, gradient, diagnostic, history, stage,
                           max_iterations_per_stage, trace_path, active_method, active_window,
                           step_selection, energy_window, iteration_observer, mask)
    finally:
        problem.variable_mask = None


def _run_masked(problem, variables, energy, gradient, diagnostic, history, stage,
                max_iterations_per_stage, trace_path, active_method, active_window,
                step_selection, energy_window, iteration_observer, mask):
    """L-BFGS/Armijo loop over the variables selected by `mask` (all if None)."""
    restrict = (lambda g: g) if mask is None else (lambda g: g * mask)
    full_gradient, gradient = gradient, restrict(gradient)
    accepted_count = 0
    reason = "iteration_limit"
    for iteration in range(max_iterations_per_stage):
        if stage[0] == "mesh_relax" and _success(problem.config, diagnostic):
            reason = "all_tolerances_satisfied"
            break
        base_direction = _lbfgs_direction(gradient, history)
        base_type = "lbfgs"
        base_slope = float(np.dot(gradient, base_direction))
        if not np.isfinite(base_slope) or base_slope >= -1e-16:
            base_direction, base_slope = -gradient, -float(np.dot(gradient, gradient))
            base_type = "steepest"
            history.clear()
        if base_slope >= -1e-16:
            reason = "zero_search_direction_before_convergence"
            break
        near_active = diagnostic["terminal_ratio_margin_min"] <= 1e-5
        def candidate_directions():
            if active_method == "sqp":
                if near_active:
                    yield from _active_directions(problem, variables, gradient,
                                                  history, active_window)
                yield base_direction, base_type
            elif active_method == "adaptive":
                if near_active:
                    yield from _adaptive_active_directions(
                        problem, variables, gradient, history, active_window)
                yield base_direction, base_type
            else:
                if near_active:
                    projected = _legacy_active_direction(problem, variables, gradient)
                    if projected is not None:
                        yield projected, "active_projection"
                yield base_direction, base_type
                if not near_active:
                    projected = _legacy_active_direction(problem, variables, gradient)
                    if projected is not None:
                        yield projected, "active_projection"
        best = None
        accepted_trials = []
        rejection = "Armijo decrease not attained"
        evaluations = 0
        prev_X, _, _, _, _ = problem.unpack(variables)
        for direction, direction_type in candidate_directions():
            slope = float(np.dot(gradient, direction))
            if slope >= -1e-16:
                continue
            alpha = 1.0
            for _ in range(32):
                trial = variables + alpha * direction
                evaluations += 1
                try:
                    trial_X, _, _, _, _ = problem.unpack(trial)
                    step = np.linalg.norm(trial_X - prev_X, axis=1)
                    if np.any(step > CFL_STEP_FRACTION * problem.vertex_scale):
                        raise ValidationError("Trial step exceeds local CFL displacement cap")
                    trial_energy, trial_full_grad, trial_diag, _, _, _ = problem.evaluate(trial, stage)
                    trial_grad = restrict(trial_full_grad)
                    controlled_force = (stage[0] != "mesh_relax" or
                                        trial_diag["force_max"] <=
                                        max(MAX_FORCE_GROWTH_FACTOR * diagnostic["force_max"],
                                            diagnostic["force_max"] + MAX_FORCE_GROWTH_ABSOLUTE))
                    if (controlled_force and
                            trial_energy["total"] <= energy["total"] + 1e-4 * alpha * slope):
                        candidate = (trial_energy["total"], trial, trial_energy,
                                     trial_grad, trial_diag, alpha, direction_type,
                                     trial_full_grad)
                        accepted_trials.append(candidate)
                        if best is None or candidate[0] < best[0]:
                            best = candidate
                        break
                    if not controlled_force:
                        rejection = "force growth above numerical safeguard"
                except ValidationError as exc:
                    rejection = str(exc)
                alpha *= 0.5
            if (best is not None and active_method == "legacy" and
                    (step_selection == "energy" or stage[0] != "mesh_relax")):
                break
        if best is None:
            reason = f"line_search_failed at {stage[0]} iteration {iteration + 1}: {rejection}"
            if trace_path is not None:
                _append_trace(trace_path, {"event": "line_search_failed", "stage": stage[0],
                                           "stage_iteration": iteration + 1,
                                           "evaluations": evaluations, "reason": rejection})
            break
        if stage[0] == "mesh_relax":
            best, energy_best = _choose_candidate(
                problem, accepted_trials, step_selection, energy_window)
        else:
            energy_best = best[0]
        _, trial, trial_energy, trial_grad, trial_diag, alpha, direction_type, trial_full_grad = best
        if trace_path is not None:
            old_X, old_n, old_alpha, _, _ = problem.unpack(variables)
            new_X, new_n, new_alpha, _, _ = problem.unpack(trial)
            angle_cosine = np.clip(np.sum(old_n * new_n, axis=1), -1, 1)
            step_details = {
                "alpha": alpha, "direction_type": direction_type,
                "line_search_evaluations": evaluations,
                "reduced_step_norm": float(np.linalg.norm(trial - variables)),
                "max_position_step_nm": float(np.max(np.linalg.norm(new_X - old_X, axis=1))),
                "max_director_step_rad": float(np.max(np.arccos(angle_cosine))),
                "max_alpha_step": float(np.max(np.abs(new_alpha - old_alpha))),
                "energy_change": trial_energy["total"] - energy["total"],
                "candidate_count": len(accepted_trials),
                "energy_tradeoff": best[0] - energy_best,
                "step_selection": step_selection,
            }
        step = trial - variables
        y = trial_grad - gradient
        ys = float(np.dot(y, step))
        if direction_type in ("active_steepest", "active_projection",
                              "adaptive_active_steepest"):
            history.clear()
        if ys > 1e-12 * np.linalg.norm(y) * np.linalg.norm(step):
            history.append((step, y, 1 / ys))
            if len(history) > 10:
                history.pop(0)
        variables, energy, gradient, diagnostic = trial, trial_energy, trial_grad, trial_diag
        full_gradient = trial_full_grad
        accepted_count += 1
        if iteration_observer is not None:
            iteration_observer(stage[0], iteration + 1, variables, energy,
                               full_gradient, diagnostic, problem)
        if trace_path is not None:
            _append_trace(trace_path, {"event": "iteration", "stage": stage[0],
                                       "stage_iteration": iteration + 1,
                                       **step_details,
                                       **_trace_metrics(problem, variables, full_gradient,
                                                        energy, diagnostic)})
    return variables, energy, full_gradient, diagnostic, accepted_count, reason


def _self_intersecting(problem, variables):
    """True if transverse intersection depth has grown past the mesh's
    pre-existing baseline (see `ReducedProblem.baseline_intersection_depth`)
    by more than one contact-tolerance length `delta`."""
    X, n, alpha, _, _ = problem.unpack(variables)
    fields = _geometry(X, n, alpha, problem.faces, problem.h0)
    _, depth = problem.closure.intersection_depth(fields["Y"])
    margin = problem.config["numerics"]["delta"]
    return depth > problem.baseline_intersection_depth + margin


def _advance_stage(problem, variables, name, start_params, target_params,
                    max_iterations_per_stage, trace_path, active_method, active_window,
                    step_selection, energy_window, iteration_observer,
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
        energy, gradient, diagnostic, _, _, _ = problem.evaluate(variables, stage)
        trial_variables, trial_energy, trial_gradient, trial_diagnostic, accepted_count, trial_reason = (
            _run_at_params(problem, variables, energy, gradient, diagnostic, [], stage,
                          max_iterations_per_stage, trace_path, active_method, active_window,
                          step_selection, energy_window, iteration_observer))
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


def _solve(directory: Path, max_iterations_per_stage: int = 100, resume: bool = False,
           progress=None, trace_iterations: bool = False, iteration_observer=None,
           active_method: str = "legacy", active_window: float = 1e-5,
           step_selection: str = "energy", energy_window: float = 0.1):
    """Run the continuation stages and atomically checkpoint each stage."""
    directory = Path(directory).resolve()
    if max_iterations_per_stage < 1:
        raise ValidationError("max_iterations_per_stage must be positive")
    if active_method not in ("legacy", "sqp", "adaptive"):
        raise ValidationError("active_method must be legacy, sqp or adaptive")
    if not np.isfinite(active_window) or active_window <= 0:
        raise ValidationError("active_window must be positive and finite")
    if step_selection not in ("energy", "equilibrium"):
        raise ValidationError("step_selection must be energy or equilibrium")
    if not np.isfinite(energy_window) or energy_window < 0:
        raise ValidationError("energy_window must be nonnegative and finite")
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
        validate_pressure_closure(mesh, initial, config["material"]["h0"], pressure_closure)
    problem = ReducedProblem(config, mesh, reference, initial, pressure_closure)
    X = np.asarray([v["X"] for v in latest["vertices"]], float)
    n = np.asarray([v["n"] for v in latest["vertices"]], float)
    alpha = np.asarray([v["alpha"] for v in latest["vertices"]], float)
    variables = problem.pack(X, n, alpha)
    if trajectory["status"] == "converged":
        return trajectory
    trace_path = directory / "optimizer_trace.jsonl" if trace_iterations else None
    if trace_path is not None:
        _append_trace(trace_path, {"event": "run_start", "resume": resume,
                                   "from_state": trajectory["states"][-1]["state_id"],
                                   "active_method": active_method,
                                   "active_window": active_window,
                                   "step_selection": step_selection,
                                   "energy_window": energy_window,
                                   "max_iterations_per_stage": max_iterations_per_stage})
    previous = trajectory["states"][-1]["stage"]
    # An interruption is recorded after the last durable stage checkpoint.
    # Continue with the following stage, just as for a run left marked running.
    completed_stage = trajectory["status"] in ("running", "interrupted")
    start = 0 if previous == "initial" else min(
        next(i for i, s in enumerate(STAGES) if s[0] == previous) + completed_stage,
        len(STAGES) - 1)
    reason = "iteration_limit"
    previous_params = STAGES[start - 1][1:] if start > 0 else STAGES[start][1:]
    for stage in STAGES[start:]:
        try:
            energy, gradient, diagnostic, _, _, _ = problem.evaluate(variables, stage)
        except ValidationError as exc:
            reason = f"inadmissible_checkpoint: {exc}"
            break
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_start", "stage": stage[0],
                                       "stage_iteration": 0,
                                       **_trace_metrics(problem, variables, gradient,
                                                        energy, diagnostic)})
        variables, energy, gradient, diagnostic, reason = _advance_stage(
            problem, variables, stage[0], previous_params, stage[1:],
            max_iterations_per_stage, trace_path, active_method, active_window,
            step_selection, energy_window, iteration_observer)
        previous_params = stage[1:]
        try:
            diagnostic = _checkpoint(directory, trajectory, problem, variables, stage)
        except ValidationError as exc:
            reason = f"checkpoint_validation_failed: {exc}"
            break
        if progress is not None:
            progress(stage[0], diagnostic, trajectory["states"][-1]["energy"])
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_end", "stage": stage[0],
                                       "state_id": trajectory["states"][-1]["state_id"]})
        if stage[0] == "mesh_relax" and _success(config, diagnostic):
            reason = "all_tolerances_satisfied"
            break
    trajectory["status"] = "converged" if reason == "all_tolerances_satisfied" else "failed"
    if trajectory["states"][-1]["stage"] == "mesh_relax":
        _, gradient, _, _, _, _ = problem.evaluate(variables, STAGES[-1])
        trajectory["kkt"] = _kkt_diagnostics(problem, variables, gradient,
                                              trajectory["states"][-1]["diagnostics"])
    else:
        trajectory["kkt"] = {"status": "not_evaluated", "force_max": None,
                             "director_torque_max": None,
                             "stretch_residual_max": None,
                             "active_terminal_constraints": 0,
                             "complementarity_max": None}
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
          progress=None, trace_iterations: bool = False, active_method: str = "legacy",
          active_window: float = 1e-5, step_selection: str = "energy",
          energy_window: float = 0.1, iteration_observer=None):
    """Run optimization and mark a user interruption for a later resume."""
    try:
        return _solve(directory, max_iterations_per_stage, resume, progress,
                      trace_iterations, iteration_observer,
                      active_method=active_method,
                      active_window=active_window,
                      step_selection=step_selection,
                      energy_window=energy_window)
    except KeyboardInterrupt:
        directory = Path(directory).resolve()
        trajectory = read_json(directory / "trajectory.json")
        trajectory["status"] = "interrupted"
        trajectory["stop_reason"] = "keyboard_interrupt; resume from last stage checkpoint"
        write_json(directory / "trajectory.json", trajectory)
        return trajectory
