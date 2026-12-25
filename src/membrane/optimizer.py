"""Constrained director normalization, admissible line search and L-BFGS."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .closure import Closure
from .formats import ValidationError, read_json, relative_path, validate_schema, write_json
from .diagnostics import field_ranges, mid_tail_folds
from .curved_tails import prism_volume, tail_jacobian
from .functional import energy_and_gradient, _geometry, mesh_regularization_reference
from .geometry import (intersection_angle, intersection_frame, intersection_point, lipid_regions,
                       reference_face_areas)
from .midplane import Midplane
from .validation import validate_config, validate_midplane, validate_state


# (name, mesh-regularization weight, contact penalty key in numerics). Each
# stage is an augmented-Lagrangian outer loop on the tail-end contact.
STAGES = (("contact", 1.0, "contact_rho0"),
          ("tighten", 1.0, "contact_rho"),
          ("mesh_relax", 1.0, "contact_rho"))
MAX_FORCE_GROWTH_FACTOR = 4.0
MAX_FORCE_GROWTH_ABSOLUTE = 5.0  # kT/nm; numerical line-search safeguard
# Per-vertex line-search step cap, as a fraction of the vertex's local edge
# length, to make surface self-tunnelling in one step implausible cheaply.
CFL_STEP_FRACTION = 0.1
FREE_RT_MARGIN = 0.05  # nm; minimum R_t - r_p for free_tube_radius


class ReducedProblem:
    """Variables: free X, throat angles (cylindrical and cylinder-intersection
    throats), radial positions of radially sliding vertices, free directors,
    mid-surface heights w and the scaled logs of the reservoir lipid-number
    scales s (one per lipid region)."""

    def __init__(self, config, mesh, reference, initial, midplane):
        self.config, self.mesh, self.reference = config, mesh, reference
        self.ids = {name: i for i, name in enumerate(mesh["vertices"])}
        self.faces = np.asarray([[self.ids[name] for name in tri["vertex_ids"]]
                                 for tri in mesh["triangles"]], dtype=int)
        self.midplane = midplane
        self.nw = len(midplane.P0)
        self.X0 = np.asarray([v["X"] for v in initial["vertices"]], float)
        self.n0 = np.asarray([v["n"] for v in initial["vertices"]], float)
        self.h0 = config["material"]["h0"]
        self.mesh_reference = mesh_regularization_reference(self.faces, self.X0)
        self.groups = {g["id"]: g for g in mesh["groups"]}
        self.free_x = np.ones_like(self.X0, dtype=bool)
        self.fixed_n = np.zeros(len(self.X0), dtype=bool)
        self.fixed_n_values = self.n0.copy()
        cylindrical = {}
        sliding = {}
        saddle = {}
        self.free_rt, self.rt0, self.rt_min = False, 0.0, 0.0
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
            elif rule["type"] == "fix_cylinder_intersection":
                frame = intersection_frame(rule, self.X0[vertices])
                if rule.get("free_tube_radius"):
                    if self.free_rt:
                        raise ValidationError("free_tube_radius is supported for one throat only")
                    self.free_rt, self.rt0 = True, frame[4]
                    self.rt_min = frame[5] + FREE_RT_MARGIN
                for i in vertices:
                    saddle[i] = frame
            elif rule["type"] in ("radial_slide", "fix_director_radial"):
                center, axis = np.asarray(rule["center"]), np.asarray(rule["axis"])
                for i in vertices:
                    radial = self.X0[i] - center - np.dot(self.X0[i] - center, axis) * axis
                    radial /= np.linalg.norm(radial)
                    if rule["type"] == "radial_slide":
                        sliding[i] = radial
                    else:
                        # The vertex cannot leave its initial ray (validated),
                        # so the radial director is a constant vector.
                        self.fixed_n[i] = True
                        self.fixed_n_values[i] = radial if rule["orientation"] == "outward" else -radial
        self.sad_ids = np.asarray(sorted(saddle), dtype=int)
        self.sad_frame = [saddle[i] for i in self.sad_ids]
        self.ray_ids = np.asarray(sorted(sliding), dtype=int)
        self.ray_dir = np.asarray([sliding[i] for i in self.ray_ids]).reshape(-1, 3)
        self.ray_base = self.X0[self.ray_ids] - np.einsum("ij,ij->i", self.X0[self.ray_ids], self.ray_dir)[:, None] * self.ray_dir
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
        self.free_x[self.ray_ids] = False
        self.free_x[self.sad_ids] = False
        self.free_n = ~self.fixed_n
        self.nx = int(np.sum(self.free_x))
        self.nc = len(self.cyl_ids)
        self.nsd = len(self.sad_ids)
        self.nr = len(self.ray_ids)
        self.nrt = int(self.free_rt)
        self.nxc = self.nx + self.nc + self.nsd + self.nrt + self.nr
        self.na = self.nxc + 3 * int(np.sum(self.free_n))
        self.A0 = reference_face_areas(self.X0, self.faces, config["material"])
        self.component = lipid_regions(mesh, self.faces)
        self.ns = int(self.component.max()) + 1
        # Contact weights: lumped reference area per neutral vertex.
        self.contact_weight = np.zeros(len(self.X0))
        for k in range(3):
            np.add.at(self.contact_weight, self.faces[:, k], self.A0 / 3)
        self.contact_lambda = np.zeros(len(self.X0))
        # M nodes regularized by the bending term: those carrying less than
        # one monolayer's worth of tail ends; refreshed every outer iteration
        # (fixed within an inner solve, so the energy stays smooth).
        self.midplane_free = midplane.interior.copy()
        # d^2F/dlog(s)^2 ~ K_a * total area; scale log(s) to O(1) curvature
        # so the first (steepest-descent) step is not dominated by it.
        self.s_scale = np.sqrt(max(config["material"]["K_a"], 1e-12)
                               * np.bincount(self.component, weights=self.A0, minlength=self.ns))
        # "curved" (numerics.thickness_law): the tail ends Y are the unknowns
        # (P1 prism volume with multipliers mu, nu for the tail focus, and
        # tail-bend energy against the director, see curved_tails._curved_tails).
        # "linear" (default): h = h0 - h0 alpha + h0^2/2 J_n, no extra unknowns.
        law = config["numerics"].get("thickness_law", "linear")
        self.curved = law in ("curved", "prism")
        # "prism": curved tails with the director eliminated, n = (Y - X)/|Y - X|
        # (the chord of the tail); no tail-bend energy, no free-director unknowns.
        # A fixed-director vertex keeps Y on its ray, Y = X + ((Y - X).n) n.
        self.prism = law == "prism"
        if self.prism:
            self.free_n = np.zeros_like(self.free_n)
            self.na = self.nxc
        self.nh = 3 * len(self.X0) if self.curved else 0
        self.volume_face = config["numerics"].get("volume_constraint", "node") == "face"
        self.volume_mu = np.zeros(len(self.faces) if self.volume_face else len(self.X0))
        self.focus_nu = np.zeros(len(self.faces))
        self.j_min = config["numerics"].get("focus_min", 0.1)
        # Diagnostic zone around the throat (numerics.relax_zone [nm], relax_mode "closure": no contact Y in M there,
        # "volume": no per-face volume constraint there; face volume mode only): see tube_pore_closure_problem.md, D1/D2.
        self.contact_mask = np.ones(len(self.X0))
        self.soft_mask = np.zeros(len(self.X0))
        self.pool_idx = None
        self.volume_mask = np.ones(len(self.faces))
        zone = config["numerics"].get("relax_zone", 0.0)
        if zone > 0:
            throat = np.unique(np.concatenate([[self.ids[n] for n in self.groups[r["group"]].get("vertex_ids", [])]
                                               for r in config["boundary_conditions"]
                                               if r["type"] in ("fix_cylinder_intersection", "fix_cylindrical")]
                                              + [[]]).astype(int))
            if len(throat) == 0:
                raise ValidationError("relax_zone needs a throat group (fix_cylinder_intersection or fix_cylindrical)")
            d = np.min(np.linalg.norm(self.X0[:, None, :] - self.X0[throat][None, :, :], axis=2), axis=1)
            inside = d < zone
            modes = set(str(config["numerics"].get("relax_mode", "")).split("+"))
            zf = np.any(inside[self.faces], axis=1)
            if modes & {"closure", "soft"}:
                self.contact_mask = (~inside).astype(float)
            if "soft" in modes:
                # soft closure (variant B): in the zone Y-M is only a spring kc/2 W g^2, no multiplier
                self.soft_mask = inside.astype(float)
            if modes & {"volume", "pool"}:
                self.volume_mask = (~zf).astype(float)
            if "pool" in modes and self.volume_face:
                # pooled volume (zone Z): one constraint on the total volume of the zone faces
                self.pool_idx = np.flatnonzero(zf)
        self.closure = Closure(self.faces, self.X0, config["numerics"]["ell_excl"])
        # Self-intersection is checked on the neutral surface X, not on the
        # tail ends: in a closed pore the tail ends of the two monolayers
        # touch on M and the rim's tails converge to the hydrophobic edge, so
        # any terminal-surface overlap test fires exactly on the correct
        # state. A healthy rim keeps X smooth and free of self-crossings.
        _, self.baseline_intersection_depth = self.closure.intersection_depth(self.X0[self.faces])
        # Per-vertex local edge-length scale for the CFL-style step cap.
        edges = np.concatenate([self.faces[:, (a, b)] for a, b in ((0, 1), (1, 2), (2, 0))])
        edges = np.sort(edges, axis=1)
        lengths = np.linalg.norm(self.X0[edges[:, 0]] - self.X0[edges[:, 1]], axis=1)
        self.vertex_scale = np.full(len(self.X0), np.inf)
        np.minimum.at(self.vertex_scale, edges[:, 0], lengths)
        np.minimum.at(self.vertex_scale, edges[:, 1], lengths)

    def pack(self, X, n, w=None, lipid_scale=1.0, h=None):
        angles = np.zeros(self.nc)
        if self.nc:
            displacement = X[self.cyl_ids] - self.cyl_center - self.cyl_axial[:, None] * self.cyl_axis
            angles = np.arctan2(np.sum(displacement * self.cyl_e2, axis=1),
                                np.sum(displacement * self.cyl_e1, axis=1))
        saddle = np.asarray([intersection_angle(f, X[i]) for i, f in zip(self.sad_ids, self.sad_frame)])
        radii = np.einsum("ij,ij->i", X[self.ray_ids], self.ray_dir)
        w = np.zeros(self.nw) if w is None else np.asarray(w, float)
        s = np.atleast_1d(np.asarray(lipid_scale, float))
        s = np.full(self.ns, s[0]) if s.size == 1 else s
        if s.size != self.ns:
            raise ValidationError(f"lipid_scale has {s.size} entries for {self.ns} lipid regions")
        if self.curved and h is None:
            h = _geometry(X, n, self.faces, self.h0, s[self.component] * self.A0)["h"]
            h = X + h[:, None] * n
        h = np.zeros(0) if self.nh == 0 else np.asarray(h, float).ravel()
        rt = []
        if self.free_rt:  # R_t from the throat itself, so a resumed run restarts at the stored radius
            c, t = self.sad_frame[0][0], self.sad_frame[0][1]
            v = X[self.sad_ids] - c
            rt = [float(np.mean(np.linalg.norm(v - np.outer(v @ t, t), axis=1)))]
        return np.concatenate((X[self.free_x], angles, saddle, rt, radii, n[self.free_n].ravel(), w,
                               np.log(s) * self.s_scale, h))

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
        psi = variables[self.nx + self.nc:self.nx + self.nc + self.nsd]
        saddle_tangent = np.empty((self.nsd, 3))
        saddle_drt = np.zeros((self.nsd, 3))
        rt = float(variables[self.nx + self.nc + self.nsd]) if self.free_rt else None
        if self.free_rt and rt < self.rt_min:
            raise ValidationError("Trial tube radius at the throat approaches the pore radius")
        for k, (i, f) in enumerate(zip(self.sad_ids, self.sad_frame)):
            X[i], saddle_tangent[k], saddle_drt[k] = intersection_point(f, psi[k], rt)
        self.saddle_drt = saddle_drt
        tangent = (tangent, saddle_tangent)
        radii = variables[self.nx + self.nc + self.nsd + self.nrt:self.nxc]
        X[self.ray_ids] = self.ray_base + radii[:, None] * self.ray_dir
        raw = variables[self.nxc:self.na].reshape((-1, 3))
        norms = np.linalg.norm(raw, axis=1)
        if np.any(norms < 1e-10):
            raise ValidationError("Trial director has near-zero length")
        n = self.fixed_n_values.copy()
        n[self.free_n] = raw / norms[:, None]
        return X, n, tangent, norms

    def unpack_extra(self, variables):
        """Mid-surface heights w and the per-component lipid-number scales s."""
        start = self.na + self.nw
        return variables[self.na:start], np.exp(variables[start:start + self.ns] / self.s_scale)

    def unpack_h(self, variables):
        """Tail ends Y [N, 3] (curved tails), else None."""
        tail = variables[self.na + self.nw + self.ns:]
        return tail.reshape(-1, 3) if self.curved else None

    def tail_terms(self, variables, rho):
        if not self.curved:
            return None
        return dict(Y=self.unpack_h(variables), mu=self.volume_mu, nu=self.focus_nu,
                    rho=rho, j_min=self.j_min, weight=self.contact_weight,
                    k_b=0.0 if self.prism else
                    self.config["numerics"].get("tail_bend", self.config["material"]["k_t"]),
                    smooth=self.config["numerics"].get("tail_smoothing", 0.0),
                    tail_variance=self.config["numerics"].get("tail_variance", 0.0),
                    face_volume=self.config["numerics"].get("face_volume_stiffness", 0.0),
                    volume_mode="face" if self.volume_face else "node", volume_mask=self.volume_mask,
                    pool=self.pool_idx, cot=self.mesh_reference[0])

    @staticmethod
    def lipid_scale_value(s):
        """`lipid_scale` as stored: a number for one component, else a list."""
        return float(s[0]) if len(s) == 1 else [float(v) for v in s]

    def prism_tails(self, X, variables):
        """Prism law: tail ends Y' (fixed-director vertices projected on their ray),
        chord lengths and the director n = e. Returns Y', n, ell, and the projector data."""
        Y = self.unpack_h(variables).copy()
        P = self.fixed_n_values
        D = Y - X
        Dp = np.where(self.fixed_n[:, None], np.sum(D * P, axis=1)[:, None] * P, D)
        Y = X + Dp
        ell = np.linalg.norm(Dp, axis=1)
        if np.any(ell < 1e-10):
            raise ValidationError("Trial tail has near-zero length")
        return Y, Dp / ell[:, None], ell

    def evaluate(self, variables, stage):
        X, n, tangent, norms = self.unpack(variables)
        w, lipid_scale = self.unpack_extra(variables)
        if self.prism:
            Yp, n, ell = self.prism_tails(X, variables)
        _, mesh_weight, rho = stage
        cfg = self.config
        contact = dict(midplane=self.midplane, w=w, lam=self.contact_lambda, rho=rho,
                       weight=self.contact_weight * (self.contact_mask + self.soft_mask * (
                           cfg["numerics"].get("soft_contact_stiffness", 0.0) / rho)), m_stiffness=cfg["numerics"]["midplane_bending"],
                       m_mask=self.midplane_free)
        energy, gx, gn, fields = energy_and_gradient(
            cfg, self.mesh, X, n, self.A0, self.X0, self.reference["A_flat"],
            mesh_weight * cfg["numerics"].get("mesh_regularization_scale", 1.0),
            self.mesh_reference, lipid_scale[self.component], contact,
            self.tail_terms(variables, rho) if not self.prism else
            dict(self.tail_terms(variables, rho), Y=Yp))
        if self.prism:
            # n = (Y' - X)/ell: chain rule of the director gradient onto X and Y'.
            gD = (gn - np.sum(gn * n, axis=1)[:, None] * n) / ell[:, None]
            gx = gx - gD
            gY = fields["grad_Y"] + gD
            # fixed-director vertices: Y' = X + P (Y - X), P = n n^T
            pf = self.fixed_n[:, None]
            Pg = np.sum(gY * n, axis=1)[:, None] * n
            gx = gx + np.where(pf, gY - Pg, 0.0)
            fields["grad_Y"] = np.where(pf, Pg, gY)
            gn = np.zeros_like(gn)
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
        tangent, saddle_tangent = tangent
        grad_c = np.sum(gx[self.cyl_ids] * tangent, axis=1)
        grad_sd = np.sum(gx[self.sad_ids] * saddle_tangent, axis=1)
        grad_rt = [float(np.sum(gx[self.sad_ids] * self.saddle_drt))] if self.free_rt else []
        grad_r = np.einsum("ij,ij->i", gx[self.ray_ids], self.ray_dir)
        grad_s = np.bincount(self.component, weights=fields["dF_dlog_s_face"], minlength=self.ns)
        reduced = np.concatenate((gx[self.free_x], grad_c, grad_sd, grad_rt, grad_r, grad_n.ravel(), fields["grad_w"],
                                  grad_s / self.s_scale,
                                  fields.get("grad_Y", np.zeros((0, 3))).ravel() if self.curved else []))
        reduced_x = np.where(self.free_x, gx, 0)
        force = np.linalg.norm(reduced_x, axis=1)
        if self.nc:
            force[self.cyl_ids] = np.abs(grad_c) / self.cyl_radius
        force[self.ray_ids] = np.abs(grad_r)
        if self.nsd:
            force[self.sad_ids] = np.abs(grad_sd) / np.linalg.norm(saddle_tangent, axis=1)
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
            "contact_rho": rho,
            "contact_gap_max": float(np.max(np.abs(fields["gap"]) * self.contact_mask)),
            "lipid_scale": self.lipid_scale_value(lipid_scale),
        }
        if np.any(self.soft_mask):
            kc = self.config["numerics"].get("soft_contact_stiffness", 0.0)
            diagnostics["soft_contact_energy"] = float(kc / 2 * np.sum(self.soft_mask * self.contact_weight * fields["gap"]**2))
            diagnostics["soft_gap_max"] = float(np.max(np.abs(fields["gap"]) * self.soft_mask))
        if self.free_rt:
            diagnostics["throat_tube_radius"] = float(variables[self.nx + self.nc + self.nsd])
            diagnostics["throat_tube_radius_grad"] = float(reduced[self.nx + self.nc + self.nsd])
        if self.curved:
            diagnostics["volume_residual_max"] = float(np.max(np.abs(fields["volume_residual"])))
            diagnostics["tail_gradient_max"] = float(np.max(np.abs(np.linalg.norm(fields["grad_Y"], axis=1))))
            diagnostics["focus_min"] = float(np.min(fields["focus"]))
            # chequerboard check: the nodal volume constraint leaves per-face volumes free
            diagnostics["face_volume_dev_max"] = float(np.max(np.abs(fields["face_ratio"] - 1)))
        return energy, reduced, diagnostics, X, n

    def tail_ends(self, variables):
        if self.prism:
            X, _, _, _ = self.unpack(variables)
            return self.prism_tails(X, variables)[0]
        if self.curved:
            return self.unpack_h(variables)
        X, n, _, _ = self.unpack(variables)
        _, lipid_scale = self.unpack_extra(variables)
        h = _geometry(X, n, self.faces, self.h0, lipid_scale[self.component] * self.A0)["h"]
        return X + h[:, None] * n

    def volume_terms(self, variables):
        """Column-volume residuals c_i and focus factors j_i at `variables` (curved tails)."""
        X, _, _, _ = self.unpack(variables)
        Y = self.tail_ends(variables)
        _, lipid_scale = self.unpack_extra(variables)
        A0 = lipid_scale[self.component] * self.A0
        V = prism_volume(X[self.faces], Y[self.faces])[0]
        if self.volume_face:
            c = self.volume_mask * (V / (A0 * self.h0) - 1)
            if self.pool_idx is not None:
                N = (A0 * self.h0)[self.pool_idx]
                c[self.pool_idx[0]] = np.sum(V[self.pool_idx] - N) / np.sum(N)
            return c, tail_jacobian(X[self.faces], Y[self.faces])[0]
        Vn = np.zeros(len(X))
        for k in range(3):
            np.add.at(Vn, self.faces[:, k], (V - A0 * self.h0) / 3)
        return Vn / self.contact_weight, tail_jacobian(X[self.faces], Y[self.faces])[0]

    def gaps(self, variables):
        """Signed tail-end gaps g_i to the mid surface at `variables`."""
        w, _ = self.unpack_extra(variables)
        return self.midplane.gap_and_gradient(self.tail_ends(variables), w)[0] * self.contact_mask

    def update_midplane_free(self, variables):
        """Regularize the M nodes carrying < 1 monolayer of tail ends."""
        ratio = self.midplane.attachment(self.tail_ends(variables), self.contact_weight)
        self.midplane_free = ratio < 1.0


def _stationary(config, diagnostic):
    """Inner (fixed-multiplier) stationarity: force, director torque and, for
    an independent thickness or tail ends, dE/dh or dE/dY (force units)."""
    t = config["tolerances"]
    return (diagnostic["force_max"] <= t["force"]
            and diagnostic["director_torque_max"] <= t["director_torque"]
            and diagnostic.get("tail_gradient_max", 0.0) <= t["force"])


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


def _kkt_diagnostics(problem, variables, gradient, diagnostic):
    """Stationarity residuals, evaluated over all variables."""
    _, _, _, director_norms = problem.unpack(variables)
    force = np.zeros_like(problem.X0)
    force[problem.free_x] = gradient[:problem.nx]
    force_norm = np.linalg.norm(force, axis=1)
    if problem.nc:
        force_norm[problem.cyl_ids] = (np.abs(gradient[problem.nx:problem.nx + problem.nc])
                                       / problem.cyl_radius)
    if problem.nsd:
        _, _, (_, saddle_tangent), _ = problem.unpack(variables)
        start = problem.nx + problem.nc
        force_norm[problem.sad_ids] = (np.abs(gradient[start:start + problem.nsd])
                                       / np.linalg.norm(saddle_tangent, axis=1))
    force_norm[problem.ray_ids] = np.abs(gradient[problem.nx + problem.nc + problem.nsd + problem.nrt:problem.nxc])
    torque = gradient[problem.nxc:problem.na].reshape((-1, 3)) * director_norms[:, None]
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
    gap = diagnostic.get("contact_gap_max")
    if "volume_residual_max" in diagnostic and not _volume_ok(config, diagnostic):
        return False
    if diagnostic.get("tail_gradient_max", 0.0) > t["force"]:
        return False
    return (all(diagnostic[a] is not None and diagnostic[a] <= t[b] for a, b in checks)
            and diagnostic["thickness_margin_min"] >= t["thickness_margin"]
            and diagnostic["triangle_quality_min"] >= t["min_triangle_quality"]
            and gap is not None and gap <= t["contact_gap"])


def _volume_ok(config, diagnostic):
    t, j_min = config["tolerances"], config["numerics"].get("focus_min", 0.1)
    tol = t.get("volume_residual", 0.01)
    return diagnostic["volume_residual_max"] <= tol and diagnostic["focus_min"] >= j_min - tol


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
    gap = diagnostic.get("contact_gap_max")
    if gap is not None and gap > t["contact_gap"]:
        result.append(f"contact_gap_max={gap:.4g}>{t['contact_gap']:.4g}")
    if diagnostic.get("tail_gradient_max", 0.0) > t["force"]:
        result.append(f"tail_gradient_max={diagnostic['tail_gradient_max']:.4g}>{t['force']:.4g}")
    if "volume_residual_max" in diagnostic and not _volume_ok(config, diagnostic):
        result.append(f"volume_residual_max={diagnostic['volume_residual_max']:.4g}, "
                      f"focus_min={diagnostic['focus_min']:.4g}")
    return result


def _append_trace(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def physical_energy(energy):
    """Energy of the shape without the contact multiplier/penalty, the
    mid-surface and mesh regularizations."""
    # The tail-bend energy of curved tails is physical (a model term).
    return (energy["membrane_excess"] + energy["stretch"] + energy["tension"]
            + energy.get("tail_bend", 0.0))


def _trace_metrics(problem, variables, gradient, energy, diagnostic):
    kkt = _kkt_diagnostics(problem, variables, gradient, diagnostic)
    return {"energy_total": energy["total"],
            "energy_physical": physical_energy(energy),
            "force_max": diagnostic["force_max"],
            "director_torque_max": diagnostic["director_torque_max"],
            "contact_rho": diagnostic.get("contact_rho"),
            "contact_gap_max": diagnostic.get("contact_gap_max"),
            "lipid_scale": diagnostic.get("lipid_scale"),
            "kkt_status": kkt["status"],
            "kkt_force_max": kkt["force_max"],
            "kkt_director_torque_max": kkt["director_torque_max"]}


def _checkpoint(directory, trajectory, problem, variables, stage):
    energy, _, diagnostic, X, n = problem.evaluate(variables, stage)
    w, lipid_scale = problem.unpack_extra(variables)
    h = problem.tail_ends(variables) if problem.curved else None
    state_id = f"step{len(trajectory['states']):06d}"
    bare = {"format": "membrane.state", "version": 3, "mesh_id": problem.mesh["mesh_id"],
            "state_id": state_id, "lipid_scale": problem.lipid_scale_value(lipid_scale),
            "midplane_w": w.tolist(),
            **({"focus_lambda_faces": problem.focus_nu.tolist()} if problem.curved else {}),
            **({"volume_lambda_faces": problem.volume_mu.tolist()} if problem.curved and problem.volume_face else {}),
            "vertices": [{"id": name, "X": X[i].tolist(), "n": n[i].tolist(),
                          "contact_lambda": float(problem.contact_lambda[i]),
                          **({} if h is None else
                             {"tail_end": h[i].tolist(), "volume_lambda": 0.0 if problem.volume_face else float(problem.volume_mu[i])})}
                         for i, name in enumerate(problem.mesh["vertices"])]}
    state, arrays = validate_state(problem.config, problem.mesh, bare,
                                   problem.reference,
                                   {name: problem.X0[i] for name, i in problem.ids.items()})
    pairs, depth = problem.closure.intersection_depth(arrays["X"][arrays["faces"]])
    diagnostic["self_intersections"] = pairs
    diagnostic["intersection_depth_max"] = depth
    diagnostic["tail_fold_count"], diagnostic["tail_fold_area"] = mid_tail_folds(
        problem.midplane, w, problem.mesh, arrays)
    diagnostic["F_phys"] = physical_energy(energy) + diagnostic.get("soft_contact_energy", 0.0)
    diagnostic.update(field_ranges(arrays["h"], [t["J_n"] for t in state["triangles"]]))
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


def _run_masked(problem, variables, energy, gradient, diagnostic, history, stage,
                max_iterations_per_stage, trace_path, iteration_observer):
    """L-BFGS/Armijo loop over all variables."""
    accepted_count = 0
    reason = "iteration_limit"
    for iteration in range(max_iterations_per_stage):
        if _stationary(problem.config, diagnostic):
            reason = "stationary"
            break
        direction = -_lbfgs_apply(gradient, history)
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
    """True if the neutral surface's transverse self-crossing depth has grown
    past its initial value by more than `numerics.delta`."""
    X, _, _, _ = problem.unpack(variables)
    _, depth = problem.closure.intersection_depth(X[problem.faces])
    return depth > problem.baseline_intersection_depth + problem.config["numerics"]["delta"]


def _advance_stage(problem, variables, stage, history, max_iterations_per_stage,
                   trace_path, iteration_observer):
    """Augmented-Lagrangian outer loop on the tail-end contact g_i = 0.

    Each outer iteration runs L-BFGS at fixed multipliers lambda_i until
    stationarity or the iteration cap, then lambda_i += rho * g_i. The
    multiplier is only updated after an inner solve that accepted steps (an
    update from a stalled solve has no information and can only overshoot),
    only while the gap tolerance is violated, and never after the last inner
    solve, so the returned state is stationary at the multipliers it is
    stored with. Stops when the gap and stationarity tolerances hold, the
    inner solve stalls, or self-intersection grows past baseline.
    """
    name, _, rho = stage
    config = problem.config
    energy = gradient = diagnostic = None
    reason = "iteration_limit"
    max_outer = config["numerics"]["contact_max_outer"]
    for outer in range(max_outer):
        problem.update_midplane_free(variables)
        energy, gradient, diagnostic, _, _ = problem.evaluate(variables, stage)
        if _success(config, diagnostic):
            reason = "all_tolerances_satisfied"
            break
        trial, trial_energy, trial_gradient, trial_diagnostic, accepted, trial_reason = _run_masked(
            problem, variables, energy, gradient, diagnostic, history, stage,
            max_iterations_per_stage, trace_path, iteration_observer)
        if accepted == 0:
            reason = trial_reason
            break
        if _self_intersecting(problem, trial):
            reason = f"self_intersection_detected at {name} outer {outer + 1}"
            break
        variables, energy, gradient, diagnostic, reason = (
            trial, trial_energy, trial_gradient, trial_diagnostic, trial_reason)
        if outer < max_outer - 1 and not _success(config, diagnostic):
            if diagnostic["contact_gap_max"] > config["tolerances"]["contact_gap"]:
                problem.contact_lambda = problem.contact_lambda + rho * problem.gaps(variables)
            if problem.curved and not _volume_ok(config, diagnostic):
                c, j = problem.volume_terms(variables)
                problem.volume_mu = problem.volume_mu + rho * c
                problem.focus_nu = np.maximum(0, problem.focus_nu - rho * (j - problem.j_min))
        if trace_path is not None:
            _append_trace(trace_path, {"event": "contact_outer", "stage": name,
                                       "outer_iteration": outer + 1, "contact_rho": rho,
                                       "contact_gap_max": diagnostic["contact_gap_max"],
                                       "volume_residual_max": diagnostic.get("volume_residual_max"),
                                       "focus_min": diagnostic.get("focus_min"),
                                       "energy_physical": physical_energy(energy)})
    return variables, energy, gradient, diagnostic, reason


def _stage_params(config, index):
    name, mesh_weight, rho_key = STAGES[index]
    return name, mesh_weight, config["numerics"][rho_key]


def load_midplane(directory, trajectory, mesh):
    midplane = read_json(relative_path(directory, trajectory["midplane_file"]))
    validate_midplane(mesh, midplane)
    return Midplane.from_document(midplane)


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
    problem = ReducedProblem(config, mesh, reference, initial, load_midplane(directory, trajectory, mesh))
    X = np.asarray([v["X"] for v in latest["vertices"]], float)
    n = np.asarray([v["n"] for v in latest["vertices"]], float)
    w = latest.get("midplane_w")
    if w is not None and len(w) != problem.nw:
        raise ValidationError("state.midplane_w does not match the mid-surface vertex count")
    problem.contact_lambda = np.asarray([v.get("contact_lambda", 0.0) for v in latest["vertices"]], float)
    h = None
    if problem.curved and all("tail_end" in v for v in latest["vertices"]):
        h = [v["tail_end"] for v in latest["vertices"]]
        if problem.volume_face:
            if "volume_lambda_faces" in latest:
                problem.volume_mu = np.asarray(latest["volume_lambda_faces"], float)
        else:
            problem.volume_mu = np.asarray([v.get("volume_lambda", 0.0) for v in latest["vertices"]], float)
        if "focus_lambda_faces" in latest:
            problem.focus_nu = np.asarray(latest["focus_lambda_faces"], float)
    variables = problem.pack(X, n, w, latest.get("lipid_scale", 1.0), h)
    if trajectory["status"] == "converged":
        return trajectory
    trace_path = directory / "optimizer_trace.jsonl" if trace_iterations else None
    if trace_path is not None:
        _append_trace(trace_path, {"event": "run_start", "resume": resume,
                                   "from_state": trajectory["states"][-1]["state_id"],
                                   "max_iterations_per_stage": max_iterations_per_stage})
    names = [s[0] for s in STAGES]
    previous = trajectory["states"][-1]["stage"]
    # An interruption is recorded after the last durable stage checkpoint.
    # Continue with the following stage, just as for a run left marked running.
    completed_stage = trajectory["status"] in ("running", "interrupted")
    start = 0 if previous == "initial" else min(names.index(previous) + completed_stage,
                                                len(STAGES) - 1)
    reason = "iteration_limit"
    for index in range(start, len(STAGES)):
        stage = _stage_params(config, index)
        name = stage[0]
        # Re-seed with unit directors, exactly as a resume from the stage
        # checkpoint does, so both paths are identical.
        X, n, _, _ = problem.unpack(variables)
        variables = problem.pack(X, n, *problem.unpack_extra(variables),
                                 problem.tail_ends(variables) if problem.curved else None)
        try:
            energy, gradient, diagnostic, _, _ = problem.evaluate(variables, stage)
        except ValidationError as exc:
            reason = f"inadmissible_checkpoint: {exc}"
            break
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_start", "stage": name,
                                       "stage_iteration": 0,
                                       **_trace_metrics(problem, variables, gradient,
                                                        energy, diagnostic)})
        # Fresh L-BFGS history per stage (kept across its AL outer loop), so a
        # resume from a stage checkpoint reproduces the continuous run.
        variables, energy, gradient, diagnostic, reason = _advance_stage(
            problem, variables, stage, [], max_iterations_per_stage,
            trace_path, iteration_observer)
        try:
            diagnostic = _checkpoint(directory, trajectory, problem, variables, stage)
        except ValidationError as exc:
            reason = f"checkpoint_validation_failed: {exc}"
            break
        if progress is not None:
            progress(name, diagnostic, trajectory["states"][-1]["energy"])
        if trace_path is not None:
            _append_trace(trace_path, {"event": "stage_end", "stage": name,
                                       "state_id": trajectory["states"][-1]["state_id"]})
        # A stalled stage still hands its state and multipliers to the next
        # one; only a self-intersecting surface ends the run.
        if reason.startswith("self_intersection"):
            break
    final = trajectory["states"][-1]
    if final["stage"] == "mesh_relax" and _success(config, final["diagnostics"]):
        reason = "all_tolerances_satisfied"
    trajectory["status"] = "converged" if reason == "all_tolerances_satisfied" else "failed"
    if final["stage"] == "mesh_relax":
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        trajectory["kkt"] = _kkt_diagnostics(problem, variables, gradient, final["diagnostics"])
    else:
        trajectory["kkt"] = {"status": "not_evaluated", "force_max": None,
                             "director_torque_max": None}
    if trajectory["status"] == "failed":
        unmet = _unmet_tolerances(config, final["diagnostics"])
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
