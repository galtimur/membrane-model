"""Diagnostics stored with every state in the version 3 trajectory."""

from __future__ import annotations

import numpy as np

from .geometry import lipid_regions, tail_folds


def mid_tail_folds(midplane, w, mesh: dict, arrays: dict) -> tuple[int, float]:
    """`tail_folds` projected on the mid-surface normal (see Midplane.leaflet_normals)."""
    X, Y, faces = arrays["X"], arrays["Y"], arrays["faces"]
    normals = midplane.leaflet_normals(X, Y, w, faces, lipid_regions(mesh, faces))
    # Chord direction and length, so that X + h e = Y also for curved tails.
    h = np.linalg.norm(Y - X, axis=1)
    return tail_folds(X, (Y - X) / h[:, None], h, faces, normals=normals)


def field_ranges(h, J_n) -> dict:
    """Min, max and mean of the nodal thickness h and of the triangle curvature
    J_n (both kept in the state), recorded per trajectory entry for comparisons."""
    h, J_n = np.asarray(h, float), np.asarray(J_n, float)
    return {"h_min": float(h.min()), "h_max": float(h.max()), "h_mean": float(h.mean()),
            "J_n_min": float(J_n.min()), "J_n_max": float(J_n.max()), "J_n_mean": float(J_n.mean())}


def initial_diagnostics(config: dict, state: dict, arrays: dict, mesh: dict, midplane) -> dict:
    return {
        "force_max": None,
        "director_torque_max": None,
        "director_unit_max": float(np.max(np.abs(np.linalg.norm(arrays["n"], axis=1) - 1))),
        "boundary_position_max": 0.0,
        "boundary_director_angle_max": 0.0,
        "boundary_radius_max": 0.0,
        "thickness_margin_min": float(np.min(arrays["h"]) - config["numerics"]["h_min"]),
        "triangle_quality_min": float(np.min(arrays["quality"])),
        "self_intersections": None,
        "intersection_depth_max": None,
        "contact_rho": None,
        "contact_gap_max": None,
        "lipid_scale": state.get("lipid_scale", 1.0),
        **dict(zip(("tail_fold_count", "tail_fold_area"),
                   mid_tail_folds(midplane, np.zeros(len(midplane.P0)), mesh, arrays))),
        "F_phys": None,
        **field_ranges(arrays["h"], [t["J_n"] for t in state["triangles"]]),
    }
