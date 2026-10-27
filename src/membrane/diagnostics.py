"""Diagnostics stored with every state in the version 2 trajectory."""

from __future__ import annotations

import numpy as np

from .geometry import tail_folds


def initial_diagnostics(config: dict, state: dict, arrays: dict) -> dict:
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
                   tail_folds(arrays["X"], arrays["n"], arrays["h"], arrays["faces"]))),
    }
