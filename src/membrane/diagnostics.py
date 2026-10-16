"""Diagnostics stored with every state in the version 2 trajectory."""

from __future__ import annotations

import numpy as np


def initial_diagnostics(config: dict, state: dict, arrays: dict) -> dict:
    triangles = state["triangles"]
    return {
        "force_max": None,
        "director_torque_max": None,
        "stretch_residual_max": None,
        "director_unit_max": float(np.max(np.abs(np.linalg.norm(arrays["n"], axis=1) - 1))),
        "boundary_position_max": 0.0,
        "boundary_director_angle_max": 0.0,
        "boundary_radius_max": 0.0,
        "closure_gap_max": None,
        "thickness_margin_min": float(np.min(arrays["h"]) - config["numerics"]["h_min"]),
        "wedge_min_ratio": min(t["wedge_min_ratio"] for t in triangles),
        "terminal_ratio_margin_min": min(t["terminal_ratio"] for t in triangles) - config["numerics"]["epsilon_q"],
        "triangle_quality_min": float(np.min(arrays["quality"])),
        "self_intersections": None,
    }
