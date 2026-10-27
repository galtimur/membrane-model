"""Enclosed volume of a closed terminal surface and its analytic gradient."""

from __future__ import annotations

import numpy as np


def enclosed_volume_and_gradient(Y, faces, extra_X, cap_faces):
    """Signed volume of the closed surface formed by `faces` (over `Y`) and
    `cap_faces` (over `[Y; extra_X]`), with dV/dY.

    V = (1/6) sum_T p0 . (p1 x p2) over every triangle of the closed surface,
    for consistently outward-oriented winding. `extra_X` points are fixed
    constants (the far-field cap apexes), so they carry no gradient; the
    returned gradient is truncated to the real (non-cap) vertices.
    """
    extra_X = np.zeros((0, 3)) if extra_X is None else np.asarray(extra_X, float)
    cap_faces = np.zeros((0, 3), dtype=int) if cap_faces is None else np.asarray(cap_faces, dtype=int)
    combined = np.concatenate((Y, extra_X), axis=0)
    all_faces = np.concatenate((faces, cap_faces), axis=0) if len(cap_faces) else faces
    tri = combined[all_faces]
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    volume = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2)))) / 6
    grad = np.zeros_like(combined)
    for k, g in ((0, np.cross(p1, p2) / 6), (1, np.cross(p2, p0) / 6), (2, np.cross(p0, p1) / 6)):
        np.add.at(grad, all_faces[:, k], g)
    return volume, grad[:len(Y)]
