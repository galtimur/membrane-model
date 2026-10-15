"""Analytic positivity certificate for trilinear wedge elements."""

from __future__ import annotations

import numpy as np

from .formats import ValidationError


def wedge_polynomials(X: np.ndarray, Y: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, d = X[faces], Y[faces] - X[faces]
    ex1, ex2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    ed1, ed2 = d[:, 1] - d[:, 0], d[:, 2] - d[:, 0]
    a = np.einsum("tij,tj->ti", d, np.cross(ed1, ed2))
    b = np.einsum("tij,tj->ti", d, np.cross(ex1, ed2) + np.cross(ed1, ex2))
    c = np.einsum("tij,tj->ti", d, np.cross(ex1, ex2))
    return a, b, c


def certificate(X: np.ndarray, Y: np.ndarray, faces: np.ndarray,
                q_ref: np.ndarray | None, epsilon_q: float,
                triangle_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c = wedge_polynomials(X, Y, faces)
    q1 = a + b + c
    if np.any(c <= 0):
        t, v = map(int, np.argwhere(c <= 0)[0])
        raise ValidationError(f"Wedge {triangle_ids[t]} vertex {v}: q(0)={c[t,v]:.6g} must be positive; check face orientation and director")
    if np.any(q1 <= 0):
        t, v = map(int, np.argwhere(q1 <= 0)[0])
        raise ValidationError(f"Wedge {triangle_ids[t]} vertex {v}: q(1)={q1[t,v]:.6g} must be positive")
    xi = np.zeros_like(a)
    positive_a = a > 0
    np.divide(-b, 2 * a, out=xi, where=positive_a)
    interior = positive_a & (xi > 0) & (xi < 1)
    qmin = np.minimum(c, q1)
    q_at_min = (a * xi + b) * xi + c
    qmin = np.where(interior, np.minimum(qmin, q_at_min), qmin)
    if np.any(qmin <= 0):
        t, v = map(int, np.argwhere(qmin <= 0)[0])
        raise ValidationError(f"Wedge {triangle_ids[t]} vertex {v}: min q={qmin[t,v]:.6g} must be positive")
    if q_ref is None:
        q_ref = q1.copy()
    if q_ref.shape != q1.shape or np.any(q_ref <= 0):
        raise ValidationError("q_ref must have three positive values per triangle")
    ratio = qmin / q_ref
    terminal_ratio = q1 / q_ref
    if np.any(terminal_ratio < epsilon_q - 1e-12):
        t, v = map(int, np.argwhere(terminal_ratio < epsilon_q - 1e-12)[0])
        raise ValidationError(f"Wedge {triangle_ids[t]} vertex {v}: terminal ratio {terminal_ratio[t,v]:.6g} below epsilon_q={epsilon_q}")
    return q_ref, np.min(ratio, axis=1), np.min(terminal_ratio, axis=1)
