"""P1 triangle geometry, lumped splay, thickness and pore generation."""

from __future__ import annotations

import math

import numpy as np

from .formats import ValidationError


def far_field_alpha(material: dict) -> float:
    """Uniform area strain minimizing K_a/2*alpha^2 + sigma_m/(1+alpha)."""
    K_a, sigma = material["K_a"], material["sigma_m"]
    alpha = sigma / K_a
    for _ in range(50):
        residual = K_a * alpha * (1 + alpha)**2 - sigma
        slope = K_a * (1 + alpha) * (1 + 3 * alpha)
        step = residual / slope
        alpha -= step
        if abs(step) < 1e-15:
            break
    return alpha


def thickness(h0: float, alpha, J_lump):
    """Linearized volume incompressibility h = h0 - h0*alpha - h0^2/2*J_n."""
    return h0 - h0 * alpha - h0 * h0 * J_lump / 2


def face_areas(X, faces):
    """Per-triangle area from vertex positions."""
    x = X[faces]
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return np.linalg.norm(cross, axis=1) / 2


def reference_face_areas(X0, faces, material: dict):
    """Per-triangle zero-strain reference area A0 of the initial lipid content.

    alpha_T = A_T/(s*A0_T) - 1 with the reservoir lipid-number scale s
    (state["lipid_scale"], 1 initially). The as-generated/as-given mesh
    already sits at the uniform far-field strain alpha_inf (lipids under
    ambient tension sigma_m), so its own area is A0*(1+alpha_inf).
    """
    return face_areas(X0, faces) / (1 + far_field_alpha(material))


def graded_radii(join: float, outer: float, count: int, first: float) -> list[float]:
    """`count` intervals from `join` to `outer`, the first of length `first`,
    growing geometrically (uniform if that is already finer)."""
    length = outer - join
    if count * first >= length:
        return [join + length * k / count for k in range(count + 1)]
    lo, hi = 1.0, 2.0
    while first * (hi**count - 1) / (hi - 1) < length:
        hi *= 2
    for _ in range(200):
        q = (lo + hi) / 2
        lo, hi = (q, hi) if first * (q**count - 1) / (q - 1) < length else (lo, q)
    q = (lo + hi) / 2
    radii = [join]
    for k in range(count):
        radii.append(radii[-1] + first * q**k)
    radii[-1] = outer
    return radii


def generate_pore(config: dict) -> tuple[dict, dict]:
    g = config["geometry"]
    extent = config["geometry_init"]["rim_radial_extent"]
    resolution = config["mesh_resolution"]
    radius, outer, half = g["pore_radius"], g["outer_radius"], g["far_field_half_spacing"]
    join = radius + extent
    if outer <= join:
        raise ValidationError("geometry.outer_radius must exceed pore_radius + rim_radial_extent")
    nf, nr, na = (resolution[k] for k in ("flat_meridional_intervals", "rim_meridional_intervals", "azimuthal_intervals"))
    # The deformation decays within a few nm of the rim, so the flat parts
    # start at the rim's meridional spacing at the junction and coarsen
    # geometrically toward the frame.
    radii = graded_radii(join, outer, nf, extent * math.pi / nr)
    profile = []
    for r in reversed(radii):
        profile.append((r, half, 0.0, -1.0))
    for k in range(1, nr + 1):
        phi = math.pi * k / nr
        r = radius + extent * (1 - math.sin(phi))
        z = half * math.cos(phi)
        # Smooth tilted director seed. The surface normal of a narrow ellipse
        # can make its terminal wedge fold even when the neutral mesh is valid.
        normal_r, normal_z = 1.3 * math.sin(phi), -math.cos(phi)
        norm = math.hypot(normal_r, normal_z)
        profile.append((r, z, normal_r / norm, normal_z / norm))
    for r in radii[1:]:
        profile.append((r, -half, 0.0, 1.0))

    count_r = len(profile)
    vertices, state_vertices, triangles = [], [], []
    for i, (r, z, nr_, nz_) in enumerate(profile):
        for j in range(na):
            theta = 2 * math.pi * j / na
            c, s = math.cos(theta), math.sin(theta)
            vertex_id = f"v{i:04d}_{j:04d}"
            vertices.append(vertex_id)
            state_vertices.append({"id": vertex_id, "X": [r * c, r * s, z], "n": [nr_ * c, nr_ * s, nz_]})
    for i in range(count_r - 1):
        for j in range(na):
            a, b = vertices[i * na + j], vertices[(i + 1) * na + j]
            c, d = vertices[(i + 1) * na + (j + 1) % na], vertices[i * na + (j + 1) % na]
            triangles.append({"id": f"t{i:04d}_{j:04d}_a", "vertex_ids": [a, b, c]})
            triangles.append({"id": f"t{i:04d}_{j:04d}_b", "vertex_ids": [a, c, d]})

    def loop(i: int, name: str, kind: str) -> dict:
        ring = vertices[i * na:(i + 1) * na]
        return {"id": name, "kind": kind, "vertex_ids": ring,
                "edge_vertex_ids": [[ring[j], ring[(j + 1) % na]] for j in range(na)]}

    mesh = {"format": "membrane.mesh", "version": 2, "mesh_id": "pore", "vertices": vertices,
            "triangles": triangles, "groups": [loop(0, "outer_top", "boundary"),
                                            loop(nf + nr // 2, "throat", "interior_loop"),
                                            loop(count_r - 1, "outer_bottom", "boundary")]}
    state = {"format": "membrane.state", "version": 2, "mesh_id": "pore", "state_id": "initial", "vertices": state_vertices}
    return mesh, state


def tail_folds(X, n, h, faces, rel_tol=0.05):
    """Diagnostic for tails of one monolayer passing each other.

    The terminal triangle (Y_i = X_i + h_i n_i on the face's shared
    vertices) is measured by its oriented area along its neutral face's
    normal. In a converging fan (the pore rim) this area tends to 0 from
    above; a negative value means neighbouring tail ends crossed. In a
    converged fan the area is O(discretization) noise around zero (about
    -1% of A_T at 20/32/96), hence the count threshold. Returns (number of
    faces with oriented terminal area < -rel_tol * A_T, total negative
    oriented area in nm^2). Not part of the energy or any barrier.
    """
    x = X[faces]
    y = x + (h[faces])[:, :, None] * n[faces]
    C = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    area = np.linalg.norm(C, axis=1) / 2
    N = C / (2 * area[:, None])
    oriented = np.einsum("ij,ij->i", np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]), N) / 2
    folded = oriented < -rel_tol * area
    return int(np.sum(folded)), float(-np.sum(np.minimum(oriented, 0.0)))


def terminal_face_triangles(X, n, h, faces):
    """Independent per-face terminal triangle via rigid translation.

    Each neutral-mesh face's own 3 vertices are translated by the same
    vector `h_T * n_hat_T` (face-mean thickness along the face-mean director,
    renormalized). The result is congruent to the face (same shape and area,
    so it cannot self-degenerate) and shares no vertices with any other
    face's terminal triangle. Used only as the geometric input to the
    self-intersection barrier (`closure.Closure.intersection_depth`), not as
    part of the energy.
    """
    x = X[faces]
    n_bar = n[faces].mean(axis=1)
    n_hat = n_bar / np.linalg.norm(n_bar, axis=1, keepdims=True)
    h_T = h[faces].mean(axis=1)
    return x + (h_T[:, None] * n_hat)[:, None, :]


def compute_fields(mesh: dict, state: dict, h0: float, material: dict,
                    initial_positions=None) -> tuple[dict, dict]:
    ids = mesh["vertices"]
    index = {name: i for i, name in enumerate(ids)}
    if len(index) != len(ids):
        raise ValidationError("mesh.vertices has duplicate IDs")
    by_id = {v["id"]: dict(v) for v in state["vertices"]}
    if len(by_id) != len(state["vertices"]) or set(by_id) != set(ids):
        raise ValidationError("state.vertices must contain each mesh vertex exactly once")
    X = np.array([by_id[name]["X"] for name in ids], dtype=float)
    n = np.array([by_id[name]["n"] for name in ids], dtype=float)
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(n)):
        raise ValidationError("Non-finite coordinates or directors")
    X0 = X if initial_positions is None else initial_positions
    t_ids = [t["id"] for t in mesh["triangles"]]
    if len(set(t_ids)) != len(t_ids):
        raise ValidationError("mesh.triangles has duplicate IDs")
    try:
        faces = np.array([[index[v] for v in t["vertex_ids"]] for t in mesh["triangles"]], dtype=int)
    except KeyError as exc:
        raise ValidationError(f"Triangle refers to missing vertex {exc}") from exc
    if len(faces) == 0 or np.any((faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])):
        raise ValidationError("Degenerate triangle vertex IDs")
    x = X[faces]
    e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    cross = np.cross(e1, e2)
    double_area = np.linalg.norm(cross, axis=1)
    if np.any(double_area <= 1e-12):
        bad = int(np.argmin(double_area))
        raise ValidationError(f"Triangle {t_ids[bad]} has zero or near-zero area")
    area = double_area / 2
    A0 = state.get("lipid_scale", 1.0) * reference_face_areas(X0, faces, material)
    alpha_T = area / A0 - 1
    if np.any(alpha_T <= -1):
        bad = int(np.argmin(alpha_T))
        raise ValidationError(f"Area strain alpha at triangle {t_ids[bad]} is {alpha_T[bad]:.6g}; must exceed -1")
    N = cross / double_area[:, None]
    grad = np.stack((np.cross(N, x[:, 2] - x[:, 1]),
                     np.cross(N, x[:, 0] - x[:, 2]),
                     np.cross(N, x[:, 1] - x[:, 0])), axis=1) / double_area[:, None, None]
    J = np.einsum("tij,tij->t", n[faces], grad)
    weights = np.zeros(len(ids))
    jsum = np.zeros(len(ids))
    asum = np.zeros(len(ids))
    normal_sum = np.zeros((len(ids), 3))
    for k in range(3):
        np.add.at(weights, faces[:, k], area)
        np.add.at(jsum, faces[:, k], area * J)
        np.add.at(asum, faces[:, k], area * alpha_T)
        np.add.at(normal_sum, faces[:, k], area[:, None] * N)
    if np.any(weights <= 0):
        raise ValidationError("Isolated mesh vertex")
    J_lump = jsum / weights
    alpha_lump = asum / weights
    h = thickness(h0, alpha_lump, J_lump)
    Y = X + h[:, None] * n
    normal_lengths = np.linalg.norm(normal_sum, axis=1)
    if np.any(normal_lengths <= 1e-12):
        raise ValidationError("Vertex normal is undefined due to cancelling adjacent face normals")
    avg_N = normal_sum / normal_lengths[:, None]
    tilt = np.linalg.norm(n - avg_N, axis=1)
    lengths2 = np.sum((x - np.roll(x, -1, axis=1)) ** 2, axis=2)
    quality = 4 * math.sqrt(3) * area / np.sum(lengths2, axis=1)
    quality = np.minimum(quality, 1.0)
    for i, name in enumerate(ids):
        by_id[name].update(J_n_lump=float(J_lump[i]), alpha=float(alpha_lump[i]), h=float(h[i]),
                            Y=Y[i].tolist(), tilt_norm=float(tilt[i]))
    triangle_fields = []
    for i, name in enumerate(t_ids):
        triangle_fields.append({"id": name, "area": float(area[i]), "N": N[i].tolist(),
                                "J_n": float(J[i]), "alpha": float(alpha_T[i]), "quality": float(quality[i])})
    result = {**state, "vertices": [by_id[name] for name in ids], "triangles": triangle_fields}
    arrays = {"X": X, "n": n, "alpha": alpha_T, "alpha_lump": alpha_lump, "A0": A0, "Y": Y, "h": h,
              "faces": faces, "area": area, "N": N, "J": J, "quality": quality, "ids": ids,
              "triangle_ids": t_ids}
    return result, arrays
