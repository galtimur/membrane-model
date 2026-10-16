"""P1 triangle geometry, lumped splay, thickness and pore generation."""

from __future__ import annotations

import math

import numpy as np

from .formats import ValidationError


def rim_minor_radius(config: dict) -> float:
    """Half-torus rim radius tied to the bilayer contact scale 2*h0 - delta."""
    return 2 * config["material"]["h0"] - config["numerics"]["delta"]


def generate_pore(config: dict) -> tuple[dict, dict]:
    g = config["geometry"]
    lam = config["geometry_init"]["flat_relax_length"]
    resolution = config["mesh_resolution"]
    radius, outer, half = g["pore_radius"], g["outer_radius"], g["far_field_half_spacing"]
    a = rim_minor_radius(config)
    join = radius + a
    if outer <= join:
        raise ValidationError("geometry.outer_radius must exceed pore_radius + 2*material.h0 - numerics.delta")
    nf, nr, na = (resolution[k] for k in ("flat_meridional_intervals", "rim_meridional_intervals", "azimuthal_intervals"))

    def relax(r: float, sign: float) -> tuple[float, float, np.ndarray]:
        # Exponential relaxation from the rim height a (at r=join) to the
        # far-field half-spacing half, deliberately not tangent to the rim
        # circle: the resulting kink is an accepted feature of the initial
        # guess that the optimizer subsequently relaxes.
        decay = math.exp(-(r - join) / lam)
        magnitude = half + (a - half) * decay
        slope = sign * (-(a - half) / lam * decay)
        normal = np.array([slope, -sign])
        normal /= np.linalg.norm(normal)
        return sign * magnitude, normal

    def bisector(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        # Splits the kink evenly between the two mesh rings adjacent to the
        # rim/flat junction instead of concentrating the whole angle change
        # in a single ring step, which the wedge-positivity certificate
        # otherwise rejects for short relaxation lengths.
        s = u + v
        return s / np.linalg.norm(s)

    profile = []
    for k in range(nf + 1):
        r = outer + (join - outer) * k / nf
        if k == 0:
            profile.append((r, half, 0.0, -1.0))
        elif k == nf:
            z, normal = relax(r, 1.0)
            normal = bisector(normal, np.array([0.0, -1.0]))
            profile.append((r, z, float(normal[0]), float(normal[1])))
        else:
            z, normal = relax(r, 1.0)
            profile.append((r, z, float(normal[0]), float(normal[1])))
    for k in range(1, nr + 1):
        phi = math.pi * k / nr
        r = radius + a * (1 - math.sin(phi))
        z = a * math.cos(phi)
        if k == nr:
            _, flat_normal = relax(join, -1.0)
            normal = bisector(np.array([math.sin(phi), -math.cos(phi)]), flat_normal)
            profile.append((r, z, float(normal[0]), float(normal[1])))
        else:
            profile.append((r, z, math.sin(phi), -math.cos(phi)))
    for k in range(1, nf + 1):
        r = join + (outer - join) * k / nf
        if k == nf:
            profile.append((r, -half, 0.0, 1.0))
        else:
            z, normal = relax(r, -1.0)
            profile.append((r, z, float(normal[0]), float(normal[1])))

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

    mesh = {"format": "membrane.mesh", "version": 1, "mesh_id": "pore", "vertices": vertices,
            "triangles": triangles, "groups": [loop(0, "outer_top", "boundary"),
                                            loop(nf + nr // 2, "throat", "interior_loop"),
                                            loop(count_r - 1, "outer_bottom", "boundary")]}
    state = {"format": "membrane.state", "version": 1, "mesh_id": "pore", "state_id": "initial", "vertices": state_vertices}
    return mesh, state


def compute_fields(mesh: dict, state: dict, h0: float) -> tuple[dict, dict]:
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
    N = cross / double_area[:, None]
    grad = np.stack((np.cross(N, x[:, 2] - x[:, 1]),
                     np.cross(N, x[:, 0] - x[:, 2]),
                     np.cross(N, x[:, 1] - x[:, 0])), axis=1) / double_area[:, None, None]
    J = np.einsum("tij,tij->t", n[faces], grad)
    weights = np.zeros(len(ids))
    jsum = np.zeros(len(ids))
    normal_sum = np.zeros((len(ids), 3))
    for k in range(3):
        np.add.at(weights, faces[:, k], area)
        np.add.at(jsum, faces[:, k], area * J)
        np.add.at(normal_sum, faces[:, k], area[:, None] * N)
    if np.any(weights <= 0):
        raise ValidationError("Isolated mesh vertex")
    J_lump = jsum / weights
    h = h0 - h0 * h0 * J_lump / 2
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
        by_id[name].update(J_n_lump=float(J_lump[i]), h=float(h[i]), Y=Y[i].tolist(), tilt_norm=float(tilt[i]))
    triangle_fields = []
    for i, name in enumerate(t_ids):
        triangle_fields.append({"id": name, "area": float(area[i]), "N": N[i].tolist(),
                                "J_n": float(J[i]), "quality": float(quality[i])})
    result = {**state, "vertices": [by_id[name] for name in ids], "triangles": triangle_fields}
    arrays = {"X": X, "n": n, "Y": Y, "h": h, "faces": faces, "area": area,
              "N": N, "J": J, "quality": quality, "ids": ids, "triangle_ids": t_ids}
    return result, arrays
