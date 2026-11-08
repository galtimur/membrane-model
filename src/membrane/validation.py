"""Semantic checks that cannot be expressed by JSON Schema."""

from __future__ import annotations

from collections import defaultdict, deque
import math

import numpy as np

from .formats import ValidationError, relative_path, validate_schema
from .geometry import compute_fields, intersection_frame


def is_tube(config: dict) -> bool:
    return config["initialization"]["mode"] == "generate_tube"


def validate_config(config: dict, base) -> None:
    validate_schema(config, "config")
    if config["numerics"]["h_min"] >= config["material"]["h0"]:
        raise ValidationError("numerics.h_min must be less than material.h0")
    if config["initialization"]["mode"] == "generate_pore":
        g = config["geometry"]
        if g["outer_radius"] <= g["pore_radius"] + config["geometry_init"]["rim_radial_extent"]:
            raise ValidationError("outer_radius must exceed pore_radius + rim_radial_extent")
    for key in ("output_directory",):
        relative_path(base, config[key])
    if config["initialization"].get("base_run"):
        relative_path(base, config["initialization"]["base_run"])
    if is_tube(config):
        g, res = config["geometry"], config["mesh_resolution"]
        if "tube_radius" not in g and not config["initialization"].get("base_run"):
            raise ValidationError("geometry.tube_radius is required without initialization.base_run")
        if "pore" in g and not {"rim_meridional_intervals", "pore_patch_intervals"} <= set(res):
            raise ValidationError("a tube pore needs mesh_resolution.rim_meridional_intervals and pore_patch_intervals")
    if config["initialization"]["mode"] == "import":
        for key in ("mesh_file", "state_file", "midplane_file"):
            relative_path(base, config["initialization"][key])
    for rule in config["boundary_conditions"]:
        for key in ("axis", "tube_axis", "pore_axis"):
            if key in rule and abs(np.linalg.norm(rule[key]) - 1) > 1e-8:
                raise ValidationError(f"{rule['type']} {key} must be unit length")
        if "vector" in rule and abs(np.linalg.norm(rule["vector"]) - 1) > 1e-8:
            raise ValidationError(f"{rule['type']} vector must be unit length")


def validate_midplane(mesh: dict, midplane: dict) -> None:
    """Check a `membrane.midplane` document: schema, mesh pairing, valid
    nondegenerate consistently oriented triangles."""
    validate_schema(midplane, "midplane")
    if midplane["mesh_id"] != mesh["mesh_id"]:
        raise ValidationError("midplane.mesh_id does not match mesh.mesh_id")
    P = np.asarray(midplane["vertices"], float)
    faces = np.asarray(midplane["triangles"], dtype=int)
    if np.any(faces >= len(P)):
        raise ValidationError("midplane triangle refers to a missing vertex")
    x = P[faces]
    if np.any(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) <= 1e-12):
        raise ValidationError("midplane has a degenerate triangle")
    directed = {(int(f[k]), int(f[(k + 1) % 3])) for f in faces for k in range(3)}
    if len(directed) != 3 * len(faces):
        raise ValidationError("midplane triangles are inconsistently oriented or repeated")


def validate_topology(mesh: dict, tube: bool = False) -> dict:
    """Manifold, consistently oriented mesh with labeled boundary loops. A
    pore (generated or imported) is one connected surface with the groups
    outer_top, outer_bottom (its two boundary loops) and throat; a tube may
    consist of several components (its monolayer sheets)."""
    validate_schema(mesh, "mesh")
    ids = mesh["vertices"]
    triangles = mesh["triangles"]
    group_ids = [group["id"] for group in mesh["groups"]]
    if len(set(group_ids)) != len(group_ids):
        raise ValidationError("Duplicate group ID")
    if len({t["id"] for t in triangles}) != len(triangles):
        raise ValidationError("Duplicate triangle ID")
    vertex_set = set(ids)
    edges = defaultdict(list)
    neighbours = defaultdict(set)
    tri_id_set = {t["id"] for t in triangles}
    for t in triangles:
        vertices = t["vertex_ids"]
        if not set(vertices) <= vertex_set:
            raise ValidationError(f"Triangle {t['id']} references a missing vertex")
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            edges[frozenset((a, b))].append((t["id"], a, b))
    for edge, uses in edges.items():
        if len(uses) > 2:
            raise ValidationError(f"Non-manifold edge {sorted(edge)}")
        if len(uses) == 2:
            (t1, a, b), (t2, c, d) = uses
            if (a, b) != (d, c):
                raise ValidationError(f"Faces {t1}, {t2} have inconsistent orientation")
            neighbours[t1].add(t2)
            neighbours[t2].add(t1)
    visited = {triangles[0]["id"]}
    queue = deque(visited)
    while queue:
        for other in neighbours[queue.popleft()]:
            if other not in visited:
                visited.add(other)
                queue.append(other)
    if len(visited) != len(triangles) and not tube:
        raise ValidationError("Mesh triangles are disconnected")
    free_edges = {e for e, uses in edges.items() if len(uses) == 1}
    groups = {g["id"]: g for g in mesh["groups"]}
    labeled_boundary = set()
    for group in mesh["groups"]:
        gid, kind = group["id"], group["kind"]
        vids = group.get("vertex_ids", [])
        pairs = group.get("edge_vertex_ids", [])
        tids = group.get("triangle_ids", [])
        if len({frozenset(p) for p in pairs}) != len(pairs):
            raise ValidationError(f"Group {gid} repeats an edge")
        if not set(vids) <= vertex_set or not set(tids) <= tri_id_set:
            raise ValidationError(f"Group {gid} refers to a missing vertex or triangle")
        if kind in ("boundary", "interior_loop"):
            if not vids or not pairs or len(pairs) != len(vids):
                raise ValidationError(f"Group {gid} must list all vertices and edges of one loop")
            degree = defaultdict(int)
            loop_neighbours = defaultdict(set)
            for a, b in pairs:
                edge = frozenset((a, b))
                if a not in vids or b not in vids or edge not in edges:
                    raise ValidationError(f"Group {gid} contains an invalid edge")
                if (len(edges[edge]) == 1) != (kind == "boundary"):
                    raise ValidationError(f"Group {gid} has edge of wrong kind")
                degree[a] += 1
                degree[b] += 1
                loop_neighbours[a].add(b)
                loop_neighbours[b].add(a)
                if kind == "boundary":
                    if edge in labeled_boundary:
                        raise ValidationError(f"Boundary edge appears in multiple groups: {sorted(edge)}")
                    labeled_boundary.add(edge)
            if set(degree) != set(vids) or any(value != 2 for value in degree.values()):
                raise ValidationError(f"Group {gid} is not a closed loop")
            seen = {vids[0]}
            pending = deque(seen)
            while pending:
                for other in loop_neighbours[pending.popleft()]:
                    if other not in seen:
                        seen.add(other)
                        pending.append(other)
            if seen != set(vids):
                raise ValidationError(f"Group {gid} contains multiple disconnected loops")
        elif pairs:
            raise ValidationError(f"Group {gid} may not contain loop edges")
    if free_edges != labeled_boundary:
        raise ValidationError("Unlabeled or multiply labeled outer boundary edges")
    if tube:
        return groups
    boundary_groups = [g for g in mesh["groups"] if g["kind"] == "boundary"]
    if len(boundary_groups) != 2:
        raise ValidationError("Expected exactly two outer boundary loops")
    for required, kind in (("outer_top", "boundary"), ("outer_bottom", "boundary"), ("throat", "interior_loop")):
        if required not in groups or groups[required]["kind"] != kind:
            raise ValidationError(f"Required group {required} ({kind}) is missing")
    return groups


def validate_boundaries(config: dict, mesh: dict, state: dict, groups: dict,
                        initial_positions: dict | None = None) -> dict:
    vertices = {v["id"]: v for v in state["vertices"]}
    X = {name: np.asarray(v["X"], dtype=float) for name, v in vertices.items()}
    fixed = defaultdict(dict)
    fixed_n = {}
    cylindrical = {}
    sliding = {}
    radial_n = {}
    saddle = {}
    for rule in config["boundary_conditions"]:
        gid = rule["group"]
        if gid not in groups:
            raise ValidationError(f"Boundary condition refers to missing group {gid}")
        group = groups[gid]
        kind = rule["type"]
        if kind.endswith("spring") and group["kind"] not in ("boundary", "interior_loop"):
            raise ValidationError(f"{kind} requires a loop group: {gid}")
        for vid in group.get("vertex_ids", []):
            if kind == "fix_position":
                target = (X[vid] if initial_positions is None else np.asarray(initial_positions[vid])) if rule["value"] == "initial" else np.asarray(rule["value"])
                for component in rule["components"]:
                    k = "xyz".index(component)
                    if k in fixed[vid] and abs(fixed[vid][k] - target[k]) > 1e-8:
                        raise ValidationError(f"Conflicting fixed position at {vid}.{component}")
                    fixed[vid][k] = float(target[k])
                    if abs(X[vid][k] - target[k]) > config["tolerances"]["boundary_position"]:
                        raise ValidationError(f"Initial position violates fix_position at {vid}.{component}")
            elif kind == "fix_director":
                vec = np.asarray(rule["vector"])
                if vid in fixed_n and np.linalg.norm(fixed_n[vid] - vec) > 1e-8:
                    raise ValidationError(f"Conflicting fixed directors at {vid}")
                fixed_n[vid] = vec
                if np.linalg.norm(np.asarray(vertices[vid]["n"]) - vec) > config["tolerances"]["boundary_director_angle"] + 1e-8:
                    raise ValidationError(f"Initial director violates fix_director at {vid}")
            elif kind == "fix_cylindrical":
                if vid in cylindrical:
                    raise ValidationError(f"Duplicate cylindrical constraint at {vid}")
                cylindrical[vid] = rule
                axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
                v = X[vid] - center
                axial = float(np.dot(v, axis))
                radial = float(np.linalg.norm(v - axial * axis))
                tol = config["tolerances"]["boundary_radius"]
                if max(abs(radial - rule["radius"]), abs(axial - rule["axial_coordinate"])) > tol:
                    raise ValidationError(f"Initial throat constraint fails at {vid}")
            elif kind == "fix_cylinder_intersection":
                if vid in saddle or vid in cylindrical or vid in sliding:
                    raise ValidationError(f"Duplicate throat or radial constraint at {vid}")
                saddle[vid] = rule
            elif kind == "radial_slide":
                if vid in sliding or vid in cylindrical:
                    raise ValidationError(f"Duplicate radial or cylindrical constraint at {vid}")
                axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
                v = X[vid] - center
                if np.linalg.norm(v - np.dot(v, axis) * axis) <= 1e-9:
                    raise ValidationError(f"radial_slide vertex {vid} lies on the axis")
                sliding[vid] = rule
            elif kind == "fix_director_radial":
                if vid in fixed_n or vid in radial_n:
                    raise ValidationError(f"Conflicting fixed directors at {vid}")
                axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
                v = X[vid] - center
                radial = v - np.dot(v, axis) * axis
                if np.linalg.norm(radial) <= 1e-9:
                    raise ValidationError(f"fix_director_radial vertex {vid} lies on the axis")
                vec = radial / np.linalg.norm(radial) * (1 if rule["orientation"] == "outward" else -1)
                radial_n[vid] = vec
                if np.linalg.norm(np.asarray(vertices[vid]["n"]) - vec) > config["tolerances"]["boundary_director_angle"] + 1e-8:
                    raise ValidationError(f"Initial director violates fix_director_radial at {vid}")
    for vid, rule in cylindrical.items():
        if len(fixed[vid]) == 3:
            raise ValidationError(f"Cylindrical constraint duplicates full position fixing at {vid}")
    for gid in {rule["group"] for rule in config["boundary_conditions"] if rule["type"] == "fix_cylinder_intersection"}:
        rule = next(r for r in config["boundary_conditions"] if r["type"] == "fix_cylinder_intersection" and r["group"] == gid)
        vids = groups[gid]["vertex_ids"]
        c, t, p, _, R_t, r_p = intersection_frame(rule, [X[v] for v in vids])
        tol = config["tolerances"]["boundary_radius"]
        for vid in vids:
            v = X[vid] - c
            if (abs(np.linalg.norm(v - np.dot(v, t) * t) - R_t) > tol
                    or abs(np.linalg.norm(v - np.dot(v, p) * p) - r_p) > tol or np.dot(v, p) <= 0):
                raise ValidationError(f"Initial throat is off the cylinder intersection at {vid}")
            if fixed[vid]:
                raise ValidationError(f"fix_cylinder_intersection combined with fix_position at {vid}")
    for vid in sliding:
        if fixed[vid]:
            raise ValidationError(f"radial_slide combined with fix_position at {vid}")
    # A radial director stays radial only if the vertex cannot leave its ray.
    for vid, vec in radial_n.items():
        if vid not in sliding and len(fixed[vid]) != 3:
            raise ValidationError(f"fix_director_radial at {vid} requires radial_slide or a fully fixed position")
        if vid in fixed_n and np.linalg.norm(fixed_n[vid] - vec) > 1e-8:
            raise ValidationError(f"Conflicting fixed directors at {vid}")
        fixed_n[vid] = vec
    for rule in config["boundary_conditions"]:
        kind = rule["type"]
        for vid in groups[rule["group"]].get("vertex_ids", []):
            if kind == "position_spring" and len(fixed[vid]) == 3:
                raise ValidationError(f"Position spring acts on fully fixed vertex {vid}")
            if kind == "director_spring" and vid in fixed_n:
                raise ValidationError(f"Director spring acts on fixed director {vid}")
            if kind == "radial_spring" and vid in cylindrical:
                raise ValidationError(f"Radial spring duplicates fixed radius at {vid}")
    seen = set()
    for load in config["loads"]["nodal_forces"]:
        vid = load["vertex_id"]
        if vid not in vertices or vid in seen:
            raise ValidationError(f"Unknown or repeated nodal force vertex {vid}")
        seen.add(vid)
        if any(abs(load["force"][k]) > 0 for k in fixed[vid]):
            raise ValidationError(f"Nodal force acts along fixed component at {vid}")
    seen = set()
    for load in config["loads"]["face_tractions"]:
        gid = load["group"]
        if gid in seen or gid not in groups or groups[gid]["kind"] != "face_region" or not groups[gid].get("triangle_ids"):
            raise ValidationError(f"Invalid or repeated face traction group {gid}")
        seen.add(gid)
    for name, z in (() if is_tube(config) else (("outer_top", 1), ("outer_bottom", -1))):
        for vid in groups[name]["vertex_ids"]:
            pos = X[vid]
            if abs(np.hypot(*pos[:2]) - config["geometry"]["outer_radius"]) > 1e-7 or abs(pos[2] - z * config["geometry"]["far_field_half_spacing"]) > 1e-7:
                raise ValidationError(f"{name} has incorrect geometry at {vid}")
    # A free flat throat (no fix_cylindrical BC) relaxes away from pore_radius.
    pinned = any(r["type"] == "fix_cylindrical" and r["group"] == "throat" for r in config["boundary_conditions"])
    for vid in ([] if is_tube(config) or not pinned else groups["throat"]["vertex_ids"]):
        pos = X[vid]
        if abs(np.hypot(*pos[:2]) - config["geometry"]["pore_radius"]) > 1e-7 or abs(pos[2]) > 1e-7:
            raise ValidationError(f"Throat geometry mismatch at {vid}")
    # Linearized response to a global translation t and rotation omega.
    rigid_rows = []
    for vid, components in fixed.items():
        x = X[vid]
        for k in components:
            basis = np.eye(3)[k]
            rigid_rows.append(np.r_[basis, np.cross(x, basis)])
    for vid, vec in fixed_n.items():
        for basis in np.eye(3):
            rigid_rows.append(np.r_[np.zeros(3), np.cross(vec, basis)])
    for vid, rule in cylindrical.items():
        axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
        v = X[vid] - center
        radial = v - np.dot(v, axis) * axis
        radial /= np.linalg.norm(radial)
        for basis in (axis, radial):
            rigid_rows.append(np.r_[basis, np.cross(X[vid], basis)])
    for vid, rule in saddle.items():
        c, t, p = (np.asarray(rule[k], float) for k in ("center", "tube_axis", "pore_axis"))
        v = X[vid] - c
        for normal in (v - np.dot(v, t) * t, v - np.dot(v, p) * p):
            normal = normal / np.linalg.norm(normal)
            rigid_rows.append(np.r_[normal, np.cross(X[vid], normal)])
    for vid, rule in sliding.items():
        axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
        v = X[vid] - center
        radial = v - np.dot(v, axis) * axis
        radial /= np.linalg.norm(radial)
        for basis in (axis, np.cross(axis, radial)):
            rigid_rows.append(np.r_[basis, np.cross(X[vid], basis)])
    if not rigid_rows or np.linalg.matrix_rank(np.asarray(rigid_rows), tol=1e-9) < 6:
        raise ValidationError("Boundary conditions leave global translation or rotation modes free")
    return {"fixed_position": fixed, "fixed_director": fixed_n}


def validate_state(config: dict, mesh: dict, state: dict, reference: dict | None = None,
                   initial_positions: dict | None = None) -> tuple[dict, dict]:
    validate_schema(state, "state")
    if state["mesh_id"] != mesh["mesh_id"]:
        raise ValidationError("state.mesh_id does not match mesh.mesh_id")
    groups = validate_topology(mesh, is_tube(config))
    n = np.asarray([v["n"] for v in state["vertices"]])
    if np.max(np.abs(np.linalg.norm(n, axis=1) - 1)) > config["tolerances"]["director_unit"] + 1e-12:
        raise ValidationError("Initial directors are not unit vectors")
    original_vertices = {v["id"]: v for v in state["vertices"]}
    original_triangles = {t["id"]: t for t in state.get("triangles", [])}
    X0 = (None if initial_positions is None
          else np.asarray([initial_positions[name] for name in mesh["vertices"]], dtype=float))
    computed, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"], X0)
    validate_boundaries(config, mesh, computed, groups, initial_positions)
    if float(np.min(arrays["quality"])) < config["tolerances"]["min_triangle_quality"]:
        i = int(np.argmin(arrays["quality"]))
        raise ValidationError(f"Triangle {arrays['triangle_ids'][i]} quality is below min_triangle_quality")
    if np.any(arrays["h"] <= config["numerics"]["h_min"]):
        i = int(np.argmin(arrays["h"]))
        raise ValidationError(f"Thickness at {arrays['ids'][i]} is {arrays['h'][i]:.6g}, below h_min")
    if reference is not None:
        validate_schema(reference, "reference")
        if reference["mesh_id"] != mesh["mesh_id"]:
            raise ValidationError("reference.mesh_id does not match mesh.mesh_id")
    computed_by_id = {v["id"]: v for v in computed["vertices"]}
    for name, old in original_vertices.items():
        new = computed_by_id[name]
        for field in ("J_n_lump", "alpha", "h", "Y", "tilt_norm"):
            if field in old and not np.allclose(old[field], new[field], rtol=1e-8, atol=1e-9):
                raise ValidationError(f"Stale computed field {field} at vertex {name}")
    for triangle in computed["triangles"]:
        old = original_triangles.get(triangle["id"], {})
        for field in ("area", "N", "J_n", "alpha", "quality"):
            if field in old and not np.allclose(old[field], triangle[field], rtol=1e-8, atol=1e-9):
                raise ValidationError(f"Stale computed field {field} at triangle {triangle['id']}")
    if original_triangles and set(original_triangles) != set(arrays["triangle_ids"]):
        raise ValidationError("state.triangles contains unknown or missing triangles")
    if len(original_triangles) != len(state.get("triangles", [])):
        raise ValidationError("state.triangles contains duplicate IDs")
    return computed, arrays
