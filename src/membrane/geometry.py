"""P1 triangle geometry, lumped splay, thickness and pore/tube generation."""

from __future__ import annotations

import math

import numpy as np

from .formats import ValidationError, read_json, relative_path


def far_field_alpha(material: dict) -> float:
    """Uniform area strain minimizing (K_a/2*alpha^2 + sigma_m)/(1+alpha).

    Stretch K_a/2*alpha^2 is per reference (lipid) area and tension sigma_m
    per lipid; per unit frame area both carry 1/(1+alpha). Stationarity:
    K_a*alpha*(1 + alpha/2) = sigma_m.
    """
    K_a, sigma = material["K_a"], material["sigma_m"]
    return 2 * sigma / K_a / (1 + math.sqrt(1 + 2 * sigma / K_a))


def thickness(h0: float, alpha, J_lump):
    """Linearized volume incompressibility h = h0 - h0*alpha + h0^2/2*J_n,
    J_n = -div_s n."""
    return h0 - h0 * alpha + h0 * h0 * J_lump / 2


def face_areas(X, faces):
    """Per-triangle area from vertex positions."""
    x = X[faces]
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return np.linalg.norm(cross, axis=1) / 2


def face_components(faces):
    """Connected-component label of every triangle (vertex-sharing), numbered
    in order of first appearance in `faces`. Each component (monolayer sheet)
    carries its own lipid-number scale s."""
    faces = np.asarray(faces, dtype=int)
    parent = list(range(int(faces.max()) + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces.tolist():
        ra = find(a)
        for v in (b, c):
            rv = find(v)
            if rv != ra:
                parent[rv] = ra
    roots = [find(int(a)) for a in faces[:, 0]]
    labels = {}
    return np.asarray([labels.setdefault(r, len(labels)) for r in roots], dtype=int)


def face_lipid_scale(lipid_scale, component):
    """Per-triangle s from a state's `lipid_scale`: one number (shared by all
    components) or a list with one entry per connected component."""
    count = int(component.max()) + 1
    s = np.atleast_1d(np.asarray(lipid_scale, float))
    if s.size == 1:
        s = np.full(count, s[0])
    if s.size != count:
        raise ValidationError(f"lipid_scale has {s.size} entries for {count} mesh components")
    if np.any(s <= 0):
        raise ValidationError("lipid_scale must be positive")
    return s[component]


def reference_face_areas(X0, faces, material: dict):
    """Per-triangle zero-strain reference area A0 of the initial lipid content.

    alpha_T = A_T/(s*A0_T) - 1 with the reservoir lipid-number scale s of
    the triangle's component (state["lipid_scale"], 1 initially). The as-generated/as-given mesh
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


def generate_belt(config: dict) -> tuple[dict, dict]:
    """Pore with a hydrophobic belt (geometry.belt_half_height = L).

    The two monolayers are separate sheets. Each one bends from its far-field
    height +-half down to a free edge ring on the cylinder rho = r at z = +-L
    (smoothstep over rim_radial_extent). The edge rings are fixed by
    fix_cylindrical (radius r, axial +-L), so L and r are boundary values;
    the belt itself is the energy W_h(L, r) (belt.py) and the water cylinder
    is excluded for tail ends (belt_wall.py). Groups: belt_top/belt_bottom
    (edge rings), outer_top/outer_bottom (far field).
    """
    g = config["geometry"]
    extent = config["geometry_init"]["rim_radial_extent"]
    res = config["mesh_resolution"]
    r, outer, half = g["pore_radius"], g["outer_radius"], g["far_field_half_spacing"]
    L = g["belt_half_height"]
    seed_radius = config["geometry_init"].get("seed_radius")
    vertical_seed = config["geometry_init"].get("seed") == "vertical"
    interpolated_seed = config["geometry_init"].get("seed") == "interpolated"
    h0 = config["material"]["h0"]
    if not 0 < L < half:
        raise ValidationError("geometry.belt_half_height must lie in (0, far_field_half_spacing)")
    join = r + extent
    if outer <= join:
        raise ValidationError("geometry.outer_radius must exceed pore_radius + rim_radial_extent")
    nf, nr, na = (res[k] for k in ("flat_meridional_intervals", "rim_meridional_intervals", "azimuthal_intervals"))
    # Transition rings from the edge (first spacing = edge arc length) to the join,
    # then the flat sheet coarsening toward the frame.
    radii = graded_radii(r, join, nr, 2 * math.pi * r / na)
    radii += graded_radii(join, outer, nf, extent * math.pi / nr)[1:]

    def height(rho):
        t = min(max((rho - r) / extent, 0.0), 1.0)
        return L + (half - L) * (3 * t * t - 2 * t**3), (half - L) * 6 * t * (1 - t) / extent, t

    vertices, state_vertices, triangles = [], [], []
    rings = {}
    for side, sign in (("top", 1.0), ("bottom", -1.0)):
        start = len(vertices)
        for i, rho in enumerate(radii):
            z, dz, t = height(rho)
            z, dz = sign * z, sign * dz
            # Seed director: at the edge the tail reaches the mid surface z = 0
            # at distance h0 (ratio L/h0 down, sqrt(h0^2-L^2)/h0 outward);
            # in the flat far field it points straight to the midplane. The
            # solver relaxes it; the seed only keeps the initial tails off the wall.
            out, down = (math.sqrt(max(h0 * h0 - L * L, 0.0)) / h0, L / h0)
            # Optional (geometry_init.seed_radius): the outward tilt fades as
            # rho/seed_radius near a small hole, so div n ~ n_r/rho stays finite.
            fade = min(1.0, rho / seed_radius) if seed_radius else 1.0
            if vertical_seed:
                # Flat sheet with a hole cut out: directors are normal to the plane.
                a_, b_ = 0.0, 1.0
            elif interpolated_seed:
                # Analytic interpolation in L: the edge tail reaches the midplane,
                # sin(theta_edge) = sqrt(1 - (L/h0)^2) (vertical at L = h0,
                # horizontal at L = 0), decaying to vertical over the transition.
                # The radial part carries rho/(rho + c), c = rim_radial_extent, so the
                # 1/rho divergence of n_r stays bounded for small holes.
                s_edge = math.sqrt(max(0.0, 1.0 - (L / h0) ** 2))
                s_ = s_edge * (1 - t) ** 2 * rho / (rho + extent)
                a_, b_ = s_, math.sqrt(max(0.0, 1.0 - s_ * s_))
            else:
                a_, b_ = (1 - t) * out * fade + t * 0.0, (1 - t) * down + t * 1.0
            norm = math.hypot(a_, b_)
            nr_, nz_ = a_ / norm, -sign * b_ / norm
            for j in range(na):
                theta = 2 * math.pi * j / na
                c, s = math.cos(theta), math.sin(theta)
                vertex_id = f"{side[0]}{i:04d}_{j:04d}"
                vertices.append(vertex_id)
                state_vertices.append({"id": vertex_id, "X": [rho * c, rho * s, z],
                                       "n": [nr_ * c, nr_ * s, nz_]})
        rings[side] = start
        for i in range(len(radii) - 1):
            for j in range(na):
                a = start + i * na + j
                b = start + (i + 1) * na + j
                c_ = start + (i + 1) * na + (j + 1) % na
                d = start + i * na + (j + 1) % na
                # Winding: the neutral normal (right-hand rule) must follow the
                # director, +z for the bottom sheet and -z for the top one.
                first, second = ([a, b, c_], [a, c_, d]) if side == "bottom" else ([a, c_, b], [a, d, c_])
                triangles.append({"id": f"t{side[0]}{i:04d}_{j:04d}_a", "vertex_ids": [vertices[v] for v in first]})
                triangles.append({"id": f"t{side[0]}{i:04d}_{j:04d}_b", "vertex_ids": [vertices[v] for v in second]})

    def loop(start: int, index: int, name: str, kind: str) -> dict:
        ring = vertices[start + index * na:start + (index + 1) * na]
        return {"id": name, "kind": kind, "vertex_ids": ring,
                "edge_vertex_ids": [[ring[j], ring[(j + 1) % na]] for j in range(na)]}

    m = len(radii) - 1
    mesh = {"format": "membrane.mesh", "version": 3, "mesh_id": "belt", "vertices": vertices,
            "triangles": triangles,
            "groups": [loop(rings["top"], 0, "belt_top", "boundary"),
                       loop(rings["top"], m, "outer_top", "boundary"),
                       loop(rings["bottom"], 0, "belt_bottom", "boundary"),
                       loop(rings["bottom"], m, "outer_bottom", "boundary")]}
    state = {"format": "membrane.state", "version": 3, "mesh_id": "belt", "state_id": "initial",
             "vertices": state_vertices}
    return mesh, state


def generate_pore(config: dict) -> tuple[dict, dict]:
    if "belt_half_height" in config["geometry"]:
        return generate_belt(config)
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

    mesh = {"format": "membrane.mesh", "version": 3, "mesh_id": "pore", "vertices": vertices,
            "triangles": triangles, "groups": [loop(0, "outer_top", "boundary"),
                                            loop(nf + nr // 2, "throat", "interior_loop"),
                                            loop(count_r - 1, "outer_bottom", "boundary")]}
    state = {"format": "membrane.state", "version": 3, "mesh_id": "pore", "state_id": "initial", "vertices": state_vertices}
    return mesh, state


def tube_leaflet_radii(R: float, h0: float, material: dict) -> tuple[float, float]:
    """Neutral-surface radii (outer, inner) of a cylindrical bilayer whose
    initial tail ends Y = X + h n both lie on the mid cylinder of radius R.

    With n = -e_r (outer) / +e_r (inner) on a cylinder of radius r,
    J_n = -div n = +1/r / -1/r, so h = h0(1 - alpha_inf) +- h0^2/(2r) and
    r -+ h = R is a quadratic in r.
    """
    h1 = h0 * (1 - far_field_alpha(material))
    c = h0 * h0 / 2
    outer = ((R + h1) + math.sqrt((R + h1) ** 2 + 4 * c)) / 2
    inner = ((R - h1) + math.sqrt((R - h1) ** 2 + 4 * c)) / 2
    return outer, inner


BASE_RADIUS_SPREAD = 0.15  # nm, admissible variation of a base tube's radius along z


def _base_tube_radii(config: dict, base_dir) -> tuple[float, float, float]:
    """(R_t, r_out, r_in) of the last state of a converged pore-free tube run:
    mean radii of the tail ends and of the two sheets over the central half
    of the tube. The tube must be uniform along z to BASE_RADIUS_SPREAD."""
    directory = relative_path(base_dir, config["initialization"]["base_run"])
    trajectory = read_json(directory / "trajectory.json")
    base_config = read_json(relative_path(directory, trajectory["config_file"]))
    if (base_config["initialization"]["mode"] != "generate_tube" or "pore" in base_config["geometry"]):
        raise ValidationError("initialization.base_run must be a pore-free generate_tube run")
    length = config["geometry"]["tube_length"]
    if abs(base_config["geometry"]["tube_length"] - length) > 1e-9:
        raise ValidationError("base_run tube_length differs from geometry.tube_length")
    state = read_json(relative_path(directory, trajectory["states"][-1]["state_file"]))
    X = np.asarray([v["X"] for v in state["vertices"]], float)
    n = np.asarray([v["n"] for v in state["vertices"]], float)
    if "Y" in state["vertices"][0]:
        Y = np.asarray([v["Y"] for v in state["vertices"]], float)
    else:
        raise ValidationError("base_run state lacks computed tail ends Y")
    r, rY = np.hypot(X[:, 0], X[:, 1]), np.hypot(Y[:, 0], Y[:, 1])
    outer = np.einsum("ij,ij->i", n[:, :2], X[:, :2]) < 0
    bins = np.clip(((X[:, 2] / length + 0.5) * 10).astype(int), 0, 9)
    for sheet, name in ((outer, "outer"), (~outer, "inner")):
        means = [r[sheet & (bins == b)].mean() for b in range(10) if np.any(sheet & (bins == b))]
        if max(means) - min(means) > BASE_RADIUS_SPREAD:
            raise ValidationError(f"base_run {name} sheet radius varies by {max(means) - min(means):.3g} nm "
                                  f"along z (> {BASE_RADIUS_SPREAD} nm); continue the base run")
    central = np.abs(X[:, 2]) < length / 4
    return float(rY[central].mean()), float(r[central & outer].mean()), float(r[central & ~outer].mean())


def tube_parameters(config: dict, base_dir=None) -> tuple[float, float, float]:
    """(R_t, r_out, r_in): mid-cylinder and sheet radii of a generated tube,
    measured from `initialization.base_run` or derived from tube_radius."""
    if config["initialization"].get("base_run"):
        return _base_tube_radii(config, base_dir)
    R, h0 = config["geometry"]["tube_radius"], config["material"]["h0"]
    if R <= 2 * h0:
        raise ValidationError("geometry.tube_radius must exceed 2*h0")
    return (R, *tube_leaflet_radii(R, h0, config["material"]))


def generate_tube(config: dict, base_dir=None) -> tuple[dict, dict]:
    """Cylindrical bilayer along z: two coaxial monolayer sheets (outer with
    director -e_r, inner with +e_r), each an open cylinder of length L with
    a boundary ring at z = +-L/2. The sheets are separate mesh components.
    With geometry.pore the sheets are joined through a pore rim instead."""
    if "pore" in config["geometry"]:
        return generate_tube_pore(config, base_dir)
    g, resolution = config["geometry"], config["mesh_resolution"]
    length = g["tube_length"]
    nz, na = resolution["axial_intervals"], resolution["azimuthal_intervals"]
    _, *radii = tube_parameters(config, base_dir)
    vertices, state_vertices, triangles, groups = [], [], [], []
    for prefix, name, r, sign in (("o", "outer_leaflet", radii[0], -1.0), ("i", "inner_leaflet", radii[1], 1.0)):
        start = len(vertices)
        for k in range(nz + 1):
            z = length * (k / nz - 0.5)
            for j in range(na):
                theta = 2 * math.pi * j / na
                c, s = math.cos(theta), math.sin(theta)
                vertex_id = f"{prefix}{k:04d}_{j:04d}"
                vertices.append(vertex_id)
                state_vertices.append({"id": vertex_id, "X": [r * c, r * s, z], "n": [sign * c, sign * s, 0.0]})
        def ring(k, j):
            return vertices[start + k * na + j % na]
        for k in range(nz):
            for j in range(na):
                a, b, c, d = ring(k, j), ring(k + 1, j), ring(k + 1, j + 1), ring(k, j + 1)
                # Alternate the diagonal by row (no helical bias). Order
                # (a, b, c) has normal -e_r; the face normal must point along
                # the director (into the bilayer), so the inner sheet is flipped.
                pair = ([a, b, c], [a, c, d]) if k % 2 == 0 else ([a, b, d], [b, c, d])
                for tag, tri in zip("ab", pair):
                    triangles.append({"id": f"t{prefix}{k:04d}_{j:04d}_{tag}",
                                      "vertex_ids": tri if sign < 0 else tri[::-1]})
        for k, end in ((0, "bottom"), (nz, "top")):
            loop = [ring(k, j) for j in range(na)]
            groups.append({"id": f"{name}_{end}", "kind": "boundary", "vertex_ids": loop,
                           "edge_vertex_ids": [[loop[j], loop[(j + 1) % na]] for j in range(na)]})
    mesh = {"format": "membrane.mesh", "version": 3, "mesh_id": "tube", "vertices": vertices,
            "triangles": triangles, "groups": groups}
    state = {"format": "membrane.state", "version": 3, "mesh_id": "tube", "state_id": "initial", "vertices": state_vertices}
    return mesh, state


def _graded_to(start: float, end: float, first: float, last: float, min_count: int = 1) -> list[float]:
    """Graded points from start to end (first step `first`, geometric growth)
    with the fewest intervals (at least `min_count`) whose last step does not
    exceed `last`."""
    for count in range(min_count, 400):
        points = graded_radii(start, end, count, first)
        if points[-1] - points[-2] <= last + 1e-12:
            return points
    raise ValidationError("Cannot grade the pore patch; check the mesh resolution")


def generate_tube_pore(config: dict, base_dir=None) -> tuple[dict, dict]:
    """Cylindrical bilayer with a pore through its wall at theta = 0, z = 0
    (pore axis +x). Both sheets are built on the unrolled cylinder (arc
    length p = R_t*theta at the mid radius, z): a structured grid with a
    square of pore_patch_intervals cells removed around the pore, a patch of
    rings from the rim junction circle (8m nodes, polar rings, one 2:1
    coarsening, then rings morphing linearly from that circle to the square)
    and a half-elliptic rim joining the two sheets as in `generate_pore`.
    The throat ring lies exactly on the intersection of the mid cylinder
    (radius R_t about z) and the pore cylinder (radius pore.radius about x):
    the pore radius is the throat's distance from the pore axis.
    """
    g, res = config["geometry"], config["mesh_resolution"]
    length, r_p, extent = g["tube_length"], g["pore"]["radius"], g["pore"]["rim_extent"]
    nz, nu = res["axial_intervals"], res["azimuthal_intervals"]
    nr, m = res["rim_meridional_intervals"], res["pore_patch_intervals"]
    R_t, r_out, r_in = tube_parameters(config, base_dir)
    d_out, d_in = r_out - R_t, R_t - r_in
    hg, hz, half = 2 * math.pi * R_t / nu, length / nz, m // 2
    a_min = half * min(hg, hz)
    rho_j = r_p + extent
    if nz % 2 or m % 2 or nr % 2:
        raise ValidationError("axial_intervals, pore_patch_intervals and rim_meridional_intervals must be even")
    if m > nu - 4 or m > nz - 4:
        raise ValidationError("pore_patch_intervals must leave at least 2 grid cells around the patch")
    if a_min < rho_j + max(hg, hz):
        raise ValidationError("pore patch too small for pore.radius + pore.rim_extent; increase pore_patch_intervals")
    if r_p >= R_t:
        raise ValidationError("pore.radius must be smaller than the tube radius")

    nodes = []  # (id, p, v, kind, extra)
    def node(name, p, v, kind, extra=None):
        nodes.append((name, p, v, kind, extra))
        return name
    triangles = []
    def tri(a, b, c, region):
        triangles.append(([a, b, c], region))

    def signed(j):
        return (j + nu // 2) % nu - nu // 2

    # Square patch boundary (counterclockwise from angle 0), grid (k', j').
    square = ([(k, half) for k in range(0, half)] + [(half, j) for j in range(half, -half, -1)]
              + [(k, -half) for k in range(half, -half, -1)] + [(-half, j) for j in range(-half, half)]
              + [(k, half) for k in range(-half, 0)])
    # Ring geometry shared by both sheets.
    s0 = extent * math.pi / nr
    rho_d = rho_j + 0.35 * (a_min - rho_j)
    polar = _graded_to(rho_j, rho_d, s0, 2 * math.pi * rho_d / (8 * m))
    step = polar[-1] - polar[-2]
    # At least one ring between the 2:1 coarsening and the square.
    blend = _graded_to(0.0, a_min - rho_d, 1.2 * step, max(hg, hz), min_count=2)
    blend = [b / (a_min - rho_d) for b in blend][1:]
    corner = [((j * hg, k * hz)) for k, j in square]
    region_of = {}
    sheets = {}
    for pre, sheet in (("o", "outer"), ("i", "inner")):
        grid = {}
        for k in range(nz + 1):
            for j in range(nu):
                kk, jj = k - nz // 2, signed(j)
                if abs(kk) < half and abs(jj) < half:
                    continue
                grid[k, j] = node(f"{pre}g{k:04d}_{j:04d}", jj * hg, kk * hz, sheet)
        for k in range(nz):
            for j in range(nu):
                kk, jj = k - nz // 2, signed(j)
                if -half <= kk < half and -half <= jj < half:
                    continue
                a, b, c, d = grid[k, j], grid[k, (j + 1) % nu], grid[k + 1, (j + 1) % nu], grid[k + 1, j]
                pair = ([a, b, c], [a, c, d]) if k % 2 == 0 else ([a, b, d], [b, c, d])
                for t in pair:
                    tri(*t, sheet)
        rings = []
        for i, rho in enumerate(polar):
            rings.append([node(f"{pre}p{i:03d}_{j:04d}", rho * math.cos(math.pi * j / (4 * m)),
                               rho * math.sin(math.pi * j / (4 * m)), sheet) for j in range(8 * m)])
        for i, t in enumerate(blend[:-1]):
            ring = []
            for j in range(4 * m):
                c = (rho_d * math.cos(math.pi * j / (2 * m)), rho_d * math.sin(math.pi * j / (2 * m)))
                ring.append(node(f"{pre}b{i:03d}_{j:04d}", c[0] + t * (corner[j][0] - c[0]),
                                 c[1] + t * (corner[j][1] - c[1]), sheet))
            rings.append(ring)
        rings.append([grid[k + nz // 2, j % nu] for k, j in square])
        sheets[sheet] = rings
        groups_end = [(grid[0, j], grid[nz, j]) for j in range(nu)]
        region_of[sheet] = groups_end
    # Rim: ring 0 is the outer sheet's junction circle, ring nr the inner's.
    rim = [sheets["outer"][0]]
    for k in range(1, nr):
        phi = math.pi * k / nr
        rho = r_p + extent * (1 - math.sin(phi))
        rim.append([node(f"r{k:03d}_{j:04d}", rho * math.cos(math.pi * j / (4 * m)),
                         rho * math.sin(math.pi * j / (4 * m)), "rim", (phi, j)) for j in range(8 * m)])
    rim.append(sheets["inner"][0])

    def connect(inner, outer, region):
        if len(inner) == len(outer):
            count = len(inner)
            for j in range(count):
                a, b = inner[j], inner[(j + 1) % count]
                c, d = outer[(j + 1) % count], outer[j]
                tri(a, c, d, region)
                tri(a, b, c, region)
        else:
            count = len(outer)
            for j in range(count):
                i0, i1, i2 = inner[2 * j], inner[2 * j + 1], inner[(2 * j + 2) % len(inner)]
                o0, o1 = outer[j], outer[(j + 1) % count]
                tri(i0, i1, o0, region)
                tri(i1, o1, o0, region)
                tri(i1, i2, o1, region)

    for sheet, rings in sheets.items():
        for a, b in zip(rings[:-1], rings[1:]):
            connect(a, b, sheet)
    for k in range(nr):
        connect(rim[k], rim[k + 1], "outer" if k < nr // 2 else "inner")

    # 3D positions and directors.
    position = {}
    director = {}
    for name, p, v, kind, extra in nodes:
        theta = p / R_t
        e_r = np.array([math.cos(theta), math.sin(theta), 0.0])
        if kind in ("outer", "inner"):
            r = r_out if kind == "outer" else r_in
            position[name] = np.array([r * e_r[0], r * e_r[1], v])
            director[name] = -e_r if kind == "outer" else e_r
            continue
        phi, j = extra
        psi = math.pi * j / (4 * m)
        if abs(phi - math.pi / 2) < 1e-12:
            y, z = r_p * math.cos(psi), r_p * math.sin(psi)
            X = np.array([math.sqrt(R_t * R_t - y * y), y, z])
            theta = math.atan2(X[1], X[0])
            e_r = np.array([math.cos(theta), math.sin(theta), 0.0])
        else:
            w = (d_out if phi < math.pi / 2 else d_in) * math.cos(phi)
            X = np.array([(R_t + w) * e_r[0], (R_t + w) * e_r[1], v])
        e_theta = np.array([-e_r[1], e_r[0], 0.0])
        e_rho = math.cos(psi) * e_theta + math.sin(psi) * np.array([0.0, 0.0, 1.0])
        nvec = 1.3 * math.sin(phi) * e_rho - math.cos(phi) * e_r
        position[name] = X
        director[name] = nvec / np.linalg.norm(nvec)
    # Orient every face along its vertices' directors (into the bilayer).
    mesh_triangles, regions = [], {"outer": [], "inner": []}
    for index, (vids, region) in enumerate(triangles):
        x = [position[v] for v in vids]
        normal = np.cross(x[1] - x[0], x[2] - x[0])
        if np.dot(normal, sum(director[v] for v in vids)) < 0:
            vids = vids[::-1]
        tid = f"t{index:06d}"
        mesh_triangles.append({"id": tid, "vertex_ids": vids})
        regions[region].append(tid)
    groups = []
    for sheet in ("outer", "inner"):
        for end, which in (("bottom", 0), ("top", 1)):
            loop = [pair[which] for pair in region_of[sheet]]
            groups.append({"id": f"{sheet}_leaflet_{end}", "kind": "boundary", "vertex_ids": loop,
                           "edge_vertex_ids": [[loop[j], loop[(j + 1) % nu]] for j in range(nu)]})
    throat = rim[nr // 2]
    groups.append({"id": "throat", "kind": "interior_loop", "vertex_ids": throat,
                   "edge_vertex_ids": [[throat[j], throat[(j + 1) % len(throat)]] for j in range(len(throat))]})
    for sheet in ("outer", "inner"):
        groups.append({"id": f"lipid_region_{sheet}", "kind": "face_region", "triangle_ids": regions[sheet]})
    vertices = [name for name, *_ in nodes]
    mesh = {"format": "membrane.mesh", "version": 3, "mesh_id": "tube_pore", "vertices": vertices,
            "triangles": mesh_triangles, "groups": groups}
    state = {"format": "membrane.state", "version": 3, "mesh_id": "tube_pore", "state_id": "initial",
             "vertices": [{"id": name, "X": position[name].tolist(), "n": director[name].tolist()}
                          for name in vertices]}
    return mesh, state


def generate_mesh(config: dict, base_dir=None) -> tuple[dict, dict]:
    """Initial mesh and state of a `generate_*` initialization mode."""
    mode = config["initialization"]["mode"]
    if mode == "generate_pore":
        return generate_pore(config)
    if mode == "generate_tube":
        return generate_tube(config, base_dir)
    raise ValidationError(f"initialization.mode {mode} does not generate a mesh")


def intersection_frame(rule: dict, X0) -> tuple:
    """Frame of a `fix_cylinder_intersection` throat: center c, tube axis t,
    pore axis p (perpendicular to t, pointing to the pore), q = t x p, and
    the tube and pore radii (R_t, r_p) of the initial throat vertices X0."""
    c, t, p = (np.asarray(rule[k], float) for k in ("center", "tube_axis", "pore_axis"))
    if abs(np.dot(t, p)) > 1e-8:
        raise ValidationError("fix_cylinder_intersection: pore_axis must be perpendicular to tube_axis")
    v = np.asarray(X0, float) - c
    R_t = float(np.mean(np.linalg.norm(v - np.outer(v @ t, t), axis=1)))
    r_p = float(np.mean(np.linalg.norm(v - np.outer(v @ p, p), axis=1)))
    if r_p >= R_t:
        raise ValidationError("fix_cylinder_intersection: pore radius must be smaller than the tube radius")
    return c, t, p, np.cross(t, p), R_t, r_p


def intersection_point(frame, psi):
    """Point at angle psi on the intersection of the tube cylinder (radius
    R_t about t) and the pore cylinder (radius r_p about p), on the pore's
    side, and its derivative d/dpsi."""
    c, t, p, q, R_t, r_p = frame
    y, z = r_p * math.cos(psi), r_p * math.sin(psi)
    x = math.sqrt(R_t * R_t - y * y)
    return (c + x * p + y * q + z * t,
            (y * r_p * math.sin(psi) / x) * p - r_p * math.sin(psi) * q + r_p * math.cos(psi) * t)


def intersection_angle(frame, X):
    c, t, _, q, _, _ = frame
    v = np.asarray(X, float) - c
    return math.atan2(float(v @ t), float(v @ q))


def lipid_regions(mesh: dict, faces) -> np.ndarray:
    """Lipid-region label of every triangle; each region has its own
    lipid-number scale s (all at the same sigma_m). Face-region groups named
    `lipid_region_*` (in mesh order) must partition the triangles; without
    them every connected component is a region."""
    named = [g for g in mesh.get("groups", []) if g["id"].startswith("lipid_region_")]
    if not named:
        return face_components(faces)
    index = {t["id"]: i for i, t in enumerate(mesh["triangles"])}
    label = np.full(len(mesh["triangles"]), -1, dtype=int)
    for k, group in enumerate(named):
        if group["kind"] != "face_region":
            raise ValidationError(f"{group['id']} must be a face_region group")
        ids = [index[t] for t in group["triangle_ids"]]
        if np.any(label[ids] >= 0):
            raise ValidationError("lipid_region_* groups overlap")
        label[ids] = k
    if np.any(label < 0):
        raise ValidationError("lipid_region_* groups do not cover every triangle")
    return label


def tail_folds(X, n, h, faces, rel_tol=0.1, normals=None):
    """Diagnostic for tails of one monolayer passing each other.

    The terminal triangle (Y_i = X_i + h_i n_i on the face's shared
    vertices) is measured by its oriented area along its neutral face's
    normal. In a converging fan (the pore rim) this area tends to 0 from
    above; a negative value means neighbouring tail ends crossed. In a
    converged fan the area is O(discretization) noise around zero (about
    -1% of A_T at 20/32/96, down to -5% at the throat at loose tolerances;
    genuine crossings reach -20..-80%), hence the count threshold. Returns (number of
    faces with oriented terminal area < -rel_tol * A_T, total negative
    oriented area in nm^2). Not part of the energy or any barrier.

    `normals` (per face, unit, oriented like the neutral face) replaces the
    neutral face normal N as the projection direction. The solver passes the
    mid-surface normal (`Midplane.leaflet_normals`): the tail ends of both
    leaflets lie on M, and at a pore throat N is nearly perpendicular to M, so
    the projection on N is blind there (flat pore) or tilted (tube).
    """
    x = X[faces]
    y = x + (h[faces])[:, :, None] * n[faces]
    C = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    area = np.linalg.norm(C, axis=1) / 2
    N = C / (2 * area[:, None]) if normals is None else normals
    oriented = np.einsum("ij,ij->i", np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0]), N) / 2
    folded = oriented < -rel_tol * area
    return int(np.sum(folded)), float(-np.sum(np.minimum(oriented, 0.0)))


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
    component = lipid_regions(mesh, faces)
    A0 = face_lipid_scale(state.get("lipid_scale", 1.0), component) * reference_face_areas(X0, faces, material)
    alpha_T = area / A0 - 1
    if np.any(alpha_T <= -1):
        bad = int(np.argmin(alpha_T))
        raise ValidationError(f"Area strain alpha at triangle {t_ids[bad]} is {alpha_T[bad]:.6g}; must exceed -1")
    N = cross / double_area[:, None]
    grad = np.stack((np.cross(N, x[:, 2] - x[:, 1]),
                     np.cross(N, x[:, 0] - x[:, 2]),
                     np.cross(N, x[:, 1] - x[:, 0])), axis=1) / double_area[:, None, None]
    J = -np.einsum("tij,tij->t", n[faces], grad)  # J_n = -div_s n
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
    if all("tail_end" in v for v in state["vertices"]):
        # Curved tails: the tail ends are independent; h is the chord length.
        Y = np.asarray([by_id[name]["tail_end"] for name in ids], float)
        h = np.linalg.norm(Y - X, axis=1)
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
              "triangle_ids": t_ids, "component": component}
    return result, arrays
