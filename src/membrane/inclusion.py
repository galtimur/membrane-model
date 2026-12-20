"""Cylindrical protein inclusion in a flat bilayer (axisymmetric mesh, two monolayer sheets).

Each monolayer is an annulus between the inclusion wall rho = r_inc and the frame rho = R_out.  The
protein is only a boundary condition on the neutral surface: the inner ring of the top/bottom sheet is
fixed at (rho, z) = (r_inc, +-H/2); the director there is free.  The frame ring is fixed at z = +-h_ff
with the director along -+z.  The sheets are separate mesh components (own lipid scale each).

`write_inclusion(directory, config)` writes mesh/state/midplane for `initialization.mode = "import"`.
The mid surface M0 is the flat polar annulus of `membrane.midplane.generate_midplane`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .formats import write_json
from .geometry import _graded_to
from .midplane import generate_midplane, midplane_document


def profile_height(rho, r_inc, R_out, H, h_ff, decay):
    """Initial neutral-surface height of the top sheet: wall height H/2 -> h_ff at the frame."""
    s, L = rho - r_inc, R_out - r_inc
    f = np.exp(-s / decay) * np.maximum(0.0, 1.0 - s / L) ** 2   # f(L) = f'(L) = 0: flat at the frame
    return h_ff + (H / 2 - h_ff) * f


def generate_inclusion(r_inc: float, R_out: float, H: float, h_ff: float, na: int = 64,
                       first: float = 0.2, last: float = 2.0, decay: float = 1.5):
    """(mesh, state) of the two sheets. Radii graded from the wall (step `first`) to the frame (<= `last`)."""
    if not 0 < r_inc < R_out - 3 * decay:
        raise ValueError("need 0 < r_inc < R_out - 3*decay")
    radii = np.asarray(_graded_to(r_inc, R_out, first, last))
    z_top = profile_height(radii, r_inc, R_out, H, h_ff, decay)
    dz = np.gradient(z_top, radii)
    dz[-1] = 0.0      # the frame ring (last radius) is exactly flat: fix_director (0, 0, -+1) is validated to 1e-8
    vertices, state_vertices, triangles, groups = [], [], [], []
    for tag, sign in (("t", 1.0), ("b", -1.0)):
        order = range(len(radii) - 1, -1, -1) if sign > 0 else range(len(radii))
        start = len(vertices)
        rows = []
        for i in order:
            r, z = radii[i], sign * z_top[i]
            # director points to the tails (toward the mid plane): top (z', -1)/n, bottom (z', +1)/n with z' = dz
            # of the TOP profile (the bottom sheet is its mirror image z -> -z)
            nrm = math.hypot(dz[i], 1.0)
            nr_, nz_ = dz[i] / nrm, -sign / nrm
            ids = []
            for j in range(na):
                th = 2 * math.pi * j / na
                c, s = math.cos(th), math.sin(th)
                vid = f"{tag}{len(rows):04d}_{j:04d}"
                ids.append(vid)
                vertices.append(vid)
                state_vertices.append({"id": vid, "X": [r * c, r * s, z], "n": [nr_ * c, nr_ * s, nz_]})
            rows.append(ids)
        for i in range(len(rows) - 1):
            for j in range(na):
                a, b = rows[i][j], rows[i + 1][j]
                c_, d = rows[i + 1][(j + 1) % na], rows[i][(j + 1) % na]
                triangles.append({"id": f"t{tag}{i:04d}_{j:04d}_a", "vertex_ids": [a, b, c_]})
                triangles.append({"id": f"t{tag}{i:04d}_{j:04d}_b", "vertex_ids": [a, c_, d]})
        outer_row, inner_row = (rows[0], rows[-1]) if sign > 0 else (rows[-1], rows[0])
        for name, ring in (("outer_" + ("top" if sign > 0 else "bottom"), outer_row),
                           ("inclusion_" + ("top" if sign > 0 else "bottom"), inner_row)):
            groups.append({"id": name, "kind": "boundary", "vertex_ids": ring,
                           "edge_vertex_ids": [[ring[j], ring[(j + 1) % na]] for j in range(na)]})
    mesh = {"format": "membrane.mesh", "version": 3, "mesh_id": "inclusion", "vertices": vertices,
            "triangles": triangles, "groups": groups}
    state = {"format": "membrane.state", "version": 3, "mesh_id": "inclusion", "state_id": "initial",
             "vertices": state_vertices}
    return mesh, state


def inclusion_boundary_conditions() -> list[dict]:
    bcs = []
    for g, nz in (("outer_top", -1.0), ("outer_bottom", 1.0)):
        bcs.append({"type": "fix_position", "group": g, "components": ["x", "y", "z"], "value": "initial"})
        bcs.append({"type": "fix_director", "group": g, "vector": [0.0, 0.0, nz]})
    for g in ("inclusion_top", "inclusion_bottom"):
        bcs.append({"type": "fix_position", "group": g, "components": ["x", "y", "z"], "value": "initial"})
    return bcs


def write_inclusion(directory: Path, config: dict, H: float, na: int = 64, **kw) -> dict:
    """Write mesh.json, state.json, midplane.json into `directory`; return the import `initialization` block.

    `config["geometry"]` must carry pore_radius (= r_inc), outer_radius and far_field_half_spacing.
    A_flat is the area of the two flat (polygonal) annuli, the reference level of stretch/tension: both terms
    vanish for the flat state at any sigma_m (A_flat is irrelevant at sigma_m = 0).
    """
    directory = Path(directory)
    g = config["geometry"]
    mesh, state = generate_inclusion(g["pore_radius"], g["outer_radius"], H, g["far_field_half_spacing"], na, **kw)
    P, faces = generate_midplane(config)
    write_json(directory / "inclusion_mesh.json", mesh)
    write_json(directory / "inclusion_state.json", state)
    write_json(directory / "inclusion_midplane.json", midplane_document(P, faces, mesh["mesh_id"]))
    # area of the two flat polygonal annuli of the mesh (na-gon rings): na sin(2 pi/na) (R^2 - r^2); the continuum
    # value 2 pi (R^2 - r^2) is larger by (2 pi/na)^2/6 (0.07% for na = 96), i.e. sigma_m * dA of spurious energy
    A_flat = na * math.sin(2 * math.pi / na) * (g["outer_radius"] ** 2 - g["pore_radius"] ** 2)
    return {"mode": "import", "mesh_file": "inclusion_mesh.json", "state_file": "inclusion_state.json",
            "midplane_file": "inclusion_midplane.json", "A_flat": A_flat}
