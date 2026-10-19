"""P1 director-splay/tilt/stretch energy and analytic Cartesian derivatives."""

from __future__ import annotations

import numpy as np

from .formats import ValidationError
from .geometry import far_field_alpha, thickness
from .pressure import enclosed_volume_and_gradient


def _geometry(X, n, alpha, faces, h0):
    x = X[faces]
    e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    C = np.cross(e1, e2)
    L = np.linalg.norm(C, axis=1)
    if np.any(L <= 1e-12):
        raise ValidationError("Zero or near-zero neutral triangle area")
    A, N = L / 2, C / L[:, None]
    d = np.stack((x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]), axis=1)
    Bvec = np.cross(d, n[faces]).sum(axis=1)
    J = np.einsum("ij,ij->i", C, Bvec) / L**2
    W, S = np.zeros(len(X)), np.zeros(len(X))
    for k in range(3):
        np.add.at(W, faces[:, k], A)
        np.add.at(S, faces[:, k], A * J)
    if np.any(W <= 0):
        raise ValidationError("Isolated neutral vertex")
    if np.any(alpha <= -1):
        raise ValidationError("Area strain alpha must exceed -1")
    Jl = S / W
    h = thickness(h0, alpha, Jl)
    return dict(A=A, N=N, C=C, L=L, d=d, Bvec=Bvec, J=J,
                W=W, Jl=Jl, h=h, Y=X + h[:, None] * n)


def _scatter(target, faces, values):
    for k in range(3):
        np.add.at(target, faces[:, k], values[:, k])


def _boundary(config, mesh, X, n, X0, gx, gn):
    ids = {name: i for i, name in enumerate(mesh["vertices"])}
    groups = {g["id"]: g for g in mesh["groups"]}
    energy = 0.0
    nodes = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    for rule in config["boundary_conditions"]:
        kind = rule["type"]
        if not kind.endswith("spring"):
            continue
        edges = np.asarray([[ids[a], ids[b]] for a, b in groups[rule["group"]]["edge_vertex_ids"]], dtype=int)
        a, b = edges[:, 0], edges[:, 1]
        edge = X[b] - X[a]
        length = np.linalg.norm(edge, axis=1)
        if np.any(length <= 1e-12):
            raise ValidationError("Zero-length boundary edge")
        density = np.zeros(len(edges))
        ga, gb = np.zeros((len(edges), 3)), np.zeros((len(edges), 3))
        for t in nodes:
            w0, w1 = 1 - t, t
            if kind == "director_spring":
                v = w0 * n[a] + w1 * n[b] - np.asarray(rule["vector"])
                density += np.sum(v * v, axis=1) / 2
                local = rule["stiffness"] * length[:, None] * v / 2
                np.add.at(gn, a, w0 * local)
                np.add.at(gn, b, w1 * local)
            elif kind == "position_spring":
                target = (w0 * X0[a] + w1 * X0[b]) if rule["target"] == "initial" else np.asarray(rule["target"])
                v = w0 * X[a] + w1 * X[b] - target
                density += np.sum(v * v, axis=1) / 2
                local = rule["stiffness"] * length[:, None] * v / 2
                ga += w0 * local
                gb += w1 * local
            else:
                axis, center = np.asarray(rule["axis"]), np.asarray(rule["center"])
                v = w0 * X[a] + w1 * X[b] - center
                radial = v - np.einsum("ij,j->i", v, axis)[:, None] * axis
                radius = np.linalg.norm(radial, axis=1)
                if np.any(radius <= 1e-12):
                    raise ValidationError("Radial spring reaches its axis")
                residual = radius - rule["radius"]
                density += residual**2 / 2
                local = (rule["stiffness"] * length * residual / (2 * radius))[:, None] * radial
                ga += w0 * local
                gb += w1 * local
        energy += float(rule["stiffness"] * np.dot(length, density / 2))
        edge_force = (rule["stiffness"] * density / (2 * length))[:, None] * edge
        np.add.at(gx, a, ga - edge_force)
        np.add.at(gx, b, gb + edge_force)
    return energy


def mesh_regularization_reference(faces, X0):
    """Geometry fixed for the entire run, shared by repeated trial evaluations."""
    x = X0[faces]
    cross = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    normals = np.zeros_like(X0)
    for k in range(3):
        np.add.at(normals, faces[:, k], cross)
    length = np.linalg.norm(normals, axis=1)
    normals /= length[:, None]
    edge_faces = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edge_area = np.tile(area / 3, 3)
    edges, inverse = np.unique(np.sort(edge_faces, axis=1), axis=0, return_inverse=True)
    dual_area = np.bincount(inverse, weights=edge_area, minlength=len(edges))
    a, b = edges[:, 0], edges[:, 1]
    length2 = np.sum((X0[b] - X0[a])**2, axis=1)
    tangent_normal = normals[a] + normals[b]
    tangent_normal /= np.linalg.norm(tangent_normal, axis=1)[:, None]
    return a, b, tangent_normal, dual_area / length2


def _mesh_regularization(config, faces, X, X0, gx, weight, reference=None):
    """Weak fixed-reference tangent gauge; zero for rigidly undeformed mesh."""
    if weight <= 0:
        return 0.0
    a, b, tangent_normal, base_factor = (
        mesh_regularization_reference(faces, X0) if reference is None else reference)
    displacement = (X[b] - X[a]) - (X0[b] - X0[a])
    tangent = displacement - np.sum(displacement * tangent_normal, axis=1)[:, None] * tangent_normal
    gamma = 0.01 * config["material"]["k_t"] * weight
    factor = gamma * base_factor
    force = factor[:, None] * tangent
    np.add.at(gx, a, -force)
    np.add.at(gx, b, force)
    return float(np.dot(factor, np.sum(tangent * tangent, axis=1)) / 2)


def energy_and_gradient(config, mesh, X, n, alpha, X0, A_flat,
                        closure=None, k_c=0.0, delta=None, mesh_weight=0.0,
                        mesh_reference=None, pressure_value=0.0,
                        extra_X=None, cap_faces=None):
    """Return (energy components, dF/dX, dF/dn, dF/dalpha, geometric fields)."""
    ids = {name: i for i, name in enumerate(mesh["vertices"])}
    faces = np.asarray([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]], dtype=int)
    X, n, X0 = np.asarray(X, float), np.asarray(n, float), np.asarray(X0, float)
    alpha = np.asarray(alpha, float)
    h0 = config["material"]["h0"]
    z = _geometry(X, n, alpha, faces, h0)
    A, N, J, h, Y = (z[k] for k in ("A", "N", "J", "h", "Y"))
    B, kt, J0, sigma, K_a = (config["material"][k] for k in ("B", "k_t", "J0", "sigma_m", "K_a"))
    # Lumped nodal measure M_i; sigma_m acts on the lipid number
    # N = sum M_i/(a0(1+alpha_i)), K_a on the area per lipid. Both are
    # measured relative to the uniform flat reference at alpha_inf.
    alpha_inf = far_field_alpha(config["material"])
    M = z["W"] / 3
    lipid = 1 / (1 + alpha)
    nf = n[faces]
    nbar = nf.mean(axis=1)
    variance = np.sum((nf - nbar[:, None])**2, axis=(1, 2)) / 12
    tilt_density = kt / 2 * (np.sum((nbar - N)**2, axis=1) + variance)
    splay_density = B / 2 * ((J - J0)**2 - J0**2)
    components = {"membrane_excess": float(np.dot(A, splay_density + tilt_density)),
                  "stretch": float(K_a / 2 * (np.dot(M, alpha * alpha) - A_flat * alpha_inf**2)),
                  "tension": float(sigma * (np.dot(M, lipid) - A_flat / (1 + alpha_inf))),
                  "closure": 0.0, "mesh": 0.0, "boundary": 0.0, "external": 0.0}
    gx, gn = np.zeros_like(X), np.zeros_like(n)
    galpha = M * (K_a * alpha - sigma * lipid * lipid)
    node_density = K_a / 2 * alpha * alpha + sigma * lipid
    adj_A = splay_density + tilt_density + node_density[faces].sum(axis=1) / 3
    adj_J = A * B * (J - J0)
    adj_N = -kt * A[:, None] * (nbar - N)
    adj_nf = kt * A[:, None, None] * ((nbar - N)[:, None] / 3 + (nf - nbar[:, None]) / 12)
    adj_Y = np.zeros_like(Y)
    closure_active = False
    if closure is not None and k_c > 0:
        eclose, adj_Y_attr, extra_A, gaps = closure.evaluate(Y, A, delta)
        components["closure"] += float(k_c * eclose)
        adj_A += k_c * extra_A
        adj_Y += k_c * adj_Y_attr
        z["gaps"] = gaps
        closure_active = True
    if pressure_value != 0.0:
        V, gradV = enclosed_volume_and_gradient(Y, faces, extra_X, cap_faces)
        components["closure"] += float(pressure_value * V)
        adj_Y += pressure_value * gradV
        z["volume"] = V
        closure_active = True
    if closure_active:
        gx += adj_Y
        gn += h[:, None] * adj_Y
        adj_h = np.einsum("ij,ij->i", adj_Y, n)
        galpha -= h0 * adj_h
        adj_Jl = -(h0 * h0 / 2) * adj_h
        adj_S = adj_Jl / z["W"]
        adj_W = -adj_Jl * z["Jl"] / z["W"]
        face_S = adj_S[faces].sum(axis=1)
        adj_J += A * face_S
        adj_A += J * face_S + adj_W[faces].sum(axis=1)
    L, C, Bvec, d = (z[k] for k in ("L", "C", "Bvec", "d"))
    adj_C = (adj_J / L**2)[:, None] * (Bvec - 2 * J[:, None] * C)
    adj_B = (adj_J / L**2)[:, None] * C
    adj_nf += np.cross(adj_B[:, None, :], d)
    adj_d = np.cross(nf, adj_B[:, None, :])
    adj_x = np.stack((adj_d[:, 1] - adj_d[:, 2], adj_d[:, 2] - adj_d[:, 0],
                      adj_d[:, 0] - adj_d[:, 1]), axis=1)
    adj_C += adj_A[:, None] * N / 2
    adj_C += (adj_N - np.einsum("ij,ij->i", adj_N, N)[:, None] * N) / L[:, None]
    e1, e2 = X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]]
    adj_e1, adj_e2 = np.cross(e2, adj_C), np.cross(adj_C, e1)
    adj_x[:, 0] -= adj_e1 + adj_e2
    adj_x[:, 1] += adj_e1
    adj_x[:, 2] += adj_e2
    _scatter(gx, faces, adj_x)
    _scatter(gn, faces, adj_nf)
    components["mesh"] = _mesh_regularization(config, faces, X, X0, gx,
                                               mesh_weight, mesh_reference)
    components["boundary"] = _boundary(config, mesh, X, n, X0, gx, gn)
    for load in config["loads"]["nodal_forces"]:
        i = ids[load["vertex_id"]]
        force = np.asarray(load["force"])
        components["external"] -= float(np.dot(force, X[i] - X0[i]))
        gx[i] -= force
    face_index = {t["id"]: i for i, t in enumerate(mesh["triangles"])}
    groups = {g["id"]: g for g in mesh["groups"]}
    for load in config["loads"]["face_tractions"]:
        selected = np.asarray([face_index[t] for t in groups[load["group"]]["triangle_ids"]], dtype=int)
        tri = faces[selected]
        e1 = X0[tri[:, 1]] - X0[tri[:, 0]]
        e2 = X0[tri[:, 2]] - X0[tri[:, 0]]
        initial_area = np.linalg.norm(np.cross(e1, e2), axis=1) / 2
        traction = np.asarray(load["traction"])
        displacement = (X[tri] - X0[tri]).mean(axis=1)
        components["external"] -= float(np.dot(initial_area, displacement @ traction))
        for k in range(3):
            np.add.at(gx, tri[:, k], -initial_area[:, None] * traction / 3)
    components["total"] = float(sum(components.values()))
    return components, gx, gn, galpha, z


def terminal_ratio_gradient(config, faces, X, n, alpha, q_ref, face_index, local_index,
                            geometry=None, incident_faces=None):
    """Gradient of q_T,i(1)/q_ref for an active terminal constraint."""
    h0 = config["material"]["h0"]
    z = _geometry(X, n, alpha, faces, h0) if geometry is None else geometry
    face = faces[face_index]
    Y = z["Y"]
    e1, e2 = Y[face[1]] - Y[face[0]], Y[face[2]] - Y[face[0]]
    D = Y[face[local_index]] - X[face[local_index]]
    cross = np.cross(e1, e2)
    adj_Y = np.zeros_like(Y)
    gx = np.zeros_like(X)
    adj_Y[face[local_index]] += cross
    gx[face[local_index]] -= cross
    de1, de2 = np.cross(e2, D), np.cross(D, e1)
    adj_Y[face[0]] -= de1 + de2
    adj_Y[face[1]] += de1
    adj_Y[face[2]] += de2
    gx += adj_Y
    gn = z["h"][:, None] * adj_Y
    adj_h = np.einsum("ij,ij->i", adj_Y, n)
    galpha = -h0 * adj_h
    adj_Jl = -(h0 * h0 / 2) * adj_h
    adj_S = adj_Jl / z["W"]
    adj_W = -adj_Jl * z["Jl"] / z["W"]
    selected = slice(None) if incident_faces is None else incident_faces
    local_faces = faces[selected]
    adj_J = z["A"][selected] * adj_S[local_faces].sum(axis=1)
    adj_A = (z["J"][selected] * adj_S[local_faces].sum(axis=1)
             + adj_W[local_faces].sum(axis=1))
    L, C, J, Bvec, d = (z[k][selected] for k in ("L", "C", "J", "Bvec", "d"))
    adj_C = (adj_J / L**2)[:, None] * (Bvec - 2 * J[:, None] * C)
    adj_B = (adj_J / L**2)[:, None] * C
    nf = n[local_faces]
    adj_nf = np.cross(adj_B[:, None, :], d)
    adj_d = np.cross(nf, adj_B[:, None, :])
    adj_x = np.stack((adj_d[:, 1] - adj_d[:, 2], adj_d[:, 2] - adj_d[:, 0],
                      adj_d[:, 0] - adj_d[:, 1]), axis=1)
    adj_C += adj_A[:, None] * z["N"][selected] / 2
    x = X[local_faces]
    adj_e1 = np.cross(x[:, 2] - x[:, 0], adj_C)
    adj_e2 = np.cross(adj_C, x[:, 1] - x[:, 0])
    adj_x[:, 0] -= adj_e1 + adj_e2
    adj_x[:, 1] += adj_e1
    adj_x[:, 2] += adj_e2
    _scatter(gx, local_faces, adj_x)
    _scatter(gn, local_faces, adj_nf)
    return gx / q_ref, gn / q_ref, galpha / q_ref
