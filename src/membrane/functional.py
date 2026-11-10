"""P1 director-splay/tilt/stretch energy and analytic Cartesian derivatives."""

from __future__ import annotations

import numpy as np

from .curved_tails import _curved_tails
from .energy_utils import _scatter
from .formats import ValidationError
from .belt_wall import penetration, wall_al, wall_penalty
from .geometry import far_field_alpha, thickness


def _geometry(X, n, faces, h0, A0):
    x = X[faces]
    e1, e2 = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
    C = np.cross(e1, e2)
    L = np.linalg.norm(C, axis=1)
    if np.any(L <= 1e-12):
        raise ValidationError("Zero or near-zero neutral triangle area")
    A, N = L / 2, C / L[:, None]
    alpha = A / A0 - 1
    if np.any(alpha <= -1):
        raise ValidationError("Area strain alpha must exceed -1")
    d = np.stack((x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]), axis=1)
    Bvec = np.cross(d, n[faces]).sum(axis=1)
    # J_n = -div_s n (positive for a micelle-like, heads-convex bend).
    J = -np.einsum("ij,ij->i", C, Bvec) / L**2
    W, S, T = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X))
    for k in range(3):
        np.add.at(W, faces[:, k], A)
        np.add.at(S, faces[:, k], A * J)
        np.add.at(T, faces[:, k], A * alpha)
    if np.any(W <= 0):
        raise ValidationError("Isolated neutral vertex")
    # Edge normals for the tilt: N_e is the normalized area-weighted sum of
    # the (one or two) faces sharing edge e; face edge k joins corners k, k+1.
    pairs = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2)
    lo, hi = pairs.min(axis=2), pairs.max(axis=2)
    _, edge = np.unique((lo * len(X) + hi).ravel(), return_inverse=True)
    edge = edge.reshape(-1, 3)
    Csum = np.zeros((edge.max() + 1, 3))
    np.add.at(Csum, edge.ravel(), np.repeat(C, 3, axis=0))
    Clen = np.linalg.norm(Csum, axis=1)
    if np.any(Clen <= 1e-12):
        raise ValidationError("Edge normal is undefined due to cancelling adjacent face normals")
    Jl = S / W
    alpha_lump = T / W
    h = thickness(h0, alpha_lump, Jl)
    z = dict(A=A, N=N, C=C, L=L, d=d, Bvec=Bvec, J=J, W=W, Jl=Jl, h=h,
             alpha=alpha, T=T, alpha_lump=alpha_lump,
             edge=edge, Ne=Csum / Clen[:, None], Clen=Clen)
    return z


def mesh_regularization_reference(faces, X0):
    """Reference triangle shapes, fixed for the run: cot of each reference
    angle (opposite edge k -> k+1) and the reference area."""
    x = X0[faces]
    cot = []
    for k in range(3):
        u, v = x[:, k] - x[:, (k + 2) % 3], x[:, (k + 1) % 3] - x[:, (k + 2) % 3]
        cot.append(np.einsum("ij,ij->i", u, v) / np.linalg.norm(np.cross(u, v), axis=1))
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
    return np.stack(cot, axis=1), area


def _mesh_regularization(config, faces, X, X0, gx, weight, reference=None):
    """Conformal (MIPS) shape distortion of every triangle against its
    reference shape, gamma * sum_T A0_T (tr C / (2 det F) - 1).

    Depends only on triangle shape, not on area (that is K_a's job) or on
    position, so for a fluid membrane it is a pure gauge on the mesh's
    shear; it vanishes for any similarity of the reference triangle and
    grows like 1/quality as a triangle degenerates, a smooth barrier
    instead of the hard quality wall. For a linear map of the reference
    triangle, A0 tr C = sum_k cot(theta0_k) |e_k|^2 / 2 and det F = A/A0.
    """
    if weight <= 0:
        return 0.0
    cot, area0 = mesh_regularization_reference(faces, X0) if reference is None else reference
    x = X[faces]
    edges = np.stack([x[:, (k + 1) % 3] - x[:, k] for k in range(3)], axis=1)
    S = np.einsum("tk,tkj,tkj->t", cot, edges, edges)
    C = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    L = np.linalg.norm(C, axis=1)
    A, N = L / 2, C / L[:, None]
    gamma = 0.1 * config["material"]["k_t"] * weight
    energy = float(gamma * np.sum(area0 * (S / (4 * A) - 1)))
    dS = gamma * area0 / (4 * A)
    dA = -gamma * area0 * S / (4 * A * A)
    grad = np.zeros_like(x)
    for k in range(3):
        g = 2 * (dS * cot[:, k])[:, None] * edges[:, k]
        grad[:, (k + 1) % 3] += g
        grad[:, k] -= g
        # dA/dx_k = N x (x_{k+2} - x_{k+1}) / 2
        grad[:, k] += dA[:, None] * np.cross(N, x[:, (k + 2) % 3] - x[:, (k + 1) % 3]) / 2
    _scatter(gx, faces, grad)
    return energy


def energy_and_gradient(config, mesh, X, n, A0, X0, A_flat,
                        mesh_weight=0.0, mesh_reference=None, lipid_scale=1.0,
                        contact=None, tails=None, wall=None, ring=None):
    """Return (energy components, dF/dX, dF/dn, geometric fields).

    alpha is not an independent DOF: alpha_T = A_T/(s*A0_T) - 1 is derived
    from the current triangle area each call. The global lipid-number scale
    s (`lipid_scale`) is the reservoir degree of freedom: the frame is fixed
    but lipids are exchanged with the reservoir at chemical potential sigma_m,
    so the total lipid number s*sum(A0_T)/a0 is free. `lipid_scale` is a
    number or a per-triangle array (one s per mesh component, all at the same
    sigma_m); dF/dlog(s) is returned in fields["dF_dlog_s"] (common s) and
    per triangle in fields["dF_dlog_s_face"].

    `contact` (optional) enforces the tail-end contact Y_i = X_i + h_i n_i on
    the mid surface M by the augmented-Lagrangian term
    sum_i W_i (lam_i g_i + rho/2 g_i^2); keys: midplane, w, lam, rho, weight,
    m_stiffness and optional m_mask (M nodes to regularize). dE/dw is
    returned in fields["grad_w"].

    `tails` (optional) makes the tail ends Y independent (curved tails, see
    `curved_tails._curved_tails`); keys: Y, mu, nu (per face), rho, j_min, k_b, weight.
    dE/dY is returned in fields["grad_Y"].

    `wall` (optional) excludes tail ends from the water cylinder rho < r at
    every z (`belt_wall.py`); keys: r, lam, rho (AL, default) or k (mode
    "penalty"), weight. The AL energy is reported as components["wall"] and
    the multiplier update as fields["wall_lam"]; it is not physical energy.
    """
    ids = {name: i for i, name in enumerate(mesh["vertices"])}
    faces = np.asarray([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]], dtype=int)
    X, n, X0 = np.asarray(X, float), np.asarray(n, float), np.asarray(X0, float)
    A0 = lipid_scale * np.asarray(A0, float)
    h0 = config["material"]["h0"]
    z = _geometry(X, n, faces, h0, A0)
    A, N, J, h, alpha = (z[k] for k in ("A", "N", "J", "h", "alpha"))
    B, kt, J0, sigma, K_a = (config["material"][k] for k in ("B", "k_t", "J0", "sigma_m", "K_a"))
    # sigma_m acts on the lipid number N = sum A_T/(a0(1+alpha_T)), K_a on
    # the area per lipid integrated over the reference (lipid) area
    # s*A0_T = A_T/(1+alpha_T); both measured relative to the uniform flat
    # reference at alpha_inf.
    alpha_inf = far_field_alpha(config["material"])
    lipid = 1 / (1 + alpha)
    nf = n[faces]
    # Tilt of the P1 director against the Crouzeix-Raviart (edge-midpoint)
    # interpolant of the edge normals N_e, integrated exactly by the
    # edge-midpoint rule: A_T/3 sum_k |(n_k + n_{k+1})/2 - N_e(k)|^2. Unlike a
    # constant face normal it carries no O(l^2) bias ~ l^2 |grad n|^2/12;
    # unlike nodal normals it leaves no free crease (3 edges per vertex).
    edge, Ne = z["edge"], z["Ne"]
    tm = (nf + np.roll(nf, -1, axis=1)) / 2 - Ne[edge]
    tilt_density = kt / 6 * np.sum(tm**2, axis=(1, 2))
    # The director points from head to tail, so a micelle-like (lysolipid)
    # bend has div n < 0 and J_n = -div n > 0, the same sign as the
    # conventional J0 (lysolipids J0 > 0, DOPC/DOPE J0 < 0).
    splay_density = B / 2 * ((J - J0)**2 - J0**2)
    components = {"membrane_excess": float(np.dot(A, splay_density + tilt_density)),
                  "stretch": float(K_a / 2 * (np.dot(A0, alpha * alpha)
                                              - A_flat * alpha_inf**2 / (1 + alpha_inf))),
                  "tension": float(sigma * (np.dot(A, lipid) - A_flat / (1 + alpha_inf))),
                  "contact": 0.0, "volume": 0.0, "focus": 0.0, "tail_bend": 0.0, "tail_smooth": 0.0,
                  "midplane": 0.0, "mesh": 0.0}
    gx, gn = np.zeros_like(X), np.zeros_like(n)
    # dF/dalpha_T at fixed A_T of stretch A_T*K_a/2*alpha^2/(1+alpha) and
    # tension; the thickness chain adds to it below. Then d/dA_T includes
    # dalpha_T/dA_T = 1/A0_T.
    dF_dalpha = A * lipid * lipid * (K_a * alpha * (1 + alpha / 2) - sigma)
    adj_A = splay_density + tilt_density + (K_a / 2 * alpha * alpha + sigma) * lipid
    adj_J = A * B * (J - J0)
    adj_tm = kt / 3 * A[:, None, None] * tm
    adj_nf = (adj_tm + np.roll(adj_tm, 1, axis=1)) / 2
    nv = len(X)
    adj_h = np.zeros(nv)
    adj_Jl, adj_al = np.zeros(nv), np.zeros(nv)
    gY = np.zeros_like(X)
    if tails is not None:
        tail_fields, tail_dlogs = _curved_tails(tails, faces, X, n, A0, h0, gx, gn, gY, components)
        z.update(tail_fields)
        z["h"] = h = tail_fields["tail_length"]
    if contact is not None:
        Y = X + h[:, None] * n if tails is None else tails["Y"]
        g, dg_dY, f, dg_dw = contact["midplane"].gap_and_gradient(Y, contact["w"])
        W, lam, rho = contact["weight"], contact["lam"], contact["rho"]
        components["contact"] = float(np.dot(W, lam * g + rho / 2 * g * g))
        q = W * (lam + rho * g)
        G = q[:, None] * dg_dY
        if tails is not None:
            gY += G
        else:
            gx += G
            gn += h[:, None] * G
            adj_h += np.einsum("ij,ij->i", G, n)
        grad_w = np.zeros(len(contact["w"]))
        np.add.at(grad_w, contact["midplane"].faces[f].ravel(), (q[:, None, None] * dg_dw).ravel())
        e_m, g_m = contact["midplane"].regularization(contact["w"], contact["m_stiffness"],
                                                      contact.get("m_mask"))
        components["midplane"] = e_m
        z["grad_w"] = grad_w + g_m
        z["gap"] = g
    if ring is not None:
        # Belt edge ring (plan: rbar = r with multiplier mu; rho_i >= r by AL;
        # W_h(L_eff, rbar) with its position gradient). Keys: top, bottom
        # (vertex indices), r, sigma_h, xi_h, mu, lam (per vertex), rho_pen.
        from .belt import belt_position_energy
        top, bottom = np.asarray(ring["top"], int), np.asarray(ring["bottom"], int)
        ids = np.concatenate((top, bottom))
        Ew, gW, info = belt_position_energy(X, top, bottom, ring["sigma_h"], ring.get("xi_h", 1.0))
        components["belt"] = components.get("belt", 0.0) + Ew
        gx += gW
        rho_ring = np.hypot(X[ids, 0], X[ids, 1])
        rbar = float(rho_ring.mean())
        safe = np.where(rho_ring > 0, rho_ring, 1.0)
        grad_rbar = np.zeros_like(X)
        grad_rbar[ids, 0] = X[ids, 0] / safe / len(ids)
        grad_rbar[ids, 1] = X[ids, 1] / safe / len(ids)
        mu = float(ring["mu"])
        components["ring_mu"] = mu * (rbar - ring["r"])
        gx += mu * grad_rbar
        Eg, gP, lam_new = wall_al(X[ids], ring["r"], ring["lam"][ids], ring["rho_pen"], 1.0)
        components["ring_wall"] = Eg
        gx[ids] += gP
        z["ring_rbar"] = rbar
        z["ring_L_eff"] = info["L_eff"]
        z["ring_lam"] = lam_new
        z["ring_gap_max"] = float(max(0.0, ring["r"] - rho_ring.min()))
    if wall is not None:
        # Tail ends outside the water cylinder rho >= r (see belt_wall.py).
        Yw = X + h[:, None] * n if tails is None else tails["Y"]
        W_w = wall.get("weight", 1.0)
        if wall.get("mode", "al") == "penalty":
            Ew, Gw = wall_penalty(Yw, wall["r"], wall["k"], W_w)
            z["wall_lam"] = None
        else:
            Ew, Gw, lam_new = wall_al(Yw, wall["r"], wall["lam"], wall["rho"], W_w)
            z["wall_lam"] = lam_new
        components["wall"] = Ew
        if tails is not None:
            gY += Gw
        else:
            gx += Gw
            gn += h[:, None] * Gw
            adj_h += np.einsum("ij,ij->i", Gw, n)
        z["wall_phi_max"] = float(penetration(Yw, wall["r"])[0].max(initial=0.0))
    coupled = contact is not None or wall is not None
    if coupled and tails is None:
        # h_i = h0 - h0*alpha_i + h0^2/2*J_i.
        adj_Jl += (h0 * h0 / 2) * adj_h
        adj_al += -h0 * adj_h
    if coupled:
        # Lumped alpha_i = T_i/W_i, J_i = S_i/W_i (sums of A_T*alpha_T,
        # A_T*J_T over incident faces).
        adj_S, adj_T = adj_Jl / z["W"], adj_al / z["W"]
        adj_W = -(adj_Jl * z["Jl"] + adj_al * z["alpha_lump"]) / z["W"]
        face_S = adj_S[faces].sum(axis=1)
        face_T = adj_T[faces].sum(axis=1)
        adj_J += A * face_S
        adj_A += J * face_S + alpha * face_T
        adj_A += adj_W[faces].sum(axis=1)
        dF_dalpha += A * face_T
    adj_A += dF_dalpha / A0
    # alpha_T = A_T/(s*A0_T) - 1, so dalpha_T/dlog(s) = -(1 + alpha_T).
    z["dF_dlog_s_face"] = -dF_dalpha * (1 + alpha)
    if tails is not None:
        z["dF_dlog_s_face"] = z["dF_dlog_s_face"] + tail_dlogs
        z["grad_Y"] = gY
    z["dF_dlog_s"] = float(np.sum(z["dF_dlog_s_face"]))
    L, C, Bvec, d = (z[k] for k in ("L", "C", "Bvec", "d"))
    # J = -C.Bvec/L^2 with L^2 = C.C.
    adj_C = -(adj_J / L**2)[:, None] * (Bvec + 2 * J[:, None] * C)
    adj_B = -(adj_J / L**2)[:, None] * C
    adj_nf += np.cross(adj_B[:, None, :], d)
    adj_d = np.cross(nf, adj_B[:, None, :])
    adj_x = np.stack((adj_d[:, 1] - adj_d[:, 2], adj_d[:, 2] - adj_d[:, 0],
                      adj_d[:, 0] - adj_d[:, 1]), axis=1)
    adj_C += adj_A[:, None] * N / 2
    # N_e = Csum_e/|Csum_e| with Csum_e the sum of C_T over the faces of e.
    adj_Ne = np.zeros_like(Ne)
    np.add.at(adj_Ne, edge.ravel(), -adj_tm.reshape(-1, 3))
    adj_Ne = (adj_Ne - np.einsum("ij,ij->i", adj_Ne, Ne)[:, None] * Ne) / z["Clen"][:, None]
    adj_C += adj_Ne[edge].sum(axis=1)
    e1, e2 = X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]]
    adj_e1, adj_e2 = np.cross(e2, adj_C), np.cross(adj_C, e1)
    adj_x[:, 0] -= adj_e1 + adj_e2
    adj_x[:, 1] += adj_e1
    adj_x[:, 2] += adj_e2
    _scatter(gx, faces, adj_x)
    _scatter(gn, faces, adj_nf)
    components["mesh"] = _mesh_regularization(config, faces, X, X0, gx,
                                               mesh_weight, mesh_reference)
    components["total"] = float(sum(components.values()))
    return components, gx, gn, z

