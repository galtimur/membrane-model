"""P1 director-splay/tilt/stretch energy and analytic Cartesian derivatives."""

from __future__ import annotations

import numpy as np

from .formats import ValidationError
from .geometry import far_field_alpha, thickness


def _geometry(X, n, faces, h0, A0, saddle=False):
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
    if saddle:
        # Saddle invariant K = det grad_s n = [(div n)^2 - tr((grad_s n)^2)]/2
        # with grad_s n = sum_l n_l (x) grad phi_l, Q_kl = grad phi_k . n_l
        # = C.(d_k x n_l)/L^2, so div n = sum_k Q_kk = -J.
        R = np.cross(d[:, :, None, :], n[faces][:, None, :, :])
        Q = np.einsum("tj,tklj->tkl", C, R) / (L**2)[:, None, None]
        K = 0.5 * (J**2 - np.einsum("tkl,tlk->t", Q, Q))
        SK = np.zeros(len(X))
        for k in range(3):
            np.add.at(SK, faces[:, k], A * K)
        z.update(R=R, Q=Q, K=K, Kl=SK / W)
    return z


def volume_law(h, J, K, alpha, h0):
    """Exact incompressibility of a straight-tail column, per neutral area:
    residual c = h - h^2 J/2 + h^3 K/3 - h0/(1+alpha) and the focus factor
    j = 1 - h J + h^2 K = dc/dh (the Jacobian of X -> X + h n)."""
    c = h - h * h * J / 2 + h**3 * K / 3 - h0 / (1 + alpha)
    j = 1 - h * J + h * h * K
    return c, j


GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))


def prism_volume(x, y):
    """Exact volume of the P1 prism P(u, v, t) = X(u, v) + t (Y - X)(u, v) of
    every face (x, y: corner positions [F, 3, 3]); the integrand is quadratic
    in t, so two-point Gauss is exact. Returns V and dV/dx, dV/dy."""
    dc = (y - x).mean(axis=1)
    V = np.zeros(len(x))
    gx, gy = np.zeros_like(x), np.zeros_like(y)
    for t in GAUSS:
        p = (1 - t) * x + t * y
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        V += 0.25 * np.einsum("ij,ij->i", np.cross(a, b), dc)
        ga, gb, gd = 0.25 * np.cross(b, dc), 0.25 * np.cross(dc, a), 0.25 * np.cross(a, b)
        for g, k in ((ga, 1), (gb, 2)):
            gx[:, k] += (1 - t) * g
            gx[:, 0] -= (1 - t) * g
            gy[:, k] += t * g
            gy[:, 0] -= t * g
        gy += gd[:, None, :] / 3
        gx -= gd[:, None, :] / 3
    return V, gx, gy


def tail_jacobian(x, y):
    """Prism Jacobian at the tail ends over that at the neutral surface,
    r = (eY1 x eY2).d_c / (eX1 x eX2).d_c, and dr/dx, dr/dy. r -> 0 at the
    focus of the tails of a face, r < 0 once they have crossed."""
    dc = (y - x).mean(axis=1)
    out = []
    for p in (x, y):
        a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        f = np.einsum("ij,ij->i", np.cross(a, b), dc)
        ga, gb, gd = np.cross(b, dc), np.cross(dc, a), np.cross(a, b)
        gp = np.zeros_like(p)
        gp[:, 1], gp[:, 2], gp[:, 0] = ga, gb, -ga - gb
        out.append((f, gp, gd))
    (f0, gx0, gd0), (f1, gy1, gd1) = out
    if np.any(np.abs(f0) <= 1e-14):
        raise ValidationError("Tail direction lies in its neutral face")
    r = f1 / f0
    # dr = (df1 - r df0)/f0, with f1 = f1(y, dc), f0 = f0(x, dc), dc = mean(y - x).
    gd = (gd1 - r[:, None] * gd0) / f0[:, None]
    gx = -r[:, None, None] * gx0 / f0[:, None, None] - gd[:, None, :] / 3
    gy = gy1 / f0[:, None, None] + gd[:, None, :] / 3
    return r, gx, gy


def _curved_tails(tails, faces, X, n, A0, h0, gx, gn, gY, components):
    """Curved tails: the tail ends Y are independent. The tail-bend energy
    k_b/2 W_i |e_i - n_i|^2 (e = (Y-X)/|Y-X|, the chord of the tail) ties
    them to the director; each node's share of the P1 prism volume equals its
    lipid volume (c_i = (V_i - V_nom,i)/W_i = 0, augmented Lagrangian) and
    every face's prism Jacobian r_T >= j_min (PHR, weight A0_T).
    Returns dF/dlog(s) per face (from V_nom = s A0 h0)."""
    Y, W, mu, nu, rho = (tails[k] for k in ("Y", "weight", "mu", "nu", "rho"))
    D = Y - X
    ell = np.linalg.norm(D, axis=1)
    e = D / ell[:, None]
    kb = tails["k_b"]
    components["tail_bend"] = float(np.dot(W, kb / 2 * np.sum((e - n)**2, axis=1)))
    ge = (W * kb)[:, None] * (e - n)
    gD = (ge - np.sum(ge * e, axis=1)[:, None] * e) / ell[:, None]
    gn -= ge
    if tails.get("smooth", 0.0) > 0:
        # Numerical regularization of the tail length (not physical): the
        # nodal volume shares leave the 3-sublattice mode of h (any
        # h_a + h_b + h_c = const on the three sublattices keeps every
        # prism volume) free where the contact does not pin Y; the reference
        # Dirichlet energy eps/2 int |grad h|^2 = eps/4 sum_T sum_k
        # cot0_k (h_k+1 - h_k)^2 removes it.
        cot = tails["cot"]
        dh = ell[np.roll(faces, -1, axis=1)] - ell[faces]
        eps = tails["smooth"]
        components["tail_smooth"] = float(eps / 4 * np.sum(cot * dh * dh))
        q = eps / 2 * cot * dh
        gl = np.zeros(len(X))
        for k in range(3):
            np.add.at(gl, np.roll(faces, -1, axis=1)[:, k], q[:, k])
            np.add.at(gl, faces[:, k], -q[:, k])
        gD += gl[:, None] * e
    gY += gD
    gx -= gD
    x, y = X[faces], Y[faces]
    V, dVx, dVy = prism_volume(x, y)
    Vn, Vnom = np.zeros(len(X)), np.zeros(len(X))
    for k in range(3):
        np.add.at(Vn, faces[:, k], V / 3)
        np.add.at(Vnom, faces[:, k], A0 * h0 / 3)
    c = (Vn - Vnom) / W
    components["volume"] = float(np.dot(W, mu * c + rho / 2 * c * c))
    q = mu + rho * c  # dE/dV_i = dE/dc_i / W_i * W_i
    qf = q[faces].sum(axis=1) / 3
    _scatter(gx, faces, qf[:, None, None] * dVx)
    _scatter(gY, faces, qf[:, None, None] * dVy)
    r, drx, dry = tail_jacobian(x, y)
    viol = np.maximum(0, nu - rho * (r - tails["j_min"]))
    components["focus"] = float(np.dot(A0, viol * viol - nu * nu) / (2 * rho))
    qr = -A0 * viol
    _scatter(gx, faces, qr[:, None, None] * drx)
    _scatter(gY, faces, qr[:, None, None] * dry)
    # focus weight A0 = s A0_ref and V_nom both scale with s.
    dlogs = -qf * A0 * h0 + (viol * viol - nu * nu) / (2 * rho) * A0
    return dict(volume_residual=c, focus=r, tail_length=ell), dlogs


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
                        contact=None, thickness=None, tails=None):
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

    `thickness` (optional) switches to the exact volume law: h is the given
    nodal field (key h) instead of the linear law, and the column volume
    c_i = h - h^2 J/2 + h^3 K/3 - h0/(1+alpha) = 0 and the focus condition
    j_i = 1 - h J + h^2 K >= j_min are added as augmented-Lagrangian terms
    sum_i W_i (mu_i c_i + rho/2 c_i^2) and
    sum_i W_i/(2 rho) (max(0, nu_i - rho (j_i - j_min))^2 - nu_i^2);
    keys: h, mu, nu, rho, j_min, weight. dE/dh is returned in fields["grad_h"].

    `tails` (optional) makes the tail ends Y independent (curved tails, see
    `_curved_tails`); keys: Y, mu, nu (per face), rho, j_min, k_b, weight.
    dE/dY is returned in fields["grad_Y"].
    """
    ids = {name: i for i, name in enumerate(mesh["vertices"])}
    faces = np.asarray([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]], dtype=int)
    X, n, X0 = np.asarray(X, float), np.asarray(n, float), np.asarray(X0, float)
    A0 = lipid_scale * np.asarray(A0, float)
    h0 = config["material"]["h0"]
    z = _geometry(X, n, faces, h0, A0, saddle=thickness is not None)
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
                  "midplane": 0.0, "mesh": 0.0, "boundary": 0.0, "external": 0.0}
    gx, gn = np.zeros_like(X), np.zeros_like(n)
    # dF/dalpha_T at fixed A_T of stretch A_T*K_a/2*alpha^2/(1+alpha) and
    # tension; the thickness chain adds to it below. Then d/dA_T includes
    # dalpha_T/dA_T = 1/A0_T.
    dF_dalpha = A * lipid * lipid * (K_a * alpha * (1 + alpha / 2) - sigma)
    adj_A = splay_density + tilt_density + (K_a / 2 * alpha * alpha + sigma) * lipid
    adj_J = A * B * (J - J0)
    adj_tm = kt / 3 * A[:, None, None] * tm
    adj_nf = (adj_tm + np.roll(adj_tm, 1, axis=1)) / 2
    exact = thickness is not None
    if exact:
        # Exact volume law: h is an independent nodal field; the column
        # volume c_i = 0 and the focus condition j_i >= j_min are imposed by
        # augmented Lagrangians (equality, and PHR for the inequality).
        h = np.asarray(thickness["h"], float)
        z["h"] = h
    nv = len(X)
    adj_h = np.zeros(nv)
    adj_Jl, adj_al, adj_Kl = np.zeros(nv), np.zeros(nv), np.zeros(nv)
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
    if exact:
        Jl, Kl, al = z["Jl"], z["Kl"], z["alpha_lump"]
        c, j = volume_law(h, Jl, Kl, al, h0)
        W, mu, nu, rho_v = thickness["weight"], thickness["mu"], thickness["nu"], thickness["rho"]
        viol = np.maximum(0, nu - rho_v * (j - thickness["j_min"]))
        components["volume"] = float(np.dot(W, mu * c + rho_v / 2 * c * c))
        components["focus"] = float(np.dot(W, viol * viol - nu * nu) / (2 * rho_v))
        qc, qj = W * (mu + rho_v * c), -W * viol
        adj_h += qc * j + qj * (2 * h * Kl - Jl)
        adj_Jl += -qc * h * h / 2 - qj * h
        adj_Kl += qc * h**3 / 3 + qj * h * h
        adj_al += qc * h0 / (1 + al)**2
        z["grad_h"] = adj_h
        z["volume_residual"], z["focus"] = c, j
    elif contact is not None and tails is None:
        # h_i = h0 - h0*alpha_i + h0^2/2*J_i.
        adj_Jl += (h0 * h0 / 2) * adj_h
        adj_al += -h0 * adj_h
    if contact is not None or exact:
        # Lumped alpha_i = T_i/W_i, J_i = S_i/W_i, K_i = SK_i/W_i (sums of
        # A_T*alpha_T, A_T*J_T, A_T*K_T over incident faces).
        adj_S, adj_T = adj_Jl / z["W"], adj_al / z["W"]
        adj_W = -(adj_Jl * z["Jl"] + adj_al * z["alpha_lump"]) / z["W"]
        face_S = adj_S[faces].sum(axis=1)
        face_T = adj_T[faces].sum(axis=1)
        adj_J += A * face_S
        adj_A += J * face_S + alpha * face_T
        if exact:
            adj_SK = adj_Kl / z["W"]
            adj_W -= adj_Kl * z["Kl"] / z["W"]
            face_K = adj_SK[faces].sum(axis=1)
            adj_K = A * face_K
            adj_A += z["K"] * face_K
            # K = (J^2 - sum Q_kl Q_lk)/2
            adj_J += adj_K * J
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
    if exact:
        Q, R = z["Q"], z["R"]
        adj_Q = -adj_K[:, None, None] * np.swapaxes(Q, 1, 2)
        # Q_kl = C.R_kl/L^2, R_kl = d_k x n_l.
        adj_C += (np.einsum("tkl,tklj->tj", adj_Q, R)
                  - 2 * np.einsum("tkl,tkl->t", adj_Q, Q)[:, None] * C) / (L**2)[:, None]
        adj_R = adj_Q[..., None] * (C / (L**2)[:, None])[:, None, None, :]
        adj_d += np.cross(nf[:, None, :, :], adj_R).sum(axis=2)
        adj_nf += np.cross(adj_R, d[:, :, None, :]).sum(axis=1)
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
    return components, gx, gn, z

