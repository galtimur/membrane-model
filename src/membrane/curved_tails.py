"""Curved-tail energy: tail ends Y independent of the neutral surface.

Tail-bend, lipid-volume (augmented Lagrangian), tail-focus (PHR) and the
optional tail-length smoothing terms, with their analytic gradients. Used by
`functional.energy_and_gradient` when `tails` is given.
"""

from __future__ import annotations

import numpy as np

from .energy_utils import _scatter
from .formats import ValidationError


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
    tv = tails.get("tail_variance", 0.0)
    dlog_tv = 0.0
    if tv > 0:
        # Numerical regularization (not physical) of the grid-scale zigzag of the tail
        # length (3-sublattice mode: h_a + h_b + h_c = const keeps every prism volume;
        # where the tails run along M the contact does not pin it). kv/2 sum_T N_T
        # Var_T(ell)/h0^2, N_T = s A0_T h0: no 1/size factor, so a smooth profile costs
        # O(size^2 |grad ell|^2) and vanishes under refinement, the zigzag does not.
        Nv = A0 * h0
        lf = ell[faces]
        dev = lf - lf.mean(axis=1)[:, None]
        var = np.mean(dev * dev, axis=1)
        e_tv = tv / 2 * Nv * var / h0**2
        components["tail_variance"] = float(np.sum(e_tv))
        gl = np.zeros(len(X))
        np.add.at(gl, faces, (tv * Nv / (3 * h0**2))[:, None] * dev)
        gD += gl[:, None] * e
        dlog_tv = e_tv                                       # N_T ~ s
    gY += gD
    gx -= gD
    x, y = X[faces], Y[faces]
    V, dVx, dVy = prism_volume(x, y)
    if tails.get("volume_mode", "node") == "face":
        # Per-face constraint c_T = V_T/N_T - 1 = 0, N_T = s A0_T h0 (augmented Lagrangian,
        # multiplier mu per face): every prism holds its own lipid volume.
        N = A0 * h0
        c = V / N - 1
        m = tails.get("volume_mask")          # diagnostic: faces with m = 0 are free of the volume constraint
        m = np.ones(len(N)) if m is None else m
        components["volume"] = float(np.dot(m * N, mu * c + rho / 2 * c * c))
        qf = m * (mu + rho * c)                              # dE/dV_T
        # N_T ~ s: dE/dlog s = N (mu c + rho c^2/2) + N (mu + rho c) dc/dlog s, dc/dlog s = -(1 + c)
        dlog_vol = m * N * (mu * c + rho / 2 * c * c) - N * qf * (1 + c)
        c = m * c
        pool = tails.get("pool")
        if pool is not None:
            # pooled zone: one constraint on the total volume of the faces in `pool` (multiplier at pool[0])
            Np = N[pool]
            Ng = np.sum(Np)
            cg = np.sum(V[pool] - Np) / Ng
            mg = mu[pool[0]]
            components["volume"] += float(Ng * (mg * cg + rho / 2 * cg * cg))
            qf = qf.copy()
            qf[pool] += mg + rho * cg
            dlog_vol = dlog_vol.copy()
            dlog_vol[pool[0]] += Ng * (mg * cg + rho / 2 * cg * cg) - Ng * (mg + rho * cg) * (1 + cg)
            c = c.copy()
            c[pool[0]] = cg
    else:
        Vn, Vnom = np.zeros(len(X)), np.zeros(len(X))
        for k in range(3):
            np.add.at(Vn, faces[:, k], V / 3)
            np.add.at(Vnom, faces[:, k], A0 * h0 / 3)
        c = (Vn - Vnom) / W
        components["volume"] = float(np.dot(W, mu * c + rho / 2 * c * c))
        q = mu + rho * c  # dE/dV_i = dE/dc_i / W_i * W_i
        qf = q[faces].sum(axis=1) / 3
        dlog_vol = -qf * A0 * h0
    kv = tails.get("face_volume", 0.0)
    dlog_fv = 0.0
    if kv > 0:
        # Numerical regularization (not physical): the nodal volume shares leave modes
        # in which the face prisms alternate around the ring (some faces thicker, the
        # neighbours thinner, equal nodal sums). The penalty kv/2 sum_T N_T c_T^2,
        # N_T = s A0_T h0, c_T = V_T/N_T - 1 removes them; kv -> inf is the (locking)
        # per-face constraint, kv -> 0 the nodal one.
        N = A0 * h0
        cf = V / N - 1
        components["face_volume"] = float(kv / 2 * np.dot(N, cf * cf))
        qv = kv * cf
        _scatter(gx, faces, qv[:, None, None] * dVx)
        _scatter(gY, faces, qv[:, None, None] * dVy)
        dlog_fv = kv / 2 * N * cf * cf - kv * N * cf * (cf + 1)   # N = s A0_ref h0, dc/dlog s = -(1 + c)
    _scatter(gx, faces, qf[:, None, None] * dVx)
    _scatter(gY, faces, qf[:, None, None] * dVy)
    r, drx, dry = tail_jacobian(x, y)
    viol = np.maximum(0, nu - rho * (r - tails["j_min"]))
    components["focus"] = float(np.dot(A0, viol * viol - nu * nu) / (2 * rho))
    qr = -A0 * viol
    _scatter(gx, faces, qr[:, None, None] * drx)
    _scatter(gY, faces, qr[:, None, None] * dry)
    # focus weight A0 = s A0_ref and V_nom both scale with s.
    dlogs = dlog_vol + (viol * viol - nu * nu) / (2 * rho) * A0 + dlog_fv + dlog_tv
    face_ratio = V / (A0 * h0)
    return dict(volume_residual=c, focus=r, tail_length=ell, face_ratio=face_ratio), dlogs
