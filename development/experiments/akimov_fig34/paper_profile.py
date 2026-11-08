"""paper_profile.py LIPID R : profile of the paper's two-region model (Akimov 2017, Eqs. 4-5, 9-14, with R_v = r + h)
on the same coordinate as profiles.py: s from the edge (equator, s=0) along the top monolayer, through the rim
(vertical region) and out along the flat sheet (horizontal region). Returns arrays (full profile by mirror) and
checks that the density integrated over the profile reproduces the paper's energy W.

Conventions: J_n = -div n (AGENTS.md), div n = n' + n/rho (horizontal) and v' + 1/R (vertical),
t = n - H' (horizontal), t = v - N_z = v + u' (vertical), h = h0 - h0 alpha + h0^2/2 J (paper law),
chi = atan2(v, n) with horizontal directors ~ -z. Density per unit neutral area, both monolayers (factor 2).
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import paper_model as pm
import axisym1d as A


def paper_profile(lip, r):
    B, KA, h0, J0 = A.LIPIDS[lip]
    P = pm.Paper(B, KA, h0, J0)
    Rv = r + h0
    b = P.minimize(r, starts=[(r + 0.9, h0), (r + 0.5, 0.5 * h0)], Rv=Rv)
    W, d = P.energy(b.x[0], b.x[1], r, ret=True, Rv=Rv)
    x, M, K, nv = d["x"], d["M"], d["K"], d["nv"]
    rho = d["rho"]; z = d["z"]
    n = x[:M]; al = x[M:2 * M]; u = x[nv:nv + K]; v = x[nv + K:nv + 2 * K]
    Kt = P.Kt; KAa = P.KA
    # ---- horizontal region (rho >= R0), nodes ordered from the joint outward
    D1, D2 = pm.d1_matrix(rho), pm.d2_matrix(rho)
    divh = D1 @ n + n / rho
    J_h = -divh
    # tilt t = n - H' with H' from Eq. 4, written with the solver's own operator (no double differentiation):
    # t = n + h^2/2 (D2 n + D1 n/rho - n/rho^2) + h D1 alpha   (paper_model.py: tn, ta)
    t_h = n + 0.5 * h0 ** 2 * (D2 @ n + (D1 @ n) / rho - n / rho ** 2) + h0 * (D1 @ al)
    Hp = n - t_h                                  # slope of the neutral surface (for the arc length only)
    H = h0 - 0.5 * h0 ** 2 * divh - h0 * al
    dens_h = 2 * (B / 2 * ((J_h - J0) ** 2 - J0 ** 2) + Kt / 2 * t_h ** 2 + KAa / 2 * al ** 2)
    ds_h = np.concatenate([[0.0], np.cumsum(np.sqrt(np.diff(rho) ** 2 + np.diff(H) ** 2))])
    chi_h = np.arctan2(-np.sqrt(np.clip(1 - n ** 2, 0, None)), n)
    h_h = h0 - h0 * al + 0.5 * h0 ** 2 * J_h
    # ---- vertical region (equator z = 0 at R = r  ->  joint z = Z0 at R = R0)
    R = Rv + u
    up = pm.d1_matrix(z) @ u; vp = pm.d1_matrix(z) @ v
    J_v = -(vp + 1.0 / R)
    t_v = v + up
    dens_v = 2 * (B / 2 * ((-J_v + J0) ** 2 - J0 ** 2) + Kt / 2 * t_v ** 2)   # exact local density, (div + J0)^2 - J0^2
    # quadratic (paper) vertical density, exactly as the model's W uses it: f0 + G.q + q.H.q/2 with q = (u, u', v, v')
    f0, G, Hq = P.vert_coeffs(Rv)
    qv = np.stack([u, up, v, vp], 1)
    dq_quad = f0 + qv @ G + 0.5 * np.einsum("ia,ab,ib->i", qv, Hq, qv)     # per dz, includes 2 pi R sqrt(1+u'^2)
    ds_v = np.concatenate([[0.0], np.cumsum(np.sqrt(np.diff(R) ** 2 + np.diff(z) ** 2))])
    chi_v = np.arctan2(v, np.sqrt(np.clip(1 - v ** 2, 0, None)))        # n = (cos chi, sin chi): n_z = v
    # ---- stitch: vertical (equator -> joint), then horizontal (joint -> far), joint counted once
    s_v = ds_v; s_h = ds_v[-1] + ds_h[1:]
    s_top = np.concatenate([s_v, s_h])
    X = np.concatenate([R - r, rho[1:]])                          # distance from the edge along rho (x = rho - r)
    Z = np.concatenate([z, H[1:]])
    Jt = np.concatenate([J_v, J_h[1:]])
    alt = np.concatenate([np.zeros(K), al[1:]])
    ht = np.concatenate([h0 + 0.5 * h0 ** 2 * J_v, h_h[1:]])
    chit = np.concatenate([chi_v, chi_h[1:]])
    wt = np.concatenate([dens_v, dens_h[1:]])
    # full profile by mirror (same mapping as profiles.py)
    def full(vv): return np.concatenate([vv[::-1], vv[1:]])
    s_full = np.concatenate([-s_top[::-1], s_top[1:]])
    # energy check: sum over the half profile of density * area element, area per unit (2 pi R for the rim, 2 pi rho in the flat sheet)
    # energy checks (trapezoid).  Horizontal: W_b = 2 * int 2 pi rho f_h drho = int dens_h 2 pi rho drho.
    # Vertical: W_m = int_{-Z0}^{Z0} f dz = 2 int_0^{Z0} f dz (the rim spans both monolayers).
    Ecalc_h = float(np.sum(0.5 * (dens_h[1:] + dens_h[:-1]) * 0.5 * (rho[1:] + rho[:-1]) * 2 * np.pi * np.diff(rho)))
    Rm_v = 0.5 * (R[1:] + R[:-1]); um_v = 0.5 * (up[1:] + up[:-1]); dz = np.diff(z)
    dens_v_mid = 0.5 * (dens_v[1:] + dens_v[:-1])
    Ecalc_v_exact = float(np.sum(dens_v_mid * 2 * np.pi * Rm_v * np.sqrt(1 + um_v ** 2) * dz))   # = int_{-Z0}^{Z0} f dA
    Ecalc_v_quad = float(2 * np.sum(0.5 * (dq_quad[1:] + dq_quad[:-1]) * np.diff(z)))
    Echeck_quad = Ecalc_h + Ecalc_v_quad                 # must reproduce W (solver's own energy)
    Echeck_exact = Ecalc_h + Ecalc_v_exact              # physical local density of the same profile
    out = dict(s=s_full, x=full(X), z=full(Z), chi=full(chit), h=full(ht), J=full(Jt), alpha=full(alt), w=full(wt),
               E_paper=float(W), E_check_quad=Echeck_quad, E_check_exact=Echeck_exact, E_h=Ecalc_h, E_v_quad=Ecalc_v_quad, E_v_exact=Ecalc_v_exact, hmin=float(np.min(ht)), r=float(r), R0=float(b.x[0]), Z0=float(b.x[1]))
    return out


if __name__ == "__main__":
    lip, r = sys.argv[1], float(sys.argv[2])
    o = paper_profile(lip, r)
    outdir = Path(__file__).resolve().parent / "data" / "profiles"; outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / f"prof_paper_{lip}_r{r}.npz", **{k: v for k, v in o.items() if np.ndim(v)})
    print(lip, r, {k: round(v, 4) for k, v in o.items() if np.ndim(v) == 0}, flush=True)
