"""Exact (untruncated) vertical-region energy of the paper-model optimum vs its quadratic estimate.
trunc_check.py LIPID R  -> prints W_L (quadratic), W_exact (same u, v, n, alpha; exact density in the vertical region)."""
import sys, json
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import paper_model as pm, axisym1d as A
lip, r = sys.argv[1], float(sys.argv[2])
B, KA, h, J0 = A.LIPIDS[lip]
out = {}
for name, dv in (("Rv=r+h", h), ("Rv=r", 0.0)):
    P = pm.Paper(B, KA, h, J0); Rv = r + dv
    b = P.minimize(r, starts=[(r + 0.9, h), (r + 0.5, 0.5 * h)], Rv=Rv)
    W, d = P.energy(b.x[0], b.x[1], r, ret=True, Rv=Rv)
    x, K, nv = d["x"], d["K"], d["nv"]; z = d["z"]
    u = x[nv:nv + K]; v = x[nv + K:nv + 2 * K]
    up = pm.d1_matrix(z) @ u; vp = pm.d1_matrix(z) @ v
    R = Rv + u
    dens = 2 * np.pi * R * np.sqrt(1 + up ** 2) * (0.5 * B * ((vp + 1 / R + J0) ** 2 - J0 ** 2) + 0.5 * P.Kt * (v + up) ** 2)
    Wv_exact = 2 * float(np.sum(pm.trap(z) * dens))
    f0, G, H = P.vert_coeffs(Rv)
    q = np.stack([u, up, v, vp], 1)
    dq = f0 + q @ G + 0.5 * np.einsum("ia,ab,ib->i", q, H, q)
    Wv_quad = 2 * float(np.sum(pm.trap(z) * dq))
    out[name] = dict(W_L=float(W), Wv_quad=Wv_quad, Wv_exact=Wv_exact, W_exact_total=float(W - Wv_quad + Wv_exact),
                     R0=float(b.x[0]), Z0=float(b.x[1]), u_max=float(np.abs(u).max()), v_end=float(v[-1]))
print(lip, r, json.dumps({k: {kk: round(vv, 2) for kk, vv in v_.items()} for k, v_ in out.items()}))
