"""paper_slope_all.py : large-radius slope of the paper model (R_v = r + h) for all lipid sets: gamma_inf (pN)."""
import sys, json
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np
import paper_model as pm, axisym1d as A
out = {}
for lip in ("ref-0.1", "ref", "ref+0.1", "DOPC", "POPC", "DMPC"):
    B, KA, h, J0 = A.LIPIDS[lip]; W = {}
    for r in (9.0, 12.0):
        P = pm.Paper(B, KA, h, J0)
        W[r] = P.minimize(r, starts=[(r + 0.9, h), (r + 0.5, 0.5 * h)], Rv=r + h).fun
    g = (W[12.0] - W[9.0]) / (2 * np.pi * 3.0)
    out[lip] = dict(gamma_kT_nm=g, gamma_pN=g * 4.14, W9=W[9.0], W12=W[12.0])
    print(lip, round(g * 4.14, 2), flush=True)
json.dump(out, open("development/experiments/akimov_fig34/paper_slope_all.json", "w"), indent=1)
