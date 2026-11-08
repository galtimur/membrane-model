"""axi_slope.py LIPID LAW : large-radius slope gamma = dE/dr / 2 pi of the axisymmetric pore (r = 9 -> 12 nm),
an independent check of the straight-edge result (same functional, different geometry). Prints JSON."""
import sys, json
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np
import axisym1d as A
import axisym1d_curved as C
lip, law = sys.argv[1], sys.argv[2]
E = {}
for r in (9.0, 12.0):
    if law == "linear":
        p = A.Pore(lip, r); x, lam, info = p.solve(p.mask(1)); E[r] = info["E"]; h = float(p.report(x)["h"].min()); ok = info["gn"] < 1e-5
    else:
        p = C.PoreCurved(lip, r); x, info = p.solve_c(); E[r] = info["E"]; h = info["hmin"]; ok = info["gn"] < 1e-5
gam = (E[12.0] - E[9.0]) / (2 * np.pi * 3.0)
print(json.dumps(dict(lipid=lip, law=law, gamma_kT_nm=gam, gamma_pN=gam * 4.14, hmin=h, ok=bool(ok))), flush=True)
