"""Large-radius slopes gamma = (E(12) - E(9)) / (2 pi 3), in pN (1 kT/nm = 4.14 pN).

  slopes.py paper            -> data/paper_slope_all.json: paper model (R_v = r + h), all lipid sets
  slopes.py axi LIPID LAW    -> stdout (one JSON line): axisymmetric pore, linear or curved law
                                (an independent check of the straight-edge result, same functional)."""
import sys, json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_model as pm, axisym1d as A

def paper():
    out = {}
    for lip in ("ref-0.1", "ref", "ref+0.1", "DOPC", "POPC", "DMPC"):
        B, KA, h, J0 = A.LIPIDS[lip]; W = {}
        for r in (9.0, 12.0):
            P = pm.Paper(B, KA, h, J0)
            W[r] = P.minimize(r, starts=[(r + 0.9, h), (r + 0.5, 0.5 * h)], Rv=r + h).fun
        g = (W[12.0] - W[9.0]) / (2 * np.pi * 3.0)
        out[lip] = dict(gamma_kT_nm=g, gamma_pN=g * 4.14, W9=W[9.0], W12=W[12.0])
        print(lip, round(g * 4.14, 2), flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "data" / "paper_slope_all.json", "w"), indent=1)

def axi(lip, law):
    import axisym1d_curved as C
    E = {}
    for r in (9.0, 12.0):
        if law == "linear":
            p = A.Pore(lip, r); x, lam, info = p.solve(p.mask(1)); E[r] = info["E"]; h = float(p.report(x)["h"].min()); ok = info["gn"] < 1e-5
        else:
            p = C.PoreCurved(lip, r); x, info = p.solve_c(); E[r] = info["E"]; h = info["hmin"]; ok = info["gn"] < 1e-5
    gam = (E[12.0] - E[9.0]) / (2 * np.pi * 3.0)
    print(json.dumps(dict(lipid=lip, law=law, gamma_kT_nm=gam, gamma_pN=gam * 4.14, hmin=h, ok=bool(ok))), flush=True)

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "paper":
        paper()
    elif len(sys.argv) == 4 and sys.argv[1] == "axi":
        axi(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
