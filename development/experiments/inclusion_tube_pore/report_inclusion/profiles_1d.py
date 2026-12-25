"""profiles_1d.py -- profiles z, alpha, J_n of the 1D model (paper, paper+cos; N = 300) at r_inc = 2 nm, dH = +-0.4."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import paper_horizontal_1d as P

for name, cos in (("paper", False), ("papercos", True)):
    for dh in (-0.4, 0.4):
        h = P.HorizontalGeo(2.0, "dA0", cos, False, n=300)
        res = h.solve(dh)
        n, a, u, hs, c, H, s, t, q, m, dens = h._fields(res["x"])
        with open(Path(__file__).parent / "data" / f"profile4_{name}_dh{dh}.dat", "w") as f:
            f.write("rho z alpha J\n")
            for r_, z_, a_, j_ in zip(h.rho, H, a, -u):
                f.write(f"{r_:.6g} {z_:.6g} {a_:.6g} {j_:.6g}\n")
        print(name, dh, round(res["fun"], 3), res["ok"])
