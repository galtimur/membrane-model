"""decompose_dh0.py -- origin of the dH = 0 energy in the 1D model (paper+cos, N = 300, dA0): free director at the wall.

Bending B/2((J-J0)^2 - J0^2) = B/2 J^2 - B J0 J.  The linear term -B J0 int J dA is a boundary term: int J dA = 2 pi r n_wall
per monolayer (div n integrates to the flux of n through the wall, the frame has n vertical).  Both monolayers:
    E_lin = -2 B J0 * 2 pi r n_wall,
and the free director lowers E by tilting at the wall (cost: B/2 J^2 and tilt).  Output: data/dh0_decomposition_1d.csv
"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import paper_horizontal_1d as P

rows = []
for r in (2.0, 5.0):
    h = P.HorizontalGeo(r, "dA0", True, False, n=300)
    res = h.solve(0.0)
    n, a, u, hs, c, H, s, t, q, m, dens = h._fields(res["x"])
    e = 2 * h.w * q * m                                    # both monolayers, base-area weights
    J = -u
    quad = float(np.sum(e * P.B / 2 * J**2))
    lin = float(np.sum(e * (-P.B * P.J0 * J)))
    tilt = float(np.sum(e * P.KT / 2 * t**2))
    stretch = float(np.sum(e * P.KA / 2 * a**2))
    rows.append(dict(r_inc=r, F=res["fun"], bend_quad=quad, bend_linear=lin, tilt=tilt, stretch=stretch,
                     n_wall=float(n[0]), wall_flux_estimate=-2 * P.B * P.J0 * 2 * np.pi * r * float(n[0])))
out = Path(__file__).parent / "data" / "dh0_decomposition_1d.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for x in rows: print({k: round(v, 3) for k, v in x.items()})
