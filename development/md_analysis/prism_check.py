"""prism_check.py -- exact prism (volume-cell) law along the ensemble-mean profile of the flat MD pore.

Input: out/profile_field.csv (profile_field.py): per profile bin the mean head position (rho, zeta), the mean
head -> tail-end vector and the number of head samples n (over `frames` frames, see mean_field.py).
The profile is cut into cells by the mid points between neighbouring bins (heads and ends); cell k is the planar
quadrilateral [head_lo, head_hi, end_hi, end_lo] in the (rho, zeta) half plane, its volume is the solid of
revolution, V = 2 pi rho_centroid A (Pappus).  Lipids in the cell per frame: n_k / frames.  The prism law says
V_k / (lipids per frame) = const (= the hydrocarbon volume of one lipid between the head surface and the tail
ends).  Two tops are used: (a) the mean tail ends; (b) the mean ends moved along their vector onto the mid
plane zeta = 0 (the dividing surface M; only where the vector crosses zeta = 0 within 2x its length).
Prints the volume per lipid along the profile relative to the flat part (rho > 3 nm)."""
import numpy as np
from pathlib import Path
from md_paths import OUT
A = np.loadtxt(OUT / "profile_field.csv", delimiter=",", skiprows=1)
frames = int(np.load(OUT / "mean_field.npz")["frames"])
H, T, n = A[:, 0:2], A[:, 2:4], A[:, 8]
E = H + T
# drop the outermost bins on both ends (cut by the periodic box)
H, T, E, n = H[1:-1], T[1:-1], E[1:-1], n[1:-1]
def to_mid(h, t):
    if abs(t[1]) < 1e-6:
        return None
    s = -h[1] / t[1]
    return h + s * t if 0 < s < 2.0 else None
Em = [to_mid(h, t) for h, t in zip(H, T)]
def cell_volume(h0, h1, e1, e0):
    P = np.array([h0, h1, e1, e0])
    x, y = P[:, 0], P[:, 1]
    a = 0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y)
    Ar = a.sum()
    cx = np.sum((x + np.roll(x, -1)) * a) / (3 * Ar)
    return abs(2 * np.pi * cx * Ar)
rows = []
for k in range(1, len(H) - 1):
    hl, hh = 0.5 * (H[k - 1] + H[k]), 0.5 * (H[k] + H[k + 1])
    el, eh = 0.5 * (E[k - 1] + E[k]), 0.5 * (E[k] + E[k + 1])
    va = cell_volume(hl, hh, eh, el) / (n[k] / frames)
    vb = np.nan
    if Em[k - 1] is not None and Em[k] is not None and Em[k + 1] is not None:
        ml, mh = 0.5 * (Em[k - 1] + Em[k]), 0.5 * (Em[k] + Em[k + 1])
        vb = cell_volume(hl, hh, mh, ml) / (n[k] / frames)
    rows.append((H[k, 0], H[k, 1], np.hypot(*T[k]), va, vb))
R = np.array(rows)
flat = R[:, 0] > 3.0
va0, vb0 = R[flat, 3].mean(), np.nanmean(R[flat, 4])
print(f"frames {frames}; flat part: volume per lipid (a) head->mean ends {va0:.3f} nm3, (b) head->mid plane {vb0:.3f} nm3")
print(f"{'head rho':>8s} {'zeta':>6s} {'|<t>|':>6s} {'(a) V/lip':>9s} {'rel':>5s} {'(b) V/lip':>9s} {'rel':>5s}")
for r in R:
    print(f"{r[0]:8.2f} {r[1]:+6.2f} {r[2]:6.2f} {r[3]:9.3f} {r[3]/va0:5.2f} {r[4]:9.3f} {r[4]/vb0 if np.isfinite(r[4]) else np.nan:5.2f}")
rim = R[:, 0] < 2.5
print(f"rim cells (head rho < 2.5): (a) rel min {np.min(R[rim,3])/va0:.2f} max {np.max(R[rim,3])/va0:.2f} mean {np.mean(R[rim,3])/va0:.2f}")
np.savetxt(OUT / "prism_check.csv", R, delimiter=",", header="head_rho,head_zeta,abs_mean_t,V_per_lipid_mean_ends,V_per_lipid_mid_plane")
