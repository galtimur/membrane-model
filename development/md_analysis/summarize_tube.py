"""summarize_tube.py -- binned statistics of out/tube_lipids.csv (tube_pore_geometry.py).

Bins in s = d_P - R_pore (in-sheet distance of the lipid's P from the pore rim); per leaflet and per side
(axial: rim crossed along the tube axis, azimuthal: around the tube).  Tail-end areal density is per
annulus of s_end on the sheet (area pi((R+s2)^2-(R+s1)^2)), relative to 3..4.5 nm, per leaflet."""
from md_paths import OUT, flat_files, tube_files
import numpy as np
from pathlib import Path
A = np.loadtxt(OUT / "tube_lipids.csv", delimiter=",", skiprows=1)
fr, inner, axial, s, Rp, L, off, dm, sE = A[:, 0], A[:, 3], A[:, 4], A[:, 6], A[:, 7], A[:, 8], A[:, 9], A[:, 10], A[:, 11]
nfr = len(np.unique(fr))
edges = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5]
def area(lo, hi, R):
    a, b = np.maximum(R + lo, 0), np.maximum(R + hi, 0)
    return np.pi * (b * b - a * a)
for name, sel in (("outer leaflet", inner == 0), ("inner leaflet", inner == 1)):
    print(f"== {name}  (frames {nfr}, mean R_pore {Rp.mean():.2f} nm)")
    far = sel & (sE >= 3.0) & (sE < 4.5)
    Afar = sum(area(3.0, 4.5, r) for r in np.unique(Rp[sel]))  # approx (one R per frame)
    Afar = np.sum([area(3.0, 4.5, Rp[fr == f][0]) for f in np.unique(fr)])
    rho_far = far.sum() / Afar
    print(f"{'s [nm]':>10s} {'n':>6s} {'len mean':>8s} {'p95':>5s} {'max':>5s} {'off ax':>7s} {'off az':>7s} {'|r_E-M|<.5':>10s} {'ends rel':>8s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = sel & (s >= lo) & (s < hi)
        if m.sum() < 20:
            continue
        me = sel & (sE >= lo) & (sE < hi)
        Aan = np.sum([area(lo, hi, Rp[fr == f][0]) for f in np.unique(fr)])
        print(f"{lo:4.1f}..{hi:<4.1f} {m.sum():6d} {L[m].mean():8.2f} {np.percentile(L[m],95):5.2f} {L[m].max():5.2f} "
              f"{off[m & (axial==1)].mean() if (m&(axial==1)).sum() else np.nan:+7.2f} {off[m & (axial==0)].mean() if (m&(axial==0)).sum() else np.nan:+7.2f} "
              f"{np.mean(dm[m] < 0.5):10.2f} {me.sum()/Aan/rho_far:8.2f}")
