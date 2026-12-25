"""prism_atoms.py -- volume-cell check with atoms: do the director cells of the mean profile hold one lipid's
hydrocarbon each, and whose atoms are inside?

Usage: python prism_atoms.py [step]   (default 8)
Cells: as in prism_check.py variant (b): between neighbouring mean director lines (mid points of neighbouring
profile bins), from the mean head curve to the mid plane zeta = 0 (dividing surface M); where a mean vector does
not reach zeta = 0 (rim equator) the cell is closed at the mean tail end (variant a) and flagged.
Per frame: every acyl atom (chain carbons C22-C218, C32-C318 and their hydrogens) is assigned to the cell that
contains its (rho, zeta); heads (glycerol C2) are assigned by the same profile bins as in profile_field.py.
Reported per cell: acyl atoms / (head count x acyl atoms per lipid)  (= 1 for an exact volume cell) and the
fraction of those atoms that belong to lipids whose head is in the same cell ('own')."""
import sys
import numpy as np
import MDAnalysis as mda
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter
from md_paths import OUT, flat_files
step = int(sys.argv[1]) if len(sys.argv) > 1 else 8
A = np.loadtxt(OUT / "profile_field.csv", delimiter=",", skiprows=1)
H, T = A[1:-1, 0:2], A[1:-1, 2:4]
E = H + T
def to_mid(h, t):
    s = -h[1] / t[1] if abs(t[1]) > 1e-6 else -1
    return (h + s * t, True) if 0 < s < 2.0 else (h + t, False)
M = [to_mid(h, t) for h, t in zip(H, T)]
cells = []
for k in range(1, len(H) - 1):
    hl, hh = 0.5 * (H[k - 1] + H[k]), 0.5 * (H[k] + H[k + 1])
    ok = M[k - 1][1] and M[k][1] and M[k + 1][1]
    if ok:
        el, eh = 0.5 * (M[k - 1][0] + M[k][0]), 0.5 * (M[k][0] + M[k + 1][0])
    else:
        el, eh = 0.5 * (E[k - 1] + E[k]), 0.5 * (E[k] + E[k + 1])
    cells.append((k, MPath(np.array([hl, hh, eh, el, hl])), ok, H[k]))
# head bins: the head belongs to cell k if it is inside the polygon spanned by the head curve band
# (between the two boundary director lines, within 0.6 nm of the head curve along the line)
head_polys = []
for k in range(1, len(H) - 1):
    hl, hh = 0.5 * (H[k - 1] + H[k]), 0.5 * (H[k] + H[k + 1])
    tl, th = 0.5 * (T[k - 1] + T[k]), 0.5 * (T[k] + T[k + 1])
    ul, uh = tl / np.linalg.norm(tl), th / np.linalg.norm(th)
    head_polys.append(MPath(np.array([hl - 0.6 * ul, hh - 0.6 * uh, hh + 0.6 * uh, hl + 0.6 * ul, hl - 0.6 * ul])))
u = mda.Universe(*flat_files())
lip = u.select_atoms("resname DOPC")
res = lip.residues
names_acyl = [f"C2{i}" for i in range(2, 19)] + [f"C3{i}" for i in range(2, 19)]
acyl = lip.select_atoms("name " + " ".join(names_acyl))
# hydrogens by name: H atoms of the acyl carbons (CHARMM names H<n><letter> on chain carbons)
sel_H = lip.select_atoms("name H2R H2S H2X H2Y H3R H3S H3X H3Y H4R H4S H4X H4Y H5R H5S H5X H5Y H6R H6S H6X H6Y "
                         "H7R H7S H7X H7Y H8R H8S H8X H8Y H9R H9X H10R H10X H11R H11S H11X H11Y H12R H12S H12X H12Y "
                         "H13R H13S H13X H13Y H14R H14S H14X H14Y H15R H15S H15X H15Y H16R H16S H16X H16Y "
                         "H17R H17S H17X H17Y H18R H18S H18T H18X H18Y H18Z")
hc = acyl + sel_H
per_lipid = len(hc) / len(res)
pos_of = {r.resindex: k for k, r in enumerate(res)}
owner = np.array([pos_of[ri] for ri in hc.resindices])
iC2 = np.array([r.atoms[r.atoms.names == "C2"][0].index for r in res])
iP = np.array([r.atoms[r.atoms.names == "P"][0].index for r in res])
W = u.select_atoms("resname TIP3 and name OW OH2")
mi = lambda d, L: d - L * np.round(d / L)
cm = lambda x, L: np.angle(np.mean(np.exp(2j * np.pi * x / L))) * L / (2 * np.pi) % L
nc = len(cells)
atoms_in = np.zeros(nc); own_in = np.zeros(nc); heads_in = np.zeros(nc); used = 0
for fi in range(0, len(u.trajectory), step):
    u.trajectory[fi]; box = u.dimensions[:3] / 10
    P = u.atoms[iP].positions / 10; zP = P[:, 2]
    cen = np.array([np.percentile(zP, 25), np.percentile(zP, 75)])
    for _ in range(20):
        lab = np.argmin(np.abs(mi(zP[:, None] - cen[None, :], box[2])), axis=1)
        cen = np.array([cm(zP[lab == k], box[2]) for k in (0, 1)])
    w = W.positions / 10
    core = [np.sum(np.abs(mi(w[:, 2] - c, box[2])) < 1.0) for c in cen]
    b = int(np.argmax(core))
    if core[b] < 50:
        continue
    zc = cen[b]
    wc = w[np.abs(mi(w[:, 2] - zc, box[2])) < 1.0]
    Hh, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    i, j = np.unravel_index(np.argmax(gaussian_filter(Hh, 2, mode="wrap")), Hh.shape)
    p0 = np.array([(i + 0.5) * box[0] / 90, (j + 0.5) * box[1] / 90])
    d = mi(wc[:, :2] - p0, box[:2]); pc = p0 + d[np.hypot(d[:, 0], d[:, 1]) < 2.0].mean(0)
    C2 = u.atoms[iC2].positions / 10
    hr = np.hypot(*mi(C2[:, :2] - pc, box[:2]).T); hz = mi(C2[:, 2] - zc, box[2])
    inb = lab == b
    x = hc.positions / 10
    ar = np.hypot(*mi(x[:, :2] - pc, box[:2]).T); az = mi(x[:, 2] - zc, box[2])
    mine = inb[owner]
    pts = np.column_stack([ar, az]); hpts = np.column_stack([hr, hz])
    for c, (k, poly, ok, hk) in enumerate(cells):
        hin = head_polys[c].contains_points(hpts) & inb
        heads_in[c] += hin.sum()
        ain = poly.contains_points(pts) & mine
        atoms_in[c] += ain.sum()
        own_in[c] += np.sum(ain & hin[owner])
    used += 1
print(f"frames {used}; hydrocarbon atoms per lipid {per_lipid:.0f}")
print(f"{'head rho':>8s} {'zeta':>6s} {'closed at':>9s} {'heads/fr':>8s} {'atoms/(heads*N)':>15s} {'own frac':>8s}")
flat_ratio = []
for c, (k, poly, ok, hk) in enumerate(cells):
    ratio = atoms_in[c] / max(heads_in[c] * per_lipid, 1)
    if hk[0] > 3.0 and ok:
        flat_ratio.append(ratio)
    print(f"{hk[0]:8.2f} {hk[1]:+6.2f} {'M' if ok else 'mean end':>9s} {heads_in[c]/used:8.2f} {ratio:15.2f} {own_in[c]/max(atoms_in[c],1):8.2f}")
print(f"flat cells (closed at M) mean ratio {np.mean(flat_ratio):.2f}")
