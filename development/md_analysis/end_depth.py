"""end_depth.py -- depth distribution of the chain ends in the flat part of the pored bilayer (rho_head > 3 nm).

Why the mean end points of the two leaflets sit 0.45 nm apart (profile_field.png): compare per leaflet the zeta
distribution of the individual chain ends (C218 sn-2, C318 sn-1) and of their mid point; and the total density
of all acyl atoms / of CH3 vs zeta (methyl trough or a void?)."""
from md_paths import OUT, flat_files, tube_files
import numpy as np, MDAnalysis as mda
from pathlib import Path
from scipy.ndimage import gaussian_filter
u = mda.Universe(*flat_files())
res = u.select_atoms("resname DOPC").residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iC2, iA, iB, iP = idx("C2"), idx("C218"), idx("C318"), idx("P")
acylC = u.select_atoms("resname DOPC and (name C2* C3*) and not name C2 C3 C21 C31")
W = u.select_atoms("resname TIP3 and name OW OH2")
mi = lambda d, L: d - L * np.round(d / L)
cm = lambda x, L: np.angle(np.mean(np.exp(2j * np.pi * x / L))) * L / (2 * np.pi) % L
zb = np.arange(-1.5, 1.5001, 0.05); zcen = 0.5 * (zb[1:] + zb[:-1])
hist = {k: np.zeros(len(zcen)) for k in ("top_sn2", "top_sn1", "top_mid", "bot_sn2", "bot_sn1", "bot_mid", "acyl", "ch3")}
nfr = 0
for fi in range(0, len(u.trajectory), 10):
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
    H, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    i, j = np.unravel_index(np.argmax(gaussian_filter(H, 2, mode="wrap")), H.shape)
    pc = np.array([(i + 0.5) * box[0] / 90, (j + 0.5) * box[1] / 90])
    C2 = u.atoms[iC2].positions / 10
    rho = np.hypot(*mi(C2[:, :2] - pc, box[:2]).T)
    # mid plane from the flat part: mean of the two leaflets' C2 zeta (not the P cluster centre)
    flat = (lab == b) & (rho > 3.0)
    zz = mi(C2[:, 2] - zc, box[2])
    zc = zc + 0.5 * (zz[flat & (zz > 0)].mean() + zz[flat & (zz < 0)].mean())
    zz = mi(C2[:, 2] - zc, box[2])
    eA = mi(u.atoms[iA].positions[:, 2] / 10 - zc, box[2]); eB = mi(u.atoms[iB].positions[:, 2] / 10 - zc, box[2])
    eM = zz + 0.5 * (mi(eA - zz, box[2]) + mi(eB - zz, box[2]))
    for name, m in (("top", flat & (zz > 0)), ("bot", flat & (zz < 0))):
        hist[name + "_sn2"] += np.histogram(eA[m], zb)[0]; hist[name + "_sn1"] += np.histogram(eB[m], zb)[0]
        hist[name + "_mid"] += np.histogram(eM[m], zb)[0]
    a = acylC.positions / 10
    ra = np.hypot(*mi(a[:, :2] - pc, box[:2]).T)
    hist["acyl"] += np.histogram(mi(a[ra > 3.0, 2] - zc, box[2]), zb)[0]
    for e in (eA, eB):
        hist["ch3"] += np.histogram(e[flat], zb)[0]
    nfr += 1
print(f"frames {nfr}; zeta relative to the mid point between the two leaflets' glycerol layers (flat part, rho > 3 nm)")
def st(h):
    c = np.cumsum(h) / h.sum()
    q = lambda p: zcen[np.searchsorted(c, p)]
    return f"mean {np.sum(h*zcen)/h.sum():+.2f}  median {q(0.5):+.2f}  p10 {q(0.1):+.2f}  p90 {q(0.9):+.2f}  peak {zcen[np.argmax(h)]:+.2f}"
for k in ("top_sn2", "top_sn1", "top_mid", "bot_sn2", "bot_sn1", "bot_mid"):
    extra = ""
    if k.startswith("top"):
        extra = f"  below mid plane {hist[k][zcen<0].sum()/hist[k].sum():.2f}"
    else:
        extra = f"  above mid plane {hist[k][zcen>0].sum()/hist[k].sum():.2f}"
    print(f"  {k:8s}: {st(hist[k])}{extra}")
ac = hist["acyl"]; ref = ac[np.abs(zcen - 0.8) < 0.2].mean()
print("  acyl carbon density vs zeta (rel. to zeta = +-0.8):", " ".join(f"{z:+.1f}:{v/ref:.2f}" for z, v in zip(zcen[::4], ac[::4])))
