"""recheck_flat.py -- independent re-check of the flat-pore MD numbers (pored bilayer only).

Per open frame (core water > 50 in the pored bilayer, flat_pores.csv): pore radius from core water with two
thresholds; per lipid of the pored bilayer: s = rho_P - R_pore; chain lengths glycerol C2 -> C218 (sn-2) and
C2 -> C318 (sn-1); the in-plane radial offset of the tail ends relative to their own P (do the ends go
towards or away from the pore?); fraction of ends within 0.5 nm of the mid-plane; tail-end areal density
(both chains, per annulus area of the xy projection) normalised by the bulk."""
from md_paths import OUT, flat_files, tube_files
import numpy as np, MDAnalysis as mda
from pathlib import Path
from scipy.ndimage import gaussian_filter
Pn = np.loadtxt(OUT / "flat_pores.csv", delimiter=",", skiprows=1)
pores = {int(r[0]): r for r in Pn if r[1] == 1 and r[7] > 50}
u = mda.Universe(*flat_files())
res = u.select_atoms("resname DOPC").residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iP, iC2, iA, iB = idx("P"), idx("C2"), idx("C218"), idx("C318")
W = u.select_atoms("resname TIP3 and name OH2 OW O")
mi = lambda d, L: d - L * np.round(d / L)
edges = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
nb = len(edges) - 1
acc = {k: [[] for _ in range(nb)] for k in ("len", "radial", "nearmid")}
ends_cnt = np.zeros(nb); P_cnt = np.zeros(nb); area = np.zeros(nb); R2 = []; nfr = 0
for fi in sorted(pores):
    u.trajectory[fi]; box = u.dimensions[:3] / 10
    pc, zc, Rp = pores[fi][3:5], pores[fi][2], pores[fi][5]
    w = W.positions / 10; wc = w[np.abs(mi(w[:, 2] - zc, box[2])) < 1.0, :2]
    H, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    Hs = gaussian_filter(H, 2, mode="wrap"); R2.append(np.sqrt(np.count_nonzero(Hs > 0.2 * Hs.max()) * (box[0] / 90) ** 2 / np.pi))
    P = u.atoms[iP].positions / 10; C2 = u.atoms[iC2].positions / 10
    inb = np.abs(mi(P[:, 2] - zc, box[2])) < 3.5
    dP = mi(P[:, :2] - pc, box[:2]); rP = np.hypot(*dP.T); s = rP - Rp
    for iE in (iA, iB):
        E = u.atoms[iE].positions / 10
        L = np.linalg.norm(mi(E - C2, box), axis=1)
        dE = mi(E[:, :2] - pc, box[:2]); rE = np.hypot(*dE.T)
        sE = rE - Rp
        nearmid = np.abs(mi(E[:, 2] - zc, box[2])) < 0.5
        for k in range(nb):
            m = inb & (s >= edges[k]) & (s < edges[k + 1])
            acc["len"][k] += list(L[m]); acc["radial"][k] += list((rE - rP)[m]); acc["nearmid"][k] += list(nearmid[m])
            ends_cnt[k] += np.sum(inb & (sE >= edges[k]) & (sE < edges[k + 1]))
    g = (np.arange(300) + 0.5) / 300; GX, GY = np.meshgrid(g * box[0], g * box[1])
    gr = np.hypot(*mi(np.stack([GX.ravel(), GY.ravel()], 1) - pc, box[:2]).T) - Rp
    for k in range(nb):
        area[k] += np.sum((gr >= edges[k]) & (gr < edges[k + 1])) * box[0] * box[1] / gr.size
        P_cnt[k] += np.sum(inb & (s >= edges[k]) & (s < edges[k + 1]))
    nfr += 1
print(f"open frames {nfr}; R_pore (5% thr) {np.mean([pores[f][5] for f in pores]):.2f} nm, (20% thr) {np.mean(R2):.2f} nm")
bulk = ends_cnt[-2:].sum() / area[-2:].sum(); bulkP = P_cnt[-2:].sum() / area[-2:].sum()
print(f"{'s [nm]':>11s} {'lip/nm2':>8s} {'ends/nm2':>9s} {'ends rel':>8s} {'len mean':>9s} {'len p95':>8s} {'len max':>8s} {'end-P radial':>12s} {'ends |dz|<.5':>12s}")
for k in range(nb):
    L = np.array(acc["len"][k]); r = np.array(acc["radial"][k]); nm = np.array(acc["nearmid"][k])
    print(f"{edges[k]:5.1f}..{edges[k+1]:<4.1f} {P_cnt[k]/area[k]:8.2f} {ends_cnt[k]/area[k]:9.2f} {ends_cnt[k]/area[k]/bulk:8.2f} {L.mean():9.2f} {np.percentile(L,95):8.2f} {L.max():8.2f} {r.mean():+12.2f} {nm.mean():12.2f}")
print(f"bulk (s 2..4): lipids {bulkP:.2f}/nm2 per bilayer -> area/lipid {2/bulkP:.3f} nm2")
