"""flat_pore_geometry.py -- DOPC tails around the hydrophilic pore of the flat MD system.

Usage: python flat_pore_geometry.py [step]      (every step-th frame, default 10)
Input: data/md/trajs/flat.{gro,xtc}  (two bilayers stacked along z, periodic; CHARMM36 names).
Per frame, per bilayer:
  * pore = water inside the bilayer core (|z - z_mid| < 1 nm), smoothed 2D density maximum (periodic);
    R_pore = sqrt(water-covered area / pi);
  * per lipid: rho = xy distance of its P from the pore centre (min image), tail lengths
    |C_end - P| for sn-2 (C218) and sn-1 (C318), tilt of P->C_end against the normal,
    z-offset of C_end from the bilayer mid-plane, leaflet sign.
Output: development/md_analysis/out/flat_lipids.csv, flat_pores.csv
"""
from md_paths import OUT, flat_files, tube_files
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter

step = int(sys.argv[1]) if len(sys.argv) > 1 else 10
u = mda.Universe(*flat_files())
lip = u.select_atoms("resname DOPC")
water = u.select_atoms("resname TIP3 and name OH2 OW O")
res = lip.residues
Pidx = np.array([r.atoms[r.atoms.names == "P"][0].index for r in res])
E2 = np.array([r.atoms[r.atoms.names == "C218"][0].index for r in res])   # sn-2 chain end
E1 = np.array([r.atoms[r.atoms.names == "C318"][0].index for r in res])   # sn-1 chain end
NB = 90  # 2D grid for pore search, bins over box


def mi(d, L):
    return d - L * np.round(d / L)


def circ_mean(x, L):
    return np.angle(np.mean(np.exp(2j * np.pi * x / L))) * L / (2 * np.pi) % L


rows, pores = [], []
for fi in range(0, len(u.trajectory), step):
    u.trajectory[fi]
    box = u.dimensions[:3] / 10.0
    P = u.atoms[Pidx].positions / 10.0
    Ce2 = u.atoms[E2].positions / 10.0
    Ce1 = u.atoms[E1].positions / 10.0
    W = water.positions / 10.0
    # two bilayers: 2-means in periodic z of the P atoms (lipids of one bilayer)
    zP = P[:, 2]
    cen = np.array([circ_mean(zP[zP < 0.5 * box[2]] if False else zP, box[2]) + k * box[2] / 2 for k in (0, 1)]) % box[2]
    cen = np.array([np.percentile(zP, 25), np.percentile(zP, 75)])
    for _ in range(30):
        lab = np.argmin(np.abs(mi(zP[:, None] - cen[None, :], box[2])), axis=1)
        cen = np.array([circ_mean(zP[lab == k], box[2]) for k in (0, 1)])
    for b in range(2):
        zc = cen[b]
        m = lab == b
        # water in the core of this bilayer
        wm = np.abs(mi(W[:, 2] - zc, box[2])) < 1.0
        Wc = W[wm, :2]
        H, _, _ = np.histogram2d(Wc[:, 0] % box[0], Wc[:, 1] % box[1], bins=NB,
                                 range=[[0, box[0]], [0, box[1]]])
        Hs = gaussian_filter(H, sigma=2, mode="wrap")
        ix, iy = np.unravel_index(np.argmax(Hs), Hs.shape)
        pc = np.array([(ix + 0.5) * box[0] / NB, (iy + 0.5) * box[1] / NB])
        # covered area: bins with at least 1 water (smoothed above 1% of the peak), in nm^2
        cov = np.count_nonzero(Hs > 0.05 * Hs.max()) * (box[0] / NB) * (box[1] / NB)
        Rp = np.sqrt(cov / np.pi)
        Pb = P[m]
        dxy = mi(Pb[:, :2] - pc[None, :], box[:2])
        rho = np.hypot(dxy[:, 0], dxy[:, 1])
        v2 = mi(Ce2[m] - Pb, box); v1 = mi(Ce1[m] - Pb, box)
        l2 = np.linalg.norm(v2, axis=1); l1 = np.linalg.norm(v1, axis=1)
        t2 = np.degrees(np.arccos(np.clip(np.abs(v2[:, 2]) / l2, -1, 1)))
        t1 = np.degrees(np.arccos(np.clip(np.abs(v1[:, 2]) / l1, -1, 1)))
        dz2 = mi(Ce2[m, 2] - zc, box[2]); dz1 = mi(Ce1[m, 2] - zc, box[2])
        leaf = np.sign(mi(Pb[:, 2] - zc, box[2]))
        for i in range(len(Pb)):
            rows.append((fi, b, rho[i], Rp, leaf[i], l2[i], l1[i], t2[i], t1[i], dz2[i], dz1[i]))
        pores.append((fi, b, zc, pc[0], pc[1], Rp, m.sum(), len(Wc)))
    if fi == 0:
        print("frame 0 pores:", [tuple(np.round(p, 2)) for p in pores], flush=True)
np.savetxt(OUT / "flat_lipids.csv", np.array(rows), delimiter=",",
           header="frame,bilayer,rho_nm,R_pore_nm,leaflet,len_sn2_nm,len_sn1_nm,tilt_sn2_deg,tilt_sn1_deg,dz_sn2_nm,dz_sn1_nm")
np.savetxt(OUT / "flat_pores.csv", np.array(pores), delimiter=",",
           header="frame,bilayer,zc,px,py,R_pore_nm,n_lipid,n_core_water")
print("saved", len(rows), "lipid rows", flush=True)
