"""tube_pore_geometry.py -- DOPC tails around the hydrophilic pore in the wall of the MD tube.

Usage: python tube_pore_geometry.py [step]      (every step-th frame, default 5)
Input: data/md/trajs/tube_7_nm.{gro,xtc}: one DOPC tube along z (periodic), CHARMM36 names.
Per frame: tube axis = mean xy of P; local mid surface R_mid(theta, z) = smoothed mean radius of the tail
ends (C218, C318) on a 36 x 8 grid; core water = |r - R_mid| < 0.6 nm; pore centre = circular mean of the
core water (theta, z); pore radius from the core-water area on the (R theta, z) sheet (fine grid, smoothed,
5 % of the peak).  Per lipid: leaflet (r_P < R_mid: inner), in-sheet distance d of its P from the pore centre
(sqrt((R_mid dtheta)^2 + dz^2), periodic z), s = d - R_pore, side (axial if |dz| > |R dtheta|), chain length
glycerol C2 -> chain end (both chains), in-sheet offset of the end from its P away from the pore (d_E - d_P),
|r_E - R_mid| (end distance from the mid surface).
Output: out/tube_lipids.csv, out/tube_pores.csv.
"""
from md_paths import OUT, flat_files, tube_files
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter

step = int(sys.argv[1]) if len(sys.argv) > 1 else 5
u = mda.Universe(*tube_files())
res = u.select_atoms("resname DOPC").residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iP, iC2, iA, iB = idx("P"), idx("C2"), idx("C218"), idx("C318")
Wo = u.select_atoms("resname TIP3 and name OW")
NT, NZ = 36, 8
rows, pores = [], []


def cyl(x, c):
    d = x[:, :2] - c
    return np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])


for fi in range(0, len(u.trajectory), step):
    u.trajectory[fi]
    box = u.dimensions[:3] / 10.0
    P = u.atoms[iP].positions / 10; C2 = u.atoms[iC2].positions / 10
    EA = u.atoms[iA].positions / 10; EB = u.atoms[iB].positions / 10
    c = P[:, :2].mean(0)
    Eall = np.concatenate([EA, EB])
    re, te = cyl(Eall, c)
    def grid(t, z):
        return (((t + np.pi) / (2 * np.pi) * NT).astype(int) % NT, ((z % box[2]) / box[2] * NZ).astype(int) % NZ)
    it, iz = grid(te, Eall[:, 2])
    S = np.zeros((NT, NZ)); N = np.zeros((NT, NZ))
    np.add.at(S, (it, iz), re); np.add.at(N, (it, iz), 1)
    Rm = gaussian_filter(S, 1, mode="wrap") / np.maximum(gaussian_filter(N, 1, mode="wrap"), 1e-9)
    Rbar = float(np.median(re))
    Rmid = lambda r, t, z: Rm[grid(t, z)]
    w = Wo.positions / 10; rw, tw = cyl(w, c)
    core = np.abs(rw - Rmid(rw, tw, w[:, 2])) < 0.6
    if core.sum() < 5:
        continue
    t0 = np.angle(np.mean(np.exp(1j * tw[core])))
    z0 = (np.angle(np.mean(np.exp(2j * np.pi * w[core, 2] / box[2]))) * box[2] / (2 * np.pi)) % box[2]
    def sheet(t, z):
        dt = np.angle(np.exp(1j * (t - t0)))
        dz = z - z0; dz -= box[2] * np.round(dz / box[2])
        return Rbar * dt, dz
    # pore radius from the core-water area on the sheet (0.1 nm grid around the centre)
    xs, zs = sheet(tw[core], w[core, 2])
    H, _, _ = np.histogram2d(xs, zs, bins=60, range=[[-3, 3], [-3, 3]])
    Hs = gaussian_filter(H, 2)
    Rp = np.sqrt(np.count_nonzero(Hs > 0.05 * Hs.max()) * 0.01 / np.pi)
    pores.append((fi, u.trajectory.time / 1000, np.degrees(t0), z0, Rp, core.sum(), Rbar))
    rP, tP = cyl(P, c)
    inner = rP < Rmid(rP, tP, P[:, 2])
    xP, zP = sheet(tP, P[:, 2]); dP = np.hypot(xP, zP)
    axial = np.abs(zP) > np.abs(xP)
    for ch, E in ((2, EA), (1, EB)):
        dv = E - C2; dv -= box * np.round(dv / box)           # minimum image (z periodic)
        L = np.linalg.norm(dv, axis=1)
        rE, tE = cyl(E, c)
        xE, zE = sheet(tE, E[:, 2]); dE = np.hypot(xE, zE)
        dm = np.abs(rE - Rmid(rE, tE, E[:, 2]))
        for i in range(len(P)):
            rows.append((fi, i, ch, inner[i], axial[i], dP[i], dP[i] - Rp, Rp, L[i], dE[i] - dP[i], dm[i], dE[i] - Rp))
    print(f"t={u.trajectory.time/1000:5.1f} ns pore theta {np.degrees(t0):6.1f} z {z0:4.2f} R_pore {Rp:.2f} nm core water {core.sum()}", flush=True)
np.savetxt(OUT / "tube_lipids.csv", np.array(rows, float), delimiter=",",
           header="frame,lipid,chain,inner,axial,d_P_nm,s_nm,R_pore_nm,len_C2_end_nm,end_offset_nm,end_dist_mid_nm,s_end_nm")
np.savetxt(OUT / "tube_pores.csv", np.array(pores), delimiter=",",
           header="frame,time_ns,theta_deg,z_nm,R_pore_nm,n_core_water,R_mid_nm")
