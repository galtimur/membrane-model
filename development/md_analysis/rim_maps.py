"""rim_maps.py -- A1-A4 for the flat MD pore: axisymmetric maps around the pore axis of the pored bilayer.

Usage: python rim_maps.py [step]     (default 2: every 2nd frame among the open-pore frames of flat_pores.csv)
Coordinates per frame: rho = xy distance from the pore centre (min image), zeta = z - z_mid of the pored bilayer;
maps are averaged over the azimuth and over frames (number density per nm^3, annular volume 2 pi rho drho dzeta).
  A1  hydrocarbon (acyl C2..C18 of both chains + H) mass-like density map, water, head (P, N, glycerol) maps;
      hydrocarbon fraction phi = HC / (HC + water + head) atoms;
  A2  head surface = ridge of the glycerol-C2 density; mid surface = ridge of the chain-end density; profiles;
  A3  per lipid: t = mean(C218, C318) - C2 (head->tail); local interface normal n = grad(phi)/|grad phi| at its
      C2 (into the core); tilt = angle(t, n); signed meridional tilt (positive = tail end tilted away from the pore
      axis relative to n); normal projection t.n (thickness proxy) and |t|;
  A4  lipids per head-surface area along the profile (area per lipid vs arc length).
Output: out/rim_maps.npz, out/rim_lipids.csv, out/rim_maps.png (70 dpi), printed tables.
"""
from md_paths import OUT, flat_files, tube_files
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter, map_coordinates

step = int(sys.argv[1]) if len(sys.argv) > 1 else 2
Pn = np.loadtxt(OUT / "flat_pores.csv", delimiter=",", skiprows=1)
u = mda.Universe(*flat_files())
lip = u.select_atoms("resname DOPC")
res = lip.residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iP, iC2, iA, iB = idx("P"), idx("C2"), idx("C218"), idx("C318")
acyl = lip.select_atoms("(name C22 C23 C24 C25 C26 C27 C28 C29 C210 C211 C212 C213 C214 C215 C216 C217 C218 "
                        "C32 C33 C34 C35 C36 C37 C38 C39 C310 C311 C312 C313 C314 C315 C316 C317 C318)")
head = lip.select_atoms("name P N O11 O12 O13 O14 C1 C2 C3 C11 C12 C13 C14 C15 O21 O22 O31 O32 C21 C31")
water = u.select_atoms("resname TIP3")
gly = lip.select_atoms("name C2"); ends = lip.select_atoms("name C218 C318")
DR, DZ, RMAX, ZMAX = 0.1, 0.1, 4.4, 3.5
re = np.arange(0, RMAX + 1e-9, DR); ze = np.arange(-ZMAX, ZMAX + 1e-9, DZ)
rc = 0.5 * (re[1:] + re[:-1]); zcen = 0.5 * (ze[1:] + ze[:-1])
vol = (np.pi * (re[1:] ** 2 - re[:-1] ** 2))[:, None] * DZ
maps = {k: np.zeros((len(rc), len(zcen))) for k in ("hc", "water", "head", "gly", "ends")}
mi = lambda d, L: d - L * np.round(d / L)
frames = [int(r[0]) for r in Pn if r[1] == 1 and r[7] > 50][::step]
pore_of = {int(r[0]): r for r in Pn if r[1] == 1}
lip_rows = []


def cyl(x, pc, zc, box):
    d = mi(x[:, :2] - pc, box[:2])
    return np.hypot(d[:, 0], d[:, 1]), mi(x[:, 2] - zc, box[2]), d


for fi in frames:
    u.trajectory[fi]
    box = u.dimensions[:3] / 10
    r = pore_of[fi]; pc = r[3:5]; zc = r[2]
    for key, grp in (("hc", acyl), ("water", water), ("head", head), ("gly", gly), ("ends", ends)):
        rr, zz, _ = cyl(grp.positions / 10, pc, zc, box)
        H, _, _ = np.histogram2d(rr, zz, bins=[re, ze])
        maps[key] += H
    C2 = u.atoms[iC2].positions / 10
    EA = u.atoms[iA].positions / 10; EB = u.atoms[iB].positions / 10
    t = 0.5 * (mi(EA - C2, box) + mi(EB - C2, box))          # head -> mid of the two chain ends (min image per chain)
    r2, z2, d2 = cyl(C2, pc, zc, box)
    inb = np.abs(z2) < 3.4
    for i in np.flatnonzero(inb):
        lip_rows.append((fi, i, r2[i], z2[i], d2[i, 0], d2[i, 1], *t[i]))
nf = len(frames)
dens = {k: v / vol / nf for k, v in maps.items()}
S = lambda a: gaussian_filter(a, 1.5)
phi = S(maps["hc"]) / np.maximum(S(maps["hc"] + maps["water"] + maps["head"]), 1e-9)
# phi on the counts of heavy+H atoms is not a volume fraction, but its gradient direction is the interface normal
gr, gz = np.gradient(phi, DR, DZ)
L = np.array(lip_rows)
# interface normal at each lipid's glycerol C2 (bilinear on the map)
fr_r = (L[:, 2] - rc[0]) / DR; fr_z = (L[:, 3] - zcen[0]) / DZ
nr = map_coordinates(gr, [fr_r, fr_z], order=1, mode="nearest"); nz = map_coordinates(gz, [fr_r, fr_z], order=1, mode="nearest")
nn = np.hypot(nr, nz) + 1e-12; nr, nz = nr / nn, nz / nn                 # points into the core (phi increases)
er = np.stack([L[:, 4], L[:, 5]], 1) / np.maximum(L[:, 2:3], 1e-9)       # radial unit vector (xy)
t = L[:, 6:9]; tl = np.linalg.norm(t, axis=1)
t_r = np.sum(t[:, :2] * er, 1); t_z = t[:, 2]; t_phi = er[:, 0] * t[:, 1] - er[:, 1] * t[:, 0]
tn = t_r * nr + t_z * nz                                                 # normal projection
# meridional tangent pointing away from the pore axis along the surface: rotate n by 90 deg so that its r-component >= 0
tg_r, tg_z = -nz, nr
flip = (tg_r < 0) | ((np.abs(tg_r) < 1e-6) & (tg_z < 0))
tg_r, tg_z = np.where(flip, -tg_r, tg_r), np.where(flip, -tg_z, tg_z)
t_tan = t_r * tg_r + t_z * tg_z
tilt = np.degrees(np.arccos(np.clip(tn / tl, -1, 1)))
np.savetxt(OUT / "rim_lipids.csv", np.column_stack([L[:, :4], tl, tn, t_tan, t_phi, tilt, nr, nz]), delimiter=",",
           header="frame,lipid,rho_C2,zeta_C2,len_t,t_dot_n,t_tangent_outward,t_azimuthal,tilt_deg,n_r,n_z")
np.savez(OUT / "rim_maps.npz", rc=rc, zc=zcen, phi=phi, **dens)
# ---- A1: hydrocarbon density uniformity in the core (phi > 0.9 region)
hc = gaussian_filter(dens["hc"], 1.0)
bulk = hc[(rc > 3.3)[:, None] & (np.abs(zcen) < 1.0)[None, :]].mean()
print(f"frames {nf}; bulk core HC atom density {bulk:.1f} /nm3")
print("A1  HC density / bulk at zeta = 0 (mid plane) vs rho, and min over |zeta|<0.5:")
for r0 in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0):
    i = np.argmin(np.abs(rc - r0)); j = np.abs(zcen) < 0.5
    w = gaussian_filter(dens["water"], 1.0)[i, j].mean()
    print(f"   rho {r0:4.2f}: HC {hc[i, np.argmin(np.abs(zcen))]/bulk:5.2f}  (min {hc[i, j].min()/bulk:5.2f})  water {w:6.2f}/nm3")
# ---- A2: profiles
g = gaussian_filter(dens["gly"], 1.5); e = gaussian_filter(dens["ends"], 1.5)
print("A2  head-surface (glycerol ridge) zeta_h(rho) for zeta>0 and zeta<0; chain-end ridge zeta_e(rho):")
for r0 in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0):
    i = np.argmin(np.abs(rc - r0))
    up, dn = zcen > 0, zcen < 0
    zh_u = zcen[up][np.argmax(g[i, up])]; zh_d = zcen[dn][np.argmax(g[i, dn])]
    print(f"   rho {r0:4.2f}: head +{zh_u:4.2f} / {zh_d:5.2f}  gly peak {g[i].max():6.2f}  ends at zeta {zcen[np.argmax(e[i])]:+4.2f} (peak {e[i].max():5.2f})")
j0 = np.abs(zcen) < 0.25
print(f"   rim (glycerol peak on the mid plane): rho = {rc[np.argmax(g[:, j0].mean(1))]:.2f} nm")
# ---- A3: tilt vs rho of the glycerol
print("A3  per lipid vs rho_C2: |t|, t.n (normal projection), tilt, outward tangential t, azimuthal |t|")
bins = [0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5]
rr = L[:, 2]
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (rr >= lo) & (rr < hi)
    if m.sum() < 30:
        continue
    print(f"   rho {lo:3.1f}-{hi:3.1f} n {m.sum():5d}: |t| {tl[m].mean():.2f}  t.n {tn[m].mean():+.2f}  tilt {tilt[m].mean():5.1f} deg  "
          f"t_out {t_tan[m].mean():+.2f}  |t_az| {np.abs(t_phi[m]).mean():.2f}")
# ---- plot
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, k, tt in ((ax[0], "hc", "acyl atoms / nm^3"), (ax[1], "gly", "glycerol C2 / nm^3"), (ax[2], "ends", "chain ends / nm^3")):
    im = a.pcolormesh(rc, zcen, gaussian_filter(dens[k], 1.0).T, shading="auto"); a.set_title(tt); a.set_xlabel("rho [nm]"); a.set_ylabel("zeta [nm]")
    a.set_aspect("equal"); fig.colorbar(im, ax=a)
fig.tight_layout(); fig.savefig(OUT / "rim_maps.png", dpi=70)
print("saved", OUT / "rim_maps.png")
