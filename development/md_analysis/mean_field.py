"""mean_field.py -- ensemble-averaged head->tail-end field around the flat MD pore (axisymmetric average).

Usage: python mean_field.py [step]    (every step-th frame of the whole trajectory, default 4)
Per frame: pore centre of the pored bilayer (core water, |z - z_mid| < 1 nm, > 50 molecules, else frame skipped);
per lipid of that bilayer: head = glycerol C2, t = head -> mid point of the two chain ends (min image per chain).
Heads are binned on a (rho, zeta) grid (0.2 nm); in each bin the mean of t in the local cylindrical frame
(t_rho, t_zeta, t_phi) over all lipids and frames.  Mean fields are what the continuum model describes.
Output: out/mean_field.npz, out/mean_field.png (70 dpi), out/mean_field_3d.html (surface of revolution of the
mean heads -> mean ends, every 15 deg)."""
from md_paths import OUT, flat_files, tube_files
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter

step = int(sys.argv[1]) if len(sys.argv) > 1 else 4
u = mda.Universe(*flat_files())
res = u.select_atoms("resname DOPC").residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iC2, iA, iB, iP = idx("C2"), idx("C218"), idx("C318"), idx("P")
W = u.select_atoms("resname TIP3 and name OW OH2")
mi = lambda d, L: d - L * np.round(d / L)
cm = lambda x, L: np.angle(np.mean(np.exp(2j * np.pi * x / L))) * L / (2 * np.pi) % L
DR = DZ = 0.2; RMAX, ZMAX = 4.4, 2.6
re = np.arange(0, RMAX + 1e-9, DR); ze = np.arange(-ZMAX, ZMAX + 1e-9, DZ)
nr, nz = len(re) - 1, len(ze) - 1
cnt = np.zeros((nr, nz)); sr = np.zeros((nr, nz)); sz = np.zeros((nr, nz)); sp = np.zeros((nr, nz)); sp2 = np.zeros((nr, nz))
sl = np.zeros((nr, nz)); endmap = np.zeros((nr, nz))
used = 0
samples = []
for fi in range(0, len(u.trajectory), step):
    u.trajectory[fi]
    box = u.dimensions[:3] / 10
    P = u.atoms[iP].positions / 10
    zP = P[:, 2]
    cen = np.array([np.percentile(zP, 25), np.percentile(zP, 75)])
    for _ in range(20):
        lab = np.argmin(np.abs(mi(zP[:, None] - cen[None, :], box[2])), axis=1)
        cen = np.array([cm(zP[lab == k], box[2]) for k in (0, 1)])
    w = W.positions / 10
    best = None
    for b in (0, 1):
        wc = w[np.abs(mi(w[:, 2] - cen[b], box[2])) < 1.0]
        if best is None or len(wc) > len(best[1]):
            best = (b, wc)
    b, wc = best
    if len(wc) < 50:
        continue
    zc = cen[b]
    H, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    i, j = np.unravel_index(np.argmax(gaussian_filter(H, 2, mode="wrap")), H.shape)
    p0 = np.array([(i + 0.5) * box[0] / 90, (j + 0.5) * box[1] / 90])
    d = mi(wc[:, :2] - p0, box[:2]); pc = p0 + d[np.hypot(d[:, 0], d[:, 1]) < 2.0].mean(0)
    C2 = u.atoms[iC2].positions / 10
    inb = lab == b
    t = 0.5 * (mi(u.atoms[iA].positions / 10 - C2, box) + mi(u.atoms[iB].positions / 10 - C2, box))
    dxy = mi(C2[:, :2] - pc, box[:2]); rho = np.hypot(dxy[:, 0], dxy[:, 1]); zeta = mi(C2[:, 2] - zc, box[2])
    er = dxy / np.maximum(rho[:, None], 1e-9); ep = np.stack([-er[:, 1], er[:, 0]], 1)
    tr = np.sum(t[:, :2] * er, 1); tp = np.sum(t[:, :2] * ep, 1); tz = t[:, 2]
    m = inb & (rho < RMAX) & (np.abs(zeta) < ZMAX)
    ir = (rho[m] / DR).astype(int); iz = ((zeta[m] + ZMAX) / DZ).astype(int)
    np.add.at(cnt, (ir, iz), 1); np.add.at(sr, (ir, iz), tr[m]); np.add.at(sz, (ir, iz), tz[m])
    np.add.at(sp, (ir, iz), tp[m]); np.add.at(sp2, (ir, iz), tp[m] ** 2); np.add.at(sl, (ir, iz), np.linalg.norm(t[m], axis=1))
    # where the ends are (for the ends map)
    E = C2 + t
    dE = mi(E[:, :2] - pc, box[:2]); rE = np.hypot(dE[:, 0], dE[:, 1]); zE = mi(E[:, 2] - zc, box[2])
    mE = inb & (rE < RMAX) & (np.abs(zE) < ZMAX)
    np.add.at(endmap, ((rE[mE] / DR).astype(int), ((zE[mE] + ZMAX) / DZ).astype(int)), 1)
    samples.append(np.column_stack([np.full(m.sum(), fi), rho[m], zeta[m], tr[m], tz[m], tp[m]]))
    used += 1
np.save(OUT / "mean_field_samples.npy", np.concatenate(samples))   # frame, rho, zeta, t_rho, t_zeta, t_phi (head = C2)
rc = 0.5 * (re[1:] + re[:-1]); zcn = 0.5 * (ze[1:] + ze[:-1])
vol = (np.pi * (re[1:] ** 2 - re[:-1] ** 2))[:, None] * DZ
with np.errstate(invalid="ignore", divide="ignore"):
    Tr, Tz, Tp = sr / cnt, sz / cnt, sp / cnt
    Tp_rms = np.sqrt(sp2 / cnt); Lmean = sl / cnt
np.savez(OUT / "mean_field.npz", rc=rc, zc=zcn, cnt=cnt, Tr=Tr, Tz=Tz, Tp=Tp, Tp_rms=Tp_rms, L=Lmean,
         head_density=cnt / vol / used, end_density=endmap / vol / used, frames=used)
print(f"frames used {used}")
# ---- table along the mean head ridge: for each rho bin the zeta>0 bin with most heads
print(f"{'rho':>5s} {'zeta_h':>6s} {'n':>6s} {'|<t>|':>6s} {'<|t|>':>6s} {'t_rho':>6s} {'t_zeta':>7s} {'<t_phi>':>7s} {'rms t_phi':>9s} {'end rho':>7s} {'end zeta':>8s}")
for i in range(nr):
    j = np.argmax(np.where(zcn > -0.1, cnt[i], -1))
    if cnt[i, j] < 200:
        continue
    print(f"{rc[i]:5.1f} {zcn[j]:6.1f} {int(cnt[i,j]):6d} {np.hypot(Tr[i,j],Tz[i,j]):6.2f} {Lmean[i,j]:6.2f} {Tr[i,j]:+6.2f} {Tz[i,j]:+7.2f} {Tp[i,j]:+7.2f} {Tp_rms[i,j]:9.2f} {rc[i]+Tr[i,j]:7.2f} {zcn[j]+Tz[i,j]:+8.2f}")
# ---- figure: head density, end density, mean arrows
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 5))
hd = gaussian_filter(np.nan_to_num(cnt / vol), 0.7); ed = gaussian_filter(endmap / vol, 0.7)
ax.contourf(rc, zcn, ed.T, levels=12, cmap="Reds", alpha=0.6)
ax.contour(rc, zcn, hd.T, levels=4, colors="royalblue", linewidths=0.8)
ok = cnt > 300
R, Z = np.meshgrid(rc, zcn, indexing="ij")
ax.quiver(R[ok], Z[ok], Tr[ok], Tz[ok], angles="xy", scale_units="xy", scale=1, width=0.003, color="k")
ax.set_aspect("equal"); ax.set_xlim(0, RMAX); ax.set_ylim(-ZMAX, ZMAX)
ax.set_xlabel("rho from pore axis [nm]"); ax.set_ylabel("zeta [nm]")
ax.set_title(f"mean head->tail-end vector (arrows, true length) per head bin; blue: head density, red: end density; {used} frames")
fig.tight_layout(); fig.savefig(OUT / "mean_field.png", dpi=70)
# ---- 3D surface of revolution
import plotly.graph_objects as go
sel = [(i, int(np.argmax(np.where(zcn > -0.1, cnt[i], -1)))) for i in range(nr)]
sel += [(i, int(np.argmax(np.where(zcn < 0.1, cnt[i], -1)))) for i in range(nr)]
sel = [(i, j) for i, j in sel if cnt[i, j] > 300]
fig3 = go.Figure()
xs, ys, zs, hx, hy, hz, ex, ey, ez = [], [], [], [], [], [], [], [], []
for ang in np.radians(np.arange(0, 360, 15)):
    c, s = np.cos(ang), np.sin(ang)
    for i, j in sel:
        r0, z0 = rc[i], zcn[j]; r1, z1 = r0 + Tr[i, j], z0 + Tz[i, j]; p1 = Tp[i, j]
        x0, y0 = r0 * c, r0 * s; x1, y1 = r1 * c - p1 * s, r1 * s + p1 * c
        xs += [x0, x1, None]; ys += [y0, y1, None]; zs += [z0, z1, None]
        hx.append(x0); hy.append(y0); hz.append(z0); ex.append(x1); ey.append(y1); ez.append(z1)
fig3.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="gray", width=2), name="mean head->end"))
fig3.add_trace(go.Scatter3d(x=hx, y=hy, z=hz, mode="markers", marker=dict(size=3, color="royalblue"), name="mean heads"))
fig3.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="markers", marker=dict(size=3, color="crimson", symbol="diamond"), name="mean tail ends"))
fig3.update_layout(scene=dict(aspectmode="data", xaxis_title="x [nm]", yaxis_title="y [nm]", zaxis_title="zeta [nm]"),
                   title="flat DOPC pore: ensemble-averaged heads and tail ends (axisymmetric mean, every 15 deg)",
                   margin=dict(l=0, r=0, t=40, b=0))
fig3.write_html(OUT / "mean_field_3d.html", include_plotlyjs=True)
print("saved mean_field.png, mean_field_3d.html")
