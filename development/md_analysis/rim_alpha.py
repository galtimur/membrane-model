"""rim_alpha.py -- area per lipid alpha(s) along the rim of the flat MD pore, at several molecular levels,
and how much water reaches the hydrophobic core there.  Model-free: only atom positions and lipid counts.

Usage:  python rim_alpha.py [--gro G --xtc X] [--step 2] [--tag flat] [--h0 1.5]
        (defaults: md_paths.flat_files(); works for the original flat.xtc (TIP3/OH2) and for the GROMACS
         replicas data/md/sim/run/rep_T/{start.gro,prod.xtc} (SOL/OW)).

Method (see rim_alpha.md for the full description and caveats)
  Per frame: the pored bilayer = the one with most water within |z - z_mid| < 1 nm; pore axis = maximum of
  the smoothed 2D density of that core water (refined by the mean within 2 nm), as in mean_field.py.
  Every lipid of the pored bilayer gives one marker point per level, in cylindrical coordinates about the
  pore axis: rho (distance from the axis) and zeta (height above the bilayer mid-plane).
  Levels: P, C2 (glycerol), CO (mean of the ester carbons C21, C31), END (mean of chain ends C218, C318),
  and HX = the atom whose mean depth |zeta| in the flat part (rho > 3 nm) is closest to h0 (model level X:
  in the model the neutral surface X lies h0 above the tail-end surface M).
  For each level, the pooled (rho, zeta) cloud of all frames defines a mean meridian curve: one sheet running
  lower flat part -> around the rim -> upper flat part (the pore joins the two leaflets).  Arc length s is
  measured along it, s = 0 at the rim (zeta = 0), s < 0 lower, s > 0 upper.  Every marker is projected on
  the nearest curve point; the number of lipids per frame in an s-bin, n(s), and the area of the surface of
  revolution of that bin, A(s) = sum 2 pi rho ds, give a(s) = A/n and alpha(s) = a(s)/a_ref - 1.
  a_ref: (i) a_far = a(s) averaged over the flat part rho in [3, L/2 - 0.3] of the same level;
         (ii) a_int = box area / lipids per leaflet of the intact bilayer.
  The two bilayers share the box area at zero total tension, so the pored one carries tension +g and the
  intact one -g; a_far > a_int measures that (g ~ K_A (a_far - a_int)/a0 / 2 per bilayer, linear).
  Water: (a) oxygen density in (s, n) around the CO curve (n = signed normal distance, n > 0 towards water);
  (b) per lipid: number of water oxygens within 0.45 nm of its deep chain carbons (C24..C218, C34..C318),
  binned by the lipid's s on the CO curve; same quantity for the intact bilayer as the flat reference.
Output: out/rim_alpha_<tag>.npz, out/rim_alpha_<tag>.csv (profiles), out/rim_alpha_<tag>.png (70 dpi), log.
"""
import argparse
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from md_paths import OUT, flat_files

ap = argparse.ArgumentParser()
g0, x0 = flat_files()
ap.add_argument("--gro", default=g0); ap.add_argument("--xtc", default=x0)
ap.add_argument("--step", type=int, default=2); ap.add_argument("--tag", default="flat")
ap.add_argument("--h0", type=float, default=1.5)
ap.add_argument("--hx", default="C31", help="atom of the h0 level (C31 for DOPC, depth 1.53); 'auto' = closest to h0")
ap.add_argument("--align", action="store_true", help="shift rho per frame by its rim radius (CO, |zeta|<0.5) minus the median")
ap.add_argument("--rsel", default="all", choices=["all", "small", "mid", "large"], help="frames by tercile of the rim radius")
ap.add_argument("--b0", type=int, default=0, help="first frame"); ap.add_argument("--b1", type=int, default=-1)
A = ap.parse_args()

u = mda.Universe(A.gro, A.xtc)
res = u.select_atoms("resname DOPC").residues
NL = len(res)
names = list(res[0].atoms.names)
heavy = [n for n in names if not n.startswith("H")]
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
I = {n: idx(n) for n in heavy}
W = u.select_atoms("(resname TIP3 SOL) and name OW OH2")
deep = [f"C2{k}" for k in range(4, 19)] + [f"C3{k}" for k in range(4, 19)]
Ideep = np.stack([I[n] for n in deep], 1)                      # (NL, 30)
mi = lambda d, L: d - L * np.round(d / L)
cm = lambda x, L: np.angle(np.mean(np.exp(2j * np.pi * x / L))) * L / (2 * np.pi) % L
RCUT = 0.45

frames = range(A.b0, len(u.trajectory) if A.b1 < 0 else A.b1, A.step)
rec = []          # per frame per lipid of the pored bilayer: frame, rho/zeta of each level, contacts
depth_far = {n: [] for n in heavy}
a_int, a_box, Rp, used = [], [], [], 0
wat = []          # (frame, rho, zeta) of water near the pored bilayer
cont_int = []
for fi in frames:
    u.trajectory[fi]
    box = u.dimensions[:3] / 10
    X = u.atoms.positions / 10
    zP = X[I["P"], 2]
    cen = np.array([np.percentile(zP, 25), np.percentile(zP, 75)])
    for _ in range(20):
        lab = np.argmin(np.abs(mi(zP[:, None] - cen[None, :], box[2])), axis=1)
        cen = np.array([cm(zP[lab == k], box[2]) for k in (0, 1)])
    w = W.positions / 10
    core = [np.abs(mi(w[:, 2] - cen[b], box[2])) < 1.0 for b in (0, 1)]
    b = int(np.argmax([c.sum() for c in core]))
    if core[b].sum() < 50:
        continue
    wc = w[core[b]]; zc = cen[b]
    H, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    i, j = np.unravel_index(np.argmax(gaussian_filter(H, 2, mode="wrap")), H.shape)
    p0 = np.array([(i + 0.5) * box[0] / 90, (j + 0.5) * box[1] / 90])
    d = mi(wc[:, :2] - p0, box[:2]); pc = p0 + d[np.hypot(d[:, 0], d[:, 1]) < 2.0].mean(0)
    Rp.append(np.sqrt(core[b].sum() * 0.0299 / (2.0 * np.pi)))       # rough: core water volume / height 2 nm
    inb = lab == b
    nleaf_int = (~inb).sum() / 2
    a_int.append(box[0] * box[1] / nleaf_int); a_box.append(box[0] * box[1])

    def cyl(P):
        dd = mi(P[:, :2] - pc, box[:2])
        return np.hypot(dd[:, 0], dd[:, 1]), mi(P[:, 2] - zc, box[2])

    lev = {}
    for key, ats in [("P", ["P"]), ("C2", ["C2"]), ("CO", ["C21", "C31"]), ("END", ["C218", "C318"])]:
        ref = X[I[ats[0]]]
        P = ref + np.mean([mi(X[I[a]] - ref, box) for a in ats], 0)
        lev[key] = cyl(P)
    # atom depths in the flat part (for HX) and full atom rho/zeta for HX selection later
    rhoC2, zC2 = lev["C2"]
    far = inb & (rhoC2 > 3.0) & (rhoC2 < box[0] / 2 - 0.3)
    allrz = {}
    for n in heavy:
        r_, z_ = cyl(X[I[n]])
        allrz[n] = (r_, z_)
        depth_far[n].append(np.abs(z_[far]))
    # water - deep chain carbon contacts per lipid (periodic KD tree)
    Xw = w % box; Xc = X[Ideep.ravel()] % box
    tw = cKDTree(Xw, boxsize=box); tc = cKDTree(Xc, boxsize=box)
    pairs = tc.query_ball_tree(tw, RCUT)
    per_atom_sets = pairs
    nc = np.zeros(NL)
    for li in range(NL):
        s_ = set()
        for k in range(li * 30, li * 30 + 30):
            s_.update(per_atom_sets[k])
        nc[li] = len(s_)
    cont_int.append(nc[~inb].mean())
    sel = np.where(inb)[0]
    row = np.column_stack([np.full(len(sel), fi)] +
                          [np.column_stack(lev[k])[sel] for k in ("P", "C2", "CO", "END")] +
                          [nc[sel]])
    rec.append((row, {n: np.column_stack(allrz[n])[sel] for n in heavy}))
    rw, zw = cyl(w)
    m = (np.abs(zw) < 3.0) & (rw < box[0] / 2)
    wat.append(np.column_stack([np.full(m.sum(), fi), rw[m], zw[m]]))
    used += 1

nf = used
L2 = np.mean(a_box) ** 0.5 / 2
dfar = {n: np.mean(np.concatenate(v)) for n, v in depth_far.items()}
HX = min(dfar, key=lambda n: abs(dfar[n] - A.h0)) if A.hx == "auto" else A.hx
log = []
pr = lambda s: (print(s), log.append(s))
pr(f"frames used {nf}, lipids in pored bilayer {rec[0][0].shape[0]}, L/2 = {L2:.2f} nm, pore R ~ {np.mean(Rp):.2f} +- {np.std(Rp):.2f}")
pr("mean depth |zeta| in the flat part (rho > 3 nm) [nm]: " +
   ", ".join(f"{n} {dfar[n]:.2f}" for n in ["N", "P", "C1", "C2", "C3", "C21", "C31", "C22", "C32", "C24", "C34", "C218", "C318"]))
pr(f"HX level (h0 = {A.h0}, --hx {A.hx}): atom {HX}, depth {dfar[HX]:.2f}")

R = np.concatenate([r[0] for r in rec])
LV = {"P": R[:, 1:3], "C2": R[:, 3:5], "CO": R[:, 5:7], "END": R[:, 7:9],
      "HX": np.concatenate([r[1][HX] for r in rec])}
NC = R[:, 9]
a_int_m = np.mean(a_int)
WW = np.concatenate(wat)
# per-frame rim radius of the CO level: median rho of CO markers near the mid-plane close to the axis
fr = R[:, 0]; ufr = np.unique(fr)
co = LV["CO"]
r_t = np.array([np.median(co[(fr == f) & (np.abs(co[:, 1]) < 0.5) & (co[:, 0] < 2.5), 0])
                if np.any((fr == f) & (np.abs(co[:, 1]) < 0.5) & (co[:, 0] < 2.5)) else np.nan for f in ufr])
pr(f"rim radius of CO per frame: median {np.nanmedian(r_t):.2f}, std {np.nanstd(r_t):.2f}, "
   f"p10-p90 {np.nanpercentile(r_t, 10):.2f}-{np.nanpercentile(r_t, 90):.2f} nm")
keep = ~np.isnan(r_t)
if A.rsel != "all":
    q1, q2 = np.nanpercentile(r_t, [100 / 3, 200 / 3])
    keep &= {"small": r_t < q1, "mid": (r_t >= q1) & (r_t < q2), "large": r_t >= q2}[A.rsel]
kf = set(ufr[keep])
mrow = np.array([f in kf for f in fr]); mw = np.array([f in kf for f in WW[:, 0]])
if A.align:
    sh = dict(zip(ufr, r_t - np.nanmedian(r_t)))
    d_l = np.array([sh[f] for f in fr]); d_w = np.array([sh.get(f, 0.0) for f in WW[:, 0]])
    for k in LV:
        LV[k] = LV[k].copy(); LV[k][:, 0] -= d_l
    WW = WW.copy(); WW[:, 1] -= d_w
R = R[mrow]; NC = NC[mrow]; LV = {k: v[mrow] for k, v in LV.items()}; WW = WW[mw]
nf = len(kf)
pr(f"selection: rsel={A.rsel}, align={A.align}, frames {nf}")


def meridian(rz):
    """mean meridian curve through the pooled (rho, zeta) cloud: lower flat -> rim -> upper flat."""
    rho, zeta = rz[:, 0], rz[:, 1]
    d = np.median(np.abs(zeta[rho > 3.0]))
    rmin = np.percentile(rho, 1.0)
    rc = rmin + max(d, 0.3)
    left = rho < rc
    ph = np.arctan2(zeta[left], rho[left] - rc) % (2 * np.pi)          # in (pi/2, 3pi/2)
    pb = np.linspace(np.pi / 2, 3 * np.pi / 2, 37)
    k = np.digitize(ph, pb) - 1
    rr = np.array([np.median(np.hypot(rho[left] - rc, zeta[left])[k == q]) if np.sum(k == q) > 20 else np.nan
                   for q in range(36)])
    phc = 0.5 * (pb[1:] + pb[:-1]); ok = ~np.isnan(rr)
    rim = np.column_stack([rc + rr[ok] * np.cos(phc[ok]), rr[ok] * np.sin(phc[ok])])[::-1]   # bottom -> top
    rb = np.arange(rc, L2 + 1e-9, 0.1); rbc = 0.5 * (rb[1:] + rb[:-1])
    up = np.array([np.median(zeta[(rho >= rb[q]) & (rho < rb[q + 1]) & (zeta > 0)]) for q in range(len(rbc))])
    lo = np.array([np.median(zeta[(rho >= rb[q]) & (rho < rb[q + 1]) & (zeta < 0)]) for q in range(len(rbc))])
    pts = np.vstack([np.column_stack([rbc, lo])[::-1], rim, np.column_stack([rbc, up])])
    pts = pts[~np.isnan(pts).any(1)]
    pts = np.column_stack([gaussian_filter1d(pts[:, 0], 1.5, mode="nearest"), gaussian_filter1d(pts[:, 1], 1.5, mode="nearest")])
    seg = np.hypot(*np.diff(pts, axis=0).T); sc = np.concatenate([[0], np.cumsum(seg)])
    sf = np.arange(0, sc[-1], 0.01)
    cur = np.column_stack([np.interp(sf, sc, pts[:, 0]), np.interp(sf, sc, pts[:, 1])])
    i0 = np.argmin(np.where(cur[:, 0] < rc, np.abs(cur[:, 1]), np.inf))
    return cur, sf - sf[i0]


DS = 0.2
out = {}
csv_rows = []
for key in ["P", "CO", "C2", "HX"]:
    rz = LV[key]
    cur, s = meridian(rz)
    tree = cKDTree(cur)
    _, k = tree.query(rz)
    sl = s[k]
    edges = np.arange(np.floor(s.min() / DS) * DS, s.max() + DS, DS)
    cnt, _ = np.histogram(sl, edges)
    dsf = np.gradient(s)
    area, _ = np.histogram(s, edges, weights=2 * np.pi * cur[:, 0] * dsf)
    rmid, _ = np.histogram(s, edges, weights=cur[:, 0] * dsf)
    zmid, _ = np.histogram(s, edges, weights=cur[:, 1] * dsf)
    lenb, _ = np.histogram(s, edges, weights=dsf)
    sc_ = 0.5 * (edges[1:] + edges[:-1])
    n_pf = cnt / nf
    full = (lenb > 0.95 * DS) & (rmid / np.maximum(lenb, 1e-9) < L2 - 0.3)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(full & (cnt > 0), area / n_pf, np.nan)
    rr = rmid / np.maximum(lenb, 1e-9)
    farm = full & (rr > 3.0)
    a_far = np.nanmean(a[farm])
    # block error (5 blocks in time)
    fr = R[:, 0]; blocks = np.array_split(np.unique(fr), 5)
    ab = []
    for bl in blocks:
        mb = np.isin(fr, bl)
        cb, _ = np.histogram(sl[mb], edges)
        with np.errstate(divide="ignore", invalid="ignore"):
            ab.append(np.where(full & (cb > 0), area / (cb / len(bl)), np.nan))
    aerr = np.nanstd(ab, axis=0) / np.sqrt(len(blocks) - 1)
    out[key] = dict(s=sc_, rho=rr, zeta=zmid / np.maximum(lenb, 1e-9), a=a, aerr=aerr, n=n_pf, a_far=a_far,
                    curve=cur, scurve=s)
    for q in range(len(sc_)):
        if full[q]:
            csv_rows.append(f"{key},{sc_[q]:.2f},{rr[q]:.3f},{zmid[q]/max(lenb[q],1e-9):.3f},{n_pf[q]:.3f},"
                            f"{a[q]:.4f},{aerr[q]:.4f},{a[q]/a_far-1:.4f},{a[q]/a_int_m-1:.4f}")
pr(f"a_int (intact bilayer, box/leaflet) = {a_int_m:.4f} nm^2;  a_far per level: " +
   ", ".join(f"{k} {out[k]['a_far']:.4f}" for k in out))

# ---- water: density around the CO curve, contacts per lipid along s(CO)
cur, s = out["CO"]["curve"], out["CO"]["scurve"]
tang = np.gradient(cur, axis=0); tang /= np.linalg.norm(tang, axis=1)[:, None]
nrm = np.column_stack([tang[:, 1], -tang[:, 0]])                       # rotate: points out of the sheet?
mid_i = np.argmin(np.abs(s))
if nrm[mid_i, 0] > 0:                                                   # at the rim water is towards the axis
    nrm = -nrm
tree = cKDTree(cur)
dist, k = tree.query(WW[:, 1:3])
nn = np.sum((WW[:, 1:3] - cur[k]) * nrm[k], 1)
sw = s[k]
DN = 0.1
ne = np.arange(-1.6, 1.6 + 1e-9, DN); se = np.arange(np.floor(s.min() / DS) * DS, s.max() + DS, DS)
Hw, _, _ = np.histogram2d(sw, nn, [se, ne])
# volume of each (s, n) cell: 2 pi (rho + n n_rho) ds dn
rho_off = cur[:, 0][:, None] + 0.5 * (ne[1:] + ne[:-1])[None, :] * nrm[:, 0][:, None]
dsf = np.gradient(s)
Vol = np.zeros_like(Hw)
for q in range(len(ne) - 1):
    Vol[:, q], _ = np.histogram(s, se, weights=2 * np.pi * np.clip(rho_off[:, q], 0, None) * dsf * DN)
with np.errstate(divide="ignore", invalid="ignore"):
    rhoW = Hw / nf / Vol / 33.4                                          # relative to bulk water (33.4 nm^-3)
sl = s[cKDTree(cur).query(LV["CO"])[1]]
cb, _ = np.histogram(sl, se); cs, _ = np.histogram(sl, se, weights=NC)
with np.errstate(divide="ignore", invalid="ignore"):
    cont = cs / cb
scw = 0.5 * (se[1:] + se[:-1]); ncw = 0.5 * (ne[1:] + ne[:-1])
# depth where water drops to 0.5 bulk, going inward from n = +1.5
n50 = np.full(len(scw), np.nan)
for q in range(len(scw)):
    prof = rhoW[q]
    if np.all(np.isnan(prof)):
        continue
    for t in range(len(ncw) - 1, 0, -1):
        if prof[t] >= 0.5 and prof[t - 1] < 0.5:
            n50[q] = ncw[t - 1] + (0.5 - prof[t - 1]) / (prof[t] - prof[t - 1]) * DN
            break
pr(f"water-deep-tail contacts per lipid: intact bilayer {np.mean(cont_int):.3f}")
pr(f"{'s':>5s} {'rho_CO':>6s} {'n_lip':>6s} | " + " ".join(f"{'alpha_' + k:>9s}" for k in ["P", "CO", "C2", "HX"]) +
   f" | {'cont/lip':>8s} {'n50(CO)':>7s}")
for q, sv in enumerate(out["CO"]["s"]):
    if sv < -0.05 or sv > 4.0 or np.isnan(out["CO"]["a"][q]):
        continue
    al = []
    for k in ["P", "CO", "C2", "HX"]:
        o = out[k]; qq = np.argmin(np.abs(o["s"] - sv))
        al.append(o["a"][qq] / o["a_far"] - 1 if abs(o["s"][qq] - sv) < 1e-6 else np.nan)
    qw = np.argmin(np.abs(scw - sv))
    pr(f"{sv:5.1f} {out['CO']['rho'][q]:6.2f} {out['CO']['n'][q]:6.2f} | " + " ".join(f"{x:+9.3f}" for x in al) +
       f" | {cont[qw]:8.3f} {n50[qw]:+7.2f}")

np.savez(OUT / f"rim_alpha_{A.tag}.npz", **{f"{k}_{f}": out[k][f] for k in out for f in ("s", "rho", "zeta", "a", "aerr", "n", "a_far")},
         a_int=a_int_m, HX=HX, h0=A.h0, frames=nf, Rp=np.array(Rp), water_rel=rhoW, water_s=scw, water_n=ncw,
         contacts=cont, contacts_int=np.mean(cont_int), n50=n50, depth_names=np.array(list(dfar)), depth_far=np.array(list(dfar.values())))
(OUT / f"rim_alpha_{A.tag}.csv").write_text("level,s,rho,zeta,n_lip_per_frame,a,a_err,alpha_far,alpha_int\n" + "\n".join(csv_rows) + "\n")
(OUT / f"rim_alpha_{A.tag}.log").write_text("\n".join(log) + "\n")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
cols = dict(P="tab:blue", CO="tab:orange", C2="tab:green", HX="tab:red", END="tab:purple")
for k, o in out.items():
    al = o["a"] / o["a_far"] - 1
    ax[0].errorbar(o["s"], al, yerr=o["aerr"] / o["a_far"], fmt="o-", ms=3, color=cols[k], label=f"{k}" + (f" ({HX})" if k == "HX" else ""))
    ax[1].plot(o["curve"][:, 0], o["curve"][:, 1], color=cols[k], label=k)
ax[0].axhline(0, color="k", lw=0.5); ax[0].set_xlabel("s along meridian [nm] (0 = rim)"); ax[0].set_ylabel("alpha = a/a_far - 1")
ax[0].set_xlim(-4, 4); ax[0].legend(fontsize=8); ax[0].set_title("area per lipid along the rim")
ax[1].set_aspect("equal"); ax[1].set_xlabel("rho [nm]"); ax[1].set_ylabel("zeta [nm]"); ax[1].legend(fontsize=8)
ax[1].set_title("mean meridians of the levels")
im = ax[2].pcolormesh(scw, ncw, np.clip(rhoW.T, 0, 1.2), cmap="Blues", shading="auto")
ax[2].plot(scw, n50, "r-", lw=1, label="water 50 %")
ax[2].axhline(0, color="tab:orange", lw=1, label="CO level")
ax[2].set_xlim(-4, 4); ax[2].set_xlabel("s(CO) [nm]"); ax[2].set_ylabel("n from CO curve [nm] (+ = water side)")
ax[2].legend(fontsize=8); fig.colorbar(im, ax=ax[2], label="water / bulk"); ax[2].set_title("water around the CO surface")
fig.tight_layout(); fig.savefig(OUT / f"rim_alpha_{A.tag}.png", dpi=70)
print("saved", OUT / f"rim_alpha_{A.tag}.png")
