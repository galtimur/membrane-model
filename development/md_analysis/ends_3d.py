"""ends_3d.py -- interactive 3D picture of the time-averaged lipid heads and tail ends around the flat MD pore.

Usage: python ends_3d.py [first_frame] [n_frames]     (default 500 50: a 5 ns window, frame spacing 0.1 ns)
For each lipid of the pored bilayer: glycerol C2 (head) and the mid point of its two chain ends (C218, C318),
both relative to the pore centre of each frame (min image, unwrapped in time) and averaged over the window
(fast chain fluctuations averaged out; lipids move ~0.2 nm in 5 ns).  Leaflet by the sign of the averaged head
zeta; heads with |zeta| < 0.6 nm are 'rim'.  Also one raw frame (toggle in the legend).
Output: out/ends_3d.html (plotly, self-contained; rotate/zoom in a browser), out/ends_meridional.png (70 dpi),
printed interdigitation statistics."""
from md_paths import OUT, flat_files, tube_files
import sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from scipy.ndimage import gaussian_filter

f0 = int(sys.argv[1]) if len(sys.argv) > 1 else 500
nfr = int(sys.argv[2]) if len(sys.argv) > 2 else 50
Pn = np.loadtxt(OUT / "flat_pores.csv", delimiter=",", skiprows=1)
zc_ref = Pn[(Pn[:, 1] == 1)][np.argmin(np.abs(Pn[Pn[:, 1] == 1][:, 0] - f0)), 2]
u = mda.Universe(*flat_files())
res = u.select_atoms("resname DOPC").residues
idx = lambda n: np.array([r.atoms[r.atoms.names == n][0].index for r in res])
iC2, iA, iB = idx("C2"), idx("C218"), idx("C318")
W = u.select_atoms("resname TIP3 and name OW OH2")
mi = lambda d, L: d - L * np.round(d / L)


def pore_centre(box, zc):
    w = W.positions / 10
    wc = w[np.abs(mi(w[:, 2] - zc, box[2])) < 1.0]
    H, _, _ = np.histogram2d(wc[:, 0] % box[0], wc[:, 1] % box[1], bins=90, range=[[0, box[0]], [0, box[1]]])
    Hs = gaussian_filter(H, 2, mode="wrap")
    i, j = np.unravel_index(np.argmax(Hs), Hs.shape)
    # refine: circular mean of the core water within 2 nm of the peak
    p0 = np.array([(i + 0.5) * box[0] / 90, (j + 0.5) * box[1] / 90])
    d = mi(wc[:, :2] - p0, box[:2]); m = np.hypot(d[:, 0], d[:, 1]) < 2.0
    zz = mi(wc[m, 2] - zc, box[2])
    return p0 + d[m].mean(0), zc + zz.mean() * 0, wc[m]


u.trajectory[f0]
box = u.dimensions[:3] / 10
C2 = u.atoms[iC2].positions / 10
sel = np.flatnonzero(np.abs(mi(C2[:, 2] - zc_ref, box[2])) < 3.4)
acc_h = np.zeros((len(sel), 3)); acc_e = np.zeros((len(sel), 3)); prev = None
raw = None
for k in range(nfr):
    u.trajectory[f0 + k]
    box = u.dimensions[:3] / 10
    pc, zc, wcore = pore_centre(box, zc_ref)
    ref = np.array([pc[0], pc[1], zc])
    C2 = u.atoms[iC2].positions[sel] / 10
    h = mi(C2 - ref, box)
    if prev is not None:
        h = prev + mi(h - prev, box)          # unwrap in time
    prev = h
    e = h + 0.5 * (mi(u.atoms[iA].positions[sel] / 10 - C2, box) + mi(u.atoms[iB].positions[sel] / 10 - C2, box))
    acc_h += h; acc_e += e
    if k == nfr // 2:
        raw = (h.copy(), e.copy(), mi(wcore - ref, box))
H = acc_h / nfr; E = acc_e / nfr
# bring every lipid to the image nearest the pore axis (xy)
shift = H[:, :2] - mi(H[:, :2], box[:2])
H[:, :2] -= shift; E[:, :2] -= shift
lab = np.where(H[:, 2] > 0.6, 1, np.where(H[:, 2] < -0.6, -1, 0))
rhoH = np.hypot(H[:, 0], H[:, 1]); rhoE = np.hypot(E[:, 0], E[:, 1])
print(f"window frames {f0}..{f0+nfr-1} ({nfr*0.1:.0f} ns), lipids {len(sel)}: top {np.sum(lab==1)}, bottom {np.sum(lab==-1)}, rim {np.sum(lab==0)}")
for name, m in (("top", lab == 1), ("bottom", lab == -1)):
    z = E[m, 2]
    cross = np.mean(z < 0) if name == "top" else np.mean(z > 0)
    print(f"  {name:6s}: averaged end zeta mean {z.mean():+.2f} sd {z.std():.2f}; ends across the mid plane {cross:.2f}; "
          f"|zeta_end| < 0.3: {np.mean(np.abs(z) < 0.3):.2f}")
for name, m in (("top", lab == 1), ("bottom", lab == -1)):
    z = raw[1][m, 2] if False else None
hr, er = raw[0], raw[1]
labr = np.where(hr[:, 2] > 0.6, 1, np.where(hr[:, 2] < -0.6, -1, 0))
print(f"  single frame: top ends below mid plane {np.mean(er[labr==1,2] < 0):.2f}, bottom ends above {np.mean(er[labr==-1,2] > 0):.2f}")
m = lab == 0
print(f"  rim lipids: head rho {rhoH[m].mean():.2f} nm -> end rho {rhoE[m].mean():.2f} nm (end zeta sd {E[m,2].std():.2f})")
for lo, hi in ((0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.5)):
    mm = (rhoH >= lo) & (rhoH < hi) & (lab != 0)
    if mm.sum():
        print(f"  heads rho {lo}-{hi}: n {mm.sum():3d}  end-head radial {np.mean(rhoE[mm]-rhoH[mm]):+.2f} nm  |end zeta| {np.mean(np.abs(E[mm,2])):.2f}")

# ---------------- plotly 3D
import plotly.graph_objects as go
col = {1: "royalblue", -1: "crimson", 0: "seagreen"}
nm = {1: "top leaflet", -1: "bottom leaflet", 0: "rim (|zeta_head|<0.6)"}
fig = go.Figure()
def add(Hh, Ee, labs, suffix, visible):
    for L in (1, -1, 0):
        m = labs == L
        if not m.any():
            continue
        xs, ys, zs = [], [], []
        for a, b in zip(Hh[m], Ee[m]):
            xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=col[L], width=2), opacity=0.5,
                                   name=f"{nm[L]}: head->end {suffix}", legendgroup=f"{L}{suffix}", visible=visible))
        fig.add_trace(go.Scatter3d(x=Hh[m, 0], y=Hh[m, 1], z=Hh[m, 2], mode="markers", marker=dict(size=3, color=col[L]),
                                   name=f"{nm[L]}: heads (glycerol) {suffix}", legendgroup=f"{L}{suffix}", visible=visible))
        fig.add_trace(go.Scatter3d(x=Ee[m, 0], y=Ee[m, 1], z=Ee[m, 2], mode="markers",
                                   marker=dict(size=4, color=col[L], symbol="diamond", line=dict(color="black", width=1)),
                                   name=f"{nm[L]}: tail ends {suffix}", legendgroup=f"{L}{suffix}", visible=visible))
add(H, E, lab, f"(avg {nfr*0.1:.0f} ns)", True)
add(hr, er, labr, "(one frame)", "legendonly")
w = raw[2]
fig.add_trace(go.Scatter3d(x=w[:, 0], y=w[:, 1], z=w[:, 2], mode="markers", marker=dict(size=2, color="lightskyblue"),
                           opacity=0.4, name="pore water (one frame)", visible="legendonly"))
g = np.linspace(-box[0] / 2, box[0] / 2, 2)
fig.add_trace(go.Surface(x=g, y=g, z=np.zeros((2, 2)), opacity=0.15, showscale=False, colorscale=[[0, "gray"], [1, "gray"]],
                         name="mid plane zeta=0", showlegend=True))
fig.update_layout(title=f"DOPC flat pore: heads (glycerol C2) and mid point of the two chain ends, averaged over {nfr*0.1:.0f} ns; nm",
                  scene=dict(aspectmode="data", xaxis_title="x [nm]", yaxis_title="y [nm]", zaxis_title="zeta [nm]"),
                  legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, t=40, b=0))
fig.write_html(OUT / "ends_3d.html", include_plotlyjs=True)
# ---------------- meridional projection
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig2, ax = plt.subplots(figsize=(9, 4.5))
for L in (1, -1, 0):
    m = lab == L
    for a, b, ra, rb in zip(H[m], E[m], rhoH[m], rhoE[m]):
        ax.plot([ra, rb], [a[2], b[2]], color=col[L], lw=0.5, alpha=0.5)
    ax.scatter(rhoH[m], H[m, 2], s=6, color=col[L], label=nm[L] + " head")
    ax.scatter(rhoE[m], E[m, 2], s=10, marker="D", edgecolor="k", lw=0.3, color=col[L])
ax.axhline(0, color="gray", lw=0.5); ax.set_xlabel("rho from pore axis [nm]"); ax.set_ylabel("zeta [nm]"); ax.set_aspect("equal")
ax.set_xlim(0, 5); ax.legend(fontsize=7, loc="upper right"); ax.set_title(f"averaged {nfr*0.1:.0f} ns; dots heads, diamonds tail ends")
fig2.tight_layout(); fig2.savefig(OUT / "ends_meridional.png", dpi=70)
print("saved", OUT / "ends_3d.html", OUT / "ends_meridional.png")
