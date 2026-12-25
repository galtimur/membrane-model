"""profile_field.py -- mean head -> tail-end vectors binned ALONG the head profile of the flat MD pore.

Input: out/mean_field_samples.npy (mean_field.py): per lipid and frame rho, zeta of the glycerol C2 and
t = head -> mid of the chain ends in (t_rho, t_zeta, t_phi).
Profile coordinate: rim part (rho < rho0): angle psi = atan2(zeta, rho0 - rho) around the torus centre line
(rho0, 0), psi = 0 at the rim equator, +-90 deg at the top/bottom; flat part (rho >= rho0): rho, per leaflet.
rho0 = rho_rim + zeta_h (rim equator radius + flat half-thickness of the head surface, both from the data).
Per bin: mean head position, mean t, |<t>|, <|t|>, angle of <t> to the local inward normal of the mean head
curve, rms t_phi.  Output: out/profile_field.png (70 dpi), out/profile_field.csv, out/profile_field_3d.html."""
from md_paths import OUT, flat_files, tube_files
import numpy as np
from pathlib import Path
S = np.load(OUT / "mean_field_samples.npy")
_, rho, zeta, tr, tz, tp = S.T
L = np.sqrt(tr ** 2 + tz ** 2 + tp ** 2)
flat = rho > 3.0
zeta_h = np.median(np.abs(zeta[flat]))
eq = np.abs(zeta) < 0.25
rho_rim = np.percentile(rho[eq], 50)
rho0 = rho_rim + zeta_h
print(f"samples {len(rho)}; flat head half-height zeta_h {zeta_h:.2f} nm; rim equator rho {rho_rim:.2f} nm; torus centre rho0 {rho0:.2f} nm")
bins = []
inner = rho < rho0
psi = np.degrees(np.arctan2(zeta, rho0 - rho))
for lo in range(-90, 90, 10):
    bins.append(("rim", lo, inner & (psi >= lo) & (psi < lo + 10)))
for sgn, name in ((1, "top"), (-1, "bot")):
    for lo in np.arange(rho0, 4.4, 0.25):
        bins.append((name, lo, ~inner & (np.sign(zeta) == sgn) & (rho >= lo) & (rho < lo + 0.25)))
rows = []
for kind, lo, m in bins:
    if m.sum() < 100:
        continue
    rows.append((kind, lo, m.sum(), rho[m].mean(), zeta[m].mean(), tr[m].mean(), tz[m].mean(), np.sqrt(np.mean(tp[m] ** 2)), L[m].mean()))
# order along the profile: top flat (from far to rho0), rim (psi 90 -> -90), bottom flat (rho0 -> far)
top = sorted([r for r in rows if r[0] == "top"], key=lambda r: -r[1])
rim = sorted([r for r in rows if r[0] == "rim"], key=lambda r: -r[1])
bot = sorted([r for r in rows if r[0] == "bot"], key=lambda r: r[1])
seq = top + rim + bot
H = np.array([[r[3], r[4]] for r in seq])
tg = np.gradient(H, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]
nrm = np.stack([tg[:, 1], -tg[:, 0]], 1)       # rotate the tangent; orient into the core below
T = np.array([[r[5], r[6]] for r in seq])
nrm *= np.sign(np.sum(nrm * T, 1))[:, None]
print(f"{'bin':>12s} {'n':>6s} {'head rho':>8s} {'zeta':>6s} {'<t_rho>':>7s} {'<t_z>':>6s} {'|<t>|':>6s} {'<|t|>':>6s} {'tilt of <t>':>11s} {'rms t_phi':>9s} {'end rho':>7s} {'end z':>6s}")
out = []
for r, n_ in zip(seq, nrm):
    t = np.array(r[5:7]); ang = np.degrees(np.arccos(np.clip(t @ n_ / np.linalg.norm(t), -1, 1)))
    sgn = np.sign(n_[0] * t[1] - n_[1] * t[0])
    label = f"{r[0]} {r[1]:.2f}" if r[0] != "rim" else f"rim psi {r[1]:+d}"
    print(f"{label:>12s} {r[2]:6d} {r[3]:8.2f} {r[4]:+6.2f} {r[5]:+7.2f} {r[6]:+6.2f} {np.linalg.norm(t):6.2f} {r[8]:6.2f} {ang*sgn:+11.1f} {r[7]:9.2f} {r[3]+r[5]:7.2f} {r[4]+r[6]:+6.2f}")
    out.append((r[3], r[4], r[5], r[6], np.linalg.norm(t), r[8], ang * sgn, r[7], r[2]))
np.savetxt(OUT / "profile_field.csv", np.array(out), delimiter=",",
           header="head_rho,head_zeta,t_rho,t_zeta,abs_mean_t,mean_abs_t,tilt_signed_deg,rms_t_phi,n")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = np.array(out)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(A[:, 0], A[:, 1], "-o", ms=3, color="royalblue", label="mean head (glycerol) profile")
E = A[:, :2] + A[:, 2:4]
ax.plot(E[:, 0], E[:, 1], "D", ms=4, color="crimson", label="mean tail end")
for h, e in zip(A[:, :2], E):
    ax.plot([h[0], e[0]], [h[1], e[1]], color="k", lw=0.8)
ax.axhline(0, color="gray", lw=0.4); ax.set_aspect("equal"); ax.set_xlim(0, 4.5); ax.set_ylim(-2.2, 2.2)
ax.set_xlabel("rho from pore axis [nm]"); ax.set_ylabel("zeta [nm]"); ax.legend(fontsize=8, loc="upper right")
ax.set_title("flat DOPC pore: ensemble mean head -> tail end, binned along the head profile")
fig.tight_layout(); fig.savefig(OUT / "profile_field.png", dpi=70)
import plotly.graph_objects as go
xs, ys, zs, hx, hy, hz, ex, ey, ez = [], [], [], [], [], [], [], [], []
for ang in np.radians(np.arange(0, 360, 12)):
    c, s = np.cos(ang), np.sin(ang)
    for h, e in zip(A[:, :2], E):
        xs += [h[0] * c, e[0] * c, None]; ys += [h[0] * s, e[0] * s, None]; zs += [h[1], e[1], None]
        hx.append(h[0] * c); hy.append(h[0] * s); hz.append(h[1]); ex.append(e[0] * c); ey.append(e[0] * s); ez.append(e[1])
f3 = go.Figure([go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="gray", width=2), name="mean head -> end"),
                go.Scatter3d(x=hx, y=hy, z=hz, mode="markers", marker=dict(size=3, color="royalblue"), name="mean heads"),
                go.Scatter3d(x=ex, y=ey, z=ez, mode="markers", marker=dict(size=3, color="crimson", symbol="diamond"), name="mean tail ends")])
f3.update_layout(scene=dict(aspectmode="data", xaxis_title="x [nm]", yaxis_title="y [nm]", zaxis_title="zeta [nm]"),
                 title="flat DOPC pore: ensemble-mean heads and tail ends (surface of revolution)", margin=dict(l=0, r=0, t=40, b=0))
f3.write_html(OUT / "profile_field_3d.html", include_plotlyjs=True)
print("saved profile_field.png/.csv/_3d.html")
