"""plots.py [RESULT_DIR] [FIG_DIR]: paper (digitized) vs ours (linear, curved)."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/akimov34")
FIG = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/akimov_fig34_figs"); FIG.mkdir(parents=True, exist_ok=True)
allrows = json.load(open(RES / "results.json"))
rows = [r for r in allrows if r["tag"].startswith("scan_") and r["E"] is not None]
retry = {(r["lipid"], r["law"], r["r"]): r["E"] for r in allrows if r["tag"].startswith("retry_az64") and r["status"] == "converged"}
dig = json.load(open("replication_plan/digitized.json"))
BLUE, ORANGE, INK = "#0072B2", "#D55E00", "#222222"
LIP = {"DOPC": "#CC3311", "POPC": "#444444", "DMPC": "#009988"}   # same colour coding as the paper

def ours(lip, law):
    d = sorted((r["r"], r["E"], r["status"] == "converged") for r in rows if r["lipid"] == lip and r["law"] == law)
    return d

def draw(ax, lip, law, color, ls, label=None):
    d = ours(lip, law)
    ax.plot([x[0] for x in d], [x[1] for x in d], ls, color=color, lw=1.6, label=label)
    for r, e, ok in d:
        ax.plot(r, e, "o", ms=5, mfc=color if ok else "white", mec=color, mew=1.2)
        if not ok and (lip, law, r) in retry:
            ax.plot(r, retry[(lip, law, r)], "^", ms=6, mfc=color, mec="white", mew=0.6)

def style(ax, ylim, title):
    ax.set_xlabel("r, nm"); ax.set_ylabel("W, $k_BT$"); ax.set_ylim(*ylim); ax.set_xlim(0, 4.1)
    ax.set_title(title, fontsize=10); ax.grid(alpha=0.25)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

def pp(name, rmin=0.65):
    return [(r, w) for r, w in name if r >= rmin]

# 1. reference lipid, J0 = 0
fig, ax = plt.subplots(figsize=(5.2, 3.8))
p = pp(dig["fig3D"]["reference"]); ax.plot(*zip(*p), color=INK, lw=2, label="Akimov 2017, Fig. 3D")
draw(ax, "ref", "linear", BLUE, "-", "linear"); draw(ax, "ref", "curved", ORANGE, "-", "curved ($k_b=3B/h^2$)")
style(ax, (0, 120), "Reference lipid, $J_0=0$"); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / "fig3D.png", dpi=150)

# 2. reference with J0
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
cols = {"ref-0.1": "#009E73", "ref": "#56B4E9", "ref+0.1": "#CC79A7"}; keys = {"ref-0.1": "J0=-0.1", "ref": "J0=0", "ref+0.1": "J0=+0.1"}
for ax, law in zip(axs, ("linear", "curved")):
    for lip in cols:
        ax.plot(*zip(*pp(dig["fig5A"][keys[lip]], 0.9)), "-", color=cols[lip], lw=2.2, alpha=0.9)
        draw(ax, lip, law, INK, "--")
        for r, e, ok in ours(lip, law)[-1:]:
            ax.text(4.03, e, "$J_0=%s$" % ("0" if lip == "ref" else lip[3:]), fontsize=7, va="center")
    style(ax, (0, 170), f"{law}: ours (black, dashed) vs paper Fig. 5A (colour)")
axs[1].set_ylabel("")
fig.tight_layout(); fig.savefig(FIG / "fig5A.png", dpi=150)

# 3. lipids
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for ax, law in zip(axs, ("linear", "curved")):
    for lip, c in LIP.items():
        ax.plot(*zip(*pp(dig["fig4A"][lip])), "-", color=c, lw=2.2, alpha=0.5)
        draw(ax, lip, law, c, "--", lip)
    style(ax, (0, 130), f"{law}: ours (dashed, markers) vs paper Fig. 4A (solid)")
axs[0].legend(frameon=False, fontsize=8); axs[1].set_ylabel("")
fig.tight_layout(); fig.savefig(FIG / "fig4A.png", dpi=150)

# 4. ratio ours / paper, large r
import numpy as np
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for lip, key, ref in (("ref", "reference", dig["fig3D"]), ("DOPC", "DOPC", dig["fig4A"]), ("DMPC", "DMPC", dig["fig4A"])):
    rr, ww = zip(*pp(ref[key] if lip != "ref" else ref["reference"]))
    for law, ls in (("linear", "-"), ("curved", "--")):
        d = ours(lip, law); x = [a[0] for a in d if min(rr) <= a[0] <= max(rr)]
        ax.plot(x, [a[1] / np.interp(a[0], rr, ww) for a in d if a[0] in x], ls, marker="o", ms=4, color=LIP.get(lip, "#0072B2"), label=f"{lip} {law}")
ax.axhline(1, color=INK, lw=0.8); ax.set_xlabel("r, nm"); ax.set_ylabel("W(ours) / W(paper)"); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7, ncol=2)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "ratio.png", dpi=150)
print("ok")
