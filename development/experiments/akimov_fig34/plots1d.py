"""plots1d.py : figures and tables of the 1D comparison (reads /tmp/akimov1d/1d_*.json, results.json)."""
import json, glob
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = Path("docs/akimov_fig34_figs"); FIG.mkdir(parents=True, exist_ok=True)
R = {}
for f in glob.glob("/tmp/akimov1d/1d_*.json"):
    d = json.load(open(f)); R[(d["lipid"], d["r"])] = d
json.dump([R[k] for k in sorted(R)], open("development/experiments/akimov_fig34/results1d.json", "w"), indent=1)
dig = json.load(open("replication_plan/digitized.json"))
PAP = {"ref": dig["fig3D"]["reference"], "ref-0.1": dig["fig5A"]["J0=-0.1"], "ref+0.1": dig["fig5A"]["J0=+0.1"],
       "DOPC": dig["fig4A"]["DOPC"], "POPC": dig["fig4A"]["POPC"], "DMPC": dig["fig4A"]["DMPC"]}
rmin = {"ref": 0.65, "ref-0.1": 0.9, "ref+0.1": 0.9, "DOPC": 0.35, "POPC": 0.75, "DMPC": 0.15}
rows = json.load(open("development/experiments/akimov_fig34/results.json"))
d3 = {(r["lipid"], r["r"]): r["E"] for r in rows if r["tag"].startswith("scan_") and r["law"] == "linear" and r["status"] == "converged"}
RS = sorted({k[1] for k in R})
C = dict(paper="#222222", L="#0072B2", Lr="#56B4E9", Lpi="#CC79A7", Ns="#D55E00", Nf="#009E73")
def ser(lip, key): return [R[(lip, r)][key]["W"] for r in RS]
def paper(ax, lip, **kw):
    p = [a for a in PAP[lip] if a[0] >= rmin[lip]]; ax.plot(*zip(*p), color=C["paper"], lw=2.2, label="статья", **kw)
def sty(ax, yl, t):
    ax.set_xlabel("r, nm"); ax.set_ylabel("W, $k_BT$"); ax.set_xlim(0, 4.1); ax.set_ylim(*yl); ax.set_title(t, fontsize=10); ax.grid(alpha=.25)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
# A: reference lipid, all variants
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
ax = axs[0]; paper(ax, "ref")
ax.plot(RS, ser("ref", "L_rvh"), "o-", ms=4, color=C["L"], label="модель статьи, $R_v=r+h$")
ax.plot(RS, ser("ref", "L_rvr"), "s--", ms=4, color=C["Lr"], label="модель статьи, $R_v=r$")
ax.plot(RS, ser("ref", "L_rvh_pi"), "^:", ms=4, color=C["Lpi"], label="то же, $R_v=r+h$, сопряжение $\\pi/2$")
sty(ax, (-5, 140), "Линейная модель статьи (две области), эталон $J_0=0$"); ax.legend(frameon=False, fontsize=7)
ax = axs[1]; paper(ax, "ref")
ax.plot(RS, ser("ref", "N_strict"), "o-", ms=4, color=C["Ns"], label="1D нелинейная, замыкание strict")
ax.plot(RS, ser("ref", "N_free"), "s-", ms=4, color=C["Nf"], label="1D нелинейная, без замыкания")
ax.plot([r for r in RS if ("ref", r) in d3], [d3[("ref", r)] for r in RS if ("ref", r) in d3], "x", color="#222222", label="3D linear")
sty(ax, (-5, 140), "Нелинейная осесимметричная модель, эталон $J_0=0$"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "oned_ref.png", dpi=150)
# B: all curves, L_rvh and N_strict
fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
for ax, lip in zip(axs.flat, ["ref-0.1", "ref", "ref+0.1", "DOPC", "POPC", "DMPC"]):
    paper(ax, lip); ax.plot(RS, ser(lip, "L_rvh"), "o-", ms=3.5, color=C["L"], label="модель статьи ($R_v=r+h$)")
    ax.plot(RS, ser(lip, "N_strict"), "o-", ms=3.5, color=C["Ns"], label="1D strict")
    ax.plot([r for r in RS if (lip, r) in d3], [d3[(lip, r)] for r in RS if (lip, r) in d3], "x", color="#222222", ms=5, label="3D linear")
    sty(ax, (-5, 130 if lip != "ref-0.1" else 140), {"ref-0.1": "эталон $J_0=-0.1$", "ref": "эталон $J_0=0$", "ref+0.1": "эталон $J_0=+0.1$"}.get(lip, lip))
axs[0, 0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "oned_all.png", dpi=150)
# tables
def rms(lip, key, rmn=1.0):
    p = PAP[lip]; x = [a[0] for a in p]; y = [a[1] for a in p]
    dd = [R[(lip, r)][key]["W"] - np.interp(r, x, y) for r in RS if r >= rmn and x[0] - .03 <= r <= x[-1] + .03]
    return np.sqrt(np.mean(np.square(dd))), max(map(abs, dd))
T = ["\\begin{tabular}{lrrrr}", "\\toprule", "набор & rms, kT & max, kT & rms, kT & max, kT \\\\", " & \\multicolumn{2}{c}{модель статьи, $R_v=r+h$ против статьи} & \\multicolumn{2}{c}{1D strict против 3D \\texttt{linear}} \\\\ \\midrule"]
NAME = {"ref": "эталон $J_0=0$", "ref-0.1": "эталон $J_0=-0.1$", "ref+0.1": "эталон $J_0=+0.1$", "DOPC": "DOPC", "POPC": "POPC", "DMPC": "DMPC"}
for lip in NAME:
    a, b = rms(lip, "L_rvh")
    dd = [R[(lip, r)]["N_strict"]["W"] - d3[(lip, r)] for r in RS if (lip, r) in d3]
    T.append(f"{NAME[lip]} & {a:.2f} & {b:.2f} & {np.sqrt(np.mean(np.square(dd))):.2f} & {max(map(abs, dd)):.2f} \\\\")
T += ["\\bottomrule", "\\end{tabular}"]; (FIG / "tab_1d_err.tex").write_text("\n".join(T))
T = ["\\begin{tabular}{llrrrrrrrrr}", "\\toprule", "набор & модель & " + " & ".join(f"{r:g}" for r in [1.0, 1.5, 2.0, 3.0, 4.0]) + " \\\\ \\midrule"]
sel = [1.0, 1.5, 2.0, 3.0, 4.0]
T = ["\\begin{tabular}{llrrrrr}", "\\toprule", "набор & модель & " + " & ".join(f"{r:g}" for r in sel) + " \\\\ \\midrule"]
for lip in NAME:
    p = PAP[lip]; x = [a[0] for a in p]; y = [a[1] for a in p]
    T.append(f"{NAME[lip]} & статья & " + " & ".join(f"{np.interp(r, x, y):.1f}" if x[0] - .03 <= r <= x[-1] + .03 else "--" for r in sel) + " \\\\")
    for key, nm in (("L_rvh", "статья, $R_v=r+h$"), ("L_rvr", "статья, $R_v=r$"), ("N_strict", "1D strict"), ("N_free", "1D без замыкания")):
        T.append(f" & {nm} & " + " & ".join(f"{R[(lip, r)][key]['W']:.1f}" for r in sel) + " \\\\")
    T.append(f" & 3D \\texttt{{linear}} & " + " & ".join(f"{d3[(lip, r)]:.1f}" if (lip, r) in d3 else "--" for r in sel) + " \\\\ \\midrule")
T[-1] = "\\bottomrule"; T.append("\\end{tabular}"); (FIG / "tab_1d.tex").write_text("\n".join(T))
print("ok")
