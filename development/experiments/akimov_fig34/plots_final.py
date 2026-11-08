"""plots_final.py: figures/tables of the merged report (reads results_all.json via final_stats)."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import final_stats as S
FIG = Path("docs/akimov_figs"); FIG.mkdir(parents=True, exist_ok=True)
A = json.load(open("development/experiments/akimov_fig34/results_all.json"))
LIP, RS = S.LIP, S.RS
INK, LC, CC, PC = "#222222", "#0072B2", "#D55E00", "#009E73"
NAME = {"ref": "эталон $J_0=0$", "ref-0.1": "эталон $J_0=-0.1$", "ref+0.1": "эталон $J_0=+0.1$", "DOPC": "DOPC", "POPC": "POPC", "DMPC": "DMPC"}
def ser(key, l): return [A[key][f"{l}|{r}"] for r in RS]
def ser3(key, l):
    pts = [(r, A[key][f"{l}|{r}"]) for r in RS if f"{l}|{r}" in A[key] and A[key][f"{l}|{r}"][1] and A[key][f"{l}|{r}"][0] is not None]
    return [p[0] for p in pts], [p[1][0] for p in pts]
def paperline(ax, l):
    p = [a for a in S.PAP[l] if a[0] >= S.RMIN[l]]; ax.plot(*zip(*p), color=INK, lw=2.4, label="статья")
def sty(ax, t, yl=(0, 130)):
    ax.set_xlabel("r, nm"); ax.set_ylabel("W, $k_BT$"); ax.set_xlim(0, 4.1); ax.set_ylim(*yl); ax.set_title(t, fontsize=10); ax.grid(alpha=.25)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
def panel(ax, l, title, yl=(0, 130), legend=False):
    paperline(ax, l)
    ax.plot(RS, ser("L_rvh", l), "-", color=PC, lw=1.6, label="3. модель статьи ($R_v=r+h$)")
    ax.plot(RS, ser("lin1d", l), "-", color=LC, lw=1.6, label="2. линейный закон, 1D")
    x, y = ser3("lin3d", l); ax.plot(x, y, "x", color=LC, ms=5, label="2. линейный закон, 3D")
    ax.plot(RS, ser("cur1d", l), "-", color=CC, lw=1.6, label="1. curved, 1D")
    x, y = ser3("cur3d", l); ax.plot(x, y, "+", color=CC, ms=6, label="1. curved, 3D")
    sty(ax, title, yl)
    if legend: ax.legend(frameon=False, fontsize=7)
fig, ax = plt.subplots(figsize=(6.2, 4.4)); panel(ax, "ref", "Эталонный липид, $J_0=0$", (0, 120), True); fig.tight_layout(); fig.savefig(FIG / "ref.png", dpi=150)
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
for ax, l in zip(axs.flat, ["ref-0.1", "ref", "ref+0.1", "DOPC", "POPC", "DMPC"]):
    panel(ax, l, NAME[l].replace("$", "$"), (0, 170 if l in ("ref-0.1", "DOPC", "POPC") else 130), legend=(l == "ref-0.1"))
fig.tight_layout(); fig.savefig(FIG / "all.png", dpi=150)
# k_b scan
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (l, r) in zip(axs, (("ref", 2.0), ("DOPC", 1.5), ("ref", 4.0))):
    ks = sorted(float(k.split("|")[2]) for k in A["kb"] if k.startswith(f"{l}|{r}|"))
    ax.semilogx(ks, [A["kb"][f"{l}|{r}|{k}"] for k in ks], "o-", color=CC, ms=4, label="curved, 1D")
    ax.axhline(S.paper(l, r), color=INK, lw=2, label="статья")
    ax.axhline(A["lin1d"][f"{l}|{r}"], color=LC, ls="--", label="линейный закон")
    kb0 = 3 * S.LIPIDS_B[l] / S.LIPIDS_H[l] ** 2 if hasattr(S, "LIPIDS_B") else None
    ax.set_xlabel("$k_b$, kT/нм$^2$"); ax.set_ylabel("W, $k_BT$"); ax.set_title(f"{NAME[l]}, $r={r}$ нм", fontsize=10); ax.grid(alpha=.25)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig(FIG / "kb.png", dpi=150)
# tables
def paper_or(l, r): 
    p = S.paper(l, r); return "--" if p is None else f"{p:.1f}"
sel = [1.0, 1.5, 2.0, 3.0, 4.0]
T = ["\\begin{tabular}{llrrrrr}", "\\toprule", "набор & модель & " + " & ".join(f"{r:g}" for r in sel) + " \\\\ \\midrule"]
for l in LIP:
    T.append(f"{NAME[l]} & статья & " + " & ".join(paper_or(l, r) for r in sel) + " \\\\")
    for key, nm in (("L_rvh", "3. статья, $R_v=r+h$"), ("lin1d", "2. линейный, 1D"), ("cur1d", "1. \\texttt{curved}, 1D")):
        T.append(f" & {nm} & " + " & ".join(f"{A[key][f'{l}|{r}']:.1f}" for r in sel) + " \\\\")
    T.append(" & 2. линейный, 3D & " + " & ".join((f"{A['lin3d'][f'{l}|{r}'][0]:.1f}" if f"{l}|{r}" in A["lin3d"] and A["lin3d"][f"{l}|{r}"][1] else "--") for r in sel) + " \\\\")
    T.append(" & 1. \\texttt{curved}, 3D & " + " & ".join((f"{A['cur3d'][f'{l}|{r}'][0]:.1f}" if f"{l}|{r}" in A["cur3d"] and A["cur3d"][f"{l}|{r}"][1] else "--") for r in sel) + " \\\\")
    T.append("\\midrule")
T[-1] = "\\bottomrule"; T.append("\\end{tabular}"); (FIG / "tab_main.tex").write_text("\n".join(T))
# 1D vs 3D verification table
V = ["\\begin{tabular}{lrrrrrr}", "\\toprule", " & \\multicolumn{3}{c}{линейный закон} & \\multicolumn{3}{c}{\\texttt{curved}} \\\\", "набор & среднее & rms & max & среднее & rms & max \\\\ \\midrule"]
for l in LIP:
    cells = []
    for k1, k3 in (("lin1d", "lin3d"), ("cur1d", "cur3d")):
        dd = [A[k1][f"{l}|{r}"] - A[k3][f"{l}|{r}"][0] for r in RS if f"{l}|{r}" in A[k3] and A[k3][f"{l}|{r}"][1]]
        cells += [f"{np.mean(dd):.2f}", f"{np.sqrt(np.mean(np.square(dd))):.2f}", f"{max(map(abs, dd)):.2f}"]
    V.append(f"{NAME[l]} & " + " & ".join(cells) + " \\\\")
V += ["\\bottomrule", "\\end{tabular}"]; (FIG / "tab_verif.tex").write_text("\n".join(V))
# paper-model vs paper
E = ["\\begin{tabular}{lrr}", "\\toprule", "набор & rms, kT & max, kT \\\\ \\midrule"]
for l in LIP:
    dd = [A["L_rvh"][f"{l}|{r}"] - S.paper(l, r) for r in RS if r >= 1.0 and S.paper(l, r) is not None]
    E.append(f"{NAME[l]} & {np.sqrt(np.mean(np.square(dd))):.2f} & {max(map(abs, dd)):.2f} \\\\")
E += ["\\bottomrule", "\\end{tabular}"]; (FIG / "tab_paper_fit.tex").write_text("\n".join(E))
# full 1D tables (all radii)
F = ["\\begin{tabular}{ll" + "r" * len(RS) + "}", "\\toprule", "набор & модель & " + " & ".join(f"{r:g}" for r in RS) + " \\\\ \\midrule"]
for l in LIP:
    F.append(f"{NAME[l]} & статья & " + " & ".join(paper_or(l, r) for r in RS) + " \\\\")
    for key, nm in (("L_rvh", "3. статья, $R_v{=}r{+}h$"), ("lin1d", "2. линейный, 1D"), ("cur1d", "1. curved, 1D")):
        F.append(f" & {nm} & " + " & ".join(f"{A[key][f'{l}|{r}']:.1f}" for r in RS) + " \\\\")
    F.append("\\midrule")
F[-1] = "\\bottomrule"; F.append("\\end{tabular}"); (FIG / "tab_full.tex").write_text("\n".join(F))
print("ok")
