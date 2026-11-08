"""plot_profiles.py : Figure 4 of the report (straight edge): deformations and energy density along the full
neutral surface for the reference lipid and DOPC, both laws of our models and the paper's two-region model
(R_v = r + h) at r = 12 nm. Reads data/profiles/prof_strip_*.npz and prof_paper_*_r12.0.npz -> docs/akimov_figs/profile_strip.png"""
import numpy as np
from pathlib import Path
PROF = Path(__file__).resolve().parent / "data" / "profiles"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = Path(__file__).resolve().parents[3] / "docs" / "akimov_figs"; FIG.mkdir(parents=True, exist_ok=True)
NAME = {"ref": "эталон", "DOPC": "DOPC"}
OURS = {("ref", "linear"): ("#0072B2", "-"), ("ref", "curved"): ("#D55E00", "-")}
PAPER = {"ref": PROF / "prof_paper_ref_r12.0.npz", "DOPC": PROF / "prof_paper_DOPC_r12.0.npz"}
OURF = {("ref", "linear"): PROF / "prof_strip_ref_linear.npz", ("ref", "curved"): PROF / "prof_strip_ref_curved.npz"}
ld = lambda f: np.load(f)
K = [("J", "$J_n$, нм$^{-1}$"), ("alpha", "$\\alpha$"), ("h", "$h$, нм"), ("chi", "угол директора $\\chi$, рад")]
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.8))
for ax, (k, lab) in zip(axs.flat[:4], K):
    for key, fn in OURF.items():
        c, ls = OURS[key]; d = ld(fn)
        ax.plot(d["s"], d[k], ls, color=c, lw=1.6, label=f"{NAME[key[0]]}, {key[1]}")
    d = ld(PAPER["ref"])
    ax.plot(d["s"], d[k], ":", color="#000000", lw=1.8, label="эталон, модель статьи")
    ax.set_xlabel("$s$, нм (кромка при $s=0$)"); ax.set_ylabel(lab); ax.grid(alpha=.25)
    ax.axvline(0, color="#999999", lw=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs[0, 0].legend(frameon=False, fontsize=8)
axs.flat[5].set_visible(False)
for ax, lip in zip(axs.flat[4:5], ("ref",)):
    for law in ("linear", "curved"):
        c, ls = OURS[(lip, law)]; d = ld(OURF[(lip, law)])
        ax.plot(d["s"], d["w"], ls, color=c, lw=1.6, label=law)
    d = ld(PAPER[lip])
    ax.plot(d["s"], d["w"], ":", color="#000000" if lip == "ref" else "#777777", lw=1.8, label="модель статьи")
    ax.set_yscale("symlog", linthresh=0.05); ax.set_xlabel("$s$, нм (кромка при $s=0$)")
    ax.set_ylabel("$w$, $k_BT$/нм$^2$ (оба монослоя)"); ax.set_title(f"{NAME[lip]}: плотность энергии", fontsize=10)
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.suptitle("Прямая кромка, эталон: наши модели (полоса, $L=14$~нм) и модель статьи ($r=12$~нм, $R_v=r+h$)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "profile_strip.png", dpi=150); plt.close(fig)
print("ok")
