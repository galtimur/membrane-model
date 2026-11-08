"""plot_axi.py : (-> docs/akimov_figs/profile_axi_r2.png, reads data/profiles/*.npz from profiles.py and paper_profile.py)
Figure 5 of the report: axisymmetric pore, r = 2 nm, reference lipid only.
Our two laws (1D, profiles.py) and the paper's two-region model (paper_profile.py, R_v = r + h) on one coordinate."""
import numpy as np
from pathlib import Path
PROF = Path(__file__).resolve().parent / "data" / "profiles"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
FIG = Path(__file__).resolve().parents[3] / "docs" / "akimov_figs"; FIG.mkdir(parents=True, exist_ok=True)
OURS = {"linear": (PROF / "prof_axi_ref_linear_r2.0.npz", "#0072B2", "-"), "curved": (PROF / "prof_axi_ref_curved_r2.0.npz", "#D55E00", "-")}
PAP = PROF / "prof_paper_ref_r2.0.npz"
ld = np.load
K = [("J", "$J_n$, нм$^{-1}$"), ("alpha", "$\\alpha$"), ("h", "$h$, нм"), ("chi", "угол директора $\\chi$, рад")]
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.8))
for ax, (k, lab) in zip(axs.flat[:4], K):
    for law, (fn, c, ls) in OURS.items():
        d = ld(fn); ax.plot(d["s"], d[k], ls, color=c, lw=1.6, label=f"эталон, {law}")
    d = ld(PAP); ax.plot(d["s"], d[k], ":", color="#000000", lw=1.8, label="эталон, модель статьи")
    ax.set_xlabel("$s$, нм (кромка при $s=0$)"); ax.set_ylabel(lab); ax.grid(alpha=.25); ax.axvline(0, color="#999999", lw=0.6)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs.flat[0].legend(frameon=False, fontsize=8)
for ax, law in zip(axs.flat[4:5], ("linear", "curved")):
    pass
ax = axs.flat[4]
for law, (fn, c, ls) in OURS.items():
    d = ld(fn); ax.plot(d["s"], d["w"], ls, color=c, lw=1.6, label=law)
d = ld(PAP); ax.plot(d["s"], d["w"], ":", color="#000000", lw=1.8, label="модель статьи")
ax.set_yscale("symlog", linthresh=0.05); ax.set_xlabel("$s$, нм (кромка при $s=0$)")
ax.set_ylabel("$w$, $k_BT$/нм$^2$ (оба монослоя)"); ax.set_title("эталон: плотность энергии", fontsize=10)
ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axs.flat[5].set_visible(False)
fig.suptitle("Осесимметричная пора, $r=2$~нм, эталон: наши модели и модель статьи ($R_v=r+h$)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "profile_axi_r2.png", dpi=150); plt.close(fig)
print("ok")
