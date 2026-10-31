import json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = json.load(open("/tmp/exact/cmp.json"))
J0s, rps = ["-0.1", "0.0", "0.1"], ["1.0", "2.0", "3.0"]
def val(sys, m, J0, rp):
    r = rows.get(f"{sys}_{m}_J{J0}_r{rp}")
    if not r or r.get("status") == "error": return np.nan, False
    E = r["E"]
    if sys == "tube":
        ref = rows.get(f"tfix_{m}_J{J0}")
        E = E - ref["E"]
    return E, r["status"] == "converged" and r["mesh"] < 5
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, sys, title in zip(axes, ("flat", "tube"), ("плоская мембрана", "труба $R\\approx10$ нм")):
    for k, J0 in enumerate(J0s):
        for m, ls, lab in (("c", "-", "изогнутые хвосты"), ("l", "--", "линейный закон")):
            x = [float(r) for r in rps]; data = [val(sys, m, J0, r) for r in rps]
            y = [d[0] for d in data]
            ax.plot(x, y, ls, color=f"C{k}", marker="o", label=f"{lab}, $J_0={float(J0):+.1f}$")
            for xi, (yi, ok) in zip(x, data):
                if not ok and np.isfinite(yi): ax.plot(xi, yi, "x", color="k", ms=9)
    ax.set_title(title); ax.set_xlabel("$r_p$, нм"); ax.grid(alpha=0.3)
axes[0].set_ylabel("$\\Delta F$ поры, kT")
axes[1].legend(fontsize=7, ncol=1)
fig.tight_layout(); fig.savefig("/home/galimzyanov/membrane-model/docs/curved_vs_linear_energy.png", dpi=160)
