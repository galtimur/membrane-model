"""plot_rim_alpha.py -- alpha(s) across the rim of the flat MD pore, lower monolayer -> rim -> upper monolayer.

Usage: python plot_rim_alpha.py [tag ...]      (default: flat; reads out/rim_alpha_<tag>.npz from rim_alpha.py)
Left: alpha = a/a_far - 1 vs arc length s along the mean meridian of each level (h0 level C31, carbonyls,
phosphorus), band = +-1 block error (5 time blocks).  Right: the mean meridians in (rho, zeta) with the s marks.
Output: out/rim_alpha_profile_<tag>.png (70 dpi).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from md_paths import OUT

TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
LEV = [("HX", "h0 level (C31) = model X", "#257de0", "o"),
       ("CO", "carbonyls (C21/C31)", "#f47230", "s"),
       ("P", "phosphorus (heads)", "#00b894", "^")]

for tag in (sys.argv[1:] or ["flat"]):
    d = np.load(OUT / f"rim_alpha_{tag}.npz")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for k, lab, c, mk in LEV:
        s, a, e, af = d[f"{k}_s"], d[f"{k}_a"], d[f"{k}_aerr"], float(d[f"{k}_a_far"])
        m = ~np.isnan(a) & (np.abs(s) <= 4.0)
        al, er = a[m] / af - 1, e[m] / af
        ax.fill_between(s[m], al - er, al + er, color=c, alpha=0.15, lw=0)
        ax.plot(s[m], al, "-", color=c, lw=2, marker=mk, ms=5, mec="white", mew=1, label=lab)
    ax.axhline(0, color=TXT2, lw=0.8)
    ax.axvline(0, color=GRID, lw=6, zorder=0)
    ax.set_xlim(-4, 4); ax.set_ylim(-0.3, 1.6)
    ax.set_xlabel("s, arc length along the monolayer [nm]", color=TXT)
    ax.set_ylabel("α = a / a_far − 1", color=TXT)
    ax.text(-3.9, 1.55, "← lower monolayer", color=TXT2, fontsize=10, va="top")
    ax.text(3.9, 1.55, "upper monolayer →", color=TXT2, fontsize=10, va="top", ha="right")
    ax.text(0, 1.55, "rim (s = 0)", color=TXT2, fontsize=10, va="top", ha="center")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.62))
    rp = d["Rp"]
    ax.set_title(f"Area per lipid across the pore rim, MD DOPC ({tag}, {int(d['frames'])} frames)",
                 color=TXT, fontsize=11, loc="left")
    ax.text(0.0, -0.2, "a_far: same level at ρ > 3 nm.  Band: ±1 block error (5 blocks).  "
            "Axisymmetric time average; |s| < 0.6 nm bins hold ~1 lipid/frame.",
            transform=ax.transAxes, fontsize=8, color=TXT2)
    # meridians with s marks
    for k, lab, c, mk in LEV:
        s, rho, z = d[f"{k}_s"], d[f"{k}_rho"], d[f"{k}_zeta"]
        m = ~np.isnan(d[f"{k}_a"])
        bx.plot(rho[m], z[m], "-", color=c, lw=2)
        if k == "HX":
            for sv in (-3, -2, -1, 0, 1, 2, 3):
                q = np.argmin(np.abs(s - sv))
                bx.plot(rho[q], z[q], "o", color=c, ms=5, mec="white")
                bx.annotate(f"s={sv:+d}" if sv else "s=0", (rho[q], z[q]), xytext=(6, -3 if sv else 0),
                            textcoords="offset points", fontsize=8, color=TXT)
    bx.set_aspect("equal"); bx.set_xlim(0, 4.6)
    bx.set_xlabel("ρ, distance from pore axis [nm]", color=TXT); bx.set_ylabel("ζ, height [nm]", color=TXT)
    bx.set_title("Mean meridians of the levels", color=TXT, fontsize=11, loc="left")
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.text(0.05, 0.03, "pore axis at ρ = 0", transform=bx.transAxes, fontsize=8, color=TXT2)
    fig.tight_layout()
    fig.savefig(OUT / f"rim_alpha_profile_{tag}.png", dpi=70)
    print("saved", OUT / f"rim_alpha_profile_{tag}.png")
