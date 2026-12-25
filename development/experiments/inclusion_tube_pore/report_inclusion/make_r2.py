"""make_r2.py -- tables and plot data of the r_inc = 2 nm analysis (input: data/r2_components.csv, r2_wall.csv,
r2_cum_<tag>.dat written by ../analyse_r2.py).

Writes tables/tab_comp.tex (components with splay and tilt separate), tables/tab_wall.tex (state at the wall),
tables/tab_kb.tex (k_b dependence), data/r2_cumdiff_dh<dH>.dat (curved - linear, cumulative from the wall).
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
D = HERE / "data"
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
C = {r["tag"]: {k: (float(v) if k not in ("tag", "status", "state", "accepted") else v) for k, v in r.items()}
     for r in csv.DictReader(open(D / "r2_components.csv"))}
W = {r["tag"]: {k: (float(v) if k not in ("tag", "node") else v) for k, v in r.items()}
     for r in csv.DictReader(open(D / "r2_wall.csv")) if r["node"] == "wall"}


def tag(law, dh, kb=None):
    return f"{law}_dh{dh}" + ("" if kb is None else f"_kb{kb:g}")


with open(HERE / "tables" / "tab_comp.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n"
            "$\\Delta H$, нм & $F$ & \\multicolumn{3}{c}{изгиб} & наклон & растяжение & изгиб хвоста \\\\\n"
            "\\cmidrule(lr){3-5}\n & & квадр. & линейн. & сумма & & & \\\\\n")
    for law in ("linear", "curved"):
        o.write(f"\\midrule\n\\multicolumn{{8}}{{l}}{{\\texttt{{{law}}}}} \\\\\n")
        for dh in DH:
            c = C[tag(law, dh)]
            tb = f"{c['tail_bend']:.2f}" if law == "curved" else "---"
            o.write(f"${dh:+.1f}$ & {c['F_phys']:.2f} & {c['splay_q']:.2f} & {c['splay_l']:.2f} & {c['splay']:.2f} & "
                    f"{c['tilt']:.2f} & {c['stretch']:.2f} & {tb} \\\\\n")
    o.write("\\midrule\n\\multicolumn{8}{l}{разность \\texttt{curved}$-$\\texttt{linear}} \\\\\n")
    for dh in DH:
        a, b = C[tag("curved", dh)], C[tag("linear", dh)]
        o.write(f"${dh:+.1f}$ & " + " & ".join(f"{a[k] - b[k]:+.2f}" for k in ("F_phys", "splay_q", "splay_l", "splay", "tilt", "stretch", "tail_bend")) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

with open(HERE / "tables" / "tab_wall.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrrrrr}\n\\toprule\n"
            " & \\multicolumn{4}{c}{\\texttt{linear}} & \\multicolumn{6}{c}{\\texttt{curved}} \\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-11}\n"
            "$\\Delta H$ & $n_\\rho$ & $J_{\\mathbf n}$ & $\\alpha$ & $Y_\\rho$ & $n_\\rho$ & $J_{\\mathbf n}$ & $J_{\\mathbf e}$ & $\\alpha$ & $\\angle(\\mathbf e,\\mathbf n)$ & $Y_\\rho$ \\\\\n\\midrule\n")
    for dh in DH:
        a, b = W[tag("linear", dh)], W[tag("curved", dh)]
        o.write(f"${dh:+.1f}$ & {a['n_rho']:+.3f} & {a['J']:+.3f} & {a['alpha']:+.3f} & {a['Y_rho']:.2f} & "
                f"{b['n_rho']:+.3f} & {b['J']:+.3f} & {b['J_e']:+.3f} & {b['alpha']:+.3f} & {b['tail_vs_n_deg']:.1f}° & {b['Y_rho']:.2f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

with open(HERE / "tables" / "tab_kb.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrrrrr}\n\\toprule\n"
            "$\\Delta H$ & $k_b$ & $F$ & изгиб & наклон & растяж. & изгиб хв. & $n_\\rho$ & $J_{\\mathbf n}$ & $J_{\\mathbf e}$ & $\\angle(\\mathbf e,\\mathbf n)$ \\\\\n\\midrule\n")
    for dh in (0.6, -0.6):
        for kb in (6.5, 13, 26, 130, 1300, None):
            t = tag("linear", dh) if kb is None else (tag("curved", dh) if kb == 13 else tag("curved", dh, kb))
            if t not in C:
                continue
            c, w = C[t], W[t]
            name = "\\texttt{linear}" if kb is None else f"{kb:g}"
            je = f"{w['J_e']:+.3f}" if kb is not None else "---"
            ang = f"{w['tail_vs_n_deg']:.1f}°" if kb is not None else "---"
            tb = f"{c['tail_bend']:.2f}" if kb is not None else "---"
            o.write(f"${dh:+.1f}$ & {name} & {c['F_phys']:.2f} & {c['splay']:.2f} & {c['tilt']:.2f} & {c['stretch']:.2f} & {tb} & "
                    f"{w['n_rho']:+.3f} & {w['J']:+.3f} & {je} & {ang} \\\\\n")
        if dh > 0:
            o.write("\\midrule\n")
    o.write("\\bottomrule\n\\end{tabular}\n")


def cum(t):
    a = np.loadtxt(D / f"r2_cum_{t}.dat", skiprows=1)
    return a[:, 0], a[:, 1:]


grid = np.concatenate((np.linspace(2.0, 4.0, 81), np.linspace(4.05, 25.0, 420)))
for dh in (-0.4, 0.4):
    rl, Ll = cum(tag("linear", dh))
    rc, Lc = cum(tag("curved", dh))
    with open(D / f"r2_cumdiff_dh{dh}.dat", "w") as o:
        o.write("rho splay_q splay_l tilt stretch tail_bend total\n")
        for g in grid:
            v = [np.interp(g, rc, Lc[:, k], left=0.0) - np.interp(g, rl, Ll[:, k], left=0.0) for k in range(6)]
            o.write(" ".join(f"{x:.5g}" for x in [g, *v]) + "\n")
print("ok")
