"""Builds report_inclusion/data/*.dat and tables/*.tex.

Sources (all DOPC):
  ../data/inclusion_DOPC_tight.csv         3D scan, linear and curved, measure dA0 (current convention)
  ../data/inclusion_DOPC_tight_geomA.csv   3D scan, same points, measure dA (geometric; previous convention)
  data/paper_variants_1d_DOPC.csv          1D horizontal model of Akimov et al. (scan_paper_variants.py), measure dA0:
                                           literal ("paper") and with the tail projection cos(theta) ("papercos"),
                                           N = 200, 300 and the Richardson extrapolation (columns F_paper, F_papercos)
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
D = HERE.parent / "data"
(HERE / "data").mkdir(exist_ok=True); (HERE / "tables").mkdir(exist_ok=True)
DH = ["-0.6", "-0.4", "-0.2", "0.0", "0.2", "0.4", "0.6"]
R = ["5.0", "4.0", "3.0", "2.5", "2.0", "1.5", "1.25", "1.0", "0.75", "0.5"]

def load3d(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["law"], r["dh"], r["r_inc"])] = r
    return out

rows = load3d(D / "inclusion_DOPC_tight.csv")
old = load3d(D / "inclusion_DOPC_tight_geomA.csv")
F = {k: float(v["F_phys"] or 0.0) for k, v in rows.items()}
Fold = {k: float(v["F_phys"] or 0.0) for k, v in old.items()}
# 1D paper model: literal ("paper") and with the tail vertical projection cos(theta) ("papercos"), Richardson-extrapolated in N
ONE = {}
for r in csv.DictReader(open(HERE / "data" / "paper_variants_1d_DOPC.csv")):
    ONE[(f"{float(r['dh'])}", f"{float(r['r_inc'])}")] = (float(r["F_paper"]), float(r["F_papercos"]))
def p1(dh, r, k=0):
    return ONE[(dh, r)][k]
def f(law, dh, r, k="F_phys"):
    return float(rows[(law, dh, r)][k] or 0.0)

# chains for pgfplots: r_inc F excess stretch tail_bend
for law in ("linear", "curved"):
    for dh in DH:
        with open(HERE / "data" / f"chain_{law}_dh{dh}.dat", "w") as o:
            o.write("r F excess stretch tb\n")
            for r in R:
                o.write(f"{r} {f(law,dh,r)} {f(law,dh,r,'membrane_excess')} {f(law,dh,r,'stretch')} {f(law,dh,r,'tail_bend')}\n")
for dh in DH:
    for name, k in (("paper", 0), ("papercos", 1)):
        with open(HERE / "data" / f"chain_{name}_dh{dh}.dat", "w") as o:
            o.write("r F\n")
            for r in R:
                o.write(f"{r} {p1(dh, r, k)}\n")
# F vs dH at fixed r_inc
for r in ("5.0", "2.0", "1.0", "0.5"):
    for law in ("linear", "curved"):
        with open(HERE / "data" / f"dh_{law}_r{r}.dat", "w") as o:
            o.write("dh F\n")
            for dh in DH:
                o.write(f"{dh} {f(law,dh,r)}\n")
    for name, k in (("paper", 0), ("papercos", 1)):
        with open(HERE / "data" / f"dh_{name}_r{r}.dat", "w") as o:
            o.write("dh F\n")
            for dh in DH:
                o.write(f"{dh} {p1(dh, r, k)}\n")
# differences
for dh in DH:
    with open(HERE / "data" / f"diff_dh{dh}.dat", "w") as o:
        o.write("r d\n")
        for r in R:
            o.write(f"{r} {f('curved',dh,r)-f('linear',dh,r)}\n")
    for name, k in (("diffp", 0), ("diffpc", 1)):
        with open(HERE / "data" / f"{name}_dh{dh}.dat", "w") as o:
            o.write("r d\n")
            for r in R:
                o.write(f"{r} {f('linear',dh,r)-p1(dh, r, k)}\n")

def table_grid(name, cell):
    with open(HERE / "tables" / name, "w") as o:
        o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n$r_{\\rm inc}$, нм & " + " & ".join(f"${d}$" for d in DH) + " \\\\\n\\midrule\n")
        for r in R:
            o.write(f"{r} & " + " & ".join(cell(dh, r) for dh in DH) + " \\\\\n")
        o.write("\\bottomrule\n\\end{tabular}\n")
table_grid("tab_F_linear.tex", lambda dh, r: f"{f('linear',dh,r):.2f}")
table_grid("tab_F_curved.tex", lambda dh, r: f"{f('curved',dh,r):.2f}")
table_grid("tab_F_paper.tex", lambda dh, r: f"{p1(dh,r):.2f}")
table_grid("tab_diff.tex", lambda dh, r: f"{f('curved',dh,r)-f('linear',dh,r):+.2f}")
table_grid("tab_F_papercos.tex", lambda dh, r: f"{p1(dh,r,1):.2f}")
table_grid("tab_diffp.tex", lambda dh, r: f"{f('linear',dh,r)-p1(dh,r):+.2f}")
table_grid("tab_diffpc.tex", lambda dh, r: f"{f('linear',dh,r)-p1(dh,r,1):+.2f}")
table_grid("tab_measure.tex", lambda dh, r: f"{f('linear',dh,r)-Fold[('linear',dh,r)]:+.2f}/{f('curved',dh,r)-Fold[('curved',dh,r)]:+.2f}")

with open(HERE / "tables" / "tab_comp.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n$\\Delta H$, нм & \\multicolumn{3}{c}{\\texttt{linear}} & \\multicolumn{4}{c}{\\texttt{curved}} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n & $F_{\\rm phys}$ & сплей+наклон & растяж. & $F_{\\rm phys}$ & сплей+наклон & растяж. & изгиб хв. \\\\\n\\midrule\n")
    for dh in DH:
        r = "2.0"
        o.write(f"${dh}$ & {f('linear',dh,r):.2f} & {f('linear',dh,r,'membrane_excess'):.2f} & {f('linear',dh,r,'stretch'):.3f} & "
                f"{f('curved',dh,r):.2f} & {f('curved',dh,r,'membrane_excess'):.2f} & {f('curved',dh,r,'stretch'):.3f} & {f('curved',dh,r,'tail_bend'):.3f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print("ok", len(rows))

# ---- convergence (mesh, R_out), dA0 measure
conv = list(csv.DictReader(open(D / "inclusion_DOPC_convergence.csv")))
cd = {(x["law"], x["r_inc"], x["dh"], x["variant"]): x for x in conv}
with open(HERE / "tables" / "tab_conv.tex", "w") as o:
    o.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n закон & $r_{\\rm inc}$, нм & $\\Delta H$, нм & $F$ (скан) & азимут $192$ & радиальная сетка & $R_{\\rm out}=40$ \\\\\n\\midrule\n")
    for law in ("linear", "curved"):
        for r, dh in (("2.0", "0.4"), ("1.0", "-0.4"), ("3.0", "0.6")):
            base = cd[(law, r, dh, "azim192")]["F_base"]
            d = [float(cd[(law, r, dh, v)]["diff"]) for v in ("azim192", "radial", "rout40")]
            o.write(f"\\texttt{{{law}}} & {r} & ${dh}$ & {float(base):.2f} & " + " & ".join(f"{x:+.3f}" for x in d) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
CONV_MAX = max(abs(float(x["diff"])) for x in conv)

# ---- dH = 0: free vs fixed director at the wall, and 1D decomposition
fx = list(csv.DictReader(open(D / "inclusion_fixed_director_dh0.csv")))
with open(HERE / "tables" / "tab_dh0_fixed.tex", "w") as o:
    o.write("\\begin{tabular}{lrrr}\n\\toprule\n закон & $r_{\\rm inc}$, нм & директор свободен, $F$ & директор закреплён, $F$ \\\\\n\\midrule\n")
    for x in fx:
        o.write(f"\\texttt{{{x['law']}}} & {x['r_inc']} & {float(x['F_free']):.2f} & ${float(x['F_fixed']):.1e}$ \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
dc = list(csv.DictReader(open(HERE / "data" / "dh0_decomposition_1d.csv")))
with open(HERE / "tables" / "tab_dh0_1d.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n $r_{\\rm inc}$ & $F$ & изгиб $\\tfrac{B}{2}\\!\\int\\! J^2$ & изгиб $-BJ_0\\!\\int\\! J$ & наклон & растяж. & $n_\\rho(r_{\\rm inc})$ & $-2BJ_0\\,2\\pi r\\,n_\\rho$ \\\\\n\\midrule\n")
    for x in dc:
        o.write(f"{float(x['r_inc']):g} & {float(x['F']):.2f} & {float(x['bend_quad']):.2f} & {float(x['bend_linear']):.2f} & {float(x['tilt']):.2f} & {float(x['stretch']):.2f} & {float(x['n_wall']):+.3f} & {float(x['wall_flux_estimate']):.2f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print("conv max", CONV_MAX)
