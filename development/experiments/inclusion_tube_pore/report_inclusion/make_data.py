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
        o.write("\\begin{tabular}{@{}r" + "@{\\hspace{4pt}}r" * len(DH) + "@{}}\n\\toprule\n$r_{\\rm inc}$, нм & " + " & ".join(f"${d}$" for d in DH) + " \\\\\n\\midrule\n")
        for r in R:
            o.write(f"{r} & " + " & ".join(cell(dh, r) for dh in DH) + " \\\\\n")
        o.write("\\bottomrule\n\\end{tabular}\n")

with open(HERE / "tables" / "tab_comp.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n$\\Delta H$, нм & \\multicolumn{3}{c}{\\texttt{linear}} & \\multicolumn{4}{c}{\\texttt{curved}} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n & $F_{\\rm phys}$ & сплей+наклон & растяж. & $F_{\\rm phys}$ & сплей+наклон & растяж. & изгиб хв. \\\\\n\\midrule\n")
    for dh in DH:
        r = "2.0"
        o.write(f"${dh}$ & {f('linear',dh,r):.2f} & {f('linear',dh,r,'membrane_excess'):.2f} & {f('linear',dh,r,'stretch'):.3f} & "
                f"{f('curved',dh,r):.2f} & {f('curved',dh,r,'membrane_excess'):.2f} & {f('curved',dh,r,'stretch'):.3f} & {f('curved',dh,r,'tail_bend'):.3f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print("ok", len(rows))

# ---- measure effect F(dA0) - F(dA): matrices for pgfplots matrix plots (x = dH, y = index of r ascending)
R_ASC = list(reversed(R))
for law in ("linear", "curved"):
    with open(HERE / "data" / f"measure_{law}.dat", "w") as o:
        o.write("dh ri d\n")
        for i, r in enumerate(R_ASC):
            for dh in DH:
                o.write(f"{dh} {i} {f(law, dh, r) - Fold[(law, dh, r)]:.4f}\n")

# ---- dH = 0: balance of the energy in the 1D model (vertical table)
dc = {float(x["r_inc"]): x for x in csv.DictReader(open(HERE / "data" / "dh0_decomposition_1d.csv"))}
with open(HERE / "tables" / "tab_dh0_v.tex", "w") as o:
    o.write("\\begin{tabular}{lrr}\n\\toprule\n слагаемое, kT & $r_{\\rm inc}=2$~нм & $r_{\\rm inc}=5$~нм \\\\\n\\midrule\n")
    rows_v = [("изгиб, квадратичный член $\\tfrac{B}{2}\\!\\int\\! J_{\\mathbf n}^2\\,dA_0$", "bend_quad"),
              ("изгиб, линейный член $-BJ_0\\!\\int\\! J_{\\mathbf n}\\,dA_0$", "bend_linear"),
              ("наклон", "tilt"), ("растяжение", "stretch")]
    for name, k in rows_v:
        o.write(f"{name} & {float(dc[2.0][k]):+.2f} & {float(dc[5.0][k]):+.2f} \\\\\n")
    o.write("\\midrule\n\\textbf{итого} $F$ & " + f"$\\mathbf{{{float(dc[2.0]['F']):+.2f}}}$ & $\\mathbf{{{float(dc[5.0]['F']):+.2f}}}$ \\\\\n\\midrule\n")
    o.write(f"директор на стенке $n_\\rho(r_{{\\rm inc}})$ & {float(dc[2.0]['n_wall']):+.3f} & {float(dc[5.0]['n_wall']):+.3f} \\\\\n")
    o.write(f"оценка линейного члена $-2BJ_0\\cdot2\\pi r_{{\\rm inc}}\\,n_\\rho$ & {float(dc[2.0]['wall_flux_estimate']):+.2f} & {float(dc[5.0]['wall_flux_estimate']):+.2f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
conv = list(csv.DictReader(open(D / "inclusion_DOPC_convergence.csv")))
print("conv max", max(abs(float(x["diff"])) for x in conv if x["diff"]))
