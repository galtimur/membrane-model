"""Builds report_inclusion/data/*.dat and tables/*.tex from data/inclusion_DOPC_tight.csv (and the two earlier scans)."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
D = HERE.parent / "data"
(HERE / "data").mkdir(exist_ok=True); (HERE / "tables").mkdir(exist_ok=True)
rows = list(csv.DictReader(open(D / "inclusion_DOPC_tight.csv")))
DH = ["-0.6", "-0.4", "-0.2", "0.0", "0.2", "0.4", "0.6"]
R = ["5.0", "4.0", "3.0", "2.5", "2.0", "1.5", "1.25", "1.0", "0.75", "0.5"]
F = {(r["law"], r["dh"], r["r_inc"]): r for r in rows}
f = lambda law, dh, r, k="F_phys": float(F[(law, dh, r)][k] or 0.0)

# chains for pgfplots: r_inc F excess stretch tail_bend
for law in ("linear", "curved"):
    for dh in DH:
        with open(HERE / "data" / f"chain_{law}_dh{dh}.dat", "w") as o:
            o.write("r F excess stretch tb\n")
            for r in R:
                o.write(f"{r} {f(law,dh,r)} {f(law,dh,r,'membrane_excess')} {f(law,dh,r,'stretch')} {f(law,dh,r,'tail_bend')}\n")
# F vs dH at fixed r_inc
for law in ("linear", "curved"):
    for r in ("5.0", "2.0", "1.0", "0.5"):
        with open(HERE / "data" / f"dh_{law}_r{r}.dat", "w") as o:
            o.write("dh F\n")
            for dh in DH:
                o.write(f"{dh} {f(law,dh,r)}\n")
# curved - linear
for dh in DH:
    with open(HERE / "data" / f"diff_dh{dh}.dat", "w") as o:
        o.write("r d\n")
        for r in R:
            o.write(f"{r} {f('curved',dh,r)-f('linear',dh,r)}\n")

def table(law, name):
    with open(HERE / "tables" / name, "w") as o:
        o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n$r_{\\rm inc}$, нм & " + " & ".join(f"${d}$" for d in DH) + " \\\\\n\\midrule\n")
        for r in R:
            o.write(f"{r} & " + " & ".join(f"{f(law,dh,r):.2f}" for dh in DH) + " \\\\\n")
        o.write("\\bottomrule\n\\end{tabular}\n")
table("linear", "tab_F_linear.tex"); table("curved", "tab_F_curved.tex")
with open(HERE / "tables" / "tab_diff.tex", "w") as o:
    o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n$r_{\\rm inc}$, нм & " + " & ".join(f"${d}$" for d in DH) + " \\\\\n\\midrule\n")
    for r in R:
        o.write(f"{r} & " + " & ".join(f"{f('curved',dh,r)-f('linear',dh,r):+.2f}" for dh in DH) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
with open(HERE / "tables" / "tab_comp.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrrrr}\n\\toprule\n$\\Delta H$, нм & \\multicolumn{3}{c}{\\texttt{linear}} & \\multicolumn{4}{c}{\\texttt{curved}} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\n & $F_{\\rm phys}$ & сплей+наклон & растяж. & $F_{\\rm phys}$ & сплей+наклон & растяж. & изгиб хв. \\\\\n\\midrule\n")
    for dh in DH:
        r = "2.0"
        o.write(f"${dh}$ & {f('linear',dh,r):.2f} & {f('linear',dh,r,'membrane_excess'):.2f} & {f('linear',dh,r,'stretch'):.3f} & "
                f"{f('curved',dh,r):.2f} & {f('curved',dh,r,'membrane_excess'):.2f} & {f('curved',dh,r,'stretch'):.3f} & {f('curved',dh,r,'tail_bend'):.3f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

# comparison with the earlier scans (coarse mesh/tol 0.03 and fine mesh/tol 0.03)
def load(p):
    return {(r["law"], r["dh"], r["r_inc"]): float(r["F_phys"]) for r in csv.DictReader(open(D / p))}
A, B = load("inclusion_DOPC.csv"), load("inclusion_DOPC_fine.csv")
with open(HERE / "tables" / "tab_scans.tex", "w") as o:
    o.write("\\begin{tabular}{llrrrr}\n\\toprule\n закон & $\\Delta H$, нм & \\multicolumn{2}{c}{грубая сетка, 0.03} & \\multicolumn{2}{c}{мелкая сетка, 0.03} \\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n & & среднее & макс. & среднее & макс. \\\\\n\\midrule\n")
    for law in ("linear", "curved"):
        for dh in DH:
            da = [abs(A[(law, dh, r)] - f(law, dh, r)) for r in R]; db = [abs(B[(law, dh, r)] - f(law, dh, r)) for r in R]
            o.write(f"\\texttt{{{law}}} & ${dh}$ & {np.mean(da):.2f} & {max(da):.2f} & {np.mean(db):.2f} & {max(db):.2f} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print("ok", len(rows))
