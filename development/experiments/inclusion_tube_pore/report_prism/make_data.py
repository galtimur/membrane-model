"""make_data.py -- data and tables of report_prism.tex (r_inc = 2 nm).

Reads accepted states from /tmp/itp/r2 (linear, curved k_b=13 and 1300 at +-0.6) and /tmp/itp/prism (prism, regularized
prism, curved k_b=1300); writes data/*.dat for pgfplots and tables/*.tex.
"""
import csv, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from analyse_r2 import load, evaluate
from analyse_prism import row_of
from membrane.curved_tails import prism_volume

R2, PR = Path("/tmp/itp/r2"), Path("/tmp/itp/prism")
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
SERIES = {  # name: (dir, tag template)
    "linear": (R2, "linear_dh{}"),
    "curved13": (R2, "curved_dh{}"),
    "curvedinf": (None, None),       # k_b = 1300: r2 for +-0.6, prism dir otherwise
    "prism0": (PR, "prism_dh{}"),
    "prism100": (PR, "prism_dh{}_kv100"),
}


def path(name, dh):
    if name == "curvedinf":
        for d, t in ((R2, f"curved_dh{dh}_kb1300"), (PR, f"curved_dh{dh}_kb1300")):
            if (d / t / "row.json").exists():
                return d / t
        return None
    d, t = SERIES[name]
    p = d / t.format(dh)
    return p if (p / "row.json").exists() else None


rows = {}
for name in SERIES:
    for dh in DH:
        p = path(name, dh)
        if p is not None:
            rows[(name, dh)] = row_of(p.name, name, dh, p)
with open(HERE / "data" / "summary.csv", "w", newline="") as fh:
    keys = list(next(iter(rows.values())))
    w = csv.DictWriter(fh, fieldnames=["series"] + keys); w.writeheader()
    for (name, dh), r in rows.items():
        w.writerow({"series": name, **r})
for name in SERIES:
    with open(HERE / "data" / f"F_{name}.dat", "w") as fh:
        fh.write("dh F\n")
        for dh in DH:
            if (name, dh) in rows:
                fh.write(f"{dh} {rows[(name, dh)]['F']:.4f}\n")

# face-volume ratio versus rho (spread per ring) for prism0 / prism100 at +0.4 and +0.6
for name, dh in (("prism0", 0.4), ("prism100", 0.4), ("prism0", 0.6), ("prism100", 0.6)):
    L = load(path(name, dh)); z, f, node = evaluate(L)
    p, X, Y = L["p"], L["X"], L["Y"]
    faces = p.faces
    ratio = prism_volume(X[faces], Y[faces])[0] / (L["s"] * p.A0 * L["cfg"]["material"]["h0"])
    rho = np.hypot(*X[faces].mean(axis=1)[:, :2].T)
    edges = np.array([2.0, 2.1, 2.2, 2.35, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0, 7.0, 10.0])
    with open(HERE / "data" / f"ratio_{name}_dh{dh}.dat", "w") as fh:
        fh.write("rho dev\n")
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (rho >= lo) & (rho < hi)
            if m.any():
                fh.write(f"{(lo + hi) / 2:.3f} {np.max(np.abs(ratio[m] - 1)):.5f}\n")

# tables
def fmt(v, d=2):
    return "---" if v is None else f"{v:.{d}f}"

with open(HERE / "tables" / "tab_F.tex", "w") as o:
    o.write("\\begin{tabular}{rrrrrr}\n\\toprule\n$\\Delta H$, нм & \\texttt{linear} & \\texttt{curved} $k_b{=}13$ & \\texttt{curved} $k_b{=}1300$ & "
            "\\texttt{prism} без рег. & \\texttt{prism} $k_v{=}100$ \\\\\n\\midrule\n")
    for dh in DH:
        v = [rows.get((n, dh), {}).get("F") for n in ("linear", "curved13", "curvedinf", "prism0", "prism100")]
        o.write(f"${dh:+.1f}$ & " + " & ".join(fmt(x) for x in v) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

with open(HERE / "tables" / "tab_wall.tex", "w") as o:
    o.write("\\begin{tabular}{rlrrrrrrr}\n\\toprule\n$\\Delta H$ & закон & $F$ & $\\alpha$ & $J_{\\mathbf n}$ & $n_\\rho$ & $Y_\\rho$ & "
            "$V_T/V_{\\rm nom}$ min & max \\\\\n\\midrule\n")
    names = {"linear": "linear", "curvedinf": "curved 1300", "prism0": "prism", "prism100": "prism $k_v{=}100$"}
    for dh in (-0.6, 0.0, 0.4, 0.6):
        for n in ("linear", "curvedinf", "prism0", "prism100"):
            r = rows.get((n, dh))
            if r is None:
                continue
            o.write(f"${dh:+.1f}$ & {names[n]} & {r['F']:.2f} & {r['wall_alpha']:+.3f} & {r['wall_J']:+.3f} & {r['wall_n_rho']:+.3f} & "
                    f"{r['wall_Y_rho']:.2f} & {r['ratio_min']:.3f} & {r['ratio_max']:.3f} \\\\\n")
        o.write("\\midrule\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print(open(HERE / "tables" / "tab_F.tex").read())
