"""tables.py: LaTeX fragments of the report, written to docs/akimov_figs/:
  tab_checks.tex        3D checks (mesh x2 / x0.5, outer radius, rim)       <- data/results.json
  tab_strip_energy.tex  straight-edge gamma, pN                            <- data/strip_summary.json, data/paper_slope_all.json
  tab_axi_energy.tex    axisymmetric energies W, kT                        <- data/results_all.json, digitized paper (final_stats.paper)
Run after collect.py, slopes.py paper and final_stats.py (see README.md)."""
import json
from pathlib import Path
import final_stats as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
OUT = ROOT / "docs" / "akimov_figs"
OUT.mkdir(parents=True, exist_ok=True)
NAME = {"ref-0.1": "эталон $J_0=-0.1$", "ref": "эталон $J_0=0$", "ref+0.1": "эталон $J_0=+0.1$",
        "DOPC": "DOPC", "POPC": "POPC", "DMPC": "DMPC"}

def tab_checks():
    rows = json.load(open(DATA / "results.json"))
    scan = {(r["lipid"], r["law"], r["r"]): r for r in rows if r["tag"].startswith("scan_")}
    byt = {r["tag"]: r for r in rows}
    C = ["\\begin{tabular}{llrrrrr}", "\\toprule", "точка & закон & база & сетка $\\times2$ & сетка $\\times0.5$ & внеш. 12 нм & rim 2 / 4.5 нм \\\\ \\midrule"]
    for lip, r in (("ref", 1.25), ("ref", 2.0), ("DMPC", 2.0), ("DOPC", 1.5)):
        for law in ("linear", "curved"):
            b = scan.get((lip, law, r)) or byt.get(f"s0_ref_{law}_1.5")
            def g(p):
                t = byt.get(f"chk_{p}_{lip}_{law}_{r}")
                return "--" if not t or t["E"] is None else f"{t['E']:.2f}" + ("" if t["status"] == "converged" else "$^*$")
            C.append(f"{lip} $r={r}$ & \\texttt{{{law}}} & {b['E']:.2f} & {g('mesh2')} & {g('mesh05')} & {g('outer12')} & {g('rim2')} / {g('rim45')} \\\\")
    C += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_checks.tex").write_text("\n".join(C))

def tab_strip_energy():
    """Columns: paper's asymptote (read from the figure, strip_summary.json paper_fig_pN), paper model
    slope, straight edge linear/curved, axisymmetric slope linear/curved, spread of the linear starts."""
    summ = {r["lipid"]: r for r in json.load(open(DATA / "strip_summary.json"))["rows"]}
    pslope = json.load(open(DATA / "paper_slope_all.json"))
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "набор & статья (фиг.) & модель статьи, наклон & полоса, \\texttt{linear} & полоса, \\texttt{curved} & осес., \\texttt{linear} & осес., \\texttt{curved} & разброс \\texttt{linear}\\textsuperscript{*} \\\\ \\midrule"]
    for lip in NAME:
        s = summ[lip]; starts = s["strip_linear_all_starts"]
        L.append(f"{NAME[lip]} & {s['paper_fig_pN']:.1f} & {pslope[lip]['gamma_pN']:.1f} & {s['strip_linear_pN']:.1f} & "
                 f"{s['strip_curved_pN']:.1f} & {s['axi_slope_linear_pN']:.1f} & {s['axi_slope_curved_pN']:.1f} & "
                 f"{min(starts):.1f}--{max(starts):.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_strip_energy.tex").write_text("\n".join(L))

def tab_axi_energy():
    A = json.load(open(DATA / "results_all.json"))
    sel = [1.0, 1.5, 2.0, 3.0]
    # the report's table has no curved row for DMPC (open question in the reproduction notes); kept as it is
    NO_CURVED = {"DMPC"}
    T = ["\\begin{tabular}{llrrrr}", "\\toprule", "набор & модель & " + " & ".join(f"$r={r:g}$" for r in sel) + " \\\\ \\midrule"]
    for i, lip in enumerate(NAME):
        T.append(f"{NAME[lip]} & статья (оцифровка) & " + " & ".join(
            "--" if S.paper(lip, r) is None else f"{S.paper(lip, r):.1f}" for r in sel) + " \\\\")
        T.append(" & модель статьи ($R_v=r+h$) & " + " & ".join(f"{A['L_rvh'][f'{lip}|{r}']:.1f}" for r in sel) + " \\\\")
        T.append(" & \\texttt{linear}, 1D & " + " & ".join(f"{A['lin1d'][f'{lip}|{r}']:.1f}" for r in sel) + " \\\\")
        if lip not in NO_CURVED:
            T.append(" & \\texttt{curved}, 1D & " + " & ".join(f"{A['cur1d'][f'{lip}|{r}']:.1f}" for r in sel) + " \\\\")
        if i < len(NAME) - 1:
            T[-1] += " \\midrule"
    T += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_axi_energy.tex").write_text("\n".join(T))

if __name__ == "__main__":
    tab_checks(); tab_strip_energy(); tab_axi_energy()
    print("ok")
