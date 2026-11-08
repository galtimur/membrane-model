"""tables.py [RESULT_DIR] [OUT_DIR]: LaTeX fragments for the report."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/akimov34")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/akimov_fig34_figs"); OUT.mkdir(parents=True, exist_ok=True)
rows = json.load(open(RES / "results.json"))
dig = json.load(open("replication_plan/digitized.json"))
RS = [0.7, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
scan = {(r["lipid"], r["law"], r["r"]): r for r in rows if r["tag"].startswith("scan_")}
retry = {}
for r in rows:
    if r["tag"].startswith("retry_az64") and r["status"] == "converged":
        retry[(r["lipid"], r["law"], r["r"])] = r["E"]
PAPER = {"ref": dig["fig3D"]["reference"], "ref-0.1": dig["fig5A"]["J0=-0.1"], "ref+0.1": dig["fig5A"]["J0=+0.1"],
         "DOPC": dig["fig4A"]["DOPC"], "POPC": dig["fig4A"]["POPC"], "DMPC": dig["fig4A"]["DMPC"]}
NAME = {"ref": "эталон, $J_0=0$", "ref-0.1": "эталон, $J_0=-0.1$", "ref+0.1": "эталон, $J_0=+0.1$", "DOPC": "DOPC", "POPC": "POPC", "DMPC": "DMPC"}
def paper(l, r):
    if l in ("ref-0.1", "ref+0.1") and r < 0.95: return None   # unreliable digitization
    p = PAPER[l]; x = [a[0] for a in p]
    return float(np.interp(r, x, [a[1] for a in p])) if x[0] - 0.03 <= r <= x[-1] + 0.03 else None
def cell(l, law, r):
    k = (l, law, r); d = scan.get(k)
    if d is None or d["E"] is None: return "--" if k not in retry else f"\\textit{{{retry[k]:.1f}}}$^\\dagger$"
    s = f"{d['E']:.1f}"
    if d["status"] != "converged":
        s += "$^*$"
        if k in retry: s += f"\\,\\textit{{{retry[k]:.1f}}}$^\\dagger$"
    return s
lines = ["\\begin{tabular}{ll" + "r" * len(RS) + "}", "\\toprule", "липид & модель & " + " & ".join(f"{r:g}" for r in RS) + " \\\\ \\midrule"]
for l in NAME:
    pr = [paper(l, r) for r in RS]
    lines.append(f"{NAME[l]} & статья & " + " & ".join("--" if v is None else f"{v:.0f}" for v in pr) + " \\\\")
    for law in ("linear", "curved"):
        lines.append(f" & \\texttt{{{law}}} & " + " & ".join(cell(l, law, r) for r in RS) + " \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}")
(OUT / "tab_scan.tex").write_text("\n".join(lines))

# key numbers: minima / ratios
out = []
for l in ("ref", "DOPC", "POPC", "DMPC"):
    for law in ("linear", "curved"):
        pts = [(r, scan[(l, law, r)]["E"], scan[(l, law, r)]["status"] == "converged") for r in RS if (l, law, r) in scan and scan[(l, law, r)]["E"] is not None]
        good = [p for p in pts if p[2]]
        rmin = min(good, key=lambda p: p[1]); loc = [p for p in good[1:-1] if p[1] < good[good.index(p) - 1][1] and p[1] < good[good.index(p) + 1][1]]
        r4, r2 = scan[(l, law, 3.0)]["E"], scan[(l, law, 2.0)]["E"]
        slope = (scan[(l, law, 3.0)]["E"] - scan[(l, law, 2.5)]["E"]) / (2 * np.pi * 0.5)
        pp = (paper(l, 3.0) - paper(l, 2.5)) / (2 * np.pi * 0.5) if paper(l, 3.0) and paper(l, 2.5) else None
        out.append((l, law, r2, paper(l, 2.0), r4, paper(l, 3.0), slope, pp, loc[0][:2] if loc else None))
L = ["\\begin{tabular}{llrrrrrrl}", "\\toprule", "липид & модель & $W(2)$ & статья & $W(3)$ & статья & $\\gamma_{2.5\\text{--}3}$ & статья & лок. минимум \\\\", " & & kT & kT & kT & kT & kT/нм & kT/нм & (r нм; W kT) \\\\ \\midrule"]
for l, law, r2, p2, r4, p4, s, ps, loc in out:
    f = lambda v, n=1: "--" if v is None else f"{v:.{n}f}"
    L.append(f"{NAME[l]} & \\texttt{{{law}}} & {r2:.1f} & {f(p2)} & {r4:.1f} & {f(p4)} & {s:.2f} & {f(ps, 2)} & " + ("нет" if loc is None else f"{loc[0]:g}; {loc[1]:.1f}") + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_key.tex").write_text("\n".join(L)); print("\n".join(L))

# checks
C = ["\\begin{tabular}{llrrrrr}", "\\toprule", "точка & закон & база & сетка $\\times2$ & сетка $\\times0.5$ & внеш. 12 нм & rim 2 / 4.5 нм \\\\ \\midrule"]
byt = {r["tag"]: r for r in rows}
for lip, r in (("ref", 1.25), ("ref", 2.0), ("DMPC", 2.0), ("DOPC", 1.5)):
    for law in ("linear", "curved"):
        b = scan.get((lip, law, r)) or byt.get(f"s0_ref_{law}_1.5")
        def g(p):
            t = byt.get(f"chk_{p}_{lip}_{law}_{r}")
            return "--" if not t or t["E"] is None else f"{t['E']:.2f}" + ("" if t["status"] == "converged" else "$^*$")
        C.append(f"{lip} $r={r}$ & \\texttt{{{law}}} & {b['E']:.2f} & {g('mesh2')} & {g('mesh05')} & {g('outer12')} & {g('rim2')} / {g('rim45')} \\\\")
C += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_checks.tex").write_text("\n".join(C))
K = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", "точка & $k_b=3$ & 5 & 10 & 25 & 50 & 100 & базовый ($3B/h^2$) \\\\ \\midrule"]
for lip, r in (("DOPC", 1.5), ("ref", 2.0)):
    vals = [byt.get(f"chk_kb{k}_{lip}_curved_{r}") for k in (3, 5, 10, 25, 50, 100)]
    K.append(f"{lip} $r={r}$ & " + " & ".join(f"{v['E']:.1f}" for v in vals) + f" & {scan[(lip,'curved',r)]['E']:.1f} \\\\")
K += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tab_kb.tex").write_text("\n".join(K))
