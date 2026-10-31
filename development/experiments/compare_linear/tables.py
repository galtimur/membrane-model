"""Make LaTeX tables from /tmp/exact/cmp.json -> /home/.../docs/curved_vs_linear_tables.tex"""
import json, math
rows = json.load(open("/tmp/exact/cmp.json"))
J0s, rps = ["-0.1", "0.0", "0.1"], ["1.0", "2.0", "3.0"]
def get(sys, m, J0, rp):
    r = rows.get(f"{sys}_{m}_J{J0}_r{rp}")
    if not r or r.get("status") == "error": return None
    E = r["E"]
    if sys == "tube": E -= rows[f"tfix_{m}_J{J0}"]["E"]
    flag = "" if r["status"] == "converged" else "\\dag"
    if r["mesh"] > 5: flag += "*"
    return E, flag, r
def fmt(x): return "---" if x is None else f"{x[0]:.1f}{('$^{' + x[1] + '}$') if x[1] else ''}"
out = []
for sys, cap in (("flat", "Плоская мембрана: энергия поры $\\Delta F$, kT"),
                 ("tube", "Труба ($R\\approx10$~нм, длина 30~нм): энергия поры $\\Delta F=F_{\\rm пора}-F_{\\rm без\\ поры}$, kT")):
    out.append("\\begin{table}[h]\\centering\\small")
    out.append(f"\\caption{{{cap}}}")
    out.append("\\begin{tabular}{l" + "ccc" * 3 + "}\\toprule")
    out.append(" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$J_0={float(j):+.1f}$~нм$^{{-1}}$}}" for j in J0s) + "\\\\")
    out.append("\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}")
    out.append("$r_p$, нм & " + " & ".join(["лин. & изогн. & $\\Delta$"] * 3) + "\\\\\\midrule")
    for rp in rps:
        cells = []
        for J0 in J0s:
            l, c = get(sys, "l", J0, rp), get(sys, "c", J0, rp)
            d = None if (l is None or c is None) else (c[0] - l[0], "")
            cells += [fmt(l), fmt(c), "---" if d is None else f"{d[0]:+.1f}"]
        out.append(f"{float(rp):.0f} & " + " & ".join(cells) + "\\\\")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
# decomposition, flat r_p = 2 and tube r_p = 2? flat only, all J0
out.append("\\begin{table}[h]\\centering\\small")
out.append("\\caption{Плоская мембрана, $r_p=2$~нм: вклады в энергию (kT) и геометрия}")
out.append("\\begin{tabular}{lcccccc}\\toprule")
out.append(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$J_0={float(j):+.1f}$}}" for j in J0s) + "\\\\")
out.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}")
out.append(" & " + " & ".join(["лин. & изогн."] * 3) + "\\\\\\midrule")
for key, lab, f in (("E", "$\\Delta F$", "{:.1f}"), ("splay_tilt", "splay + tilt", "{:.1f}"), ("stretch", "растяжение", "{:.1f}"),
                    ("tension", "натяжение", "{:.1f}"), ("bend", "$E_{\\rm bend}$", "{:.1f}"),
                    ("deficit", "дефицит объёма, нм$^3$", "{:.1f}"), ("inverted", "вывернутых призм", "{:d}"),
                    ("h_max", "$h_{\\max}$, нм", "{:.2f}")):
    cells = []
    for J0 in J0s:
        for m in ("l", "c"):
            r = rows[f"flat_{m}_J{J0}_r2.0"]; v = r[key]
            if key == "deficit": v = abs(v) if abs(v) < 0.05 else v
            cells.append(("---" if (key == "bend" and m == "l") else f.format(v)))
    out.append(lab + " & " + " & ".join(cells) + "\\\\")
out.append("\\bottomrule\\end{tabular}\\end{table}")
open("/home/galimzyanov/membrane-model/docs/curved_vs_linear_tables.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out))
