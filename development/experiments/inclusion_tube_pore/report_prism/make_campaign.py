"""make_campaign.py -- exports the campaign results (/tmp/itp/pc/*.jsonl) to ../data/prism_*.csv and writes the
tables / pgfplots data of report_prism.tex for flat pore, inclusion reliability, scan and tube.  Idempotent."""
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
PC = Path("/tmp/itp/pc")
DATA = HERE.parent / "data"
D = HERE / "data"
T = HERE / "tables"
KEYS = ["tag", "accepted", "F_phys", "status", "time_s", "state", "reliable", "dE_last", "fv_dev", "E_fv", "E_membrane_excess", "E_stretch",
        "E_tension", "E_tail_bend", "E_mesh", "E_midplane", "R_throat", "reason"]


def load(stage):
    p = PC / f"{stage}.jsonl"
    rows = [json.loads(l) for l in open(p)] if p.exists() else []
    return rows


def export(stage, name, extra):
    rows = load(stage)
    with open(DATA / f"prism_{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=extra + KEYS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return rows


def f2(v, d=2):
    return "---" if v is None else f"{v:.{d}f}"


# ---------------------------------------------------------------- scan
scan = export("scan", "scan", ["r", "dh", "fallback"])
ref = {}
for x in csv.DictReader(open(DATA / "inclusion_DOPC_tight.csv")):
    ref[(x["law"], float(x["r_inc"]), float(x["dh"]))] = float(x["F_phys"]) if x["F_phys"] else None
P = {(r["r"], r["dh"]): r["F_phys"] for r in scan if r["accepted"]}
R = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
with open(T / "tab_scan.tex", "w") as o:
    o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n$r_{\\rm inc}$, нм & " + " & ".join(f"${d:+.1f}$" for d in DH) + " \\\\\n\\midrule\n")
    for r in R:
        o.write(f"{r:g} & " + " & ".join(f2(P.get((r, d))) for d in DH) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
with open(T / "tab_scan_diff.tex", "w") as o:
    o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n$r_{\\rm inc}$ & " + " & ".join(f"${d:+.1f}$" for d in DH) + " \\\\\n\\midrule\n")
    for lab, law in (("prism $-$ linear", "linear"), ("prism $-$ curved ($k_b{=}13$)", "curved")):
        o.write(f"\\multicolumn{{{len(DH)+1}}}{{l}}{{{lab}}} \\\\\n")
        for r in R:
            cells = []
            for d in DH:
                a, b = P.get((r, d)), ref.get((law, r, d))
                cells.append(f2(None if a is None or b is None else a - b))
            o.write(f"{r:g} & " + " & ".join(cells) + " \\\\\n")
        o.write("\\midrule\n" if law == "linear" else "")
    o.write("\\bottomrule\n\\end{tabular}\n")
for law in ("linear", "curved", "prism"):
    for d in DH:
        pts = [(r, (P.get((r, d)) if law == "prism" else ref.get((law, r, d)))) for r in R]
        with open(D / f"scan_{law}_dh{d}.dat", "w") as fh:
            fh.write("r F\n")
            for r, f in sorted(pts):
                if f is not None:
                    fh.write(f"{r} {f:.4f}\n")
# effective line tension, r in [3, 5]
with open(T / "tab_slope.tex", "w") as o:
    o.write("\\begin{tabular}{r" + "r" * len(DH) + "}\n\\toprule\n закон & " + " & ".join(f"${d:+.1f}$" for d in DH) + " \\\\\n\\midrule\n")
    for law in ("linear", "curved", "prism"):
        cells = []
        for d in DH:
            xs, ys = [], []
            for r in (3.0, 4.0, 5.0):
                f = P.get((r, d)) if law == "prism" else ref.get((law, r, d))
                if f is not None:
                    xs.append(r); ys.append(f)
            cells.append(f2(np.polyfit(xs, ys, 1)[0]) if len(xs) == 3 else "---")
        o.write(f"\\texttt{{{law}}} & " + " & ".join(cells) + " \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
acc = [r for r in scan if r["accepted"]]
summary = dict(n=len(scan), accepted=len(acc), fv_dev_max=max(r["fv_dev"] for r in acc), E_fv_max=max(r["E_fv"] for r in acc),
               fv_gt3=sum(r["fv_dev"] > 0.03 for r in acc), E_fv_gt01=sum(r["E_fv"] > 0.1 for r in acc),
               Emesh_gt1=sum(abs(r["E_mesh"] or 0) >= 1 for r in acc), fallback=sum(bool(r.get("fallback")) for r in scan))
json.dump(summary, open(D / "scan_summary.json", "w"))
print("scan", summary)

# ---------------------------------------------------------------- reliability of the inclusion
incl = export("incl", "incl_check", ["dh", "name", "kv", "mesh", "decay"])
base = {0.4: 0.0020614858915743994, 0.6: 3.1178282351748305}
rows = {(r["dh"], r["name"]): r for r in incl if r["accepted"]}
with open(T / "tab_incl.tex", "w") as o:
    o.write("\\begin{tabular}{lrrrr}\n\\toprule\n вариант & $F(+0.4)$ & $\\max|V_T/V_{\\rm nom}-1|$ & $F(+0.6)$ & $\\max|V_T/V_{\\rm nom}-1|$ \\\\\n\\midrule\n")
    names = [("base", "базовый ($na{=}96$, $R_{\\rm out}{=}25$, $k_v{=}100$)"), ("na64", "$na=64$"), ("na128", "$na=128$"), ("na160", "$na=160$"),
             ("radial", "шаг у стенки $0.05$--$0.5$"), ("rout18", "$R_{\\rm out}=18$"), ("rout40", "$R_{\\rm out}=40$"),
             ("kv30", "$k_v=30$"), ("kv300", "$k_v=300$"), ("lam0.7", "старт $\\lambda=0.7$"), ("lam3.0", "старт $\\lambda=3.0$")]
    vals = {0.4: [], 0.6: []}
    for key, lab in names:
        cells = []
        for d in (0.4, 0.6):
            r = rows.get((d, key))
            cells += [f2(r["F_phys"] if r else None, 3 if d == 0.4 else 2), f2(r["fv_dev"] if r else None, 3)]
            if r:
                vals[d].append(r["F_phys"])
        o.write(f"{lab} & " + " & ".join(cells) + " \\\\\n")
    o.write("\\midrule\n")
    for lab, fn in (("минимум", np.min), ("максимум", np.max), ("разброс (макс$-$мин)", lambda v: np.max(v) - np.min(v))):
        o.write(f"{lab} & {f2(fn(vals[0.4]), 3)} & & {f2(fn(vals[0.6]), 2)} & \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
    o.write("% control points\n")
with open(T / "tab_incl_ctrl.tex", "w") as o:
    o.write("\\begin{tabular}{lrr}\n\\toprule\n $\\Delta H$, нм & база ($na{=}96$, $R_{\\rm out}{=}25$) & $na{=}128$ / $R_{\\rm out}{=}40$ \\\\\n\\midrule\n")
    o.write(f"$0.0$ & $-1.580$ & ${rows[(0.0,'na128')]['F_phys']:.3f}$ / ${rows[(0.0,'rout40')]['F_phys']:.3f}$ \\\\\n")
    o.write(f"$-0.6$ & $9.663$ & ${rows[(-0.6,'na128')]['F_phys']:.3f}$ / ${rows[(-0.6,'rout40')]['F_phys']:.3f}$ \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- flat pore
flat = export("flat", "flat", ["law", "rp", "kb", "kv"])
with open(T / "tab_flat.tex", "w") as o:
    o.write("\\begin{tabular}{llrrrrrr}\n\\toprule\n закон & $r_p$, нм & $F$, kT & принят & $\\max|V_T/V_{\\rm nom}-1|$ & $E_{k_v}$, kT & время, с & примечание \\\\\n\\midrule\n")
    for r in sorted(flat, key=lambda r: (r["rp"], r["law"], r.get("kb") or 0, r.get("kv") if r.get("kv") is not None else -1)):
        lab = r["law"] + (f" $k_b{{=}}{r['kb']:g}$" if r.get("kb") else "") + (f" $k_v{{=}}{r['kv']:g}$" if r.get("kv") is not None else "")
        fb = (PC / "flat" / (r["tag"] + "_fb" ) / "row.json").exists()
        note = ("по контакту не сошёлся" if not r["accepted"] else "") + ("; " if fb and not r["accepted"] else "") + ("после повтора (focus\\_min 0.01)" if fb else "")
        o.write(f"\\texttt{{{lab.split()[0]}}} {' '.join(lab.split()[1:])} & {r['rp']:g} & {f2(r['F_phys'])} & {'да' if r['accepted'] else 'нет'} & "
                f"{f2(r.get('fv_dev'), 3)} & {f2(r.get('E_fv'), 2)} & {r['time_s'] or 0:.0f} & {note} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- tube
tube = export("tube", "tube", ["law", "kv", "R", "rp", "ext"]) + export("tube9", "tube9", ["law", "kv", "R", "rp", "ext"])
base = {(r["law"], r.get("kv"), r["R"]): r["F_phys"] for r in tube if r.get("rp") is None and r["accepted"]}
with open(T / "tab_tube.tex", "w") as o:
    o.write("\\begin{tabular}{lrrrrrrl}\n\\toprule\n закон & $R$, нм & $r_p$, нм & кромка, нм & $\\Delta F$, kT & принят & $\\max|V_T/V_{\\rm nom}-1|$ & причина отказа \\\\\n\\midrule\n")
    for r in sorted((r for r in tube if r.get("rp") is not None), key=lambda r: (r["R"], r["law"], r.get("kv") or 0, r["rp"], r.get("ext", 1.5))):
        lab = f"\\texttt{{{r['law']}}}" + (f" $k_v{{=}}{r['kv']:g}$" if r.get("kv") else "")
        b = base.get((r["law"], r.get("kv"), r["R"]))
        dF = None if b is None or r["F_phys"] is None else r["F_phys"] - b
        why = str(r.get("reason") or "").replace("failed: ", "").replace("_", " ")[:48]
        o.write(f"{lab} & {r['R']:g} & {r['rp']:g} & {r.get('ext', 1.5):g} & {f2(dF) if r['accepted'] or dF is None else '(' + f2(dF) + ')'} & {'да' if r['accepted'] else 'нет'} & {f2(r.get('fv_dev'), 3)} & {why} \\\\\n")
    o.write("\\bottomrule\n\\end{tabular}\n")
print("flat", len(flat), "tube", len(tube))
