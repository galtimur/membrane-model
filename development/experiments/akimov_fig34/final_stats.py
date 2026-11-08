"""final_stats.py: collect all models into data/results_all.json (written by __main__ only) and print the
numbers quoted in the merged report (stdout; saved as data/final_stats.txt by the reproduction chain).
Importing this module (plots_final.py does) computes the same tables without writing anything."""
import json, glob
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
LIP = ["ref-0.1", "ref", "ref+0.1", "DOPC", "POPC", "DMPC"]
RS = [0.7, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0]
dig = json.load(open(ROOT / "replication_plan" / "digitized.json"))
def cat(a, b):  # fig3D up to its end, then fig5A J0=0
    return a + [p for p in b if p[0] > a[-1][0]]
PAP = {"ref": cat(dig["fig3D"]["reference"], dig["fig5A"]["J0=0"]), "ref-0.1": dig["fig5A"]["J0=-0.1"], "ref+0.1": dig["fig5A"]["J0=+0.1"],
       "DOPC": dig["fig4A"]["DOPC"], "POPC": dig["fig4A"]["POPC"], "DMPC": dig["fig4A"]["DMPC"]}
RMIN = {"ref": 0.65, "ref-0.1": 0.95, "ref+0.1": 0.95, "DOPC": 0.35, "POPC": 0.75, "DMPC": 0.15}
RMAXP = {l: max(p[0] for p in PAP[l]) for l in PAP}
def paper(l, r):
    p = PAP[l]
    return float(np.interp(r, [a[0] for a in p], [a[1] for a in p])) if RMIN[l] - 0.03 <= r <= RMAXP[l] + 0.06 else None
L1 = {}
for f in sorted(glob.glob(str(DATA / "1d" / "1d_*.json"))):
    d = json.load(open(f)); L1[(d["lipid"], d["r"])] = d
C1 = {}
for f in sorted(glob.glob(str(DATA / "1dc" / "1dc_*.json"))):
    if "_kb" in f: continue
    d = json.load(open(f)); C1[(d["lipid"], d["r"])] = d
rows = json.load(open(DATA / "results.json"))
D3 = {(r["law"], r["lipid"], r["r"]): (r["E"], r["status"] == "converged") for r in rows if r["tag"].startswith("scan_")}
KB = {}
for f in sorted(glob.glob(str(DATA / "1dc" / "1dc_*_kb*.json"))):
    d = json.load(open(f)); KB[(d["lipid"], d["r"], d["kb"])] = d["E"]
allr = dict(
    L_rvh={f"{l}|{r}": L1[(l, r)]["L_rvh"]["W"] for l in LIP for r in RS}, L_rvr={f"{l}|{r}": L1[(l, r)]["L_rvr"]["W"] for l in LIP for r in RS},
    L_pi={f"{l}|{r}": L1[(l, r)]["L_rvh_pi"]["W"] for l in LIP for r in RS},
    lin1d={f"{l}|{r}": L1[(l, r)]["N_strict"]["W"] for l in LIP for r in RS}, free1d={f"{l}|{r}": L1[(l, r)]["N_free"]["W"] for l in LIP for r in RS},
    cur1d={f"{l}|{r}": C1[(l, r)]["E"] for l in LIP for r in RS},
    lin3d={f"{l}|{r}": D3[("linear", l, r)] for l in LIP for r in RS if ("linear", l, r) in D3},
    cur3d={f"{l}|{r}": D3[("curved", l, r)] for l in LIP for r in RS if ("curved", l, r) in D3},
    kb={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in KB.items()})
def write_all():
    json.dump(allr, open(DATA / "results_all.json", "w"), indent=1)

if __name__ == "__main__":
    write_all()
    for law, M1 in (("linear", {k: v["N_strict"]["W"] for k, v in L1.items()}), ("curved", {k: v["E"] for k, v in C1.items()})):
        print("1D vs 3D", law)
        for l in LIP:
            dd = [M1[(l, r)] - D3[(law, l, r)][0] for r in RS if D3.get((law, l, r), (None, False))[1]]
            print("  %-8s n=%d mean %.2f rms %.2f max|d| %.2f" % (l, len(dd), np.mean(dd), np.sqrt(np.mean(np.square(dd))), max(map(abs, dd))))
    print("ratios model/paper at r=3 (and r=2, r=1.25)")
    for r in (1.25, 2.0, 3.0):
        for l in ("ref", "DOPC", "POPC", "DMPC", "ref-0.1", "ref+0.1"):
            p = paper(l, r)
            print("  r=%.2f %-8s paper %.1f  L %.1f  lin1D %.1f  cur1D %.1f   ratios lin %.2f cur %.2f" % (r, l, p, L1[(l, r)]["L_rvh"]["W"], L1[(l, r)]["N_strict"]["W"], C1[(l, r)]["E"], L1[(l, r)]["N_strict"]["W"] / p, C1[(l, r)]["E"] / p))
    print("r=4 ref: paper %.1f lin %.1f cur %.1f L %.1f" % (paper("ref", 4.0), L1[("ref", 4.0)]["N_strict"]["W"], C1[("ref", 4.0)]["E"], L1[("ref", 4.0)]["L_rvh"]["W"]))
    print("local minima of 1D curved / linear (interior points)")
    for l in LIP:
        for nm, S in (("cur", [C1[(l, r)]["E"] for r in RS]), ("lin", [L1[(l, r)]["N_strict"]["W"] for r in RS])):
            mins = [(RS[i], round(S[i], 1)) for i in range(1, len(RS) - 1) if S[i] < S[i - 1] and S[i] < S[i + 1]]
            print("  ", l, nm, mins)
    # kb matching paper
    for (l, r) in (("ref", 2.0), ("DOPC", 1.5), ("ref", 4.0)):
        ks = sorted(k[2] for k in KB if k[0] == l and k[1] == r); vs = [KB[(l, r, k)] for k in ks]
        p = paper(l, r); kb_m = np.interp(p, vs, ks) if vs[0] <= p <= vs[-1] else None
        print("  kb match", l, r, "paper %.1f" % p, "range %.1f..%.1f" % (vs[0], vs[-1]), "kb* =", kb_m)
