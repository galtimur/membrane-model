"""scan_paper_variants.py [out.csv] -- 1D horizontal model of Akimov et al., DOPC, measure dA0, full grid.

Variants: 'paper' (literal law H = h_s) and 'papercos' (tail vertical projection, H = h_s*sqrt(1-n^2)).
Each at N = 200 and N = 300 radial nodes; E(N) = E_inf + c/N^2 (observed), so
E_inf = E300 + (E300 - E200) * (1/300^2) / (1/200^2 - 1/300^2) = E300 + 0.8*(E300 - E200).
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import paper_horizontal_1d as P

R = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
DH = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]


def point(a):
    r, dh = a
    out = dict(r_inc=r, dh=dh)
    for name, cos in (("paper", False), ("papercos", True)):
        vals, ok = {}, True
        for n in (200, 300):
            res = P.HorizontalGeo(r, "dA0", cos, False, n=n).solve(dh)
            vals[n] = res["fun"]; ok = ok and res["ok"]
        out[f"F_{name}_200"], out[f"F_{name}_300"] = vals[200], vals[300]
        out[f"F_{name}"] = vals[300] + 0.8 * (vals[300] - vals[200])
        out[f"ok_{name}"] = ok
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "paper_variants_1d_DOPC.csv"
    jobs = [(r, dh) for r in R for dh in DH]
    with ProcessPoolExecutor(14) as ex:
        rows = list(ex.map(point, jobs))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", out, len(rows), "bad:", [(x["r_inc"], x["dh"]) for x in rows if not (x["ok_paper"] and x["ok_papercos"])])
