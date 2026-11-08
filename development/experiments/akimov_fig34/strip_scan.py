"""strip_scan.py LIPID LAW : straight-edge gamma (pN). Several starts (direct; J0-continuation with 3 and 6 steps);
keeps converged states with h_min > 0.9 nm; prints all candidates as one JSON line (best = lowest energy)."""
import sys, json
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import strip1d as S
lip, law = sys.argv[1], sys.argv[2]
cur = law == "curved"
cands = []
def ok(r): return r["gn"] < 1e-5 and r["hmin"] > 0.9 and r["cmax"] < 1e-4
try:
    p = S.Strip(lip, L=14.0, curved=cur, legacy=cur); r = p.solve(); cands.append(("direct", r))
except Exception as e:
    cands.append(("direct", None))
for steps in (3, 6):
    try:
        r, _, path = S.solve_continuation(lip, L=14.0, steps=steps, curved=cur, legacy=cur); cands.append((f"cont{steps}", r))
    except Exception as e:
        cands.append((f"cont{steps}", None))
rows = [dict(start=k, gamma_pN=v["gamma_pN"], hmin=v["hmin"], gn=v["gn"], cmax=v["cmax"], healthy=ok(v)) for k, v in cands if v is not None]
good = [r for r in rows if r["healthy"]]
best = min(good, key=lambda r: r["gamma_pN"]) if good else None
print(json.dumps(dict(lipid=lip, law=law, best=best, all=rows)), flush=True)
