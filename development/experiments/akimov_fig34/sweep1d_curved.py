"""sweep1d_curved.py LIPID R OUTDIR [KB]: 1D curved-tail model at one radius -> OUTDIR/1dc_LIPID_R[_kbKB].json"""
import sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import axisym1d_curved as C
lip, r, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
kb = float(sys.argv[4]) if len(sys.argv) > 4 else None
t = time.time()
p = C.PoreCurved(lip, r, kb=kb)
try:
    x, info = p.solve_c(); res = dict(lipid=lip, r=r, kb=p.kb, **info, t=time.time() - t)
except Exception as e:
    res = dict(lipid=lip, r=r, kb=p.kb, error=repr(e))
name = f"{out}/1dc_{lip}_{r}" + (f"_kb{kb}" if kb is not None else "") + ".json"
json.dump(res, open(name, "w")); print(lip, r, kb, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k in ("E", "cmax", "focus_min", "error")}, flush=True)
