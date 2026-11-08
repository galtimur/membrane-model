"""sweep1d.py LIPID R OUTDIR : all 1D variants at one radius -> OUTDIR/1d_LIPID_R.json
 L_rvh    paper model (linear, two regions), Rv = r + h, conjugation n - v = 1
 L_rvr    same with Rv = r
 L_rvh_pi same as L_rvh with conjugation n - v = pi/2 (finite rotation)
 N_strict nonlinear meridian model, tail ends on the mid plane everywhere (= 3D closure)
 N_free   nonlinear meridian model, no closure at all (tail ends free)"""
import sys, json, time
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import paper_model as pm
import axisym1d as A
lip, r, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
B, KA, h, J0 = A.LIPIDS[lip]
res = {"lipid": lip, "r": r}
starts = [(r + 0.9 * h / 2 + 0.2, h), (r + 0.5, 0.5 * h), (r + 0.3, 0.35 * h)]
for name, Rv, c in (("L_rvh", r + h, 1.0), ("L_rvr", r, 1.0), ("L_rvh_pi", r + h, np.pi / 2)):
    t = time.time()
    P = pm.Paper(B, KA, h, J0, c=c)
    b = P.minimize(r, starts=starts, Rv=Rv)
    res[name] = dict(W=float(b.fun), R0=float(b.x[0]), Z0=float(b.x[1]), t=time.time() - t)
t = time.time()
try:
    p = A.Pore(lip, r)
    x, lam, info = p.solve(p.mask(1)); f = p.report(x)
    res["N_strict"] = dict(W=info["E"], cmax=info["cmax"], hmin=float(f["h"].min()), t=time.time() - t)
    x2, l2, i2 = p.solve(np.zeros(p.N + 1), x=x, mu0=1); f2 = p.report(x2)
    res["N_free"] = dict(W=i2["E"], hmin=float(f2["h"].min()), yz_max=float(np.abs(f2["c"]).max()), t=time.time() - t)
except Exception as e:
    res["N_error"] = repr(e)
json.dump(res, open(f"{out}/1d_{lip}_{r}.json", "w"))
print(lip, r, {k: round(v["W"], 2) for k, v in res.items() if isinstance(v, dict)}, flush=True)
