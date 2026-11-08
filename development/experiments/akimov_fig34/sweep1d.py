"""sweep1d.py LIPID R linear            -> data/1d/1d_LIPID_R.json
   sweep1d.py LIPID R curved [KB]      -> data/1dc/1dc_LIPID_R[_kbKB].json

linear: all 1D variants of the paper model and the linear-law meridian model at one radius:
 L_rvh    paper model (linear, two regions), Rv = r + h, conjugation n - v = 1
 L_rvr    same with Rv = r
 L_rvh_pi same as L_rvh with conjugation n - v = pi/2 (finite rotation)
 N_strict nonlinear meridian model, tail ends on the mid plane everywhere (= 3D closure)
 N_free   nonlinear meridian model, no closure at all (tail ends free)
curved: the 1D curved-tail model (axisym1d_curved.PoreCurved); KB overrides the tail-bend stiffness."""
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_model as pm
import axisym1d as A

if len(sys.argv) < 4 or sys.argv[3] not in ("linear", "curved"):
    sys.exit(__doc__)
lip, r, law = sys.argv[1], float(sys.argv[2]), sys.argv[3]
if law == "curved":
    import axisym1d_curved as C
    kb = float(sys.argv[4]) if len(sys.argv) > 4 else None
    out_dir = HERE / "data" / "1dc"
    out_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = C.PoreCurved(lip, r, kb=kb)
    try:
        x, info = p.solve_c(); res = dict(lipid=lip, r=r, kb=p.kb, **info, t=time.time() - t)
    except Exception as e:
        res = dict(lipid=lip, r=r, kb=p.kb, error=repr(e))
    name = out_dir / (f"1dc_{lip}_{r}" + (f"_kb{kb}" if kb is not None else "") + ".json")
    json.dump(res, open(name, "w"))
    print(lip, r, kb, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k in ("E", "cmax", "focus_min", "error")}, flush=True)
else:
    out_dir = HERE / "data" / "1d"
    out_dir.mkdir(parents=True, exist_ok=True)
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
    json.dump(res, open(out_dir / f"1d_{lip}_{r}.json", "w"))
    print(lip, r, {k: round(v["W"], 2) for k, v in res.items() if isinstance(v, dict)}, flush=True)
