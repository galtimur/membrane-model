"""analyse_prism.py -- r_inc = 2 nm: law "prism" (director = tail chord) against linear and curved (k_b = 13, 1300).

For every accepted state: F components (splay quadratic/linear, tilt, stretch, tail_bend), wall ring values,
and the volume diagnostics of the P1 prisms X -> Y:
  * ratio_T = V_T / (s A0_T h0) per face (faces of both monolayers): min / max / std  -- the per-face volume is NOT
    constrained (only the nodal share is), so this shows whether the nodal constraint leaves chequerboard modes;
  * node residual max |sum_T V_T/3 - s A0 h0/3| / W  (the constraint itself);
  * tail crossing: rays whose tail ends Y are not radially ordered; min prism Jacobian r_T.
Output: data/prism_r2.csv.
"""
import csv, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from analyse_r2 import load, evaluate
from membrane.curved_tails import prism_volume, tail_jacobian

RUNS = {"linear": Path("/tmp/itp/r2"), "curved": Path("/tmp/itp/r2"), "prism": Path("/tmp/itp/prism")}


def row_of(tag, law, dh, d):
    L = load(d)
    z, f, node = evaluate(L)
    p, X, Y, n = L["p"], L["X"], L["Y"], L["n"]
    faces, m = p.faces, L["cfg"]["material"]
    h0 = m["h0"]
    tot = {k: float(v.sum()) for k, v in f.items()}
    tb = float(node["tail_bend"].sum()) if "tail_bend" in node else 0.0
    A0s = L["s"] * p.A0
    V = prism_volume(X[faces], Y[faces])[0]
    ratio = V / (A0s * h0)
    Vn, Wn = np.zeros(len(X)), p.contact_weight * L["s"][faces].mean() if False else p.contact_weight
    for k in range(3):
        np.add.at(Vn, faces[:, k], (V - A0s * h0) / 3)
    res = np.abs(Vn) / Wn
    jr = tail_jacobian(X[faces], Y[faces])[0]
    idx = {name: i for i, name in enumerate(L["ids"])}
    ring = sorted((float(np.hypot(*X[i, :2])), i) for v, i in idx.items() if v.startswith("t") and v.endswith("_0000"))
    i0 = ring[0][1]
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))
    return dict(tag=tag, law=law, dH=dh, F=L["acc"]["F_phys"], accepted=L["acc"]["accepted"],
                splay_q=tot["splay_q"], splay_l=tot["splay_l"], tilt=tot["tilt"], stretch=tot["stretch"], tail_bend=tb,
                wall_alpha=float(z["alpha_lump"][i0]), wall_J=float(z["Jl"][i0]), wall_n_rho=float(n[i0, 0]),
                wall_ell=float(node["ell"][i0]), wall_Y_rho=float(np.hypot(*Y[i0, :2])),
                wall_tail_vs_n_deg=ang(node["e"][i0], n[i0]),
                ratio_min=float(ratio.min()), ratio_max=float(ratio.max()), ratio_std=float(ratio.std()),
                node_res_max=float(res.max()), jac_min=float(jr.min()), s=float(L["s"].mean()))


def main():
    rows = []
    for dh in (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6):
        jobs = [("linear", f"linear_dh{dh}"), ("curved", f"curved_dh{dh}"), ("curved_kb1300", f"curved_dh{dh}_kb1300"),
                ("prism", f"prism_dh{dh}")]
        for law, tag in jobs:
            base = RUNS["prism" if law == "prism" else "linear"]
            d = base / tag
            if not (d / "row.json").exists():
                continue
            try:
                rows.append(row_of(tag, law, dh, d))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            except Exception as e:  # noqa
                print(tag, "error", repr(e)[:200], flush=True)
    out = HERE / "data" / "prism_r2.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
