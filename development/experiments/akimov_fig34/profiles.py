"""profiles.py : nodal deformation and energy-density profiles along the full neutral surface,
from one far-field end (s = -S) through the edge (s = 0) to the other far-field end (s = +S).

  geom 'strip' : straight edge (1D cross-section, per unit edge length)
  geom 'axi'   : axisymmetric pore (meridian, polar coordinates as in the paper)
Usage: profiles.py GEOM LIPID LAW [R]  -> data/profiles/prof_GEOM_LIPID_LAW[_rR].npz
Nodal values: J (lumped curvature), alpha (lumped area strain), h (thickness), chi (director angle),
w = energy per unit lumped neutral area, both monolayers (mirror factor 2), tail-bend included for curved.
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strip1d as S
import axisym1d as A
import axisym1d_curved as C


def _nodal(e_elem, dA, N):
    """lump element quantity to nodes: element values shared 1/2 to each end; returns sum (not averaged)."""
    out = np.zeros(N + 1)
    np.add.at(out, np.arange(N), 0.5 * e_elem)
    np.add.at(out, np.arange(1, N + 1), 0.5 * e_elem)
    return out


def _lumped_area(dA, N):
    out = np.zeros(N + 1)
    np.add.at(out, np.arange(N), 0.5 * dA)
    np.add.at(out, np.arange(1, N + 1), 0.5 * dA)
    return out


def profile(geom, lipid, law, r=None, L=14.0):
    """returns dict of arrays on the full profile (length 2N+1), s = -S..S."""
    if geom == "strip":
        cur = (law == "curved")
        cands = []
        p0 = S.Strip(lipid, L=L, curved=cur, legacy=cur)
        cands.append((p0, p0.solve()))
        for steps in (3, 6):
            r_, p_, _ = S.solve_continuation(lipid, L=L, steps=steps, curved=cur, legacy=cur)
            cands.append((p_, r_))
        good = [(pp, rr) for pp, rr in cands if rr["gn"] < 1e-5 and rr["hmin"] > 0.9 and rr["cmax"] < 1e-4]
        p, res = min(good, key=lambda pr: pr[1]["gamma_pN"])
        x = res["x"]
        if law == "curved":
            g = p.fields_c(np.asarray(x)); f = g["f"]; bend = np.array(g["bend"])
            ex = np.array(f["splay"]) + np.array(f["tilt"]) + np.array(f["stretch"])
        else:
            f = p.fields(np.asarray(x)[:3 * (p.N - 1) + 1]); bend = np.zeros(p.N + 1)
            ex = np.array(f["splay"]) + np.array(f["tilt"]) + np.array(f["stretch"])
        xs = np.array(f["x"]); zs = np.array(f["z"]); chi = np.array(f["chi"])
        ell = np.array(f["ell"]); dA = ell
        alpha_e = np.array(f["alpha"]); J_e = np.array(f["J"])
        h = np.array(f["h"]); N = p.N
    else:
        if law == "curved":
            p = C.PoreCurved(lipid, r); x, info = p.solve_c()
            g = p.fields_c(np.asarray(x)); f = g["f"]; bend = np.array(g["bend"])
        else:
            p = A.Pore(lipid, r); x, lam, info = p.solve(p.mask(1))
            f = p.fields(np.asarray(x)); bend = np.zeros(p.N + 1)
        ex = np.array(f["splay"]) + np.array(f["tilt"]) + np.array(f["stretch"])
        xs = np.array(f["rho"]); zs = np.array(f["z"]); chi = np.array(f["chi"])
        ell = np.array(f["ell"]); dA = np.array(f["dA"])
        alpha_e = np.array(f["alpha"]); J_e = np.array(f["J"]); h = np.array(f["h"]); N = p.N
    # nodal lumping
    Wn = _lumped_area(dA, N)
    En = 2.0 * (_nodal(ex, dA, N) + bend)               # both monolayers
    w = En / Wn
    aw = _lumped_area(dA, N)
    alpha_n = _nodal(alpha_e * dA, dA, N) / aw
    J_n = _nodal(J_e * dA, dA, N) / aw
    # arc length from the equator
    seg = np.concatenate([[0.0], np.cumsum(ell)])  # arc length from the edge (node 0) along the top sheet
    s_full = np.concatenate([-seg[::-1], seg[1:]])  # far field (-S) .. edge (0) .. far field (+S)
    def full(v):  # top sheet reversed, mirror sheet (same values)
        return np.concatenate([v[::-1], v[1:]])
    out = dict(s=s_full, x=full(xs), z=full(zs), chi=full(chi), h=full(h), J=full(J_n), alpha=full(alpha_n),
               w=full(w), E_total=float(2 * (np.sum(ex) + np.sum(bend))), gamma_or_E=float(2 * (np.sum(ex) + np.sum(bend))),
               hmin=float(np.min(h)), N=N)
    return out


if __name__ == "__main__":
    geom, lip, law = sys.argv[1], sys.argv[2], sys.argv[3]
    r = float(sys.argv[4]) if len(sys.argv) > 4 else None
    out = profile(geom, lip, law, r)
    outdir = Path(__file__).resolve().parent / "data" / "profiles"; outdir.mkdir(parents=True, exist_ok=True)
    np.savez(outdir / f"prof_{geom}_{lip}_{law}{'' if r is None else '_r'+str(r)}.npz", **{k: v for k, v in out.items() if np.ndim(v)})
    print(geom, lip, law, r, "E=%.3f" % out["E_total"], "hmin=%.3f" % out["hmin"], flush=True)
