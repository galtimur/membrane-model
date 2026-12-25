"""analyse_r2.py -- post-processing of the r_inc = 2 nm states of runs_r2.py (curved vs linear).

For every run directory /tmp/itp/r2/<tag> the accepted state is re-evaluated face by face:
  splay = sum s A0_T B/2((J-J0)^2-J0^2), split into the quadratic part B/2 J^2 and the linear part -B J0 J;
  tilt  = sum s A0_T k_t/6 sum_k |tm_k|^2  (same formula as functional.py);
  stretch = sum s A0_T K_a/2 alpha^2 (sigma_m = 0);  tail_bend = sum_i W_i k_b/2 |e_i - n_i|^2 (curved).
The sum splay + tilt is checked against the stored `membrane_excess`.

Further diagnostics (both monolayers unless said otherwise):
  * radial distribution: energy of every component in rings of rho (face centroid), cumulative from the wall;
  * hydrophobic volume: real volume between each neutral surface and the mid plane z = 0 (projected prisms of
    the P1 surface) minus the lipid volume s sum A0_T h0 -- does a law create hydrophobic volume?;
  * wall: alpha, J_n, tilt, tail length |Y-X|, tail angle to the director and to the vertical, Y_rho of the
    first ring; the linear-law thickness h0 - h0 alpha + h0^2/2 J evaluated on the curved state;
  * tail order: number of rays whose tail ends Y are not radially monotonic (tails crossing).
Outputs: report_inclusion/data/r2_components.csv, r2_wall.csv, r2_cum_<tag>.dat (rho and cumulative energies).
"""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common.accept import accept, load_states, min_quality_of
from membrane.formats import read_json, relative_path
from membrane.functional import _geometry
from membrane.optimizer import ReducedProblem, load_midplane

WORK = Path("/tmp/itp/r2")
DATA = HERE / "report_inclusion" / "data"


def load(d):
    """Problem attributes and the accepted state of run directory d."""
    states, row = load_states(d)
    acc = accept(states, min_quality_of(d))
    run = d / "run"
    traj = read_json(run / "trajectory.json")
    cfg = read_json(relative_path(run, traj["config_file"]))
    mesh = read_json(relative_path(run, traj["mesh_file"]))
    ref = read_json(relative_path(run, traj["reference_file"]))
    initial = read_json(relative_path(run, traj["states"][0]["state_file"]))
    p = ReducedProblem(cfg, mesh, ref, initial, load_midplane(run, traj, mesh))
    entry = [s for s in traj["states"] if s["stage"] == acc["state"]][-1]
    st = read_json(run / entry["state_file"])
    X = np.asarray([v["X"] for v in st["vertices"]], float)
    n = np.asarray([v["n"] for v in st["vertices"]], float)
    Y = np.asarray([v["tail_end"] for v in st["vertices"]], float) if p.curved else None
    s = np.atleast_1d(np.asarray(st["lipid_scale"], float))
    return dict(cfg=cfg, p=p, X=X, n=n, Y=Y, s=s[p.component], ids=mesh["vertices"], acc=acc, entry=entry, row=row)


def evaluate(L):
    cfg, p, X, n = L["cfg"], L["p"], L["X"], L["n"]
    m = cfg["material"]
    B, kt, J0, K_a, h0 = m["B"], m["k_t"], m["J0"], m["K_a"], m["h0"]
    faces = p.faces
    A0s = L["s"] * p.A0
    z = _geometry(X, n, faces, h0, A0s)
    A, J, alpha = z["A"], z["J"], z["alpha"]
    base = A / (1 + alpha)                                   # = s A0_T
    nf = n[faces]
    tm = (nf + np.roll(nf, -1, axis=1)) / 2 - z["Ne"][z["edge"]]
    f = {"splay_q": base * B / 2 * J**2, "splay_l": base * (-B * J0 * J),
         "tilt": base * kt / 6 * np.sum(tm**2, axis=(1, 2)), "stretch": base * K_a / 2 * alpha**2}
    f["splay"] = f["splay_q"] + f["splay_l"]
    node = {}
    if p.curved:
        D = L["Y"] - X
        ell = np.linalg.norm(D, axis=1)
        e = D / ell[:, None]
        kb = cfg["numerics"].get("tail_bend", m["k_t"])
        node["tail_bend"] = p.contact_weight * kb / 2 * np.sum((e - n)**2, axis=1)
        node["ell"], node["e"] = ell, e
    else:
        ell = z["h"]
        node["ell"], node["e"] = ell, n
        L["Y"] = X + ell[:, None] * n
    return z, f, node


def hydrophobic_volume(X, faces, A0s, h0):
    """Volume between the P1 surface and z = 0 (signed projected prisms) minus the lipid volume, per monolayer."""
    x = X[faces]
    axy = 0.5 * ((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]))
    zc = x[:, :, 2].mean(axis=1)
    V = np.abs(axy) * np.abs(zc)
    top = zc > 0
    return {k: float(V[msk].sum() - (A0s[msk] * h0).sum()) for k, msk in (("top", top), ("bottom", ~top))}


def main():
    tags = sorted(p.name for p in WORK.iterdir() if (p / "row.json").exists() and (p / "run").exists())
    comp_rows, wall_rows = [], []
    for tag in tags:
        L = load(WORK / tag)
        z, f, node = evaluate(L)
        p, X = L["p"], L["X"]
        faces = p.faces
        E = L["entry"]["energy"]
        tot = {k: float(v.sum()) for k, v in f.items()}
        tb = float(node["tail_bend"].sum()) if "tail_bend" in node else 0.0
        Fp = tot["splay"] + tot["tilt"] + tot["stretch"] + tb
        vol = hydrophobic_volume(X, faces, L["s"] * p.A0, L["cfg"]["material"]["h0"])
        y = L["Y"][faces]
        axy_y = 0.5 * ((y[:, 1, 0] - y[:, 0, 0]) * (y[:, 2, 1] - y[:, 0, 1]) - (y[:, 2, 0] - y[:, 0, 0]) * (y[:, 1, 1] - y[:, 0, 1]))
        x = X[faces]
        axy_x = 0.5 * ((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1]))
        topf = x[:, :, 2].mean(axis=1) > 0
        # splay of the tail chords e (same discrete operator as J_n): what the B term would be on e
        ze = _geometry(X, node["e"], faces, L["cfg"]["material"]["h0"], L["s"] * p.A0)
        m = L["cfg"]["material"]
        splay_e = float(np.sum(z["A"] / (1 + z["alpha"]) * m["B"] / 2 * ((ze["J"] - m["J0"])**2 - m["J0"]**2)))
        dA_Y = float(np.abs(axy_y[topf]).sum() - np.abs(axy_x[topf]).sum())   # tail-end footprint minus head footprint (top)
        comp_rows.append(dict(dA_Y_top=dA_Y, splay_on_e=splay_e, tag=tag, accepted=L["acc"]["accepted"], status=L["row"].get("status"), state=L["acc"]["state"],
                              F_phys=Fp, F_stored=L["acc"]["F_phys"], excess_check=tot["splay"] + tot["tilt"] - E["membrane_excess"],
                              splay=tot["splay"], splay_q=tot["splay_q"], splay_l=tot["splay_l"], tilt=tot["tilt"],
                              stretch=tot["stretch"], tail_bend=tb, dV_top=vol["top"], dV_bottom=vol["bottom"]))
        # radial distribution (both monolayers): faces by centroid rho
        rho_f = np.hypot(*X[faces].mean(axis=1)[:, :2].T)
        order = np.argsort(rho_f)
        tb_f = np.zeros(len(faces))
        if "tail_bend" in node:
            for k in range(3):
                tb_f += node["tail_bend"][faces[:, k]] * (p.A0 / 3) / p.contact_weight[faces[:, k]]
        cols = {k: np.cumsum(f[k][order]) for k in ("splay_q", "splay_l", "tilt", "stretch")}
        cols["tail_bend"] = np.cumsum(tb_f[order])
        rr = rho_f[order]
        keep = np.r_[np.nonzero(np.diff(rr) > 1e-6)[0], len(rr) - 1]       # last face of every ring
        with open(DATA / f"r2_cum_{tag}.dat", "w") as fh:
            fh.write("rho splay_q splay_l tilt stretch tail_bend total\n")
            for i in keep:
                v = [cols[k][i] for k in ("splay_q", "splay_l", "tilt", "stretch", "tail_bend")]
                fh.write(" ".join(f"{x:.6g}" for x in [rr[i], *v, sum(v)]) + "\n")
        # wall ring (top monolayer, azimuth 0) and tail order along rays
        idx = {name: i for i, name in enumerate(L["ids"])}
        ring = sorted((float(np.hypot(*X[i, :2])), i) for v, i in idx.items() if v.startswith("t") and v.endswith("_0000"))
        i0, i1 = ring[0][1], ring[1][1]
        h0 = L["cfg"]["material"]["h0"]
        Jl, al, Je = z["Jl"], z["alpha_lump"], ze["Jl"]
        e, nn = node["e"], L["n"]
        ang = lambda a, b: float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))
        Y = L["Y"]
        rays = {}
        for v, i in idx.items():
            if v[0] in "tb" and len(v) == 10 and v[5] == "_":
                rays.setdefault((v[0], v[6:]), []).append((int(v[1:5]), i))
        crossing = 0
        for key, lst in rays.items():
            ii = [i for _, i in lst]
            ii = [ii[k] for k in np.argsort(np.hypot(*X[ii, :2].T))]
            yr = np.hypot(*Y[ii][:, :2].T)
            crossing += int(np.any(np.diff(yr) < -1e-9))
        for name, i in (("wall", i0), ("ring1", i1)):
            wall_rows.append(dict(tag=tag, node=name, rho=float(np.hypot(*X[i, :2])), z=float(X[i, 2]), alpha=float(al[i]), J=float(Jl[i]),
                                  n_rho=float(nn[i, 0]), ell=float(node["ell"][i]), h_lin=float(h0 - h0 * al[i] + h0 * h0 / 2 * Jl[i]),
                                  J_e=float(Je[i]), h_lin_e=float(h0 - h0 * al[i] + h0 * h0 / 2 * Je[i]),
                                  tail_vs_n_deg=ang(e[i], nn[i]), tail_vs_vertical_deg=ang(e[i], np.array([0, 0, -1.0])),
                                  Y_rho=float(np.hypot(*Y[i, :2])), crossing_rays=crossing))
        print(tag, {k: round(v, 3) if isinstance(v, float) else v for k, v in comp_rows[-1].items()}, flush=True)
    for name, rows in (("r2_components.csv", comp_rows), ("r2_wall.csv", wall_rows)):
        with open(DATA / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
