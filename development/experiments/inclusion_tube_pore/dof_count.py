"""dof_count.py -- degrees of freedom left by the volume + contact constraints (inclusion r = 2, small mesh, dH = 0.4).

Constraint Jacobian J = d[c_vol, g_contact]/d(variables) by central differences at a perturbed point; nullity = n_vars - rank(J) is the
dimension of the tangent space of the constraint manifold (all unknowns incl. M heights w and lipid scale s).
linear: only g (the volume is built into h); prism node: c_i (V) + g; prism face: c_T (F) + g.
"""
import sys, numpy as np
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from inclusion import build
from membrane.cli import init
from membrane.formats import read_json, write_json, relative_path
from membrane import optimizer as O


def setup(law, vc, na):
    d = Path(f"/tmp/pr/dof_{law}_{vc}_{na}")
    c = build("DOPC", law, 2.0, 0.4, d, na=na, first=0.2, last=2.0)
    c["numerics"]["volume_constraint"] = vc
    c["output_directory"] = "run"; write_json(d / "config.json", c)
    run = init(d / "config.json", force=True)
    tr = read_json(run / "trajectory.json")
    cfg = read_json(relative_path(run, tr["config_file"])); mesh = read_json(relative_path(run, tr["mesh_file"]))
    ref = read_json(relative_path(run, tr["reference_file"])); st = read_json(relative_path(run, tr["states"][0]["state_file"]))
    pb = O.ReducedProblem(cfg, mesh, ref, st, O.load_midplane(run, tr, mesh))
    X = np.array([v["X"] for v in st["vertices"]]); n = np.array([v["n"] for v in st["vertices"]])
    v = pb.pack(X, n)
    v = v + 2e-3 * np.random.default_rng(2).standard_normal(len(v))
    return pb, v


def constraints(pb, v, law):
    g = pb.gaps(v)
    if law == "linear":
        return g
    c, _ = pb.volume_terms(v)
    return np.concatenate([c, g])


def count(law, vc, na):
    pb, v = setup(law, vc, na)
    f0 = constraints(pb, v, law)
    J = np.zeros((len(f0), len(v)))
    for i in range(len(v)):
        h = 1e-6
        vp, vm = v.copy(), v.copy(); vp[i] += h; vm[i] -= h
        J[:, i] = (constraints(pb, vp, law) - constraints(pb, vm, law)) / (2 * h)
    s = np.linalg.svd(J, compute_uv=False)
    rank = int(np.sum(s > 1e-7 * s[0]))
    nv = len(pb.X0)
    print(f"{law:7s} {vc:5s} na={na}: nodes V={nv} faces F={len(pb.faces)} vars={len(v)} constraints={len(f0)} rank={rank} nullity={len(v) - rank}  "
          f"(nullity/V = {(len(v) - rank) / nv:.2f})", flush=True)


if __name__ == "__main__":
    na = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    count("linear", "node", na); count("prism", "node", na); count("prism", "face", na)
