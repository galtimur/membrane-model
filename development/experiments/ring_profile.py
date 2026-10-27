"""Per-ring meridional profile of the final state of a run directory.

uv run python development/experiments/ring_profile.py RUN_DIR
"""

import sys
from pathlib import Path

import numpy as np

from membrane.formats import read_json
from membrane.functional import _geometry
from membrane.geometry import reference_face_areas


def profile(run):
    run = Path(run)
    traj = read_json(run / "trajectory.json")
    cfg = read_json(run / "config.json")
    mesh = read_json(run / "mesh.json")
    st = read_json(run / traj["states"][-1]["state_file"])
    init = read_json(run / traj["states"][0]["state_file"])
    na = cfg["mesh_resolution"]["azimuthal_intervals"]
    ids = {k: i for i, k in enumerate(mesh["vertices"])}
    F = np.array([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]])
    X = np.array([v["X"] for v in st["vertices"]]); n = np.array([v["n"] for v in st["vertices"]])
    X0 = np.array([v["X"] for v in init["vertices"]])
    m = cfg["material"]
    A0 = st.get("lipid_scale", 1) * reference_face_areas(X0, F, m)
    z = _geometry(X, n, F, m["h0"], A0)
    nf = n[F]  # tilt against CR edge normals, as in functional.py
    tm = (nf + np.roll(nf, -1, axis=1)) / 2 - z["Ne"][z["edge"]]
    tilt = m["k_t"] / 6 * np.sum(tm ** 2, axis=(1, 2)) * z["A"]
    nb = nf.mean(1)  # old face-normal tilt, for comparison
    var_f = np.sum((nf - nb[:, None]) ** 2, axis=(1, 2)) / 12
    tilt_f = m["k_t"] / 2 * (np.sum((nb - z["N"]) ** 2, 1) + var_f) * z["A"]
    splay = m["B"] / 2 * ((z["J"] - m["J0"]) ** 2 - m["J0"] ** 2) * z["A"]
    stretch = m["K_a"] / 2 * z["alpha"] ** 2 * A0  # per reference (lipid) area
    ring = F.min(axis=1) // na  # triangle strip between rings k and k+1
    Y = X + z["h"][:, None] * n
    r = np.hypot(X[:, 0], X[:, 1])
    print(f"{'k':>3} {'r':>6} {'z':>6} {'h':>6} {'J':>7} {'Yr':>6} {'Yz':>7} {'splay':>7} {'tilt':>7} {'tiltF':>7} {'strch':>6}")
    for k in range(len(X) // na):
        sl = slice(k * na, (k + 1) * na); sel = ring == k
        print(f"{k:3d} {r[sl].mean():6.2f} {X[sl, 2].mean():6.2f} {z['h'][sl].mean():6.3f} "
              f"{z['Jl'][sl].mean():7.3f} {np.hypot(Y[sl, 0], Y[sl, 1]).mean():6.2f} {Y[sl, 2].mean():7.3f} "
              f"{splay[sel].sum():7.2f} {tilt[sel].sum():7.2f} {tilt_f[sel].sum():7.2f} {stretch[sel].sum():6.2f}")
    print("totals: splay %.2f tilt %.2f (face-normal %.2f) stretch %.2f"
          % (splay.sum(), tilt.sum(), tilt_f.sum(), stretch.sum()))


if __name__ == "__main__":
    profile(sys.argv[1])
