"""Hydrophobic volume the lipids actually occupy vs their nominal volume.

uv run python development/experiments/lipid_volume.py RUN_DIR [state_index]

Per neutral triangle the lipid prism is P(u, v, t) = X(u, v) + t (Y - X)(u, v),
t in [0, 1], with P1 X and P1 tail ends Y. Its exact volume is
  V = int_0^1 dt [(1-t) eX1 + t eY1] x [(1-t) eX2 + t eY2] . d_c / 2,
d_c = mean(Y - X) (the integrand is linear in u, v; quadratic in t, so
two-point Gauss in t is exact). The nominal lipid volume is s A0_T h0.
A ratio below 1 means the linear thickness law packs the lipids into less
volume than they have (tails overlap); a tail-end Jacobian below 0 means
the tails of one triangle cross before reaching M.
"""

import sys
from pathlib import Path

import numpy as np

from membrane.formats import read_json
from membrane.geometry import face_lipid_scale, lipid_regions, reference_face_areas

GAUSS = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))


def prism_volume(x, y):
    d = (y - x).mean(axis=1)
    V = 0.0
    for t in GAUSS:
        p = (1 - t) * x + t * y
        c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        V = V + 0.25 * np.einsum("ij,ij->i", c, d)
    return V


def tail_end_jacobian(x, y):
    """Signed area of the tail-end triangle over the neutral one."""
    c = np.cross(y[:, 1] - y[:, 0], y[:, 2] - y[:, 0])
    c0 = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return np.einsum("ij,ij->i", c, c0) / np.einsum("ij,ij->i", c0, c0)


def main(run, index=-1):
    run = Path(run)
    traj = read_json(run / "trajectory.json")
    cfg = read_json(run / "config.json")
    mesh = read_json(run / "mesh.json")
    st = read_json(run / traj["states"][index]["state_file"])
    init = read_json(run / traj["states"][0]["state_file"])
    m = cfg["material"]
    ids = {k: i for i, k in enumerate(mesh["vertices"])}
    F = np.array([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]])
    X = np.array([v["X"] for v in st["vertices"]])
    Y = np.array([v["Y"] for v in st["vertices"]])
    X0 = np.array([v["X"] for v in init["vertices"]])
    s = face_lipid_scale(st.get("lipid_scale", 1.0), lipid_regions(mesh, F))
    x, y = X[F], Y[F]
    V = prism_volume(x, y)
    Vnom = s * reference_face_areas(X0, F, m) * m["h0"]
    jac = tail_end_jacobian(x, y)
    print(f"state {traj['states'][index]['state_id']}: V = {V.sum():.2f}, nominal {Vnom.sum():.2f}, "
          f"deficit {Vnom.sum() - V.sum():.2f} nm^3; tail-end Jacobian < 0 on {np.sum(jac < 0)} faces")
    print("V/V_nom quantiles 0/1/5/50%:", np.quantile(V / Vnom, [0, 0.01, 0.05, 0.5]).round(3))
    rp = cfg["geometry"].get("pore_radius")
    if rp is not None:  # flat pore: bins by distance from the pore axis
        r = np.hypot(*x.mean(axis=1)[:, :2].T)
        edges = [0, rp + 0.5, rp + 1, rp + 1.5, rp + 2, rp + 3, rp + 4, rp + 6, np.inf]
        print(f"{'r bin':>13} {'V':>9} {'V_nom':>9} {'ratio':>6} {'min':>6}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (r >= lo) & (r < hi)
            if sel.any():
                print(f"{lo:6.2f}-{hi:6.2f} {V[sel].sum():9.2f} {Vnom[sel].sum():9.2f} "
                      f"{V[sel].sum() / Vnom[sel].sum():6.3f} {np.min(V[sel] / Vnom[sel]):6.3f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else -1)
