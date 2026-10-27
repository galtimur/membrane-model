"""List the worst-quality triangles of a stored state (ring/azimuth indices).

uv run python development/experiments/worst_triangles.py RUN_DIR [STATE_INDEX]
"""

import sys
from pathlib import Path

import numpy as np

from membrane.formats import read_json
from membrane.geometry import compute_fields


def main(run, index=-1):
    run = Path(run)
    t = read_json(run / "trajectory.json"); cfg = read_json(run / "config.json")
    mesh = read_json(run / "mesh.json")
    st = read_json(run / t["states"][index]["state_file"]); ini = read_json(run / "states/initial.json")
    X0 = np.array([v["X"] for v in ini["vertices"]])
    _, a = compute_fields(mesh, st, cfg["material"]["h0"], cfg["material"], X0)
    q, F, X = a["quality"], a["faces"], a["X"]
    na = cfg["mesh_resolution"]["azimuthal_intervals"]
    for b in np.argsort(q)[:10]:
        f = F[b]
        print("tri", b, "q %.3f" % q[b], "rings", f // na, "az", f % na, "alpha %.3f" % a["alpha"][b],
              "r", np.round(np.hypot(*X[f, :2].T), 3), "z", np.round(X[f, 2], 3))
    ring = F.min(axis=1) // na
    print("min quality per ring strip:", np.round([q[ring == k].min() for k in range(ring.max() + 1)], 2))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else -1)
