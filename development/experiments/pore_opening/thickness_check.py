"""Initial-state thickness and lumped curvature for closed/open cold starts at radius r.

Usage: python thickness_check.py R MODE(open|closed) N_FLAT,N_RIM,N_AZ
Prints h range and J_n range of the generated initial state (linear law).
"""
import sys, tempfile
from pathlib import Path
import numpy as np
from membrane import cli
from membrane.formats import read_json
from membrane.geometry import compute_fields

ROOT = Path(__file__).resolve().parents[3]
r = float(sys.argv[1]); mode = sys.argv[2]
nf, nr, na = (int(v) for v in sys.argv[3].split(","))
if mode == "open":
    c = read_json(ROOT / "examples" / "belt_ring.json")
    c["geometry"]["belt_half_height"] = 1.49
    c["geometry_init"]["seed"] = "interpolated"
    c["numerics"]["belt"]["ring"] = True
    c["numerics"]["belt"]["radius"] = r
else:
    c = read_json(ROOT / "examples" / "reference_pore.json")
    c["material"]["sigma_m"] = 0.0
c["geometry"]["pore_radius"] = r
for b in c.get("boundary_conditions", []):
    if b["type"] == "fix_cylindrical":
        b["radius"] = r
c["mesh_resolution"] = {"flat_meridional_intervals": nf, "rim_meridional_intervals": nr, "azimuthal_intervals": na}
work = Path(tempfile.mkdtemp(prefix="thk_"))
mesh, state = cli.generate_mesh(c, work)
mat = c["material"]
res, arr = compute_fields(mesh, state, mat["h0"], mat)
h = np.asarray(arr["h"]); J = np.asarray([v["J_n_lump"] for v in res["vertices"]])
X = np.asarray([v["X"] for v in state["vertices"]], float)
rho = np.hypot(X[:, 0], X[:, 1])
i = int(np.argmin(h))
print(f"{mode} r={r} mesh={nf},{nr},{na} N={len(h)}  h_min={h.min():.4f} at rho={rho[i]:.3f} z={X[i,2]:.3f}  h_max={h.max():.3f}")
print(f"   J_n: min={J.min():.3f} max={J.max():.3f} (1/r={1/r:.3f}, 2/r={2/r:.3f})  h0^2/2*J_max={mat['h0']**2/2*J.max():.3f}")
