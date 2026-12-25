"""flat_pore.py LIPID LAW R_P OUT_DIR [SIGMA] -- flat hydrophilic pore (generate_pore), throat pinned at r_p (fix_cylindrical)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common.lipids import material, KB
from membrane.formats import read_json, write_json

ROOT = Path(__file__).resolve().parents[3]


def build(lipid, law, rp, sigma=0.0, na=96, outer=24.0, smooth=0.0, kv=None):
    c = read_json(ROOT / "examples" / "reference_pore.json")
    c["material"] = material(lipid, sigma)
    h0 = c["material"]["h0"]
    c["geometry"].update(pore_radius=rp, outer_radius=outer, far_field_half_spacing=h0)
    c["mesh_resolution"]["azimuthal_intervals"] = na
    c["numerics"].update(midplane_spacing=h0, thickness_law=law, contact_rho=100.0, mesh_regularization_scale=1.0)
    if law == "curved":
        c["numerics"].update(tail_bend=KB, focus_min=0.1, tail_smoothing=smooth, contact_rho=1000.0)
    if law == "prism":
        c["numerics"].update(focus_min=0.1, tail_smoothing=smooth, contact_rho=1000.0)
        if kv:
            c["numerics"]["face_volume_stiffness"] = kv
    for b in c["boundary_conditions"]:
        if b["type"] == "fix_cylindrical":
            b["radius"] = rp
    c["tolerances"].update(force=0.03, director_torque=0.03)
    return c


if __name__ == "__main__":
    lipid, law, rp, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "cfg.json", build(lipid, law, rp, float(sys.argv[5]) if len(sys.argv) > 5 else 0.0))
