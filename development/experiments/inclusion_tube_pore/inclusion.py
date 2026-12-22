"""inclusion.py LIPID LAW R_INC DH OUT_DIR [R_OUT] -- cylindrical inclusion, H = 2*h_eq + DH (nm).

h_eq is the equilibrium monolayer thickness of the flat membrane at sigma_m (alpha_inf included, per thickness law);
at sigma_m = 0 it equals h0.  The frame ring sits at +-h_eq.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common.lipids import material, KB
from membrane.formats import read_json, write_json
from membrane.geometry import equilibrium_half_thickness
from membrane.inclusion import inclusion_boundary_conditions, write_inclusion

ROOT = Path(__file__).resolve().parents[3]


def build(lipid, law, r_inc, dh, out, R_out=25.0, na=64, sigma=0.0, J0=None, decay=1.5, **mesh_kw):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    c = read_json(ROOT / "examples" / "reference_pore.json")
    c.pop("geometry_init"); c.pop("mesh_resolution")
    mat = material(lipid, sigma); h0 = mat["h0"]
    if J0 is not None:
        mat["J0"] = J0
    c["material"] = mat
    h_eq = equilibrium_half_thickness(mat, law)
    c["geometry"] = {"pore_radius": r_inc, "outer_radius": R_out, "far_field_half_spacing": h_eq}
    c["numerics"].update(midplane_spacing=h0, thickness_law=law, contact_rho0=10.0, contact_rho=100.0,
                         mesh_regularization_scale=1.0)
    if law in ("curved", "prism"):
        c["numerics"].update(tail_bend=KB, focus_min=0.1, tail_smoothing=0.0)
    c["initialization"] = write_inclusion(out, c, 2 * h_eq + dh, na, decay=decay, **mesh_kw)
    c["boundary_conditions"] = inclusion_boundary_conditions()
    c["tolerances"].update(force=0.03, director_torque=0.03)
    write_json(out / "cfg.json", c)
    return c


if __name__ == "__main__":
    lipid, law, r_inc, dh, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    build(lipid, law, r_inc, dh, out, float(sys.argv[6]) if len(sys.argv) > 6 else 25.0,
          J0=float(sys.argv[7]) if len(sys.argv) > 7 else None)
