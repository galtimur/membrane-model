"""tube_base.py LIPID R OUT_DIR [law] -- pore-free tube base: radial_slide ends, sigma_m = B/R^2."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common.lipids import material, sigma_tube, KB
from membrane.formats import read_json, write_json

ROOT = Path(__file__).resolve().parents[3]


def build(lipid, R, law="curved", length=30.0, nz=30, na=48, sigma=None, kv=None):
    c = read_json(ROOT / "examples" / "reference_tube.json")
    c["material"] = material(lipid, sigma_tube(lipid, R) if sigma is None else sigma)
    c["geometry"] = {"tube_radius": R, "tube_length": length}
    c["mesh_resolution"] = {"axial_intervals": nz, "azimuthal_intervals": na}
    c["numerics"].update(midplane_spacing=c["material"]["h0"], thickness_law=law, contact_rho=100.0,
                         mesh_regularization_scale=1.0)
    if law == "curved":
        c["numerics"].update(tail_bend=KB, focus_min=0.1, tail_smoothing=0.0)
    if law == "prism":
        c["numerics"].update(focus_min=0.1, tail_smoothing=0.0)
        if kv:
            c["numerics"]["face_volume_stiffness"] = kv
    c["tolerances"]["force"] = 0.03
    c["tolerances"]["director_torque"] = 0.03
    return c


if __name__ == "__main__":
    lipid, R, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
    law = sys.argv[4] if len(sys.argv) > 4 else "curved"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "cfg.json", build(lipid, R, law))
