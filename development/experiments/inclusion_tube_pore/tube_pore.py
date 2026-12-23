"""Config builders for a tube with a pore in its wall (free radii: radial_slide ends, free R_t).

build(lipid, R, rp, base_run, ...) -> config dict.  The patch size m is increased until the generator accepts it.
"""
import math, os, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common.lipids import material, sigma_tube, KB
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import generate_tube

ROOT = Path(__file__).resolve().parents[3]
LEAVES = ("outer_leaflet_bottom", "outer_leaflet_top", "inner_leaflet_bottom", "inner_leaflet_top")


def build(lipid, rp, base_run, cfg_dir, law="curved", length=30.0, na=48, rim_extent=1.5, free_rt=True,
          sigma=None, R=None, thickness_numerics=None):
    """`base_run`: directory of the converged pore-free tube (same lipid, sigma, length);
    `cfg_dir`: directory where the config will be written (base_run is stored relative to it)."""
    cfg_dir = Path(cfg_dir)
    rel = "base"          # init() accepts base_run only inside the config directory: hard-link copy
    if not (cfg_dir / rel).exists():
        cfg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(base_run, cfg_dir / rel, copy_function=os.link)
    ref = read_json(ROOT / "examples" / "unified_tubepore_curved_m01.json")
    c = ref
    if sigma is None:      # the sigma_m of the base tube (its radius R_act belongs to it)
        sigma = read_json(Path(base_run) / "config.json")["material"]["sigma_m"]
    c["material"] = material(lipid, sigma)
    c["geometry"] = {"tube_length": length, "pore": {"radius": rp, "rim_extent": rim_extent}}
    c["initialization"] = {"mode": "generate_tube", "base_run": rel}
    c["numerics"].update(midplane_spacing=c["material"]["h0"], thickness_law=law, contact_rho0=100.0,
                         contact_rho=100.0, mesh_regularization_scale=1.0)
    if law == "curved":
        c["numerics"].update(tail_bend=KB, focus_min=0.1, tail_smoothing=0.0)
    elif law == "prism":
        c["numerics"].pop("tail_bend", None)
        c["numerics"].update(focus_min=0.1, tail_smoothing=0.0)
    else:
        for k in ("tail_bend", "focus_min", "tail_smoothing"):
            c["numerics"].pop(k, None)
    if thickness_numerics:
        c["numerics"].update(thickness_numerics)
    bcs = []
    for g, orient in zip(LEAVES, ("inward", "inward", "outward", "outward")):
        bcs.append({"type": "radial_slide", "group": g, "axis": [0.0, 0.0, 1.0], "center": [0.0, 0.0, 0.0]})
    for g, orient in zip(LEAVES, ("inward", "inward", "outward", "outward")):
        bcs.append({"type": "fix_director_radial", "group": g, "axis": [0.0, 0.0, 1.0],
                    "center": [0.0, 0.0, 0.0], "orientation": orient})
    bcs.append({"type": "fix_cylinder_intersection", "group": "throat", "center": [0.0, 0.0, 0.0],
                "tube_axis": [0.0, 0.0, 1.0], "pore_axis": [1.0, 0.0, 0.0], "free_tube_radius": free_rt})
    c["boundary_conditions"] = bcs
    c["tolerances"].update(force=0.03, director_torque=0.03)
    # patch sizing: cell ~ 2*pi*R_act/na, nz so that the axial step matches
    from membrane.geometry import tube_parameters
    probe = dict(c); probe["mesh_resolution"] = dict(axial_intervals=30, azimuthal_intervals=na,
                                                    rim_meridional_intervals=32, pore_patch_intervals=14)
    R_t = tube_parameters(dict(probe, initialization=c["initialization"]), cfg_dir)[0]
    hg = 2 * math.pi * R_t / na
    nz = int(round(length / hg / 2)) * 2
    for m in range(14, na - 2, 2):
        c["mesh_resolution"] = {"axial_intervals": nz, "azimuthal_intervals": na,
                                "rim_meridional_intervals": 32, "pore_patch_intervals": m}
        try:
            generate_tube(c, cfg_dir)
            return c
        except ValidationError as e:
            last = e
            if "patch" not in str(e) and "pore_patch" not in str(e):
                raise
    raise last


if __name__ == "__main__":
    lipid, rp, base_run, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    free = (sys.argv[5] != "fixed") if len(sys.argv) > 5 else True
    out.mkdir(parents=True, exist_ok=True)
    ext = float(sys.argv[6]) if len(sys.argv) > 6 else 1.5
    c = build(lipid, rp, base_run, out, free_rt=free, rim_extent=ext)
    write_json(out / "cfg.json", c)
    print(c["mesh_resolution"])
