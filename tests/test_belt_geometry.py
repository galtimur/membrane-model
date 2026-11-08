"""Belt pore: two-sheet mesh with edge rings on the cylinder rho = r at z = +-L,
the belt energy W_h(L, r) in the solver, and BC consistency."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from membrane.belt import belt_energy, sigma_h_kT_per_nm2
from membrane.cli import init
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import generate_pore
from membrane.optimizer import physical_energy, solve
from membrane.validation import validate_config


ROOT = Path(__file__).resolve().parents[1]


def _belt_config(L=0.5, small=True):
    config = read_json(ROOT / "examples" / "belt_pore.json")
    config["geometry"]["belt_half_height"] = L
    for rule in config["boundary_conditions"]:
        if rule["type"] == "fix_cylindrical":
            rule["axial_coordinate"] = L if rule["group"] == "belt_top" else -L
    if small:
        config["mesh_resolution"] = {"flat_meridional_intervals": 6, "rim_meridional_intervals": 10,
                                     "azimuthal_intervals": 24}
    return config


class BeltGeometryTests(unittest.TestCase):
    def test_edge_rings_lie_on_the_belt_cylinder(self):
        config = _belt_config()
        mesh, state = generate_pore(config)
        X = {v["id"]: np.asarray(v["X"]) for v in state["vertices"]}
        r, L = config["geometry"]["pore_radius"], config["geometry"]["belt_half_height"]
        for group, z in (("belt_top", L), ("belt_bottom", -L)):
            g = next(g for g in mesh["groups"] if g["id"] == group)
            for vid in g["vertex_ids"]:
                self.assertAlmostEqual(np.hypot(*X[vid][:2]), r, places=12)
                self.assertAlmostEqual(X[vid][2], z, places=12)

    def test_two_sheets_are_separate_components(self):
        config = _belt_config()
        mesh, _ = generate_pore(config)
        from membrane.geometry import lipid_regions
        ids = {name: i for i, name in enumerate(mesh["vertices"])}
        faces = np.asarray([[ids[v] for v in t["vertex_ids"]] for t in mesh["triangles"]])
        self.assertEqual(int(lipid_regions(mesh, faces).max()) + 1, 2)

    def test_director_seed_points_head_to_tail(self):
        config = _belt_config()
        mesh, state = generate_pore(config)
        for v in state["vertices"]:
            n = np.asarray(v["n"])
            self.assertAlmostEqual(np.linalg.norm(n), 1.0, places=12)
            # top sheet: tails point down (n_z < 0); bottom: up (n_z > 0)
            self.assertTrue(np.sign(n[2]) == (-1 if v["X"][2] > 0 else 1))

    def test_rejects_edge_bc_inconsistent_with_geometry(self):
        config = _belt_config()
        config["boundary_conditions"][4]["radius"] = config["geometry"]["pore_radius"] + 0.1
        with self.assertRaises(ValidationError):
            validate_config(config, ROOT / "examples")

    def test_belt_energy_is_added_and_physical(self):
        config = _belt_config(L=0.4)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "c.json"
            write_json(source, config)
            result = solve(init(source), max_iterations_per_stage=100)
        energy = result["states"][-1]["energy"]
        expected = belt_energy(0.4, config["geometry"]["pore_radius"],
                               sigma_h_kT_per_nm2(36.0, 293.0), 1.0)[0]
        self.assertAlmostEqual(energy["belt"], expected, places=6)
        self.assertAlmostEqual(physical_energy(energy),
                               energy["total"] - energy["contact"] - energy["midplane"]
                               - energy["mesh"] - energy["wall"], places=6)
        self.assertEqual(result["status"], "converged", result["stop_reason"])
