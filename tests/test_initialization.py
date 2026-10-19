"""Checks for geometry, file round trips and the analytic wedge certificate."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from membrane.cli import init, validate_run
from membrane.constraints import certificate
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import generate_pore
from membrane.validation import validate_state, validate_topology
from membrane.validation import validate_config


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = read_json(ROOT / "examples" / "reference_pore.json")
    config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                 "rim_meridional_intervals": 12,
                                 "azimuthal_intervals": 24}
    return config


class InitializationTests(unittest.TestCase):
    def test_generated_mesh_and_fields(self):
        config = small_config()
        mesh, state = generate_pore(config)
        self.assertEqual(len(mesh["vertices"]), 504)
        self.assertEqual(len(mesh["triangles"]), 960)
        computed, arrays, q_ref = validate_state(config, mesh, state)
        self.assertGreater(float(np.min(arrays["h"])), config["numerics"]["h_min"])
        self.assertTrue(np.all(q_ref > 0))
        self.assertEqual(len(computed["triangles"]), 960)

    def test_reversed_face_rejected(self):
        mesh, _ = generate_pore(small_config())
        mesh["triangles"][0]["vertex_ids"].reverse()
        with self.assertRaisesRegex(ValidationError, "orientation"):
            validate_topology(mesh)

    def test_wedge_interior_minimum_rejected(self):
        X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        Y = X + np.array([[0., 0., 1.], [-2., 0., 1.], [0., -4., 1.]])
        with self.assertRaisesRegex(ValidationError, "min q"):
            certificate(X, Y, np.array([[0, 1, 2]]), None, 0.05, ["folded"])

    def test_stale_imported_field_rejected(self):
        config = small_config()
        mesh, state = generate_pore(config)
        computed, _, _ = validate_state(config, mesh, state)
        computed["vertices"][0]["h"] += 0.1
        with self.assertRaisesRegex(ValidationError, "Stale computed field h"):
            validate_state(config, mesh, computed)

    def test_area_strain_below_minus_one_rejected(self):
        config = small_config()
        mesh, state = generate_pore(config)
        state["vertices"][3]["alpha"] = -1.0
        with self.assertRaisesRegex(ValidationError, "alpha"):
            validate_state(config, mesh, state)

    def test_invalid_units_rejected_before_geometry(self):
        config = small_config()
        config["units"]["length"] = "angstrom"
        with self.assertRaisesRegex(ValidationError, "config.units.length"):
            validate_config(config, ROOT / "examples")

    def test_pressure_value_requires_closure_mesh_file(self):
        config = small_config()
        config["loads"]["pressure"] = {"value": 0.1, "closure_mesh_file": None}
        with self.assertRaisesRegex(ValidationError, "requires closure_mesh_file"):
            validate_config(config, ROOT / "examples")
        config["loads"]["pressure"] = {"value": 0.0, "closure_mesh_file": "closure.json"}
        with self.assertRaisesRegex(ValidationError, "requires closure_mesh_file"):
            validate_config(config, ROOT / "examples")

    def test_init_validate_and_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = small_config()
            config["output_directory"] = "run"
            write_json(root / "config.json", config)
            run = init(root / "config.json")
            self.assertIn("Valid run", validate_run(run))
            with self.assertRaisesRegex(ValidationError, "exists"):
                init(root / "config.json")
            self.assertEqual(init(root / "config.json", force=True), run)
            imported = copy.deepcopy(config)
            imported.pop("geometry_init")
            imported.pop("mesh_resolution")
            imported["initialization"] = {
                "mode": "import", "mesh_file": "run/mesh.json", "state_file": "run/states/initial.json",
                "A_flat": read_json(run / "reference.json")["A_flat"]}
            imported["output_directory"] = "imported"
            write_json(root / "import.json", imported)
            imported_run = init(root / "import.json")
            self.assertIn("Valid run", validate_run(imported_run))


if __name__ == "__main__":
    unittest.main()
