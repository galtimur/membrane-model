"""Physical regression: the reference pore on a small mesh closes and its
physical energy stays where the converged scheme puts it."""

from pathlib import Path
import tempfile
import unittest

from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import physical_energy, solve


ROOT = Path(__file__).resolve().parents[1]


class RegressionTests(unittest.TestCase):
    def test_reference_pore_energy_on_small_mesh(self):
        config = read_json(ROOT / "examples" / "reference_pore.json")
        config["mesh_resolution"] = {"flat_meridional_intervals": 10,
                                     "rim_meridional_intervals": 16,
                                     "azimuthal_intervals": 48}
        config["output_directory"] = "run"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            write_json(source, config)
            result = solve(init(source), max_iterations_per_stage=100)
        final = result["states"][-1]
        diagnostics = final["diagnostics"]
        self.assertEqual(result["status"], "converged", result["stop_reason"])
        # 16.28 kT at force tolerance 0.005, 16.38 kT at the reference 0.03
        # (the mesh-converged limit is ~15.3 kT; this mesh is coarse on
        # purpose). With the face-normal tilt it was 19.1-19.4 kT.
        self.assertGreater(physical_energy(final["energy"]), 15.8)
        self.assertLess(physical_energy(final["energy"]), 17.0)
        self.assertLessEqual(diagnostics["contact_gap_max"], config["tolerances"]["contact_gap"])
        self.assertEqual(diagnostics["self_intersections"], 0)
        self.assertEqual(diagnostics["tail_fold_count"], 0)
        self.assertGreater(diagnostics["lipid_scale"], 1.0)
        self.assertLess(diagnostics["lipid_scale"], 1.01)
        # Regularizations stay negligible next to the physical energy.
        self.assertLess(abs(final["energy"]["mesh"]) + abs(final["energy"]["midplane"]), 0.5)


if __name__ == "__main__":
    unittest.main()
