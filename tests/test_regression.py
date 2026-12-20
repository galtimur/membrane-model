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
        # 73.4 kT at the reference tolerance 0.03 (73.1 kT on 20/32/96).
        # With the old, inverted J0 sign (J0 = -0.1 acting as a lysolipid)
        # it was 16.4 kT; J0 = 0 gives 45 kT.
        # 2026-12-20: splay and tilt are weighted by dA0 = dA/(1+alpha) like the stretching; the reference pore
        # then gives 72.1 kT on this mesh (about 1 kT below the dA weights), band moved accordingly.
        self.assertGreater(physical_energy(final["energy"]), 71.6)
        self.assertLess(physical_energy(final["energy"]), 73.6)
        self.assertLessEqual(diagnostics["contact_gap_max"], config["tolerances"]["contact_gap"])
        self.assertEqual(diagnostics["self_intersections"], 0)
        # Folds of the tail-end fan at the throat, measured on the M normal:
        # 192 faces on this mesh at J0 = -0.1 (0 at J0 = +0.1); not a defect
        # to drive to zero in the linear thickness law, only a bound.
        self.assertLess(diagnostics["tail_fold_count"], 400)
        self.assertLess(diagnostics["tail_fold_area"], 5.0)
        self.assertGreater(diagnostics["lipid_scale"], 1.0)
        self.assertLess(diagnostics["lipid_scale"], 1.01)
        # Regularizations stay small next to the physical energy (the mesh
        # weight is 1 in every stage; it shifts the physical energy < 0.1 kT).
        self.assertLess(abs(final["energy"]["mesh"]) + abs(final["energy"]["midplane"]), 3.0)


if __name__ == "__main__":
    unittest.main()
