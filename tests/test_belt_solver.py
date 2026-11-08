"""Belt-wall exclusion inside the solver (numerics.belt).

An inactive wall (radius below every tail end) must not change the solution;
an active wall must add a positive, schema-valid energy term and drive the
tail ends outside the cylinder.
"""

from pathlib import Path
import tempfile
import unittest

from membrane.cli import init
from membrane.formats import read_json, write_json
from membrane.optimizer import solve


ROOT = Path(__file__).resolve().parents[1]


def _config(belt, directory):
    config = read_json(ROOT / "examples" / "reference_pore.json")
    config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                 "rim_meridional_intervals": 8,
                                 "azimuthal_intervals": 16}
    config["output_directory"] = "run"
    if belt is not None:
        config["numerics"]["belt"] = belt
    source = Path(directory) / "config.json"
    write_json(source, config)
    return source


class BeltSolverTests(unittest.TestCase):
    def test_inactive_wall_matches_no_wall(self):
        with tempfile.TemporaryDirectory() as temp:
            base = solve(init(_config(None, temp)), max_iterations_per_stage=3)
        with tempfile.TemporaryDirectory() as temp:
            walled = solve(init(_config({"radius": 0.5, "rho": 100.0}, temp)), max_iterations_per_stage=3)
        self.assertNotIn("wall", base["states"][-1].get("energy", {}))
        self.assertEqual(walled["states"][-1]["energy"]["wall"], 0.0)
        self.assertAlmostEqual(walled["states"][-1]["energy"]["total"],
                               base["states"][-1]["energy"]["total"], places=6)
        self.assertLessEqual(walled["states"][-1]["diagnostics"]["wall_gap_max"], 1e-12)

    def test_active_wall_adds_positive_energy_and_reports_gap(self):
        with tempfile.TemporaryDirectory() as temp:
            result = solve(init(_config({"radius": 4.0, "rho": 100.0}, temp)), max_iterations_per_stage=3)
        final = result["states"][-1]
        self.assertGreater(final["energy"]["wall"], 0.0)
        self.assertIn("wall_gap_max", final["diagnostics"])
        self.assertGreaterEqual(final["diagnostics"]["wall_gap_max"], 0.0)
