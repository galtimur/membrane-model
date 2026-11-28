"""Checks for the cylindrical bilayer (tube) initialization and its solver
variables: two monolayer sheets, radially sliding end rings with radial
directors, one lipid-number scale per sheet and a cylindrical mid surface."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from membrane.cli import init, validate_run
from membrane.formats import ValidationError, read_json, write_json
from membrane.geometry import compute_fields, face_components, generate_tube, lipid_regions
from membrane.midplane import Midplane, generate_midplane_tube
from membrane.optimizer import ReducedProblem, solve
from membrane.validation import validate_state


ROOT = Path(__file__).resolve().parents[1]


def small_config():
    config = read_json(ROOT / "examples" / "reference_tube.json")
    config["geometry"]["tube_length"] = 8.0
    config["mesh_resolution"] = {"axial_intervals": 8, "azimuthal_intervals": 42}
    return config


class TubeTests(unittest.TestCase):
    def test_generated_tube_is_two_sheets_touching_the_mid_cylinder(self):
        config = small_config()
        mesh, state = generate_tube(config)
        computed, arrays = validate_state(config, mesh, state)
        component = face_components(arrays["faces"])
        self.assertEqual(component.max(), 1)
        self.assertEqual(sum(g["kind"] == "boundary" for g in mesh["groups"]), 4)
        # Face normals point along the director (into the bilayer).
        n_face = arrays["n"][arrays["faces"]].mean(axis=1)
        self.assertTrue(np.all(np.einsum("ij,ij->i", n_face, arrays["N"]) > 0.99))
        # Initial tail ends of both sheets lie on the mid cylinder (up to the
        # chord error of the polygonal M).
        mid = Midplane(*generate_midplane_tube(config))
        gap = mid.gap_and_gradient(arrays["Y"], np.zeros(len(mid.P0)))[0]
        self.assertLess(np.abs(gap).max(), 0.05)
        self.assertGreater(arrays["h"].min(), config["numerics"]["h_min"])

    def test_bending_energy_of_the_initial_cylinder(self):
        # Splay excess of a bilayer cylinder: 2 * B/2 * (1/R)^2 * 2 pi R L =
        # 2 pi B L / R (the J0 terms of the two sheets cancel).
        config = read_json(ROOT / "examples" / "reference_tube.json")
        problem, variables = _problem(config, perturb=False)
        energy = problem.evaluate(variables, ("contact", 1.0, 10.0))[0]
        g, B = config["geometry"], config["material"]["B"]
        expected = 2 * math.pi * B * g["tube_length"] / g["tube_radius"]
        self.assertAlmostEqual(energy["membrane_excess"] / expected, 1.0, delta=0.03)

    def test_boundary_rules_must_remove_rigid_modes_and_keep_directors_radial(self):
        config = small_config()
        mesh, state = generate_tube(config)
        sliding_only = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"] if r["type"] == "radial_slide"])
        validate_state(sliding_only, mesh, state)
        free_ring = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"]
            if not (r["type"] == "radial_slide" and r["group"] == "outer_leaflet_top")])
        with self.assertRaisesRegex(ValidationError, "requires radial_slide"):
            validate_state(free_ring, mesh, state)
        directors_only = dict(config, boundary_conditions=[
            r for r in config["boundary_conditions"] if r["type"] == "fix_director_radial"])
        with self.assertRaisesRegex(ValidationError, "requires radial_slide"):
            validate_state(directors_only, mesh, state)

    def test_reduced_gradient_matches_finite_differences(self):
        problem, variables = _problem(small_config())
        self.assertEqual(problem.ns, 2)
        self.assertEqual(problem.nr, 4 * 42)
        stage = ("contact", 0.7, 30.0)
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(21)
        for block in (slice(None), slice(problem.nx, problem.nxc), slice(-problem.ns, None)):
            direction = np.zeros_like(variables)
            direction[block] = rng.normal(size=direction[block].shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)

    def test_point_just_outside_a_convex_edge_stays_on_the_near_side(self):
        mid = Midplane(*generate_midplane_tube(small_config()))
        # Points slightly outside the polygonal cylinder, over its edges and
        # vertices, project into no adjacent face but into far-side faces.
        P = mid.P0[np.abs(mid.P0[:, 2]) < 3]
        Y = P * np.array([1.01, 1.01, 1.0])
        g = mid.gap_and_gradient(Y, np.zeros(len(mid.P0)))[0]
        self.assertLess(np.abs(g).max(), 0.2)

    def test_init_solve_and_validate_run(self):
        config = small_config()
        config["output_directory"] = "run"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "config.json"
            write_json(source, config)
            directory = init(source)
            self.assertEqual(read_json(directory / "reference.json")["A_flat"], 0.0)
            result = solve(directory, max_iterations_per_stage=3)
            state = read_json(directory / result["states"][-1]["state_file"])
            self.assertEqual(len(state["lipid_scale"]), 2)
            self.assertEqual(len(result["states"][-1]["diagnostics"]["lipid_scale"]), 2)
            self.assertIn("Valid run", validate_run(directory))


def pore_config():
    config = read_json(ROOT / "examples" / "reference_tube_pore.json")
    config["initialization"] = {"mode": "generate_tube"}
    config["geometry"].update(tube_radius=7.5, tube_length=16.0)
    config["mesh_resolution"].update(axial_intervals=16, rim_meridional_intervals=16, pore_patch_intervals=12)
    return config


class TubePoreTests(unittest.TestCase):
    def test_generated_pore_tube_is_one_sheet_with_two_lipid_regions(self):
        config = pore_config()
        mesh, state = generate_tube(config)
        _, arrays = validate_state(config, mesh, state)
        self.assertEqual(face_components(arrays["faces"]).max(), 0)
        regions = lipid_regions(mesh, arrays["faces"])
        self.assertEqual(np.bincount(regions).tolist(), [len(regions) // 2] * 2)
        self.assertGreater(arrays["quality"].min(), 0.3)
        # The throat is the intersection of the mid cylinder (R_t about z)
        # and the pore cylinder (pore.radius about x).
        index = {name: i for i, name in enumerate(mesh["vertices"])}
        throat = next(g for g in mesh["groups"] if g["id"] == "throat")["vertex_ids"]
        T = arrays["X"][[index[v] for v in throat]]
        np.testing.assert_allclose(np.hypot(T[:, 1], T[:, 2]), 1.5, atol=1e-12)
        np.testing.assert_allclose(np.hypot(T[:, 0], T[:, 1]), 7.5, atol=1e-12)

    def test_reduced_gradient_with_throat_on_the_cylinder_intersection(self):
        problem, variables = _problem(pore_config(), scale=0.002)
        self.assertEqual(problem.ns, 2)
        self.assertGreater(problem.nsd, 0)
        stage = ("contact", 0.7, 30.0)
        _, gradient, _, _, _ = problem.evaluate(variables, stage)
        rng = np.random.default_rng(8)
        start = problem.nx + problem.nc
        for block in (slice(None), slice(start, start + problem.nsd)):
            direction = np.zeros_like(variables)
            direction[block] = rng.normal(size=direction[block].shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)
        X, _, _, _ = problem.unpack(variables)
        T = X[problem.sad_ids]
        np.testing.assert_allclose(np.hypot(T[:, 1], T[:, 2]), 1.5, atol=1e-12)

    def test_free_tube_radius_gradient_and_frozen_equivalence(self):
        config = pore_config()
        for rule in config["boundary_conditions"]:
            if rule["type"] == "fix_cylinder_intersection":
                rule["free_tube_radius"] = True
        problem, variables = _problem(config, scale=0.002)
        self.assertTrue(problem.free_rt)
        self.assertEqual(problem.nrt, 1)
        stage = ("contact", 0.7, 30.0)
        _, gradient, diag, _, _ = problem.evaluate(variables, stage)
        index = problem.nx + problem.nc + problem.nsd
        self.assertAlmostEqual(variables[index], 7.5, places=2)
        self.assertEqual(diag["throat_tube_radius"], variables[index])
        eps = 1e-6
        for block in (slice(index, index + 1), slice(None)):
            direction = np.zeros_like(variables)
            direction[block] = np.random.default_rng(3).normal(size=direction[block].shape)
            direction /= np.linalg.norm(direction)
            plus = problem.evaluate(variables + eps * direction, stage)[0]["total"]
            minus = problem.evaluate(variables - eps * direction, stage)[0]["total"]
            self.assertAlmostEqual((plus - minus) / (2 * eps), np.dot(gradient, direction), places=5)
        # the throat stays on the pore cylinder for any R_t, and R_t -> r_p is rejected
        moved = variables.copy()
        moved[index] += 0.3
        X, _, _, _ = problem.unpack(moved)
        T = X[problem.sad_ids]
        np.testing.assert_allclose(np.hypot(T[:, 0], T[:, 1]), moved[index], atol=1e-12)
        np.testing.assert_allclose(np.hypot(T[:, 1], T[:, 2]), 1.5, atol=1e-12)
        moved[index] = 1.5 + 0.01
        with self.assertRaises(ValidationError):
            problem.unpack(moved)
        # frozen R_t reproduces the fixed-radius energy
        free0, vfree = _problem(config, perturb=False)
        fixed0, vfix = _problem(pore_config(), perturb=False)
        self.assertAlmostEqual(vfree[free0.nx + free0.nc + free0.nsd], 7.5, places=9)
        e_free = free0.evaluate(vfree, stage)[0]["total"]
        e_fix = fixed0.evaluate(vfix, stage)[0]["total"]
        self.assertAlmostEqual(e_free, e_fix, places=9)

    def test_base_run_radii_and_uniformity_check(self):
        base = small_config()
        base["output_directory"] = "base"
        with tempfile.TemporaryDirectory() as temp:
            write_json(Path(temp) / "base.json", base)
            directory = init(Path(temp) / "base.json")
            config = pore_config()
            config["geometry"]["tube_length"] = base["geometry"]["tube_length"]
            config["initialization"]["base_run"] = "base"
            from membrane.geometry import tube_parameters
            R_t, r_out, r_in = tube_parameters(config, Path(temp))
            self.assertAlmostEqual(R_t, base["geometry"]["tube_radius"], delta=0.05)
            self.assertGreater(r_out, R_t)
            self.assertLess(r_in, R_t)
            path = directory / "states" / "initial.json"
            state = read_json(path)
            for v in state["vertices"]:
                if v["X"][2] > 3.5 and v["id"].startswith("o"):
                    v["X"] = [c * 1.05 if k < 2 else c for k, c in enumerate(v["X"])]
            write_json(path, state)
            with self.assertRaisesRegex(ValidationError, "varies by"):
                tube_parameters(config, Path(temp))


def _problem(config, perturb=True, scale=0.01):
    mesh, state = generate_tube(config)
    state, arrays = compute_fields(mesh, state, config["material"]["h0"], config["material"])
    problem = ReducedProblem(config, mesh, {"A_flat": 0.0}, state,
                             Midplane(*generate_midplane_tube(config)))
    if not perturb:
        return problem, problem.pack(arrays["X"], arrays["n"])
    rng = np.random.default_rng(4)
    problem.contact_lambda = rng.normal(0, 0.5, len(problem.X0))
    variables = problem.pack(arrays["X"], arrays["n"], rng.normal(0, 0.05, problem.nw), [1.01, 0.99])
    variables[:problem.na] += rng.normal(0, scale, problem.na)
    return problem, variables


if __name__ == "__main__":
    unittest.main()
