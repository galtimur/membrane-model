"""Independent directional-derivative checks of the P1 energy."""

import json
import copy
import math
from pathlib import Path
import unittest

import numpy as np

from membrane.functional import (energy_and_gradient, _geometry, mesh_regularization_reference,
                                 prism_volume, tail_jacobian)
from membrane.geometry import compute_fields, far_field_alpha, generate_pore


class FunctionalTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "reference_pore.json"
        self.config = json.loads(path.read_text(encoding="utf-8"))
        self.config["mesh_resolution"] = {"flat_meridional_intervals": 4,
                                          "rim_meridional_intervals": 8,
                                          "azimuthal_intervals": 16}
        self.mesh, state = generate_pore(self.config)
        _, arrays = compute_fields(self.mesh, state, self.config["material"]["h0"], self.config["material"])
        self.X, self.n, self.A0 = arrays["X"], arrays["n"], arrays["A0"]
        self.faces = arrays["faces"]
        self.flat = 2 * math.pi * self.config["geometry"]["outer_radius"]**2

    def test_local_energy_directional_derivative(self):
        rng = np.random.default_rng(12)
        X = self.X + 0.01 * rng.normal(size=self.X.shape)
        n = self.n + 0.01 * rng.normal(size=self.n.shape)
        dX = rng.normal(size=self.X.shape)
        dn = rng.normal(size=self.n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)

        def evaluate(t):
            return energy_and_gradient(self.config, self.mesh, X + t * dX,
                                       n + t * dn, self.A0, self.X, self.flat)

        energy, gx, gn, _ = evaluate(0)
        eps = 1e-5
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        analytic = float(np.sum(gx * dX) + np.sum(gn * dn))
        self.assertAlmostEqual(fd, analytic, delta=1e-5 * max(1, abs(fd)))

    def test_soft_boundaries_and_external_work_gradient(self):
        config, mesh = copy.deepcopy(self.config), copy.deepcopy(self.mesh)
        config["boundary_conditions"].extend([
            {"type": "position_spring", "group": "throat", "target": "initial", "stiffness": 0.3},
            {"type": "director_spring", "group": "throat", "vector": [0., 0., 1.], "stiffness": 0.2},
            {"type": "radial_spring", "group": "outer_top", "axis": [0., 0., 1.],
             "center": [0., 0., 0.], "radius": 20., "stiffness": 0.1},
        ])
        config["loads"]["nodal_forces"].append({"vertex_id": mesh["vertices"][30], "force": [0.1, -0.2, 0.3]})
        mesh["groups"].append({"id": "patch", "kind": "face_region",
                               "triangle_ids": [mesh["triangles"][5]["id"]]})
        config["loads"]["face_tractions"].append({"group": "patch", "traction": [0.2, 0.1, -0.3]})
        rng = np.random.default_rng(41)
        X = self.X + 0.01 * rng.normal(size=self.X.shape)
        n = self.n + 0.01 * rng.normal(size=self.n.shape)
        dX, dn = rng.normal(size=X.shape), rng.normal(size=n.shape)
        dX /= np.linalg.norm(dX)
        dn /= np.linalg.norm(dn)
        def evaluate(t):
            return energy_and_gradient(config, mesh, X + t * dX, n + t * dn,
                                       self.A0, self.X, self.flat)
        _, gx, gn, _ = evaluate(0)
        eps = 1e-5
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        self.assertAlmostEqual(fd, np.sum(gx * dX) + np.sum(gn * dn),
                               delta=1e-5 * max(1, abs(fd)))

    def test_local_geometry_matches_initializer(self):
        _, state = generate_pore(self.config)
        _, arrays = compute_fields(self.mesh, state, self.config["material"]["h0"], self.config["material"])
        fields = _geometry(arrays["X"], arrays["n"], arrays["faces"],
                           self.config["material"]["h0"], arrays["A0"])
        np.testing.assert_allclose(fields["J"], arrays["J"], atol=1e-12)
        np.testing.assert_allclose(fields["h"], arrays["h"], atol=1e-12)

    def _volume_terms_setup(self, seed):
        rng = np.random.default_rng(seed)
        X = self.X + 0.02 * rng.normal(size=self.X.shape)
        n = self.n + 0.05 * rng.normal(size=self.n.shape)
        weight = np.zeros(len(X))
        for k in range(3):
            np.add.at(weight, self.faces[:, k], self.A0 / 3)
        return rng, X, n, weight

    def test_exact_volume_law_gradient(self):
        rng, X, n, weight = self._volume_terms_setup(3)
        h = 1.5 + 0.1 * rng.normal(size=len(X))
        terms = dict(mu=rng.normal(size=len(X)), nu=np.abs(rng.normal(size=len(X))),
                     rho=3.0, j_min=0.6, weight=weight)
        dX, dn, dh = rng.normal(size=X.shape), rng.normal(size=n.shape), rng.normal(size=len(X))

        def evaluate(t):
            return energy_and_gradient(self.config, self.mesh, X + t * dX, n + t * dn, self.A0,
                                       self.X, self.flat, lipid_scale=1.01,
                                       thickness=dict(terms, h=h + t * dh))
        energy, gx, gn, fields = evaluate(0)
        self.assertGreater(energy["volume"], 0)
        self.assertTrue(np.any(terms["nu"] - terms["rho"] * (fields["focus"] - 0.6) > 0))
        eps = 1e-6
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        analytic = np.sum(gx * dX) + np.sum(gn * dn) + np.sum(fields["grad_h"] * dh)
        self.assertAlmostEqual(fd, analytic, delta=1e-6 * max(1, abs(fd)))

    def test_curved_tails_gradient(self):
        rng, X, n, weight = self._volume_terms_setup(5)
        Y = X + 1.5 * n / np.linalg.norm(n, axis=1)[:, None] + 0.05 * rng.normal(size=X.shape)
        terms = dict(mu=rng.normal(size=len(X)), nu=np.abs(rng.normal(size=len(self.faces))),
                     rho=5.0, j_min=0.5, k_b=10.0, weight=weight, smooth=0.7,
                     cot=mesh_regularization_reference(self.faces, self.X)[0])
        dX, dn, dY = (rng.normal(size=a.shape) for a in (X, n, Y))
        ds = 0.3

        def evaluate(t):
            return energy_and_gradient(self.config, self.mesh, X + t * dX, n + t * dn, self.A0,
                                       self.X, self.flat, lipid_scale=1.003 * np.exp(t * ds),
                                       tails=dict(terms, Y=Y + t * dY))
        energy, gx, gn, fields = evaluate(0)
        self.assertGreater(energy["tail_bend"], 0)
        self.assertGreater(energy["tail_smooth"], 0)
        eps = 1e-6
        fd = (evaluate(eps)[0]["total"] - evaluate(-eps)[0]["total"]) / (2 * eps)
        analytic = (np.sum(gx * dX) + np.sum(gn * dn) + np.sum(fields["grad_Y"] * dY)
                    + fields["dF_dlog_s"] * ds)
        self.assertAlmostEqual(fd, analytic, delta=1e-6 * max(1, abs(fd)))

    def test_saddle_invariant_and_prism_volume_on_a_sphere(self):
        # Radial director on a sphere of radius R pointing inwards (tails
        # converge, J_n = 2/R): K = 1/R^2, and the straight-tail column volume
        # per area h - h^2 J/2 + h^3 K/3 equals the spherical shell volume.
        R, h = 5.0, 1.5
        u, v = np.meshgrid(np.linspace(0.6, 1.0, 9), np.linspace(0, 0.5, 9), indexing="ij")
        X = R * np.stack((np.sin(u) * np.cos(v), np.sin(u) * np.sin(v), np.cos(u)), axis=-1).reshape(-1, 3)
        idx = np.arange(81).reshape(9, 9)
        faces = np.concatenate([np.stack((idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]), -1).reshape(-1, 3),
                                np.stack((idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]), -1).reshape(-1, 3)])
        n = -X / R
        # Orient the faces like the solver's meshes (C along the tails).
        C = np.cross(X[faces[:, 1]] - X[faces[:, 0]], X[faces[:, 2]] - X[faces[:, 0]])
        faces = np.where((np.einsum("ij,ij->i", C, n[faces[:, 0]]) < 0)[:, None], faces[:, ::-1], faces)
        z = _geometry(X, n, faces, h, np.full(len(faces), 1.0), saddle=True)
        np.testing.assert_allclose(z["J"], 2 / R, rtol=1e-3)
        np.testing.assert_allclose(z["K"], 1 / R**2, rtol=2e-3)
        V = prism_volume(X[faces], (X + h * n)[faces])[0]
        law = h - h * h * (2 / R) / 2 + h**3 / R**2 / 3
        self.assertAlmostEqual(V.sum() / z["A"].sum(), law, delta=2e-3 * law)
        r = tail_jacobian(X[faces], (X + h * n)[faces])[0]
        np.testing.assert_allclose(r, (1 - h / R)**2, rtol=1e-2)

    def test_rigid_translation_has_zero_internal_gradient(self):
        _, gx, _, _ = energy_and_gradient(self.config, self.mesh, self.X, self.n,
                                          self.A0, self.X, self.flat)
        self.assertLess(np.linalg.norm(gx.sum(axis=0)), 1e-9)

    def test_rigid_rotation_preserves_energy(self):
        theta = 0.37
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        original = energy_and_gradient(self.config, self.mesh, self.X, self.n, self.A0,
                                       self.X, self.flat, mesh_weight=1)[0]["total"]
        rotated = energy_and_gradient(self.config, self.mesh, self.X @ R.T,
                                      self.n @ R.T, self.A0, self.X @ R.T, self.flat,
                                      mesh_weight=1)[0]["total"]
        self.assertAlmostEqual(original, rotated, places=9)

    def test_planar_splay_with_nonzero_curl(self):
        mesh = {"vertices": ["a", "b", "c", "d"],
                "triangles": [{"id": "t1", "vertex_ids": ["a", "b", "c"]},
                              {"id": "t2", "vertex_ids": ["a", "c", "d"]}]}
        X = np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        splay, beta, strain = 0.02, 0.07, 0.01
        parallel = np.column_stack((splay * X[:, 0] - beta * X[:, 1],
                                    beta * X[:, 0] + splay * X[:, 1]))
        n = np.column_stack((parallel, np.sqrt(1 - np.sum(parallel**2, axis=1))))
        state = {"vertices": [{"id": name, "X": X[i].tolist(), "n": n[i].tolist()}
                              for i, name in enumerate(mesh["vertices"])]}
        material = {"K_a": 1.0, "sigma_m": 0.0}
        h0 = 1.5
        scale = 1 / math.sqrt(1 + strain)
        X0 = X.copy()
        X0[:, :2] *= scale
        _, fields = compute_fields(mesh, state, h0, material, X0)
        np.testing.assert_allclose(fields["J"], -2 * splay, atol=1e-12)
        np.testing.assert_allclose(fields["alpha"], strain, atol=1e-12)
        np.testing.assert_allclose(fields["h"], h0 - h0 * strain - h0**2 * splay, atol=1e-12)
        self.assertNotEqual(beta, 0)  # curl of the in-plane director is 2*beta

    def test_spontaneous_curvature_sign(self):
        # Head-to-tail director converging like the tails of a micelle
        # (J_n = -div n = 2*splay > 0): a lysolipid (J0 > 0) prefers it, DOPC
        # (J0 < 0) pays for it, splay density B/2*((J_n - J0)^2 - J0^2).
        mesh = {"vertices": ["a", "b", "c"],
                "triangles": [{"id": "t1", "vertex_ids": ["a", "b", "c"]}],
                "groups": []}
        X = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        splay = 0.05
        parallel = -splay * X[:, :2]
        n = np.column_stack((parallel, np.sqrt(1 - np.sum(parallel**2, axis=1))))
        energies = {}
        for J0 in (-0.1, 0.1):
            material = {"B": 10.0, "k_t": 0.0, "K_a": 1.0, "J0": J0, "h0": 1.0, "sigma_m": 0.0}
            config = {"material": material, "boundary_conditions": [],
                      "loads": {"nodal_forces": [], "face_tractions": []}}
            energy, _, _, fields = energy_and_gradient(config, mesh, X, n, np.array([0.5]), X, A_flat=0.0)
            np.testing.assert_allclose(fields["J"], 2 * splay, atol=1e-12)
            energies[J0] = energy["membrane_excess"]
        self.assertAlmostEqual(energies[-0.1] - energies[0.1], 10.0 * 0.5 * 2 * 0.1 * 2 * splay, places=12)

    def test_doubled_triangle_area_matches_closed_form_stretch_energy(self):
        mesh = {"vertices": ["a", "b", "c"],
                "triangles": [{"id": "t1", "vertex_ids": ["a", "b", "c"]}],
                "groups": []}
        X0 = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        X = np.array([[0., 0, 0], [math.sqrt(2), 0, 0], [0, math.sqrt(2), 0]])
        n = np.tile([0., 0, 1], (3, 1))
        material = {"B": 0.0, "k_t": 0.0, "K_a": 20.0, "J0": 0.0, "h0": 1.0, "sigma_m": 0.0}
        config = {"material": material, "boundary_conditions": [],
                 "loads": {"nodal_forces": [], "face_tractions": []}}
        from membrane.geometry import reference_face_areas
        A0 = reference_face_areas(X0, np.array([[0, 1, 2]]), material)
        self.assertAlmostEqual(A0[0], 0.5, places=12)
        energy, _, _, fields = energy_and_gradient(config, mesh, X, n, A0, X0, A_flat=0.0)
        np.testing.assert_allclose(fields["alpha"], [1.0], atol=1e-12)
        # The stretch density K_a/2*alpha^2 is integrated against the
        # reference (lipid) area A0_T, not the current area A_T = 2*A0_T.
        self.assertAlmostEqual(energy["stretch"], material["K_a"] / 2 * 1.0**2 * A0[0], places=12)

    def test_uniform_far_field_strain_is_stationary(self):
        material = self.config["material"]
        alpha_inf = far_field_alpha(material)
        K_a, sigma = material["K_a"], material["sigma_m"]
        self.assertAlmostEqual(K_a * alpha_inf * (1 + alpha_inf / 2), sigma, places=14)
        energy, _, _, fields = energy_and_gradient(
            self.config, self.mesh, self.X, self.n, self.A0, self.X, self.flat)
        np.testing.assert_allclose(fields["alpha"], alpha_inf, atol=1e-10)
        # Uniform alpha_inf: sigma on lipid number plus K_a on area per lipid
        # act as the far-field tension omega on the excess area.
        omega = (K_a / 2 * alpha_inf**2 + sigma) / (1 + alpha_inf)
        area = float(np.sum(fields["A"]))
        self.assertAlmostEqual(energy["stretch"] + energy["tension"],
                               omega * (area - self.flat), places=9)


def _strip_mesh(rows, cols):
    """Structured triangulation of a (rows+1) x (cols+1) node grid with
    alternating diagonals; returns (mesh, faces)."""
    w, faces = cols + 1, []
    for j in range(rows):
        for i in range(cols):
            a, b, c, d = j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i
            faces += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
    names = [f"v{i}" for i in range((rows + 1) * w)]
    mesh = {"vertices": names, "groups": [],
            "triangles": [{"id": f"t{k}", "vertex_ids": [names[i] for i in f]}
                          for k, f in enumerate(faces)]}
    return mesh, np.asarray(faces)


def _tilt_only(mesh, X, n, faces):
    material = {"B": 0.0, "k_t": 1.0, "K_a": 1.0, "J0": 0.0, "h0": 1.0, "sigma_m": 0.0}
    config = {"material": material, "boundary_conditions": [],
              "loads": {"nodal_forces": [], "face_tractions": []}}
    x = X[faces]
    A = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
    energy, _, gn, _ = energy_and_gradient(config, mesh, X, n, A, X, 0.0)
    return energy["membrane_excess"], gn


class TiltDiscretizationTests(unittest.TestCase):
    def test_tilt_bias_vanishes_faster_than_l2_on_cylinder(self):
        # Director equal to the exact normal at the nodes of a cylinder
        # patch: the continuum tilt is zero. A constant face normal leaves
        # an O(l^2) energy density; edge normals leave O(l^3) (from the
        # one-sided open-boundary edges).
        R, densities = 2.0, []
        for m in (4, 8, 16):
            theta = np.linspace(-0.25, 0.25, m + 1)
            X = np.array([[R * np.cos(t), R * np.sin(t), z]
                          for z in np.linspace(0, 2, 2 * m + 1) for t in theta])
            n = X * [1, 1, 0] / R
            mesh, faces = _strip_mesh(2 * m, m)
            densities.append(_tilt_only(mesh, X, n, faces)[0])
        self.assertGreater(densities[0] / densities[1], 7)
        self.assertGreater(densities[1] / densities[2], 7)

    def test_crease_is_not_free(self):
        # A flat strip folded by 2*theta along a node line. Nodal normals
        # would let n_i = N_i make the tilt vanish; with edge normals the
        # minimum over all nodal directors (tilt is quadratic in n) stays
        # ~ k_t theta^2 l per unit crease length.
        m, theta = 4, 0.2
        xs, ys = np.linspace(-1, 1, 2 * m + 1), np.linspace(0, 1, m + 1)
        X = np.array([[x * np.cos(theta), y, abs(x) * np.sin(theta)] for y in ys for x in xs])
        mesh, faces = _strip_mesh(m, 2 * m)
        n0 = np.zeros_like(X)
        _, b = _tilt_only(mesh, X, n0, faces)
        H = np.empty((n0.size, n0.size))
        for k in range(n0.size):
            e = np.zeros(n0.size)
            e[k] = 1
            H[:, k] = (_tilt_only(mesh, X, e.reshape(X.shape), faces)[1] - b).ravel()
        n_opt = np.linalg.lstsq(H, -b.ravel(), rcond=None)[0].reshape(X.shape)
        minimum = _tilt_only(mesh, X, n_opt, faces)[0]
        self.assertGreater(minimum, 0.05 * theta**2 / m)
