"""Gradient of the belt energy with respect to the edge-ring positions (finite differences)."""

import numpy as np

from membrane.belt import belt_position_energy


def _rings(seed=2):
    rng = np.random.default_rng(seed)
    n_t, n_b = 24, 20
    th_t = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    th_b = np.linspace(0, 2 * np.pi, n_b, endpoint=False) + 0.3
    top = np.column_stack((1.5 * np.cos(th_t), 1.5 * np.sin(th_t), 0.6 + 0.02 * rng.normal(size=n_t)))
    bot = np.column_stack((1.5 * np.cos(th_b), 1.5 * np.sin(th_b), -0.4 + 0.02 * rng.normal(size=n_b)))
    X = np.vstack((top, bot))
    return X, np.arange(n_t), np.arange(n_t, n_t + n_b)


def test_gradient_matches_finite_differences():
    X, top, bot = _rings()
    W, grad, info = belt_position_energy(X, top, bot, 8.9, 1.0)
    assert info["L_eff"] > 0 and info["rbar"] > 0
    eps = 1e-6
    fd = np.zeros_like(X)
    for i in range(X.shape[0]):
        for k in range(3):
            Xp, Xm = X.copy(), X.copy()
            Xp[i, k] += eps
            Xm[i, k] -= eps
            fd[i, k] = (belt_position_energy(Xp, top, bot, 8.9, 1.0)[0]
                        - belt_position_energy(Xm, top, bot, 8.9, 1.0)[0]) / (2 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-7)


def test_energy_matches_belt_energy_at_reduced_coordinates():
    from membrane.belt import belt_energy
    X, top, bot = _rings()
    W, _, info = belt_position_energy(X, top, bot, 8.9, 1.0)
    assert np.isclose(W, belt_energy(info["L_eff"], info["rbar"], 8.9, 1.0)[0])


def test_symmetric_rings_do_not_assume_symmetry():
    X, top, bot = _rings()
    X[bot, 2] = -0.9  # asymmetric heights: L_eff must follow the actual means
    _, _, info = belt_position_energy(X, top, bot, 8.9, 1.0)
    assert np.isclose(info["L_eff"], 0.5 * (X[top, 2].mean() + 0.9))
