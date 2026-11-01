"""The one-variable search, on a cost it can be checked against."""

import numpy as np

from airfoil import optimize_coord as oc


def test_descend_slides_along_a_wall():
    """Minimum at (0.2, 0.7) behind a stiff wall x + y <= 1: a variable at a
    time gets to the wall and along what it allows, and stays inside it."""
    lo, hi = np.zeros(3), np.array([1.0, 1.0, 0.0])

    def cost(X):
        X = np.asarray(X)
        return ((X[:, 0] - 0.2) ** 2 + (X[:, 1] - 0.7) ** 2
                + 2.5e4 * np.maximum(0.0, X[:, 0] + X[:, 1] - 1.0) ** 2)
    x, c = oc.descend(cost, [0.9, 0.05, 0.0], lo, hi, sweeps=30, log=lambda s: None)
    assert np.allclose(x[:2], [0.2, 0.7], atol=0.01)
    assert x[0] + x[1] <= 1.0 + 1e-3
    assert x[2] == 0.0               # a fixed variable stays
    assert c < 1e-3


def test_descend_keeps_a_held_variable():
    lo, hi = np.zeros(2), np.ones(2)
    cost = lambda X: np.sum((np.asarray(X) - 0.3) ** 2, axis=1)
    x, _ = oc.descend(cost, [0.8, 0.8], lo, hi, log=lambda s: None, hold=[1])
    assert abs(x[0] - 0.3) < 0.01 and x[1] == 0.8


def test_descend_ignores_nonfinite_points():
    lo, hi = np.zeros(1), np.ones(1)

    def cost(X):
        v = (np.asarray(X)[:, 0] - 0.3) ** 2
        return np.where(np.asarray(X)[:, 0] > 0.6, np.nan, v)
    x, _ = oc.descend(cost, [0.5], lo, hi, log=lambda s: None)
    assert abs(x[0] - 0.3) < 0.01
