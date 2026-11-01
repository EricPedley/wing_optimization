"""The evolution strategy's loop, on small problems (no wing model)."""

import numpy as np

from airfoil import optimize_es as es


def bowl(X):
    return np.sum((X - 0.3) ** 2, axis=1)


def stairs(X):
    """Flat steps: a gradient is zero almost everywhere."""
    return np.sum(np.floor(np.abs(X - 0.3) * 50.0), axis=1)


LO, HI = np.zeros(6), np.ones(6)
X0 = np.full(6, 0.9)


def test_it_finds_the_minimum_of_a_bowl():
    x, c = es.evolve(bowl, X0, LO, HI, generations=600)
    assert c < 1e-3 and np.all(np.abs(x - 0.3) < 0.05)


def test_it_crosses_a_staircase():
    _, c = es.evolve(stairs, X0, LO, HI, generations=600)
    assert c < 0.1 * float(stairs(X0[None])[0])


def test_it_stays_in_the_box():
    seen = []

    def spy(X):
        seen.append(X.copy())
        return np.sum(X, axis=1)
    x, _ = es.evolve(spy, X0, LO, HI, generations=50)
    X = np.vstack(seen)
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert np.all(x < 0.5)


def test_a_seed_repeats_a_run():
    a = es.evolve(bowl, X0, LO, HI, generations=100, seed=3)
    b = es.evolve(bowl, X0, LO, HI, generations=100, seed=3)
    c = es.evolve(bowl, X0, LO, HI, generations=100, seed=4)
    assert np.array_equal(a[0], b[0]) and not np.array_equal(a[0], c[0])


def test_a_nan_cost_is_never_the_best():
    def holes(X):
        c = bowl(X)
        c[X[:, 0] < 0.5] = np.nan
        return c
    x, c = es.evolve(holes, X0, LO, HI, generations=200)
    assert np.isfinite(c) and x[0] >= 0.5
