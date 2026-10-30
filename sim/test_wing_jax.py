"""The JAX aero model (sim/wing_jax.py) against the numpy reference, on the
same state grid the C++ equivalence test uses, as built and twisted."""

import numpy as np

from sim import wing_jax, wing_model
from sim.test_wing_equiv import (AS_BUILT, broken_wing, make_grid, rounded_tip_wing,
                                 sectioned_wing, twisted_wing)


def compare(path):
    p, ref_strips = wing_model.load_as_built(path)
    w = wing_jax.wing_from_params(p)
    s = wing_jax.strips(w, p.num_strips)
    worst_f = worst_m = 0.0
    for u, v, wz, pr, q, rr, dl, dr, tl, tr in make_grid():
        F0, M0 = wing_model.forces_moments(p, ref_strips, np.array([u, v, wz]),
                                           np.array([pr, q, rr]), dl, dr, (tr, tl))
        F1, M1 = wing_jax.forces_moments(w, s, [u, v, wz], [pr, q, rr], [dl, dr], [tr, tl])
        worst_f = max(worst_f, float(np.linalg.norm(np.asarray(F1) - F0)))
        worst_m = max(worst_m, float(np.linalg.norm(np.asarray(M1) - M0)))
    return worst_f, worst_m


def test_jax_matches_numpy():
    f, m = compare(AS_BUILT)
    assert f < 1e-9 and m < 1e-10, (f, m)


def test_jax_matches_numpy_twisted(tmp_path):
    f, m = compare(twisted_wing(tmp_path))
    assert f < 1e-9 and m < 1e-10, (f, m)


def test_jax_matches_numpy_break(tmp_path):
    f, m = compare(broken_wing(tmp_path))
    assert f < 1e-9 and m < 1e-10, (f, m)


def test_jax_matches_numpy_sections(tmp_path):
    f, m = compare(sectioned_wing(tmp_path))
    assert f < 1e-9 and m < 1e-10, (f, m)


def test_jax_matches_numpy_cutoff(tmp_path):
    f, m = compare(rounded_tip_wing(tmp_path))
    assert f < 1e-9 and m < 1e-10, (f, m)
