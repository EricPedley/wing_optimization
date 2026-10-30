"""Checks the delay-aware rate-loop design math in delay_pid.py.

Uses a representative 4S 3" plant (K ~ 1850 rad/s^2 per throttle unit,
tau 34 ms, 2 ms delay -- the values fit_delay identifies on pr0p's
vtx-slayer-one-4 in SimITL) so no simulator is needed.

Run with: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest multirotor/test_delay_pid.py -q
"""

import numpy as np
import pytest

from multirotor import delay_pid as dp

K, TAU, L = 1850.0, 0.034, 0.002


def char_fn(s, gains):
    kp, ki, kd = gains
    A, Fd = dp.loop_parts(s, K, TAU, L)
    return 1.0 + (kp + ki / s + kd * s * Fd) * A


@pytest.mark.parametrize("f_hz,zeta,alpha", [(8, 0.7, 1.5), (11, 0.5, 1.0), (6, 0.9, 2.0)])
def test_place_makes_targets_exact_roots(f_hz, zeta, alpha):
    wn = 2 * np.pi * f_hz
    g = dp.place(K, TAU, L, wn, zeta, alpha)
    s1 = wn * (-zeta + 1j * np.sqrt(1 - zeta ** 2))
    assert abs(char_fn(s1, g)) < 1e-9
    assert abs(char_fn(np.conj(s1), g)) < 1e-9
    assert abs(char_fn(-alpha * wn, g)) < 1e-9


def test_pade_roots_contain_placed_roots():
    wn = 2 * np.pi * 8
    g = dp.place(K, TAU, L, wn, 0.7, 1.5)
    r = dp.closed_loop_roots(K, TAU, L, *g)
    s1 = wn * (-0.7 + 1j * np.sqrt(1 - 0.49))
    assert np.min(np.abs(r - s1)) < 0.02 * wn


def test_ms_matches_classical_margin_bound():
    """Ms bounds the gain margin: GM >= Ms/(Ms-1)."""
    g = dp._bf_to_gains(45, 80, 30)
    ms = dp.peak_sensitivity(K, TAU, L, *g)
    w = np.logspace(0, 4.5, 20000)
    s = 1j * w
    A, Fd = dp.loop_parts(s, K, TAU, L)
    Lo = (g[0] + g[1] / s + g[2] * s * Fd) * A
    phase = np.unwrap(np.angle(Lo))
    i = np.argmin(np.abs(phase + np.pi))           # phase crossover
    gm = 1.0 / abs(Lo[i])
    assert gm >= ms / (ms - 1) - 1e-6


def test_peak_sensitivity_vectorizes():
    P, I, D = np.array([30, 45, 60]), np.array([60, 80, 120]), np.array([25, 30, 40])
    vec = dp.peak_sensitivity(K, TAU, L, *dp._bf_to_gains(P, I, D))
    one = [dp.peak_sensitivity(K, TAU, L, *dp._bf_to_gains(p, i, d))
           for p, i, d in zip(P, I, D)]
    assert np.allclose(vec, one)


def test_simulate_step_settles_and_grid_matches_scalar():
    g = dp._bf_to_gains(45, 80, 30)
    y = dp.simulate_step(K, TAU, g, L, 200.0, T=0.4)
    assert abs(y[-1] - 1.0) < 0.02
    grid = dp.simulate_step(K, TAU, g, np.array([0.0, L]), 200.0, T=0.1)
    one = dp.simulate_step(K, TAU, g, L, 200.0, T=0.1)
    assert np.allclose(grid[:, 1], one)


def test_disturbance_is_rejected():
    g = dp._bf_to_gains(45, 80, 30)
    yd = dp.simulate_step(K, TAU, g, L, 200.0, T=0.5, d_in=0.05, setpoint=False)
    assert np.abs(yd).max() > 0.05          # the torque step does push the rate
    assert abs(yd[-1]) < 0.02               # and I removes it


def test_fit_delay_recovers_known_model():
    runs = []
    for scale in (0.6, 1.0, 1.4):
        g = dp._bf_to_gains(45 * scale, 80, 30 * scale)
        y = dp.simulate_step(K * 1.1, TAU, g, 0.0025, 150.0, T=0.1)[::10]
        runs.append((g, y))
    f = dp.fit_delay(K, TAU, runs)
    assert f["L"] == pytest.approx(0.0025, abs=0.0005)
    assert f["kscale"] == pytest.approx(1.1, rel=0.1)


def test_pareto_feedback_is_monotone_in_ms():
    res = dp.pareto_feedback(K, TAU, L, 200.0, (1.6, 2.0, 2.5),
                             P=np.arange(10, 101, 10), I=np.arange(20, 201, 30),
                             D=np.arange(10, 61, 10))
    caps = sorted(res)
    for c in caps:
        assert res[c]["Ms"] <= c
    # a looser robustness cap can only improve (or keep) the objective
    iaes = [res[c]["iae"] for c in caps]
    assert all(a >= b - 1e-12 for a, b in zip(iaes, iaes[1:]))
