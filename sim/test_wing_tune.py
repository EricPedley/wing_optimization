"""The wing tuner's loop model and plant fit, on synthetic data (no SITL)."""

import numpy as np
import pytest

from sim import wing_tune as wt

PLANT = {"b": 20.0, "lam": 5.0, "ka": 0.0, "tau": 0.02, "L_ms": 2}


def test_vectorized_designs_match_single_runs():
    """Each design in a broadcast step() is its own loop: the states must not
    share arrays (they once did, and every loop diverged)."""
    both = wt.step(PLANT, np.array([40.0, 120.0]), np.array([30.0, 80.0]), np.array([0.0, 20.0]))
    for k, g in enumerate(((40.0, 30.0, 0.0), (120.0, 80.0, 20.0))):
        assert np.allclose(both[:, k], wt.step(PLANT, *g))


def test_a_robust_loop_tracks_a_step():
    y = wt.step(PLANT, 60.0, 60.0, 10.0, T=1.0)
    assert abs(y[-1] - 1.0) < 0.02 and y.max() < 1.6
    assert float(wt.peak_sensitivity(PLANT, 60.0, 60.0, 10.0)) < 2.0


def test_peak_sensitivity_grows_with_gain():
    ms = [float(wt.peak_sensitivity(PLANT, p, 0.0, 0.0)) for p in (20.0, 80.0, 250.0)]
    assert ms[0] < ms[1] < ms[2]


def test_fit_recovers_a_known_plant():
    """Synthetic replay log of a roll loop with a known plant: the two-stage
    fit gets the gain and damping back, and predicts it."""
    rng = np.random.default_rng(0)
    n = 3000
    u = np.repeat(rng.uniform(-150, 150, n // 100), 100)          # PID sum, steps
    deg_per_us, c = 0.07, 0.69 * 0.07                               # servo mapping
    a, lam = 400.0, 6.0                                             # deg/s^2 per deg, 1/s
    cmd = c * u
    pos = wt.actuator(cmd, 0, 0.02, 1e12)                          # elevon roll component
    w = np.zeros(n)
    for j in range(1, n):
        w[j] = w[j - 1] + wt.DT * (a * pos[j - 1] - lam * w[j - 1])
    sv = 1500.0 - cmd / deg_per_us                                  # both servos move together for roll
    eye = np.zeros(n)
    d = {"ts": np.arange(n) * wt.DT, "t": np.arange(n) * wt.DT, "pid0": u, "pid1": 0 * u, "pid2": 0 * u,
         "gyro0": w, "gyro1": 0 * w, "gyro2": 0 * w,
         "sv0": sv, "sv1": sv, "elevL": pos, "elevR": -pos, "m0": eye, "m1": eye,
         "vx": eye + 15.0, "vy": eye, "vz": eye}
    for i in range(3):
        for k in range(3):
            d[f"r{i}{k}"] = np.full(n, float(i == k))
    f = wt.fit_axis([d], "roll", deg_per_us, 0.02, 600.0)
    assert f["c"] == pytest.approx(c, rel=0.02)
    assert f["a"] == pytest.approx(a, rel=0.05)
    assert f["lam"] == pytest.approx(lam, rel=0.15)
    assert f["r2"] > 0.95


def test_doublets_are_steps():
    """Replay interpolates between stick rows, so every level change has to be
    a pair of rows a millisecond apart -- including the first, from centre."""
    rows = np.array(wt.doublets("roll", 0.3, amps=(0.2,), lead=2.5))
    t, roll = rows[:, 0], rows[:, 1]
    assert np.all(np.diff(t) > 0)
    for j in np.flatnonzero(np.diff(roll) != 0):
        assert t[j + 1] - t[j] < 0.002
