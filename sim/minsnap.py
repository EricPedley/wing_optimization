"""Minimum-snap trajectories through waypoints, as Tal, Ryou & Karaman generate
them for the tailsitter (arXiv 2207.03524, Sec. II-B, after Richter, Bry & Roy):
position by minimum snap, yaw by minimum yaw acceleration, between a few
waypoints set by hand (not in the middle of turns), static hover at the ends.
The turns, the transitions and the speed profile are the planner's, not
prescribed.

Position: with the waypoints fixed and the derivatives between them free,
the minimum of the integral of |snap|^2 is the degree-7 spline with C6
continuity at the interior waypoints (Euler-Lagrange), and rest (zero
velocity, acceleration, jerk) at the ends: one linear solve per axis.
Yaw: likewise the clamped cubic spline (min integral psi''^2, rest at the
ends) through the waypoints' yaws -- coordinated by default, from the
velocity heading followed continuously along the trajectory.

Timing: segment times from distance over a nominal speed per segment, then
scaled by the smallest factor c for which `feasible(traj)` holds (their
time scaling into the feasible set Sigma_T; sim/flat_indi/plan.py checks it
with the flatness transform).

ref(t) -> (p, v, a); psi(t) the yaw (their flat output, NED about down).
"""

import numpy as np
from math import factorial
from scipy.interpolate import CubicSpline

DEG = 7


def _basis(t, d):
    """Row of the d-th derivative of [1, t, ..., t^7] at t."""
    r = np.zeros(DEG + 1)
    for k in range(d, DEG + 1):
        r[k] = factorial(k) / factorial(k - d) * t ** (k - d)
    return r


def minsnap_1d(x, T):
    """Coefficients (m, 8) of the min-snap spline through x (m + 1 values)
    with segment durations T (m), rest at both ends."""
    m = len(T)
    n = 8 * m
    A = np.zeros((n, n))
    b = np.zeros(n)
    row = 0
    for j in range(m):
        c = slice(8 * j, 8 * j + 8)
        A[row, c] = _basis(0.0, 0); b[row] = x[j]; row += 1
        A[row, c] = _basis(T[j], 0); b[row] = x[j + 1]; row += 1
    for d in (1, 2, 3):
        A[row, 0:8] = _basis(0.0, d); row += 1
        A[row, 8 * (m - 1):8 * m] = _basis(T[-1], d); row += 1
    for j in range(m - 1):
        for d in range(1, 7):
            A[row, 8 * j:8 * j + 8] = _basis(T[j], d)
            A[row, 8 * (j + 1):8 * (j + 1) + 8] = -_basis(0.0, d)
            row += 1
    assert row == n
    return np.linalg.solve(A, b).reshape(m, 8)


class MinSnap:
    def __init__(self, waypoints, speeds, psi=None, c=1.0):
        """waypoints (m + 1, 3) world (y up); speeds (m) nominal per segment,
        m/s; psi (m + 1) yaw at the waypoints, or None for coordinated
        (computed from the position trajectory); c the time scale."""
        self.W = np.asarray(waypoints, float)
        self.speeds = np.asarray(speeds, float)
        self.psi_w = psi
        self.T0 = np.linalg.norm(np.diff(self.W, axis=0), axis=1) / self.speeds
        self.set_scale(c)

    def set_scale(self, c):
        self.c = c
        self.T = self.T0 * c
        self.t0 = np.r_[0.0, np.cumsum(self.T)]
        self.period = float(self.t0[-1])
        self.C = [minsnap_1d(self.W[:, i], self.T) for i in range(3)]
        self._yaw()
        return self

    def _seg(self, t):
        t = float(np.clip(t, 0.0, self.period))
        j = int(np.clip(np.searchsorted(self.t0, t, side="right") - 1, 0, len(self.T) - 1))
        return j, t - self.t0[j]

    def deriv(self, t, d):
        j, tau = self._seg(t)
        r = _basis(tau, d)
        return np.array([self.C[i][j] @ r for i in range(3)])

    def __call__(self, t):
        if t > self.period:                                # hover at the end
            return self.W[-1].copy(), np.zeros(3), np.zeros(3)
        return self.deriv(t, 0), self.deriv(t, 1), self.deriv(t, 2)

    def _yaw(self):
        from sim.flat_indi.controller import MW
        if self.psi_w is None:
            # coordinated: the span across the velocity, followed continuously
            # along the trajectory (a turn that reverses the velocity is half a
            # revolution of yaw -- unwrapping the waypoints' yaws modulo pi would
            # take the short way and fly the turn's middle with the span along
            # the velocity); at the resting ends, the direction of travel
            ts = np.linspace(0.0, self.period, 4000)
            V = np.array([MW @ self.deriv(t, 1) for t in ts])
            sp = np.hypot(V[:, 0], V[:, 1])
            ok = sp > 0.3
            h = np.unwrap(np.arctan2(V[ok, 1], V[ok, 0]))
            psi = np.interp(self.t0, ts[ok], h)
            out = list(psi)
        else:
            psi = list(self.psi_w)
            # unwrap modulo pi: each the representative nearest the last
            out = [psi[0]]
            for p in psi[1:]:
                out.append(p + np.pi * np.round((out[-1] - p) / np.pi))
        self.psi_k = np.array(out)
        self._psi = CubicSpline(self.t0, self.psi_k, bc_type="clamped")

    def psi(self, t):
        return float(self._psi(np.clip(t, 0.0, self.period)))

    def fit_time(self, feasible, lo=0.3, hi=6.0, iters=14):
        """The smallest time scale c in [lo, hi] with feasible(self) (bisection)."""
        if not feasible(self.set_scale(hi)):
            raise ValueError(f"infeasible even at c = {hi}")
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if feasible(self.set_scale(mid)):
                hi = mid
            else:
                lo = mid
        return self.set_scale(hi)
