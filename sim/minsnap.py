"""Minimum-snap trajectories through waypoints, as Tal, Ryou & Karaman generate
them for the tailsitter (arXiv 2207.03524, Sec. II-B, after Richter, Bry & Roy):
position by minimum snap, yaw by minimum yaw acceleration, between a few
waypoints set by hand (not in the middle of turns), static hover at the ends.
The turns, the transitions and the speed profile are the planner's, not
prescribed.

Position: the minimum of the integral of |snap|^2 over degree-7 segments,
through the waypoints, at rest (zero velocity, acceleration, jerk) at the
ends, continuous to snap between segments, and -- at the waypoints given a
direction -- travelling along it (v . n = 0 for the normals of the
direction: linear, so the whole thing is one equality-constrained QP, solved
by its KKT system; with no directions it is the C6 degree-7 spline).  The
directions are how their manoeuvres are designed: position and direction of
travel at the waypoints, the speed left to the planner.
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


def _snap_cost(T):
    """Hessian of the integral over [0, T] of the 4th derivative squared, in
    the coefficients of [1, t, ..., t^7]."""
    Q = np.zeros((DEG + 1, DEG + 1))
    for k in range(4, DEG + 1):
        for l in range(4, DEG + 1):
            ck = factorial(k) / factorial(k - 4)
            cl = factorial(l) / factorial(l - 4)
            e = k + l - 7
            Q[k, l] = ck * cl * T ** e / e
    return Q


def minsnap_qp(W, T, dirs):
    """Coefficients [(m, 8)] * 3 of the min-snap trajectory through W (m + 1, 3)
    with durations T (m), at rest at the ends, continuous to snap, and moving
    along dirs[k] (a 3-vector, or None) at waypoint k."""
    m = len(T)
    n1 = 8 * m
    N = 3 * n1                                     # [x coeffs, y coeffs, z coeffs]
    H = np.zeros((N, N))
    for i in range(3):
        for j in range(m):
            o = i * n1 + 8 * j
            H[o:o + 8, o:o + 8] = _snap_cost(T[j])
    rows, rhs = [], []

    def row(i, j, t, d):
        r = np.zeros(N)
        r[i * n1 + 8 * j:i * n1 + 8 * j + 8] = _basis(t, d)
        return r

    for i in range(3):
        for j in range(m):
            rows.append(row(i, j, 0.0, 0)); rhs.append(W[j, i])
            rows.append(row(i, j, T[j], 0)); rhs.append(W[j + 1, i])
        for d in (1, 2, 3):
            rows.append(row(i, 0, 0.0, d)); rhs.append(0.0)
            rows.append(row(i, m - 1, T[-1], d)); rhs.append(0.0)
        for j in range(m - 1):
            for d in range(1, 5):
                rows.append(row(i, j, T[j], d) - row(i, j + 1, 0.0, d)); rhs.append(0.0)
    for k, dk in enumerate(dirs):
        if dk is None or k == 0 or k == m:         # the ends are at rest
            continue
        dk = np.asarray(dk, float) / np.linalg.norm(dk)
        # two normals of the direction
        a = np.array([0.0, 1.0, 0.0]) if abs(dk[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        n_a = np.cross(dk, a); n_a /= np.linalg.norm(n_a)
        n_b = np.cross(dk, n_a)
        for nv in (n_a, n_b):
            rows.append(sum(nv[i] * row(i, k, 0.0, 1) for i in range(3))); rhs.append(0.0)
    A = np.array(rows)
    b = np.array(rhs)
    K = np.block([[H, A.T], [A, np.zeros((len(A), len(A)))]])
    sol = np.linalg.lstsq(K, np.r_[np.zeros(N), b], rcond=None)[0][:N]
    return [sol[i * n1:(i + 1) * n1].reshape(m, 8) for i in range(3)]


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
    def __init__(self, waypoints, speeds, psi=None, c=1.0, dirs=None):
        """waypoints (m + 1, 3) world (y up); speeds (m) nominal per segment,
        m/s; psi (m + 1) yaw at the waypoints, or None for coordinated
        (computed from the position trajectory); c the time scale; dirs
        (m + 1) the direction of travel at each waypoint (a 3-vector, or None
        to leave it free)."""
        self.W = np.asarray(waypoints, float)
        self.dirs = dirs
        self.speeds = np.asarray(speeds, float)
        self.psi_w = psi
        self.T0 = np.linalg.norm(np.diff(self.W, axis=0), axis=1) / self.speeds
        self.set_scale(c)

    def set_scale(self, c):
        self.c = c
        self.T = self.T0 * c
        self.t0 = np.r_[0.0, np.cumsum(self.T)]
        self.period = float(self.t0[-1])
        if self.dirs is None:
            self.C = [minsnap_1d(self.W[:, i], self.T) for i in range(3)]
        else:
            self.C = minsnap_qp(self.W, self.T, self.dirs)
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
