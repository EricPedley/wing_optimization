"""Hover attitude / rate controllers for the tailsitter: TinyMPC and a clipped
LQR with the same weights (the unconstrained solution TinyMPC reduces to).

The rotational dynamics at zero airspeed do not depend on the attitude (thrust
and the prop-wash aero are body-fixed; gravity only enters the translational
part), so one linearization about the hover trim serves any attitude
setpoint: the attitude error is taken about the *commanded* attitude.  The
velocity is left out of the model -- the airflow it causes is a disturbance
the integral action and the feedback ride through.

Controller state (n = 12 attitude / 9 rate, + 3 integrators):
  attitude: phi (3, error to the setpoint, body), om (3), servo (2), rpm (2),
            pwmf (2) [, int phi (3)]
  rate:     om (3, error to the rate setpoint), servo, rpm, pwmf [, int om (3)]
Inputs (4): elevon command L, R (deg), PWM R, L -- deviations from trim.

`drop` removes actuator states the flight controller cannot measure -- the
servo positions, the ESC's PWM lowpass, the motor rpm (measured on the real
aircraft by bidirectional DShot) -- by residualizing them: each is taken as
settled (x_f' = 0), and its steady state substituted, so its coupling into
the states that remain is kept (singular perturbation), not just deleted.
"""

import numpy as np
from scipy.linalg import solve_discrete_are

from sim.mpc import linearize as L
from sim.mpc.plant import IQ, IV, IW, IS, IR, IF, qmul


CORE = ("servo", "servo", "rpm", "rpm", "pwmf", "pwmf")   # the actuator block, in order


def n_first(mode):
    """States before the actuator block: (v,) phi, om -- or om (rate)."""
    return {"att": 6, "rate": 3, "full": 9}[mode]


def keep_index(mode, integral, drop=()):
    """Indices kept from the full error state (with integrators)."""
    k = n_first(mode)
    keep = list(range(k)) + [k + i for i, c in enumerate(CORE) if c not in drop]
    if integral:
        keep += [k + len(CORE) + i for i in range(3)]
    return np.array(keep)


def residualize(A, B, fast):
    """Continuous (A, B) with the states `fast` taken as settled."""
    slow = np.setdiff1d(np.arange(A.shape[0]), fast)
    if len(fast) == 0:
        return A, B
    Aff_inv = np.linalg.inv(A[np.ix_(fast, fast)])
    Asf = A[np.ix_(slow, fast)]
    Ar = A[np.ix_(slow, slow)] - Asf @ Aff_inv @ A[np.ix_(fast, slow)]
    Br = B[slow] - Asf @ Aff_inv @ B[fast]
    return Ar, Br


def build_model(P, xs, us, dt, mode="att", integral=True, drop=()):
    A, B, f0 = L.linearize_secant(P, xs, us)
    idx = {"att": L.ATT, "rate": L.RATE, "full": L.FULL}[mode]
    Ac, Bc = A[np.ix_(idx, idx)], B[idx]
    k = n_first(mode)
    fast = [k + i for i, c in enumerate(CORE) if c in drop]
    Ac, Bc = residualize(Ac, Bc, fast)
    Ad, Bd = L.discretize(Ac, Bc, dt)
    if integral:
        n = Ad.shape[0]
        k = 3                                    # integrate phi (att, full) or om (rate)
        j = 3 if mode == "full" else 0
        Ai = np.zeros((n + k, n + k))
        Ai[:n, :n] = Ad
        Ai[n:, j:j + k] = dt * np.eye(k)
        Ai[n:, n:] = np.eye(k)
        Bi = np.vstack([Bd, np.zeros((k, Bd.shape[1]))])
        Ad, Bd = Ai, Bi
    return Ad, Bd


def default_weights(mode="att", integral=True, q_phi=(400, 400, 400), q_om=None, q_int=None, q_v=(0.5, 0.5, 0.5),
                    r_elevon=1e-3, r_pwm=2.0):
    if mode in ("att", "full"):
        q_om = (4, 4, 4) if q_om is None else q_om
        q = list(q_phi) + list(q_om) + [1e-4, 1e-4,  1e-6, 1e-6,  0, 0]
        q_int = (200, 200, 200) if q_int is None else q_int
        if mode == "full":
            q = list(q_v) + q
    else:
        q_om = (40, 40, 40) if q_om is None else q_om
        q = list(q_om) + [1e-4, 1e-4,  1e-6, 1e-6,  0, 0]
        q_int = (100, 100, 100) if q_int is None else q_int
    if integral:
        q += list(q_int)
    r = [r_elevon, r_elevon, r_pwm, r_pwm]
    return np.diag(q).astype(float), np.diag(r).astype(float)


def state_scale(mode="att", integral=True):
    core = [45.0, 45.0, 5000.0, 5000.0, 0.3, 0.3]
    s = ([0.5] * 3 + [5.0] * 3 if mode in ("att", "full") else [5.0] * 3) + core
    if mode == "full":
        s = [3.0] * 3 + s
    return np.array(s + ([0.5] * 3 if integral else []))


# --- flight-controller cost ---------------------------------------------------------
# One ADMM iteration of tiny.c on the STM32G473 at 168 MHz, measured
# (sim/mpc/tinympc_c/bench, 2026-12-01): 91.5k cycles at n=15, m=4, N=15.
# Modelled as ALPHA cycles per multiply-add of the Riccati passes plus BETA
# per trajectory element (projection, duals, linear cost, residuals, copies);
# BETA is an estimate, ALPHA is then set by the one measurement.
MCU_HZ = 168e6
BETA = 30.0
_MACS = lambda n, m, N: (N - 1) * (2 * n * n + 4 * n * m + m * m)
_ELEMS = lambda n, m, N: N * n + (N - 1) * m
ALPHA = (91.5e3 - BETA * _ELEMS(15, 4, 15)) / _MACS(15, 4, 15)


def mcu_iter_us(n, m, N):
    """Modelled time of one ADMM iteration on the flight controller, us."""
    return (ALPHA * _MACS(n, m, N) + BETA * _ELEMS(n, m, N)) / MCU_HZ * 1e6


def iters_in(budget_us, n, m, N):
    """The iteration cap a time budget allows (at least one)."""
    return max(1, int(budget_us // mcu_iter_us(n, m, N)))


class HoverController:
    """Shared plumbing: the error state from the plant state, the bounds, the
    integrators; `solve` is the MPC or the LQR."""

    def __init__(self, P, xs, us, dt=0.004, mode="att", integral=True, Q=None, R=None,
                 pwm_min=0.05, pwm_max=1.0, int_lim=0.1, int_gate=0.2, weights=None, drop=(),
                 servo_est=None, vbat_fn=None, vbat_hz=2.0):
        self.P, self.xs, self.us, self.dt = P, np.asarray(xs), np.asarray(us), dt
        self.mode, self.integral, self.drop = mode, integral, tuple(drop)
        self.sel = keep_index(mode, integral, drop)
        self.A, self.B = build_model(P, xs, us, dt, mode, integral, drop)
        Q0, R0 = default_weights(mode, integral, **(weights or {}))
        Q0 = Q0[np.ix_(self.sel, self.sel)]
        self.Q = Q0 if Q is None else Q
        self.R = R0 if R is None else R
        e = P.emax
        lo = np.array([-e, -e, pwm_min, pwm_min]) - self.us
        hi = np.array([e, e, pwm_max, pwm_max]) - self.us
        self.u_lo, self.u_hi = lo, hi
        # normalizing scales: TinyMPC's one rho has to suit every
        # constraint, so states and inputs go in units of their natural ranges
        self.sx, self.su = state_scale(mode, integral)[self.sel], np.array([e, e, 0.3, 0.3])
        self.int = np.zeros(3)
        self.int_lim = int_lim
        # conditional integration: only while the error is small (a large
        # recovery would otherwise wind it up, and it overshoots unwinding)
        self.int_gate = int_gate
        self.q_ref = np.asarray(xs[IQ])
        self.w_ref = np.zeros(3)
        self.v_ref = np.zeros(3)
        self.rpm_ref = np.asarray(xs[IR])
        self.n = self.A.shape[0]
        # servo_est = (tau s, slew deg/s): no servo feedback on the aircraft, so
        # the controller runs the servo model on its own commands instead of
        # reading the true position (None: read the plant's, a perfect sensor)
        self.servo_est = servo_est
        self.s_hat = np.asarray(xs[IS], float).copy()
        # vbat_fn(u) -> the pack voltage the FC measures (a sim stand-in for
        # the ADC): the PWM is scaled by v_trim / (that, lowpassed), so the
        # motor voltage the model asked for is what the motors get on a
        # fuller or emptier pack than the design's (None: no compensation)
        self.vbat_fn, self.vbat_a = vbat_fn, 1.0 - np.exp(-2 * np.pi * vbat_hz * dt)
        self.v_trim = float(P.vbat(self.us[2:], self.xs[IR]))
        self.v_f = self.v_trim
        self.u_last = self.us.copy()

    def set_attitude(self, q):
        self.q_ref = np.asarray(q, float)

    def set_rate(self, w):
        self.w_ref = np.asarray(w, float)

    def error_state(self, x, integrate=True):
        x = np.asarray(x)
        om = x[IW]
        servo = x[IS] if self.servo_est is None else self.s_hat
        core = [servo - self.xs[IS], x[IR] - self.rpm_ref, x[IF] - self.xs[IF]]
        if self.mode in ("att", "full"):
            qi = self.q_ref * np.array([1, -1, -1, -1])
            dq = np.asarray(qmul(qi, x[IQ]))
            if dq[0] < 0:
                dq = -dq
            # the rotation vector (exact for large errors, -> 2 vec at small)
            s = np.linalg.norm(dq[1:])
            ang = 2 * np.arctan2(s, dq[0])
            phi = dq[1:] * (ang / s if s > 1e-9 else 2.0)
            first = [phi, om]
            if self.mode == "full":
                first = [x[IV] - self.v_ref] + first
        else:
            first = [om - self.w_ref]
        e = np.concatenate(first + core)
        if self.integral:
            # the first block (phi or rate error) integrated, clamped
            if integrate:
                ie = first[1] if self.mode == "full" else first[0]
                if np.linalg.norm(ie) < self.int_gate:
                    self.int = np.clip(self.int + ie * self.dt, -self.int_lim, self.int_lim)
            e = np.concatenate([e, self.int])
        return e[self.sel]

    def reset(self):
        self.int[:] = 0.0

    def __call__(self, t, x):
        e = self.error_state(x, integrate=t >= 0)     # not while held (t < 0)
        du = self.solve(e)
        u = self.us + du
        if self.vbat_fn is not None:
            self.v_f += (float(self.vbat_fn(self.u_last)) - self.v_f) * self.vbat_a
            u = u.copy()
            u[2:] = u[2:] * self.v_trim / self.v_f
        self.u_last = u
        if self.servo_est is not None:
            tau, slew = self.servo_est
            cmd = np.clip(u[:2], -self.P.emax, self.P.emax)
            h = self.dt / 8
            for _ in range(8):
                self.s_hat = self.s_hat + np.clip((cmd - self.s_hat) / tau, -slew, slew) * h
        return u


class LQR(HoverController):
    def __init__(self, *a, clip=True, **k):
        super().__init__(*a, **k)
        Pm = solve_discrete_are(self.A, self.B, self.Q, self.R)
        self.K = np.linalg.solve(self.R + self.B.T @ Pm @ self.B, self.B.T @ Pm @ self.A)
        self.Pinf = Pm
        self.clip = clip

    def solve(self, e):
        du = -self.K @ e
        return np.clip(du, self.u_lo, self.u_hi) if self.clip else du


class TinyMPC(HoverController):
    def __init__(self, *a, N=15, rho=None, max_iter=20, tol=1e-3, w_max=None, budget_us=None, **k):
        super().__init__(*a, **k)
        self.w_max = w_max
        # a time cap on the flight controller is an iteration cap here: as many
        # as the modelled cost fits in the budget (warm-started either way)
        self.iter_us = mcu_iter_us(self.n, 4, N)
        if budget_us is not None:
            max_iter = iters_in(budget_us, self.n, 4, N)
        import tinympc
        self.N = N
        # rho on the scale of the input weights' largest (the pwm's)
        rho = 1.0 if rho is None else rho
        self.rho, self.tol, self.max_iter = rho, tol, max_iter
        Sx, Su = np.diag(self.sx), np.diag(self.su)
        As = np.linalg.solve(Sx, self.A @ Sx)
        Bs = np.linalg.solve(Sx, self.B @ Su)
        Qs, Rs = Sx @ self.Q @ Sx, Su @ self.R @ Su
        self.scaled = (As, Bs, Qs, Rs)
        self.solver = tinympc.TinyMPC()
        self.solver.setup(As, Bs, Qs, Rs, N, rho=rho,
                          u_min=np.tile((self.u_lo / self.su)[:, None], (1, N - 1)),
                          u_max=np.tile((self.u_hi / self.su)[:, None], (1, N - 1)),
                          max_iter=max_iter, abs_pri_tol=tol, abs_dua_tol=tol, verbose=False)
        # TinyMPC's own cache runs the Riccati recursion for at most 1000
        # steps; with integrators and the slow motor/hover modes (spectral
        # radius ~0.997 at 250 Hz) that is far from converged, and the cached
        # gain is wrong.  Solve the DARE exactly instead.
        n = As.shape[0]
        Qr, Rr = Qs + rho * np.eye(n), Rs + rho * np.eye(Bs.shape[1])
        Pinf = solve_discrete_are(As, Bs, Qr, Rr)
        Quu_inv = np.linalg.inv(Rr + Bs.T @ Pinf @ Bs)
        Kinf = Quu_inv @ Bs.T @ Pinf @ As
        self.solver._solver.set_cache_terms(np.asfortranarray(Kinf), np.asfortranarray(Pinf),
                                            np.asfortranarray(Quu_inv), np.asfortranarray((As - Bs @ Kinf).T))
        self.iters = []
        self.iw = {"att": slice(3, 6), "full": slice(6, 9), "rate": slice(0, 3)}[self.mode]
        self._xb = None

    def x_bounds(self):
        """State bounds (unscaled error state): |om| <= w_max, else free."""
        lo, hi = -1e9 * np.ones(self.n), 1e9 * np.ones(self.n)
        if self.w_max is not None:
            off = self.w_ref if self.mode == "rate" else 0.0
            lo[self.iw], hi[self.iw] = -self.w_max - off, self.w_max - off
        return lo, hi

    def _state_bounds(self):
        """|om| <= w_max as bounds on the error state's rate block."""
        if self.w_max is None:
            return
        lo, hi = self.x_bounds()
        key = (tuple(lo[self.iw]), tuple(hi[self.iw]))
        if key != self._xb:
            N = self.N
            self.solver.set_bound_constraints(np.tile((lo / self.sx)[:, None], (1, N)),
                                              np.tile((hi / self.sx)[:, None], (1, N)),
                                              np.tile((self.u_lo / self.su)[:, None], (1, N - 1)),
                                              np.tile((self.u_hi / self.su)[:, None], (1, N - 1)))
            self._xb = key

    def solve(self, e):
        self._state_bounds()
        self.solver.set_x0(e / self.sx)
        sol = self.solver.solve()
        self.iters.append(int(self.solver._solver.solution.iter))
        return np.asarray(sol["controls"]).ravel()[:4] * self.su


class AngleCascade:
    """Betaflight's angle-mode structure around a rate controller: the
    attitude error to a rate setpoint, P with a rate cap, then the rate loop."""

    def __init__(self, rate_ctrl, k_att=8.0, w_max=8.0, q_ref=None):
        self.rc, self.k, self.w_max = rate_ctrl, k_att, w_max
        self.q_ref = np.asarray(rate_ctrl.xs[IQ] if q_ref is None else q_ref)
        for a in ("us", "u_lo", "u_hi", "xs"):
            setattr(self, a, getattr(rate_ctrl, a))

    @property
    def iters(self):
        return getattr(self.rc, "iters", None)

    def __call__(self, t, x):
        qi = self.q_ref * np.array([1, -1, -1, -1])
        dq = np.asarray(qmul(qi, np.asarray(x)[IQ]))
        if dq[0] < 0:
            dq = -dq
        s = np.linalg.norm(dq[1:])
        phi = dq[1:] * (2 * np.arctan2(s, dq[0]) / s if s > 1e-9 else 2.0)
        w = np.clip(-self.k * phi, -self.w_max, self.w_max)
        self.rc.set_rate(w)
        return self.rc(t, x)


class TinyADMM(TinyMPC):
    """TinyMPC's ADMM (as in tinympc_c/tiny.c) in numpy, to try what the
    package does not expose: how the warm start and an early exit are done.

      shift:  start from the previous solve's slacks/duals moved one step
              ahead (the standard MPC warm start); TinyMPC reuses them as
              they are.
      out:    "z" -- the projected slack (TinyMPC's output);
              "u" -- the primal first input, clipped to the bounds;
              "lqr" -- clipped -K e when the solve did not converge.
    Same solver data as the package (the scaled problem and the exact cache).
    """

    def __init__(self, *a, shift=False, out="z", **k):
        super().__init__(*a, **k)
        self.shift, self.out = shift, out
        As, Bs, Qs, Rs = self.scaled
        n, m, N, rho = As.shape[0], Bs.shape[1], self.N, self.rho
        Qr, Rr = Qs + rho * np.eye(n), Rs + rho * np.eye(m)
        Pinf = solve_discrete_are(As, Bs, Qr, Rr)
        self.Quu = np.linalg.inv(Rr + Bs.T @ Pinf @ Bs)
        self.K = self.Quu @ Bs.T @ Pinf @ As
        self.AmBKt = (As - Bs @ self.K).T
        self.As, self.Bs = As, Bs
        Pl = solve_discrete_are(As, Bs, Qs, Rs)
        self.K_lqr = np.linalg.solve(Rs + Bs.T @ Pl @ Bs, Bs.T @ Pl @ As)
        self.x = np.zeros((N, n)); self.u = np.zeros((N - 1, m))
        self.q = np.zeros((N, n)); self.r = np.zeros((N - 1, m))
        self.p = np.zeros((N, n)); self.d = np.zeros((N - 1, m))
        self.v = np.zeros((N, n)); self.vnew = np.zeros((N, n)); self.g = np.zeros((N, n))
        self.z = np.zeros((N - 1, m)); self.znew = np.zeros((N - 1, m)); self.y = np.zeros((N - 1, m))
        self.converged = []

    def _bounds_scaled(self):
        lo, hi = self.x_bounds()
        return lo / self.sx, hi / self.sx, self.u_lo / self.su, self.u_hi / self.su

    def _linear_cost(self):
        rho = self.rho
        self.q = -rho * (self.vnew - self.g)
        self.r = -rho * (self.znew - self.y)
        self.p[-1] = -rho * (self.vnew[-1] - self.g[-1])

    def _backward(self):
        for i in range(self.N - 2, -1, -1):
            self.d[i] = self.Quu @ (self.Bs.T @ self.p[i + 1] + self.r[i])
            self.p[i] = self.q[i] + self.AmBKt @ self.p[i + 1] - self.K.T @ self.r[i]

    def solve(self, e):
        xlo, xhi, ulo, uhi = self._bounds_scaled()
        if self.shift:
            for a in (self.v, self.vnew, self.g, self.z, self.znew, self.y):
                a[:-1] = a[1:].copy()
            self._linear_cost()
            self._backward()
        self.x[0] = e / self.sx
        it, ok = 0, False
        for k in range(self.max_iter):
            for i in range(self.N - 1):
                self.u[i] = -self.K @ self.x[i] - self.d[i]
                self.x[i + 1] = self.As @ self.x[i] + self.Bs @ self.u[i]
            self.vnew = np.clip(self.x + self.g, xlo, xhi)
            self.znew = np.clip(self.u + self.y, ulo, uhi)
            self.g += self.x - self.vnew
            self.y += self.u - self.znew
            self._linear_cost()
            it += 1
            res = max(np.abs(self.x - self.vnew).max(), np.abs(self.u - self.znew).max())
            dua = self.rho * max(np.abs(self.v - self.vnew).max(), np.abs(self.z - self.znew).max())
            if res < self.tol and dua < self.tol:
                ok = True
                break
            self.v, self.z = self.vnew.copy(), self.znew.copy()
            self._backward()
        self.iters.append(it)
        self.converged.append(ok)
        if ok or self.out == "z":
            u0 = self.znew[0]
        elif self.out == "u":
            u0 = np.clip(self.u[0], ulo, uhi)
        else:                                   # "lqr"
            u0 = np.clip(-self.K_lqr @ self.x[0], ulo, uhi)
        return u0 * self.su
