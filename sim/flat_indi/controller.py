"""Tal & Karaman's global incremental controller (arXiv 2207.13218, Sec. IV)
on our tailsitter, with the control model of phi_model.py.

  position/velocity PD + reference acceleration         -> a_c
  INDI on linear acceleration (measured, filtered)        -> the model force f_c
  the differential-flatness force inversion (closed form) -> attitude R_c, thrust T_c
  attitude PD + the reference's angular velocity          -> angular acceleration
  INDI on angular acceleration (filtered gyro derivative) -> the model moment m_c
  the model's moment inversion                            -> thrusts, elevons
  thrust -> rpm (T = cT rpm^2) -> PWM: static map + integral on the measured rpm

As in the paper, every filtered signal (acceleration, gyro, rpm, elevons)
goes through the same 2nd-order Butterworth (15 Hz) so the increments are
phase-matched.  Differences from the paper, forced by our hardware: the
elevon positions are not measured (a servo model -- first-order lag and slew
-- estimates them, as our rate-loop INDI does), the loop runs at the flight
controller's 250 Hz rather than 2 kHz, and the flap-transient high-pass on the
acceleration is left out.  The reference angular velocity is the numerical
derivative of the flatness attitude along the reference (their analytic
jerk-level map gives the same thing).

The flatness frame is theirs (NED, ZXY Euler psi, phi, theta: hover is
theta = 90 deg); our world is y up, so the inversion maps in and out of it.
"""

import numpy as np
from scipy.signal import butter

from sim.mpc import linearize as L
from sim.mpc.plant import G, IP, IQ, IR, IS, IV, IW, qrot
from sim.flat_indi.phi_model import fit

# our world (x, y up, z) -> NED-like (x, z, -y): a proper rotation
MW = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
GVEC = np.array([0.0, -G, 0.0])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def logm_so3(R):
    """Rotation vector of R."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return 0.5 * w
    if a > np.pi - 1e-4:            # near pi: from the symmetric part
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        v = B[:, i] / np.sqrt(max(B[i, i], 1e-12))
        return a * v * (1 if v @ w >= 0 else -1)
    return a / (2 * np.sin(a)) * w


class Biquad:
    """2nd-order Butterworth lowpass, per channel."""

    def __init__(self, fc, fs, x0):
        self.b, self.a = butter(2, fc, fs=fs)
        x0 = np.asarray(x0, float)
        self.x1 = self.x2 = x0.copy()
        self.y1 = self.y2 = x0.copy()

    def __call__(self, x):
        b, a = self.b, self.a
        y = b[0] * x + b[1] * self.x1 + b[2] * self.x2 - a[1] * self.y1 - a[2] * self.y2
        self.x2, self.x1, self.y2, self.y1 = self.x1, x, self.y1, y
        return y


class FlatINDI:
    def __init__(self, P, xs, us, ref, dt=0.004, model=None, kx=(4.0, 4.0, 4.0), kv=(4.0, 4.0, 4.0),
                 k_att=(60.0, 60.0, 60.0), k_rate=(12.0, 12.0, 12.0), f_lpf=15.0, a_max=12.0,
                 k_i_rpm=5e-5, pwm_min=0.05, fit_speed=(0.0, 4.0), heading="fixed", v_blend=(2.0, 6.0)):
        """ref(t) -> (p, v, a), our world frame.  heading: the flat output psi --
        "fixed" holds the trim's, "velocity" turns the span perpendicular to the
        reference velocity (coordinated flight, their default for forward flight),
        "blend" is fixed below v_blend[0] and coordinated above v_blend[1] (a
        hover lobe would otherwise spin the airframe at its turn rate)."""
        self.P, self.xs, self.us, self.ref, self.dt = P, np.asarray(xs), np.asarray(us), ref, dt
        self.m = model or fit(P, speed=fit_speed)
        self.mass, self.J = float(P.mass), np.asarray(P.I)
        self.kx, self.kv, self.k_att, self.k_rate = map(np.asarray, (kx, kv, k_att, k_rate))
        self.a_max, self.k_i, self.pwm_min = a_max, k_i_rpm, pwm_min
        e = P.emax
        self.emax = e
        self.u_lo = np.array([-e, -e, pwm_min, pwm_min]) - self.us     # as the MPC's, for the runners
        self.u_hi = np.array([e, e, 1.0, 1.0]) - self.us
        # the hover heading: psi of the trim attitude (b_y's horizontal direction)
        R0 = MW @ np.asarray(qrot(self.xs[IQ]))
        self.psi = np.arctan2(-R0[0, 1], R0[1, 1])
        self.by_hint = self.by_now = R0[:, 1]
        self.heading, self.v_blend = heading, v_blend
        self._pwm_map(P)
        fs = 1.0 / dt
        rpm0 = self.xs[IR]
        self.f_acc = Biquad(f_lpf, fs, np.zeros(3))
        self.f_om = Biquad(f_lpf, fs, np.zeros(3))
        self.f_T = Biquad(f_lpf, fs, self.m.cT * rpm0 ** 2)
        self.f_d = Biquad(f_lpf, fs, self.xs[IS])
        self.servo = self.xs[IS].copy()                   # the elevon estimate {L, R}
        self.v_prev, self.om_lpf_prev, self.i_rpm = None, np.zeros(3), np.zeros(2)
        self.u_prev = self.us.copy()

    # --- powertrain maps ----------------------------------------------------------------

    def _pwm_map(self, P):
        """The steady PWM for an rpm at zero inflow (quadratic fit), and the
        thrust at full PWM."""
        rpm_grid = np.linspace(0.3, 1.6, 27) * self.xs[IR][0]
        pw = []
        for r in rpm_grid:
            Q = float(P.prop(r, 0.0)[1])
            lo, hi = 0.0, 1.5
            for _ in range(50):
                p = 0.5 * (lo + hi)
                v = float(P.vbat(np.array([p, p]), np.array([r, r]))) * p
                lo, hi = (p, hi) if float(P.motor_torque(v, r)) < Q else (lo, p)
            pw.append(p)
        pw = np.array(pw)
        self.pwm_poly = np.polyfit(rpm_grid, pw, 2)
        ok = pw <= 1.0
        self.T_max = self.m.cT * (rpm_grid[ok].max() if ok.any() else rpm_grid[0]) ** 2

    # --- the flatness force inversion ------------------------------------------------------

    def psi_at(self, t):
        if self.heading == "fixed":
            return self.psi
        vN = MW @ np.asarray(self.ref(t)[1])
        psi_v = np.arctan2(vN[1], vN[0])
        if self.heading == "velocity":
            return psi_v
        # the span is an axis (psi and psi + pi give the same attitudes, through
        # the phi / theta branches): blend on the doubled angle
        lo, hi = self.v_blend
        x = np.clip((np.hypot(vN[0], vN[1]) - lo) / (hi - lo), 0.0, 1.0)
        w = x * x * (3 - 2 * x)
        c = w * np.exp(2j * psi_v) + (1 - w) * np.exp(2j * self.psi)
        return 0.5 * np.angle(c)

    def attitude_thrust(self, f, v, dsum, by_hint, psi=None):
        """Attitude (body -> our world) and total thrust making the model force
        f (our world) at ground velocity v, with the elevon sum dsum (deg)."""
        m = self.m
        fN, vN = MW @ f, MW @ v
        Rpsi = Rz(self.psi if psi is None else psi)
        fp = Rpsi.T @ fN
        if abs(fp[1]) + abs(fp[2]) < 1e-9:
            phi0 = 0.0
        else:
            phi0 = -np.arctan2(fp[1], fp[2])
        # the branch (phi, phi + pi) whose b_y is nearer the hint
        best = None
        for phi in (phi0, phi0 + np.pi):
            Rp = Rpsi @ Rx(phi)
            sc = Rp[:, 1] @ by_hint
            if best is None or sc > best[0]:
                best = (sc, phi, Rp)
        _, phi, Rp = best
        fq, vq = Rp.T @ fN, Rp.T @ vN
        U = np.linalg.norm(vq)
        eta = (m.kz - m.c_dT * dsum / 2) / m.kx
        sx = eta * (fq[0] + m.c_DV * U * vq[0]) - m.c_dV * dsum * U * vq[0] - m.c_LV * U * vq[2] - fq[2]
        sz = eta * (fq[2] + m.c_DV * U * vq[2]) - m.c_dV * dsum * U * vq[2] + m.c_LV * U * vq[0] + fq[0]
        th = np.arctan2(sx, sz)
        for t in (th, th + np.pi):
            c, s = np.cos(t), np.sin(t)
            T = (c * fq[0] - s * fq[2] + m.c_DV * U * (c * vq[0] - s * vq[2])) / m.kx
            if T >= 0:
                break
        RN = Rp @ Ry(t)
        return MW.T @ RN, max(T, 0.0)

    def ref_attitude(self, t):
        p, v, a = self.ref(t)
        f = self.mass * (np.asarray(a) - GVEC)
        # the branch nearest the airframe's current span, as the feedback's
        return self.attitude_thrust(f, np.asarray(v), self.xs[IS].sum(), self.by_now, self.psi_at(t))[0]

    # --- the loop ---------------------------------------------------------------------------

    def __call__(self, t, x):
        x, dt, m = np.asarray(x), self.dt, self.m
        tr = max(t, 0.0)
        p_ref, v_ref, a_ref = (np.asarray(z) for z in self.ref(tr))
        R = np.asarray(qrot(x[IQ]))
        v, om, rpm = x[IV], x[IW], x[IR]
        vb = R.T @ v
        self.by_now = R[:, 1]
        # sensors: the accelerometer as the velocity's difference (world), the
        # gyro, rpm -> thrust; the elevons from the servo model
        acc = np.zeros(3) if self.v_prev is None else (v - self.v_prev) / dt
        self.v_prev = v.copy()
        a_lpf = self.f_acc(acc)
        om_lpf = self.f_om(om)
        omd_lpf = (om_lpf - self.om_lpf_prev) / dt
        self.om_lpf_prev = om_lpf
        T_lpf = self.f_T(m.cT * rpm ** 2)
        d_lpf = self.f_d(self.servo)
        # outer loop: PD + feedforward, then INDI on the acceleration
        a_c = self.kx * (p_ref - x[IP]) + self.kv * (v_ref - v) + a_ref
        n = np.linalg.norm(a_c)
        if n > self.a_max:
            a_c *= self.a_max / n
        f_lpf = R @ m.force(T_lpf, d_lpf, vb)
        f_c = self.mass * (a_c - a_lpf) + f_lpf
        R_c, T_c = self.attitude_thrust(f_c, v, d_lpf.sum(), R[:, 1], self.psi_at(tr))
        # attitude PD with the reference's angular velocity (body)
        h = 0.01
        Rr0, Rr1 = self.ref_attitude(tr), self.ref_attitude(tr + h)
        om_ref = logm_so3(Rr0.T @ Rr1) / h
        om_ref = R.T @ Rr0 @ om_ref                       # into the body frame
        zeta = logm_so3(R.T @ R_c)
        omd_c = self.k_att * zeta + self.k_rate * (om_ref - om_lpf)
        # INDI on the angular acceleration
        m_lpf = m.moment(T_lpf, d_lpf, vb)
        m_c = self.J @ (omd_c - omd_lpf) + m_lpf
        T_rl, d_lr = m.actuators(m_c, T_c, vb, self.emax, self.T_max)
        # thrust -> rpm -> PWM, integral on the rpm error (the pack's sag)
        rpm_c = np.sqrt(T_rl / m.cT)
        self.i_rpm = np.clip(self.i_rpm + self.k_i * (rpm_c - rpm) * dt, -0.2, 0.2)
        pwm = np.clip(np.polyval(self.pwm_poly, rpm_c) + self.i_rpm, self.pwm_min, 1.0)
        # the servo model, for the next step's estimate
        P = self.P
        rate = np.clip((d_lr - self.servo) / P.servo_tau, -P.servo_rate, P.servo_rate)
        self.servo = np.clip(self.servo + rate * dt, -self.emax, self.emax)
        u = np.concatenate([d_lr, pwm])
        self.u_prev = u
        return u
