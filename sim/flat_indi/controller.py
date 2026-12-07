"""Tal & Karaman's global incremental controller (arXiv 2207.13218, Sec. IV)
on our tailsitter, with the control model of phi_model.py.

  position/velocity PD + reference acceleration         -> a_c
  INDI on linear acceleration (measured, filtered)        -> the model force f_c
  the differential-flatness force inversion (closed form) -> attitude R_c, thrust T_c
  attitude PD + the reference's angular velocity          -> angular acceleration
  INDI on angular acceleration (filtered gyro derivative) -> the model moment m_c
  the model's moment inversion                            -> thrusts, elevons
  thrust -> rpm -> PWM: the prop's thrust with axial inflow inverted, the
  motor equation at that rpm and inflow, and an integral on the measured rpm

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


def qrot_np(q):
    """Rotation matrix of a unit quaternion (w, x, y, z), body -> world (numpy:
    plant.qrot is JAX, and an eager JAX call per control step is ~ms)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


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
                 k_i_rpm=5e-5, pwm_min=0.05, fit_speed=(0.0, 4.0), heading="fixed", v_blend=(2.0, 6.0),
                 k_att_fast=None, k_rate_fast=None, v_sched=(2.0, 6.0),
                 rate_raw=False, ndi_aero=True, servo_lead=0.0):
        """ref(t) -> (p, v, a), our world frame.  heading: the flat output psi --
        "fixed" holds the trim's, "ref" the trajectory's, "air" the span across
        the forecast air velocity (wind_at; the trajectory's below v_blend), "velocity" turns the span perpendicular to the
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
        self.nose_now = MW.T @ R0[:, 0]
        self.heading, self.v_blend = heading, v_blend
        # attitude gains scheduled with airspeed (hover -> fast), as the PID's
        # TPA: the wing is statically unstable in pitch at cruise alpha (a ~17
        # rad/s divergence at 10 m/s in this model), which the hover gains
        # cannot hold through the servo lag
        self.k_att_fast = self.k_att if k_att_fast is None else np.asarray(k_att_fast, float)
        self.k_rate_fast = self.k_rate if k_rate_fast is None else np.asarray(k_rate_fast, float)
        self.v_sched = v_sched
        # rate_raw: the attitude loop's rate term on the unfiltered gyro (as a
        # rate PID's), the filtered one kept for the INDI increment only, where
        # it must stay phase-matched with the actuator estimate
        self.rate_raw = rate_raw
        # ndi_aero: with a fitted airframe moment (model.Wa), cancel it on the
        # current airstream and rates, not the filtered ones -- INDI then only
        # absorbs what the model misses, instead of all of it a filter-and-servo
        # lag late
        self.ndi_aero = ndi_aero
        # servo_lead k: command d + k tau dd/dt (k = 1 inverts the first-order
        # servo), the phase lead a rate PID's D-term has and an INDI loop
        # through a 60 ms servo lacks
        self.servo_lead, self.d_prev = servo_lead, self.xs[IS].copy()
        self._pwm_map(P)
        fs = 1.0 / dt
        rpm0 = self.xs[IR]
        self.f_acc = Biquad(f_lpf, fs, np.zeros(3))
        self.f_om = Biquad(f_lpf, fs, np.zeros(3))
        self.f_T = Biquad(f_lpf, fs, self.thrust(rpm0, 0.0))
        self.f_d = Biquad(f_lpf, fs, self.xs[IS])
        self.f_vb = Biquad(f_lpf, fs, np.zeros(3))
        self.servo = self.xs[IS].copy()                   # the elevon estimate {L, R}
        self.v_prev, self.om_lpf_prev, self.i_rpm = None, np.zeros(3), np.zeros(2)
        self.u_prev = self.us.copy()
        self.log = None                                   # a list to record each step into
        # wind (our world frame, m/s): None is still air.  wind_now: the wind
        # acting now (set by the caller each step; an airspeed sensor / wind
        # estimate); the aero model then sees the air velocity v - w, the
        # tracking stays on the ground.  wind_at(t): a forecast (smooth), for
        # the reference attitude and its rates, and with wind_lead > 0 the
        # attitude command is solved for the wind that far ahead (the servo lag)
        self.wind_now, self.wind_at, self.wind_lead = None, None, 0.0
        # robustness knobs (off by default): T_floor, the least total thrust
        # commanded, as a fraction of the weight (the model's airframe force,
        # extrapolated far outside its fitted envelope in a gust, can claim the
        # props are not needed while the airframe falls); air_max, the airspeed
        # (m/s) the model is shown at most (the wind's part scaled down past it)
        self.T_floor, self.air_max = 0.0, None
        # alt_priority: when the acceleration command saturates (a_max), keep
        # its vertical part and shrink the horizontal (the ground is below)
        self.alt_priority = False

    # --- powertrain maps ----------------------------------------------------------------
    # The paper uses T = cT w^2.  Our props lose most of their thrust at cruise
    # (at 11 m/s the rpm cT w^2 asks for makes *negative* thrust), so thrust is
    # the prop model with axial inflow, T = rho D^4 (ct0 n^2 + ct1 n J' + ct2 J'^2)
    # (the thrust-stand fit, sim/propulsion_fit.py), from measured rpm and the
    # airspeed along the axis -- both available on the aircraft.

    def prop(self, rpm, vax):
        """Thrust and torque per side: plant.Plant.prop in numpy."""
        P = self.P
        n, vd, D4 = np.asarray(rpm, float) / 60.0, vax / P.D, P.D ** 4
        ct, cp = np.asarray(P.ct), np.asarray(P.cp)
        T = 1.225 * D4 * (ct[0] * n * n + ct[1] * n * vd + ct[2] * vd * vd) * P.thrust_scale
        Q = 1.225 * D4 * P.D / (2 * np.pi) * P.thrust_scale * (cp[0] * n * n + cp[1] * n * vd + cp[2] * vd * vd)
        return T, Q

    def vbat(self, pwm, rpm):
        """Plant.vbat in numpy (the resistive pack)."""
        P = self.P
        d = np.clip(np.asarray(pwm, float), 0.0, 1.0)
        if P.Rb > 0.0:
            e = np.asarray(rpm, float) / P.kv
            num = P.vfull + P.Rb * np.sum(d * e) / P.R - P.Rb * P.I_av
            return max(1.0, num / (1.0 + P.Rb * np.sum(d * d) / P.R))
        return max(1.0, P.vfull - P.vsag * (0.5 * d.sum()) ** 2)

    def thrust(self, rpm, vax):
        return self.prop(np.atleast_1d(rpm), vax)[0]

    def rpm_for(self, T, vax):
        """Invert the prop's quadratic for rpm (n = rpm / 60), per side."""
        P = self.P
        k = 1.225 * P.D ** 4 * P.thrust_scale
        ct = np.asarray(P.ct)
        vd = vax / P.D
        a, b, c = k * ct[0], k * ct[1] * vd, k * ct[2] * vd * vd
        T = np.asarray(T, float)
        disc = np.maximum(b * b - 4 * a * (c - T), 0.0)
        return 60.0 * np.maximum((-b + np.sqrt(disc)) / (2 * a), 0.0)

    def pwm_for(self, rpm, vax):
        """The PWM holding rpm at that inflow: the motor equation, at the pack
        voltage the last command drew."""
        P = self.P
        Q = self.prop(rpm, vax)[1]
        nm = 8.3 / P.kv
        volts = rpm / P.kv + P.R * (Q / nm + P.I0 * np.tanh(rpm / 50.0))
        vb = self.vbat(self.u_prev[2:4], rpm)
        return volts / vb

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
        if self.heading == "ref":                     # the trajectory's own yaw (sim/minsnap.py)
            return self.ref.psi(t)
        if self.heading == "air":
            # weathervane: the span across the (forecast) air velocity, so the
            # airflow stays in the nose-belly plane instead of loading the span;
            # the trajectory's yaw where the air is slow (v_blend, doubled angle:
            # the span is an axis)
            va = np.asarray(self.ref(t)[1]) - (self.wind_at(t) if self.wind_at is not None else 0.0)
            aN = MW @ va
            lo, hi = self.v_blend
            x = np.clip((np.hypot(aN[0], aN[1]) - lo) / (hi - lo), 0.0, 1.0)
            w = x * x * (3 - 2 * x)
            c = w * np.exp(2j * np.arctan2(aN[1], aN[0])) + (1 - w) * np.exp(2j * self.ref.psi(t))
            return 0.5 * np.angle(c)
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

    def attitude_thrust(self, f, v, dsum, by_hint, psi=None, nose_hint=None):
        """Attitude (body -> our world) and total thrust making the model force
        f (our world) at air velocity v (the ground velocity in still air),
        with the elevon sum dsum (deg)."""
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
            sc = Rp[:, 1] @ (MW @ by_hint)              # the hint is in our world frame, Rp in NED
            if best is None or sc > best[0]:
                best = (sc, phi, Rp)
        _, phi, Rp = best
        fq, vq = Rp.T @ fN, Rp.T @ vN
        U = np.linalg.norm(vq)
        eta = (m.kz - m.c_dT * dsum / 2) / m.kx
        sx = eta * (fq[0] + m.c_DV * U * vq[0]) - m.c_dV * dsum * U * vq[0] - m.c_LV * U * vq[2] - fq[2]
        sz = eta * (fq[2] + m.c_DV * U * vq[2]) - m.c_dV * dsum * U * vq[2] + m.c_LV * U * vq[0] + fq[0]
        th = np.arctan2(sx, sz)
        Tof = lambda t: (np.cos(t) * fq[0] - np.sin(t) * fq[2]
                         + m.c_DV * U * (np.cos(t) * vq[0] - np.sin(t) * vq[2])) / m.kx
        if nose_hint is None:
            # theirs: the branch with T >= 0
            t = th if Tof(th) >= 0 else th + np.pi
        else:
            # the branch nearest the current nose.  Where the wing carries the
            # weight the required thrust is ~0 and "T >= 0" flips the nose by
            # 180 deg on noise; continuity does not (T is clipped at 0)
            nN = MW @ nose_hint
            t = max((th, th + np.pi), key=lambda u: (Rp @ Ry(u + m.alpha0))[:, 0] @ nN)
        T = Tof(t)
        RN = Rp @ Ry(t + m.alpha0)              # theta = theta_bar + alpha0 (their Eq.)
        return MW.T @ RN, max(T, 0.0)

    def ref_attitude(self, t):
        p, v, a = self.ref(t)
        f = self.mass * (np.asarray(a) - GVEC)
        v = np.asarray(v) - (self.wind_at(t) if self.wind_at is not None else 0.0)    # the air velocity
        # the branch nearest the airframe's current span, as the feedback's
        return self.attitude_thrust(f, v, self.xs[IS].sum(), self.by_now, self.psi_at(t),
                                    nose_hint=self.nose_now)[0]

    # --- the loop ---------------------------------------------------------------------------

    def __call__(self, t, x):
        x, dt, m = np.asarray(x), self.dt, self.m
        tr = max(t, 0.0)
        p_ref, v_ref, a_ref = (np.asarray(z) for z in self.ref(tr))
        R = qrot_np(x[IQ])
        v, om, rpm = x[IV], x[IW], x[IR]
        w = np.zeros(3) if self.wind_now is None else np.asarray(self.wind_now, float)
        if self.air_max is not None and np.linalg.norm(w) > 0:
            # trust the wind only up to an airspeed the model was fitted for
            va = v - w
            if np.linalg.norm(va) > self.air_max and np.linalg.norm(v) < self.air_max:
                lo, hi = 0.0, 1.0
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if np.linalg.norm(v - mid * w) <= self.air_max else (lo, mid)
                w = lo * w
        vb = R.T @ (v - w)                                # the airflow, body
        self.by_now, self.nose_now = R[:, 1], R[:, 0]
        # sensors: the accelerometer as the velocity's difference (world), the
        # gyro, rpm -> thrust; the elevons from the servo model
        acc = np.zeros(3) if self.v_prev is None else (v - self.v_prev) / dt
        self.v_prev = v.copy()
        a_lpf = self.f_acc(acc)
        om_lpf = self.f_om(om)
        omd_lpf = (om_lpf - self.om_lpf_prev) / dt
        self.om_lpf_prev = om_lpf
        T_lpf = self.f_T(self.thrust(rpm, vb[0]))
        d_lpf = self.f_d(self.servo)
        # outer loop: PD + feedforward, then INDI on the acceleration
        a_c = self.kx * (p_ref - x[IP]) + self.kv * (v_ref - v) + a_ref
        n = np.linalg.norm(a_c)
        if n > self.a_max:
            if self.alt_priority:
                ay = np.clip(a_c[1], -self.a_max, self.a_max)          # world y is up
                h = a_c.copy(); h[1] = 0.0
                hn = np.linalg.norm(h)
                room = np.sqrt(max(self.a_max ** 2 - ay ** 2, 0.0))
                if hn > room:
                    h *= room / hn
                a_c = h; a_c[1] = ay
            else:
                a_c *= self.a_max / n
        f_lpf = R @ m.force(T_lpf, d_lpf, vb)
        f_c = self.mass * (a_c - a_lpf) + f_lpf
        # solved for the air velocity (with a forecast, the wind a servo lag ahead)
        w_c = self.wind_at(tr + self.wind_lead) if (self.wind_at is not None and self.wind_lead > 0) else w
        R_c, T_c = self.attitude_thrust(f_c, v - w_c, d_lpf.sum(), R[:, 1], self.psi_at(tr), nose_hint=R[:, 0])
        T_c = max(T_c, self.T_floor * self.mass * 9.81)
        # attitude PD with the reference's angular velocity (body)
        h = 0.01
        Rr0, Rr1 = self.ref_attitude(tr), self.ref_attitude(tr + h)
        om_ref = logm_so3(Rr0.T @ Rr1) / h
        om_ref = R.T @ Rr0 @ om_ref                       # into the body frame
        zeta = logm_so3(R.T @ R_c)
        xs_ = np.clip((np.linalg.norm(vb) - self.v_sched[0]) / (self.v_sched[1] - self.v_sched[0]), 0.0, 1.0)
        k_att = self.k_att + (self.k_att_fast - self.k_att) * xs_
        k_rate = self.k_rate + (self.k_rate_fast - self.k_rate) * xs_
        omd_c = k_att * zeta + k_rate * (om_ref - (om if self.rate_raw else om_lpf))
        # INDI on the angular acceleration
        vb_lpf = self.f_vb(vb)
        m_lpf = m.moment_act(T_lpf, d_lpf, vb_lpf) + m.moment_aero(vb_lpf, om_lpf)
        m_c = self.J @ (omd_c - omd_lpf) + m_lpf
        m_aero = m.moment_aero(vb, om) if self.ndi_aero else m.moment_aero(vb_lpf, om_lpf)
        T_rl, d_lr = m.actuators(m_c, T_c, vb, self.emax, self.T_max, m_aero=m_aero)
        if self.servo_lead:
            d_des = d_lr
            d_lr = np.clip(d_des + self.servo_lead * self.P.servo_tau * (d_des - self.d_prev) / dt, -self.emax, self.emax)
            self.d_prev = d_des
        # thrust -> rpm -> PWM, integral on the rpm error (the pack's sag)
        rpm_c = self.rpm_for(T_rl, vb[0])
        self.i_rpm = np.clip(self.i_rpm + self.k_i * (rpm_c - rpm) * dt, -0.2, 0.2)
        pwm = np.clip(self.pwm_for(rpm_c, vb[0]) + self.i_rpm, self.pwm_min, 1.0)
        # the servo model, for the next step's estimate
        P = self.P
        rate = np.clip((d_lr - self.servo) / P.servo_tau, -P.servo_rate, P.servo_rate)
        self.servo = np.clip(self.servo + rate * dt, -self.emax, self.emax)
        u = np.concatenate([d_lr, pwm])
        if self.log is not None:
            self.log.append(dict(t=t, omd_c=omd_c, omd=omd_lpf, m_c=m_c, m_lpf=m_lpf, zeta=zeta, om_ref=om_ref,
                                 T_c=T_c, T_rl=T_rl, d_lr=d_lr, d_est=self.servo.copy(), vb=vb, a_c=a_c, a=a_lpf,
                                 f_c=f_c, f_lpf=f_lpf, pwm=pwm))
        self.u_prev = u
        return u
