"""Rate control at airspeed: a Betaflight-style PID (the flown tune C) against
FlatINDI's inner loop used as a rate controller -- with and without the
airspeed estimate -- on the full plant (sim/mpc/plant.py, SimITL's physics)
in trimmed level flight, under roll and pitch doublets.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.rate [--speeds 5 10 15 18]

Betaflight frame: gyro = (p, -q, -r) deg/s of the plant's aero body rates;
+roll rolls right, +pitch is nose down, +yaw is nose left.  Mixer
(sim/fc/pod_abs_fc_diff.txt, CUSTOMAIRPLANE): elevon L = c (roll + pitch),
R = c (pitch - roll), c = 0.0697 deg per PID-sum unit (the SimITL fit in
sim/tunes/pod_abs_tune.json); PWM R/L = throttle +- 0.00094 yaw.

The PID is sim/wing_tune.step's loop (its P/I/D scales, gyro PT1s at 250 and
500 Hz, D-term PT1s at 75 and 150 Hz, D on the measurement) plus Betaflight's
feedforward at its defaults (the flown diff sets none) and the 500 PID-sum
limit; TPA is off, as flown.  It starts trimmed: I holds the trim's elevon.

RateINDI: INDI on the angular acceleration through the fitted moment model
(sim/flat_indi/phi_model.py with the airstream terms), the airframe's own
moment cancelled on the current airflow (NDI), servo lead, and the prop's
thrust with inflow -- given the true body airspeed, a scaled one, or none
(the hover model: what rate INDI without an airspeed estimate has).
"""

import argparse

import numpy as np
from scipy.optimize import least_squares

from sim.flat_indi.controller import Biquad, FlatINDI, qrot_np
from sim.flat_indi.phi_model import fit, fit_flight
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IF, IP, IQ, IR, IS, IV, IW, NX, Plant, Sim, rot2q
from sim.wing_tune import DTERM_LPF, GYRO_LPF, SD, SF, SI, SP

DT = 1e-3
C_ELEV, C_YAW, U_LIM = 0.0697, 0.00094, 500.0
TUNE_C = dict(P=(65, 60, 80), I=(80, 100, 0), D=(65, 50, 120), F=(120, 125, 120))       # roll, pitch, yaw
PROFILE3 = dict(P=(65, 100, 80), I=(80, 120, 0), D=(65, 60, 120), F=(120, 125, 120))    # the active profile
# the best of a grid on the 10-18 m/s cells (profile 3 scaled by P 3, I 4, D 2.5, F 2.5; noise-free sim)
RETUNED = {k: tuple(np.array(v, float) * m) for (k, v), m in zip(PROFILE3.items(), (3.0, 4.0, 2.5, 2.5))}


def bf_from_body(om):
    return np.degrees(np.array([om[0], -om[1], -om[2]]))


def body_from_bf(r):
    return np.radians(np.array([r[0], -r[1], -r[2]]))


def fwd_trim(P, V):
    """Level flight along world x at V: pitch, symmetric elevon, PWM, rpm."""
    def full(z):
        th, de, pwm, rpm = z[0], z[1], z[2], z[3] * 1e4
        c, s = np.cos(th), np.sin(th)
        R = np.column_stack([[c, s, 0.0], [0.0, 0.0, 1.0], [s, -c, 0.0]])
        x = np.zeros(NX)
        x[IQ] = rot2q(R); x[IV] = [V, 0.0, 0.0]
        x[IS] = [de, de]; x[IR] = [rpm, rpm]; x[IF] = [pwm, pwm]
        return x, np.array([de, de, pwm, pwm])

    def res(z):
        x, u = full(z)
        xd = np.asarray(P.xdot(x, u))
        return [xd[3], xd[4], xd[11], xd[15] / 1e4]

    best = None
    for th0 in (0.0, 0.1, 0.2):
        sol = least_squares(res, [th0, 0.0, 0.4, 1.8], bounds=([-0.6, -P.emax, 0.0, 0.0], [1.2, P.emax, 1.0, 6.0]))
        if best is None or sol.cost < best.cost:
            best = sol
    x, u = full(best.x)
    return x, u, best.x, float(np.sqrt(2 * best.cost))


class Doublets:
    """Roll then pitch doublets (BF deg/s), through Betaflight's PT3 rc smoothing."""

    def __init__(self, roll=150.0, pitch=100.0, f_rc=40.0):
        self.prog = [(0.3, 0.6, 0, roll), (0.6, 0.9, 0, -roll), (1.5, 1.8, 1, pitch), (1.8, 2.1, 1, -pitch)]
        k = 1 - np.exp(-DT * 2 * np.pi * f_rc * 1.9615)
        n = int(3.0 / DT) + 2
        raw = np.zeros((n, 3))
        for a, b, ax, v in self.prog:
            raw[int(round(a / DT)):int(round(b / DT)), ax] = v
        s1 = np.zeros(3); s2 = np.zeros(3); s3 = np.zeros(3)
        self.sp = np.zeros((n, 3))
        for i in range(n):
            s1 += k * (raw[i] - s1); s2 += k * (s1 - s2); s3 += k * (s2 - s3)
            self.sp[i] = s3
        self.T = 2.7

    def __call__(self, t):
        i = int(np.clip(round(t / DT), 0, len(self.sp) - 2))
        return self.sp[i], (self.sp[i + 1] - self.sp[i]) / DT


class BFPID:
    def __init__(self, P, x0, u0, ref, gains=TUNE_C, v_sched=None):
        """v_sched: (V0, lo, hi) -- every gain times (V0 / V)^2 clipped to
        [lo, hi], V the true airspeed at the start (the PID's way to use an
        airspeed estimate: gains against dynamic pressure, as TPA does with
        throttle).  The I term is primed after scaling."""
        self.P, self.ref = P, ref
        self.Kp, self.Ki, self.Kd, self.Kf = (np.asarray(gains[k], float) for k in "PIDF")
        if v_sched is not None:
            V0, lo, hi = v_sched
            sc = float(np.clip((V0 / max(np.linalg.norm(x0[IV]), 1e-3)) ** 2, lo, hi))
            self.Kp, self.Ki, self.Kd, self.Kf = (k * sc for k in (self.Kp, self.Ki, self.Kd, self.Kf))
        k = lambda hz: 1 - np.exp(-DT * 2 * np.pi * hz)
        self.kg1, self.kg2, self.kd1, self.kd2 = (k(h) for h in (*GYRO_LPF, *DTERM_LPF))
        self.g1 = np.zeros(3); self.g2 = np.zeros(3); self.d1 = np.zeros(3); self.d2 = np.zeros(3)
        self.dprev = np.zeros(3)
        self.thr = float(u0[2])
        # start trimmed: I holds the trim's elevon (pitch sum; roll and yaw zero)
        pitch0 = float(u0[0]) / C_ELEV
        self.integ = np.array([0.0, pitch0 / (self.Ki[1] * SI), 0.0])

    def __call__(self, t, x):
        sp, spd = self.ref(max(t, 0.0))
        w = bf_from_body(x[IW])
        self.g1 += self.kg1 * (w - self.g1); self.g2 += self.kg2 * (self.g1 - self.g2)
        self.d1 += self.kd1 * (self.g2 - self.d1); self.d2 += self.kd2 * (self.d1 - self.d2)
        e = sp - self.g2
        u = self.Kp * SP * e + self.Ki * SI * self.integ - self.Kd * SD * (self.d2 - self.dprev) / DT \
            + self.Kf * SF * spd
        self.dprev = self.d2.copy()
        sat = np.abs(u) >= U_LIM
        self.integ += np.where(sat & (np.sign(e) == np.sign(u)), 0.0, e * DT)     # no windup at the limit
        u = np.clip(u, -U_LIM, U_LIM)
        roll, pitch, yaw = u
        return np.array([C_ELEV * (roll + pitch), C_ELEV * (pitch - roll),
                         self.thr + C_YAW * yaw, self.thr - C_YAW * yaw])


class RateINDI(FlatINDI):
    """FlatINDI's inner loop alone: body-rate reference -> angular
    acceleration -> moment -> actuators, total thrust held at the trim's.
    airspeed: "true", a float (the estimate is that times the truth), None
    (no estimate: the model at zero airspeed), or (mode, scale) with the
    speed's magnitude times scale (a stand-in for Betaflight's speed
    estimate) and its direction from mode:
      "vector": the true direction;
      "nose":   along the body x axis (magnitude only);
      "accel":  angle of attack solved from the accelerometer -- the alpha at
                which the model's body normal force matches the measured
                specific force at that speed (no sideslip);
      "bf":     the magnitude from Betaflight's own speed estimate
                (sim/flat_indi/bf_speed.py, the flown settings; started at its
                steady state), along the nose; scale unused."""

    def __init__(self, P, x0, u0, ref, model, airspeed="true", k_rate=(150.0, 150.0, 75.0), **kw):
        super().__init__(P, x0, u0, lambda t: (np.zeros(3),) * 3, dt=DT, model=model, **kw)
        self.rate_ref, self.airspeed = ref, airspeed
        self.K = np.asarray(k_rate, float)
        R = qrot_np(x0[IQ])
        vb0 = self._vb_est(R.T @ x0[IV])
        self.T_trim = float(np.sum(self.thrust(x0[IR], vb0[0])))
        self.f_vb = Biquad(40.0, 1.0 / DT, vb0)
        self.vb0 = vb0
        self.f_T = Biquad(40.0, 1.0 / DT, self.thrust(x0[IR], vb0[0]))

    def _vb_est(self, vb):
        if self.airspeed is None:
            return np.zeros(3)
        if isinstance(self.airspeed, tuple):
            mode, scale = self.airspeed
            U = np.linalg.norm(vb) * scale
            if mode == "nose":
                return np.array([U, 0.0, 0.0])
            return vb * scale                                  # "vector"; "accel" starts from the truth
        return vb * (1.0 if self.airspeed == "true" else float(self.airspeed))

    def _estimate(self, x, R):
        vb_true = R.T @ x[IV]
        if isinstance(self.airspeed, tuple) and self.airspeed[0] == "bf":
            from sim.flat_indi.bf_speed import BFSpeed, pitch_bf
            vbat = float(self.P.vbat(x[IF], x[IR]))
            if getattr(self, "_bfs", None) is None:
                self._bfs = BFSpeed()
                self._bfs.v = self._bfs.steady(x[IF], pitch_bf(R), vbat)
            else:
                self._bfs.step(self.dt, np.asarray(self.u_prev[2:4]), pitch_bf(R), vbat)
            return np.array([self._bfs.v, 0.0, 0.0])
        if not (isinstance(self.airspeed, tuple) and self.airspeed[0] == "accel"):
            return self._vb_est(vb_true)
        U = np.linalg.norm(vb_true) * self.airspeed[1]
        # the accelerometer: specific force, body frame, filtered
        if getattr(self, "_v_prev", None) is None:
            self._v_prev = x[IV].copy()
            self._f_sf = Biquad(40.0, 1.0 / DT, R.T @ np.array([0.0, 9.81, 0.0]))
        sf = R.T @ ((x[IV] - self._v_prev) / DT + np.array([0.0, 9.81, 0.0]))
        self._v_prev = x[IV].copy()
        fz_meas = self.mass * self._f_sf(sf)[2]
        T_rl = self.thrust(x[IR], getattr(self, "_vb_last", np.array([U, 0.0, 0.0]))[0])
        fz = lambda a: self.m.force(T_rl, self.servo, U * np.array([np.cos(a), 0.0, np.sin(a)]))[2]
        lo, hi = np.radians(-15.0), np.radians(85.0)
        if U < 0.5:
            vb = np.zeros(3)
        else:
            # Fz falls (more lift, more negative) with alpha over this range
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if fz(mid) > fz_meas else (lo, mid)
            a = 0.5 * (lo + hi)
            vb = U * np.array([np.cos(a), 0.0, np.sin(a)])
        self._vb_last = vb
        return vb

    def __call__(self, t, x):
        x, dt, m = np.asarray(x), self.dt, self.m
        sp, spd = self.rate_ref(max(t, 0.0))
        om_ref, omd_ref = body_from_bf(sp), body_from_bf(spd)
        R = qrot_np(x[IQ])
        vb = self._estimate(x, R)
        om, rpm = x[IW], x[IR]
        om_lpf = self.f_om(om)
        omd_lpf = (om_lpf - self.om_lpf_prev) / dt
        self.om_lpf_prev = om_lpf
        T_lpf = self.f_T(self.thrust(rpm, vb[0]))
        d_lpf = self.f_d(self.servo)
        vb_lpf = self.f_vb(vb)
        omd_c = self.K * (om_ref - om) + omd_ref
        m_lpf = m.moment_act(T_lpf, d_lpf, vb_lpf) + m.moment_aero(vb_lpf, om_lpf)
        m_c = self.J @ (omd_c - omd_lpf) + m_lpf
        m_aero = m.moment_aero(vb, om)
        T_rl, d_lr = m.actuators(m_c, self.T_trim, vb, self.emax, self.T_max, m_aero=m_aero)
        if self.servo_lead:
            d_des = d_lr
            d_lr = np.clip(d_des + self.servo_lead * self.P.servo_tau * (d_des - self.d_prev) / dt, -self.emax, self.emax)
            self.d_prev = d_des
        rpm_c = self.rpm_for(T_rl, vb[0])
        self.i_rpm = np.clip(self.i_rpm + self.k_i * (rpm_c - rpm) * dt, -0.2, 0.2)
        pwm = np.clip(self.pwm_for(rpm_c, vb[0]) + self.i_rpm, self.pwm_min, 1.0)
        rate = np.clip((d_lr - self.servo) / self.P.servo_tau, -self.P.servo_rate, self.P.servo_rate)
        self.servo = np.clip(self.servo + rate * dt, -self.emax, self.emax)
        u = np.concatenate([d_lr, pwm])
        self.u_prev = u
        return u


class BFIndi(RateINDI):
    """RateINDI as the Betaflight port would run it: in Betaflight's units
    (gyro deg/s, output PID-sum per axis through the CUSTOMAIRPLANE mixer),
    with the actuator estimate kept in PID-sum units, a 3x3 effectiveness
    B (deg/s^2 per PID-sum unit) from the model at the current airspeed and
    thrust, and the airframe-moment NDI term as an angular acceleration.
    The reference for the C code."""

    def __init__(self, P, x0, u0, ref, model, tau_yaw=0.03, **kw):
        super().__init__(P, x0, u0, ref, model, **kw)
        self.thr = float(u0[2])
        self.tau_yaw = tau_yaw
        pitch0 = float(u0[0]) / C_ELEV
        self.act = np.array([0.0, pitch0, 0.0])           # actuator estimate, PID-sum units
        self.f_act = Biquad(40.0, 1.0 / DT, self.act.copy())
        self.cmd_prev = self.act.copy()
        self.Jinv = np.linalg.inv(self.J)
        self.S = np.diag([1.0, -1.0, -1.0])                # body <-> BF axes (deg scaling below)

    def mix(self, ps):
        roll, pitch, yaw = ps
        return np.array([C_ELEV * (roll + pitch), C_ELEV * (pitch - roll)]), \
            np.array([self.thr + C_YAW * yaw, self.thr - C_YAW * yaw])

    def thrust_of_pwm(self, pwm, vax):
        """Per-side thrust at steady rpm for a PWM (inverting pwm_for by bisection)."""
        out = []
        for p in pwm:
            lo, hi = 0.0, 60000.0
            for _ in range(40):
                r = 0.5 * (lo + hi)
                lo, hi = (r, hi) if self.pwm_for(np.array([r]), vax)[0] < p else (lo, r)
            out.append(float(self.thrust(np.array([lo]), vax)[0]))
        return np.array(out)

    def B_matrix(self, ps, vb):
        """d(omega_dot, BF deg/s^2) / d(PID-sum) at the actuator state ps."""
        m = self.m

        def omd(p):
            d_lr, pwm = self.mix(p)
            T = self.thrust_of_pwm(pwm, vb[0])
            return np.degrees(self.S @ (self.Jinv @ m.moment_act(T, d_lr, vb)))

        base = omd(ps)
        h = np.array([5.0, 5.0, 20.0])
        return np.column_stack([(omd(ps + h[i] * np.eye(3)[i]) - base) / h[i] for i in range(3)])

    def __call__(self, t, x):
        x, dt, m = np.asarray(x), self.dt, self.m
        sp, spd = self.rate_ref(max(t, 0.0))
        R = qrot_np(x[IQ])
        vb = self._estimate(x, R)
        om = x[IW]
        w = bf_from_body(om)
        om_lpf = self.f_om(om)
        wd_lpf = bf_from_body((om_lpf - self.om_lpf_prev) / dt)
        self.om_lpf_prev = om_lpf
        vb_lpf = self.f_vb(vb)
        act_lpf = self.f_act(self.act)
        # the airframe's moment now vs in the filtered (synchronised) signals
        aero = np.degrees(self.S @ (self.Jinv @ (m.moment_aero(vb, om) - m.moment_aero(vb_lpf, om_lpf))))
        if self._B is None or self._kB % 10 == 0:          # the effectiveness, at 100 Hz
            self._B = self.B_matrix(act_lpf, vb)
        self._kB += 1
        nu = np.degrees(self.K * np.radians(sp - w)) + spd
        cmd = act_lpf + np.linalg.solve(self._B, nu - wd_lpf - aero)
        cmd = np.clip(cmd, -U_LIM, U_LIM)
        out = cmd.copy()
        if self.servo_lead:
            out[:2] = cmd[:2] + self.servo_lead * self.P.servo_tau * (cmd[:2] - self.cmd_prev[:2]) / dt
            out = np.clip(out, -U_LIM, U_LIM)
        self.cmd_prev = cmd
        # the actuator estimate: elevons the servo model, yaw (thrust) a first-order lag
        rate = np.clip((out[:2] - self.act[:2]) / self.P.servo_tau, -self.P.servo_rate / C_ELEV,
                       self.P.servo_rate / C_ELEV)
        self.act[:2] = self.act[:2] + rate * dt
        self.act[2] += (out[2] - self.act[2]) * dt / self.tau_yaw
        d_lr, pwm = self.mix(out)
        return np.concatenate([d_lr, np.clip(pwm, self.pwm_min, 1.0)])

    _B, _kB = None, 0


class FwIndi:
    """The firmware's INDI_G_MODEL law (Betaflight flight/indi.c), line for line,
    with export_bf.constants: per axis u = act + (K (sp - gyro) - alpha - aero) / G,
    G_roll/pitch = E * (C_DT T + C_DVC U^2) from Betaflight's speed estimate U and
    per-motor thrust from rpm, aero = U * D_BF @ (gyro - gyro_filtered), yaw a
    fixed G; servo lead on the output; the actuator estimate is the output through
    the command filter and the servo lag (a PT1), as indi.c's chain."""

    def __init__(self, P, x0, u0, ref, k, K=(150.0, 150.0, 75.0), f_alpha=40.0, lead=0.5,
                 tau_ms=None, tau_yaw_ms=30.0, g_yaw=None, use_rpm=True):
        from sim.flat_indi.bf_speed import BFSpeed, pitch_bf
        self.P, self.ref, self.k = P, ref, k
        self.K = np.asarray(K, float)
        self.thr = float(u0[2])
        self.lead = lead
        tau = (P.servo_tau if tau_ms is None else tau_ms * 1e-3)
        self.tau = np.array([tau, tau, tau_yaw_ms * 1e-3])
        self.aA = 1 - np.exp(-DT / self.tau)
        self.g_yaw = k["G_YAW"] if g_yaw is None else g_yaw
        self.use_rpm = use_rpm
        u_trim = np.array([0.0, float(u0[0]) / C_ELEV, 0.0])
        self.act = u_trim.copy()
        self.f_alpha = Biquad(f_alpha, 1.0 / DT, np.zeros(3))
        self.f_cmd = Biquad(f_alpha, 1.0 / DT, u_trim.copy())
        self.f_gyro = Biquad(f_alpha, 1.0 / DT, np.zeros(3))
        self.f_lead = Biquad(f_alpha, 1.0 / DT, np.zeros(3))
        self.q_prev = np.zeros(3)
        self.u_prev = u_trim.copy()
        self.out_prev_pwm = np.array([self.thr, self.thr])
        self._pitch_bf = pitch_bf
        self.spd = BFSpeed()
        R = qrot_np(x0[IQ])
        self.spd.v = self.spd.steady(x0[IF], pitch_bf(R), float(P.vbat(x0[IF], x0[IR])))

    def G(self, rpm, U):
        k = self.k
        if self.use_rpm:
            n, vd = rpm / 60.0, U / k["PROP_D"]
            T = float(np.mean(k["RHO_D4"] * (k["CT"][0] * n * n + k["CT"][1] * n * vd + k["CT"][2] * vd * vd)))
        else:
            T = k["T_HOVER"]
        g = k["C_DT"] * max(T, 0.0) + k["C_DVC"] * U * U
        return np.array([k["E_ROLL"] * g, k["E_PITCH"] * g, self.g_yaw])

    def __call__(self, t, x):
        x = np.asarray(x)
        sp, _ = self.ref(max(t, 0.0))
        R = qrot_np(x[IQ])
        U = self.spd.step(DT, self.out_prev_pwm, self._pitch_bf(R), float(self.P.vbat(x[IF], x[IR])))
        q = bf_from_body(x[IW])
        alpha = self.f_alpha((q - self.q_prev) / DT)
        self.q_prev = q
        qf = self.f_gyro(q)
        aero = U * (self.k["D_BF"] @ (q - qf))
        G = np.maximum(self.G(x[IR], U), 1e-3)
        nu = self.K * (sp - q) if getattr(self, "nu_cmd", None) is None else self.nu_cmd(t, x, q)
        u = self.act + (nu - alpha - aero) / G
        u = np.clip(u, -U_LIM, U_LIM)
        out = u.copy()
        if self.lead:
            du = self.f_lead((u - self.u_prev) / DT)
            out[:2] = np.clip(u[:2] + self.lead * self.tau[:2] * du[:2], -U_LIM, U_LIM)
        self.u_prev = u
        self.act = self.act + self.aA * (self.f_cmd(out) - self.act)
        roll, pitch, yaw = out
        pwm = np.array([self.thr + C_YAW * yaw, self.thr - C_YAW * yaw])
        self.out_prev_pwm = pwm
        return np.array([C_ELEV * (roll + pitch), C_ELEV * (pitch - roll), *np.clip(pwm, 0.05, 1.0)])


def perturbed(P, servo_tau=1.0, elevon=1.0):
    """The plant with a slower servo or a different elevon effectiveness than
    the controllers' models (sim/rl/env.Perturbed)."""
    import jax.numpy as jnp
    from sim.rl.env import Perturbed
    one = jnp.asarray(1.0)
    prm = dict(mass=one, inertia=jnp.ones(3), thrust=one, servo_tau=jnp.asarray(servo_tau), servo_rate=one, kv=one,
               motor_r=one, prop_inertia=one, elevon=jnp.asarray(elevon), bat_r=one, vfull=jnp.asarray(P.vfull))
    z = jnp.zeros(3)
    return Perturbed(P, prm, (z, z, z))


def run(Pfly, ctrl, x0, ref, T):
    Ts, X, U = Sim(Pfly).run(x0, ctrl, T, DT)
    sp = np.array([ref(t)[0] for t in Ts])
    w = np.array([bf_from_body(x[IW]) for x in X])
    ok = len(Ts) == int(round(T / DT)) and np.all(np.isfinite(X)) and np.abs(w).max() < 1500
    e = w - sp
    bank = [np.degrees(np.arccos(np.clip(qrot_np(x[IQ])[:, 2] @ qrot_np(X[0][IQ])[:, 2], -1, 1))) for x in X]
    sat = np.mean(np.any(np.abs(U[:, :2]) >= Pfly.emax - 1e-6, axis=1))
    return dict(ok=bool(ok), rms=np.sqrt(np.mean(e[:, :2] ** 2, axis=0)), peak=np.abs(e[:, :2]).max(axis=0),
                sat=sat, T=Ts, w=w, sp=sp, U=U, bank=max(bank))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", nargs="*", type=float, default=[5.0, 10.0, 15.0, 18.0])
    a = ap.parse_args()
    P = Plant(F.WING)
    xs, us, _, _ = L.hover_trim(P)
    model = fit_flight(P)
    ref = Doublets()
    indi_kw = dict(f_lpf=40.0, servo_lead=0.5)
    ctrls = {
        "PID tune C": lambda x0, u0, P_: BFPID(P_, x0, u0, ref, TUNE_C),
        "PID profile 3": lambda x0, u0, P_: BFPID(P_, x0, u0, ref, PROFILE3),
        "PID retuned": lambda x0, u0, P_: BFPID(P_, x0, u0, ref, RETUNED),
        "PID retuned, V-sched": lambda x0, u0, P_: BFPID(P_, x0, u0, ref, {k: tuple(np.array(v) * 1.5) for k, v in
                                                                            RETUNED.items()}, v_sched=(15.0, 0.3, 3.0)),
        # its own best gain without the estimate (sweep: K 100, servo lead 1.0)
        "INDI, no airspeed": lambda x0, u0, P_: RateINDI(P, x0, u0, ref, model, airspeed=None, k_rate=(100.0, 100.0, 50.0),
                                                         f_lpf=40.0, servo_lead=1.0),
        "INDI + airspeed": lambda x0, u0, P_: RateINDI(P, x0, u0, ref, model, airspeed="true", **indi_kw),
        "INDI + airspeed x0.8": lambda x0, u0, P_: RateINDI(P, x0, u0, ref, model, airspeed=0.8, **indi_kw),
        "INDI + airspeed x1.2": lambda x0, u0, P_: RateINDI(P, x0, u0, ref, model, airspeed=1.2, **indi_kw),
    }
    cases = {"nominal": dict(), "servo 80 ms": dict(servo_tau=80 / 60), "elevon x0.7": dict(elevon=0.7),
             "elevon x1.4": dict(elevon=1.4)}
    print("rms rate error roll / pitch (deg/s) over the doublets; X = diverged.  "
          "Doublets: roll +-150, pitch +-100 deg/s")
    for V in a.speeds:
        x0, u0, z, r = fwd_trim(P, V)
        print(f"\n{V:g} m/s: trim pitch {np.degrees(z[0]):+.1f} deg, elevon {z[1]:+.1f} deg, PWM {z[2]:.2f}, "
              f"rpm {z[3] * 1e4:.0f} (residual {r:.1e})")
        print(f"  {'':22s}" + "".join(f"{c:>20s}" for c in cases))
        for name, make in ctrls.items():
            row = f"  {name:22s}"
            for cname, kw in cases.items():
                Pf = perturbed(P, **kw) if kw else P
                res = run(Pf, make(x0, u0, P), x0, ref, ref.T)
                row += f"{'X' if not res['ok'] else '%6.1f / %-6.1f' % tuple(res['rms']):>20s}"
            print(row, flush=True)


if __name__ == "__main__":
    main()
