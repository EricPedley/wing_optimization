"""The tailsitter as a JAX plant, for model-based control (TinyMPC).

Same physics as SimITL's TailsitterPhysics::updatePhysics, minus Betaflight:
the aero is sim/wing_jax.py (held to the C++ by test_wing_equiv.py), and on top
of it the pieces the C++ adds -- servo lag + slew, the ESC delay and PWM
lowpass, the motor/prop rpm ODE, battery sag, motor reaction torque, rotor
gyroscopics, and the rigid body.

Frames, as in SimITL:
  world: the sim's world frame, y up (gravity -y).
  body:  aerospace axes, x forward (nose), y right wing, z down (belly).
State x (19):
  p (3) world position, v (3) world velocity, q (4) body->world quaternion
  (w, x, y, z), om (3) body rate, servo (2) elevon deg {left, right},
  rpm (2) {right, left}, pwmf (2) lowpassed PWM {right, left}.
Input u (4):
  servo command (2) elevon deg {left, right} (positive TE down),
  motor PWM (2) {right, left}, 0..1.

`step` is the discrete update the C++ makes (its order and its saturations);
`xdot` the smooth continuous model the controller is linearized from.
"""

import json
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from sim import wing_config, wing_jax as wj   # noqa: E402

G = 9.81
RHO = 1.225
NX, NU = 19, 4
IP, IV, IQ, IW, IS, IR, IF = (slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13),
                              slice(13, 15), slice(15, 17), slice(17, 19))
ESC_DELAY = 0.002
PWM_LPF_HZ = 100.0


# --- quaternions (w, x, y, z) -------------------------------------------------------

def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return jnp.stack([aw * bw - ax * bx - ay * by - az * bz,
                      aw * bx + ax * bw + ay * bz - az * by,
                      aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw])


def qrot(q):
    """Rotation matrix of a unit quaternion (body -> world)."""
    w, x, y, z = q
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot2q(R):
    """Quaternion of a rotation matrix (numpy)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.asarray(q, float)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


# sim body (x port, y dorsal, z nose) -> aero: the C++ SIM_TO_AERO
SIM_TO_AERO = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


class Plant:
    def __init__(self, path):
        with open(path) as f:
            doc = json.load(f)
        self.path = path
        self.model = wj.load(path)
        p = wing_config.load(path)
        self.mass = float(p.mass)
        self.I = jnp.asarray(p.inertia)
        self.Iinv = jnp.asarray(p.inv_inertia)
        cgX, cgZ = doc["cgX"], doc.get("cgZ", 0.0)
        mx = cgX - doc["motorXAft"]
        self.arm = jnp.array([[mx, doc["motorY"], doc.get("motorZ", 0.0) + cgZ],
                              [mx, -doc["motorY"], doc.get("motorZ", 0.0) + cgZ]])   # {right, left}
        sd = doc.get("motorSpinDir", {"right": 1, "left": -1})
        self.spin = jnp.array([sd["right"], sd["left"]], float)
        self.yaw_scale = doc.get("yawAuthorityScale", 1.0)
        self.thrust_scale = doc.get("thrustScale", 1.0)
        sv = doc["servo"]
        self.servo_tau = max(sv["tauSec"], 1e-4)
        self.servo_rate = sv["rateDps"]
        self.servo_deg_per_us = sv["degPerUs"]
        self.servo_sign = (sv["signL"], sv["signR"])
        self.servo_center = sv["centerUs"]
        self.servo_idx = (sv["indexL"], sv["indexR"])
        # the deflection limit: the wing's, or Betaflight's default servo range
        # (1000-2000 us) if that reaches less (a calibrated degPerUs)
        self.emax = min(doc.get("elevonMaxDeg", 30.0), sv["degPerUs"] * 500.0)
        mo, pr = doc["motor"], doc["propeller"]
        self.kv, self.R, self.I0 = mo["kv"], mo["r"], mo["i0"]
        self.Jp = max(pr["inertia"], 1e-8)
        self.D = doc["propDiameter"]
        self.ct = jnp.array([pr["ct"]["x"], pr["ct"]["y"], pr["ct"]["z"]])
        self.cp = jnp.array([pr["cp"]["x"], pr["cp"]["y"], pr["cp"]["z"]])
        bat = doc["battery"]
        self.cells = bat["cellCount"]
        self.vsag = bat.get("maxVoltageSag", 0.0)
        # the resistive pack (sim/battery_fit.py, as SimITL's tailsitter):
        # loaded V = open-circuit V - (R0 + R1) I at steady state, I the
        # motors' draw plus the avionics'.  vfull is the open-circuit voltage
        # (full, from the fitted curve, unless a caller sets it)
        self.Rb = (bat.get("internalResistance", 0.0) + bat.get("polarizationResistance", 0.0)) * self.cells
        self.I_av = doc.get("avionicsCurrent", 0.0)
        ocv = bat.get("ocv")
        self.vfull = (ocv["0"]["v"] if ocv else 4.2) * self.cells
        self._step = jax.jit(self._step_impl, static_argnums=(2,))
        self._xdot = jax.jit(self.xdot)

    # --- pieces --------------------------------------------------------------------

    def vbat(self, pwm, rpm):
        """The loaded (terminal) pack voltage at the motors' duties and rpm.
        Resistive: each winding draws (d V - rpm/kV) / R through its duty, so
        the pack's I R drop is linear in V and solved exactly.  Without a
        fitted resistance, the old maxVoltageSag x mean duty^2."""
        d = jnp.clip(jnp.asarray(pwm), 0.0, 1.0)
        if self.Rb > 0.0:
            e = jnp.asarray(rpm) / self.kv
            num = self.vfull + self.Rb * jnp.sum(d * e) / self.R - self.Rb * self.I_av
            den = 1.0 + self.Rb * jnp.sum(d * d) / self.R
            return jnp.maximum(1.0, num / den)
        pf = jnp.maximum(0.0, 0.5 * (d[0] + d[1]))
        return jnp.maximum(1.0, self.vfull - self.vsag * pf * pf)

    def prop(self, rpm, vax):
        """Thrust (N), torque (N m) and dQ/drpm for an rpm and axial inflow."""
        n, vd, D4 = rpm / 60.0, vax / self.D, self.D ** 4
        T = RHO * D4 * (self.ct[0] * n * n + self.ct[1] * n * vd + self.ct[2] * vd * vd) * self.thrust_scale
        qk = RHO * D4 * self.D / (2 * jnp.pi) * self.thrust_scale
        Q = qk * (self.cp[0] * n * n + self.cp[1] * n * vd + self.cp[2] * vd * vd)
        dQ = qk * (2 * self.cp[0] * n + self.cp[1] * vd) / 60.0
        return T, Q, dQ

    def motor_torque(self, volts, rpm):
        nm = 8.3 / self.kv
        tq = (volts - rpm / self.kv) / self.R * nm
        return tq - self.I0 * nm * jnp.tanh(rpm / 50.0)     # friction (smoothed sign)

    def loads(self, x):
        """Thrust per side, the wing+thrust force/moment (body), the motor torques."""
        q, om, rpm = x[IQ], x[IW], x[IR]
        R = qrot(q)
        vb = R.T @ x[IV]
        vax = vb[0] + jnp.cross(om, self.arm)[:, 0]
        T, Q, dQ = self.prop(rpm, vax)
        tm, ts = 0.5 * (T[0] + T[1]), 0.5 * self.yaw_scale * (T[0] - T[1])
        thr = jnp.stack([tm + ts, tm - ts])
        # the aero model's norms have no gradient at exactly zero airspeed (a
        # hover trim): evaluate 1e-5 m/s off it
        F, M = wj.forces_moments(self.model.w, self.model.s, vb + jnp.array([1e-5, 0.0, 0.0]),
                                 om, x[IS], thr)
        return R, vb, thr, F, M, Q, dQ

    def accel(self, x, mtorque):
        """World acceleration and body angular acceleration."""
        om, rpm = x[IW], x[IR]
        R, vb, thr, F, M, Q, dQ = self.loads(x)
        M = M.at[0].add(jnp.sum(-self.spin * mtorque))
        L = self.Jp * jnp.sum(self.spin * rpm) * 2 * jnp.pi / 60.0
        M = M - jnp.cross(om, jnp.array([L, 0.0, 0.0]))
        a = R @ F / self.mass + jnp.array([0.0, -G, 0.0])
        wd = self.Iinv @ (M - jnp.cross(om, self.I @ om))
        return a, wd, Q, dQ

    # --- continuous model (for linearization) --------------------------------------

    def xdot(self, x, u):
        servo_cmd, pwm = u[0:2], u[2:4]
        volts = x[IF] * self.vbat(x[IF], x[IR])
        mt = self.motor_torque(volts, x[IR])
        a, wd, Q, _ = self.accel(x, mt)
        q = x[IQ]
        qd = 0.5 * qmul(q, jnp.concatenate([jnp.zeros(1), x[IW]]))
        sd = (servo_cmd - x[IS]) / self.servo_tau
        rd = (mt - Q) * 60.0 / (2 * jnp.pi) / self.Jp
        fd = 2 * jnp.pi * PWM_LPF_HZ * (pwm - x[IF])
        return jnp.concatenate([x[IV], a, qd, wd, sd, rd, fd])

    # --- the C++ step ----------------------------------------------------------------

    def _step_impl(self, x, u, dt):
        """One TailsitterPhysics::updatePhysics.  u's PWM is the one the ESC sees
        now (already delayed by the caller: see Sim)."""
        servo_cmd = jnp.clip(u[0:2], -self.emax, self.emax)
        pwm = jnp.clip(u[2:4], 0.0, 1.0)
        rate = jnp.clip((servo_cmd - x[IS]) / self.servo_tau, -self.servo_rate, self.servo_rate)
        servo = jnp.clip(x[IS] + rate * dt, -self.emax, self.emax)
        e = 1.0 - jnp.exp(-dt * 2 * jnp.pi * PWM_LPF_HZ)
        pwmf = x[IF] + (pwm - x[IF]) * e
        volts = pwmf * self.vbat(pwmf, x[IR])
        rpm = x[IR]
        mt = self.motor_torque(volts, rpm)
        xs = x.at[IS].set(servo)
        # thrust/forces from the rpm before its update, as the C++ does
        a, wd, Q, dQ = self.accel(xs, mt)
        kM = 8.3 / (self.kv * self.kv * self.R)
        k = jnp.maximum(kM + dQ, 0.0)
        rpn = 60.0 / (2 * jnp.pi) / self.Jp
        rpm = rpm + (mt - Q) * rpn * dt / (1.0 + rpn * k * dt)
        v = x[IV] + a * dt
        om = x[IW] + wd * dt
        q = x[IQ]
        q = q + 0.5 * dt * qmul(q, jnp.concatenate([jnp.zeros(1), om]))
        q = q / jnp.linalg.norm(q)
        p = x[IP] + v * dt
        return jnp.concatenate([p, v, q, om, servo, rpm, pwmf])

    def step(self, x, u, dt):
        return self._step(jnp.asarray(x), jnp.asarray(u), float(dt))

    def rollout(self, x0, U, dt):
        """Open-loop: U (n, 4) at a step of dt each (no ESC delay)."""
        f = lambda x, u: (self._step_impl(x, u, dt),) * 2
        _, X = jax.lax.scan(f, jnp.asarray(x0), jnp.asarray(U))
        return X

    # --- helpers -----------------------------------------------------------------------

    def servo_us_to_deg(self, us, side):
        """Betaflight's servo output (us) -> elevon command deg, side 0 L, 1 R."""
        cmd = (np.clip(us, 500, 2500) - self.servo_center) * self.servo_sign[side] * self.servo_deg_per_us
        return np.clip(cmd, -self.emax, self.emax)

    def state_from_log(self, d, i):
        """The plant state at row i of a simitl-wing replay log."""
        Rsim = np.array([[d[f"r{a}{b}"][i] for b in range(3)] for a in range(3)])
        Raero = Rsim @ SIM_TO_AERO.T
        wW = np.array([d["wx"][i], d["wy"][i], d["wz"][i]])
        x = np.zeros(NX)
        x[IP] = [d["posx"][i], d["posy"][i], d["posz"][i]]
        x[IV] = [d["vx"][i], d["vy"][i], d["vz"][i]]
        x[IQ] = rot2q(Raero)
        x[IW] = Raero.T @ wW
        x[IS] = [d["elevL"][i], d["elevR"][i]]
        x[IR] = [d["rpm0"][i], d["rpm1"][i]]
        x[IF] = [d["m0"][i], d["m1"][i]]
        return x


class Sim:
    """The plant stepped at the C++ rate with the ESC transport delay: a
    command held for `ctrl_dt`, physics at `dt`."""

    def __init__(self, plant, dt=1.0 / 8000):
        self.p, self.dt = plant, dt
        self.nd = max(1, int(ESC_DELAY / dt))
        self.nsub, self._hold_j = None, None

    def _hold(self, x, buf, u, nsub):
        def body(c, _):
            x, buf = c
            pwm_now = buf[0]
            buf = jnp.concatenate([buf[1:], u[None, 2:4]], 0)
            x = self.p._step_impl(x, jnp.concatenate([u[0:2], pwm_now]), self.dt)
            return (x, buf), x
        (x, buf), X = jax.lax.scan(body, (x, buf), None, length=nsub)
        return x, buf, X

    def run(self, x0, controller, T, ctrl_dt, pwm0=None, hold=0.0):
        """Closed loop for T seconds; controller(t, x) -> u.  Returns times,
        states (at ctrl_dt) and inputs, from release.  With `hold`, the pose
        and motion are pinned at x0 for that long first while the controller
        and actuators run (as simitl-wing's --hold does)."""
        nsub = int(round(ctrl_dt / self.dt))
        if self.nsub != nsub:
            self.nsub = nsub
            self._hold_j = jax.jit(partial(self._hold, nsub=nsub))
        x = jnp.asarray(x0)
        pw = np.asarray(x0)[IF] if pwm0 is None else pwm0
        buf = jnp.tile(jnp.asarray(pw)[None, :], (self.nd, 1))
        ts, xs, us = [], [], []
        nh = int(round(hold / ctrl_dt))
        n = int(round(T / ctrl_dt))
        pin = np.r_[0:13]
        x0 = np.asarray(x0)
        for k in range(-nh, n):
            t = k * ctrl_dt
            u = np.asarray(controller(t, np.asarray(x)), float)
            if k >= 0:
                ts.append(t); xs.append(np.asarray(x)); us.append(u)
            x, buf, _ = self._hold_j(x, buf, jnp.asarray(u))
            if k < 0:
                x = x.at[pin].set(x0[pin])
            if not np.all(np.isfinite(np.asarray(x))):
                break
        return np.array(ts), np.array(xs), np.array(us)
