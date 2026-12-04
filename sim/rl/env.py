"""The tailsitter as a reinforcement-learning environment: the TinyMPC position
task (sim/mpc/fig8.py) on the same plant (sim/mpc/plant.py), with domain
randomization of the model and of the disturbances.

Pure JAX in the gymnax/PureJaxRL style: `reset(key)` and `step(state, action)`
are functions of arrays only, so a batch of environments is one `jax.vmap` and
a whole rollout one `jax.lax.scan`, on the GPU next to the policy.  Episodes
reset themselves when they end (`step` returns the first observation of the
next one, and `done`).

The plant is not modified: `Perturbed` is a shallow copy of a `Plant` whose
parameters are (traced) arrays drawn per episode, plus three hooks the base
model has no notion of -- wind (aero sees the air-relative velocity), an
external force and torque (a CG / trim / gust error the controller must
reject), and elevon effectiveness.  Physics runs at `sim_dt` (SimITL's 8 kHz
by default) with the ESC transport delay; the policy acts at `ctrl_dt`
(250 Hz, as the MPC).

Task: track p_ref(t) = c + Ry(psi) [ax sin wt, 0, ay sin 2wt] (world, y up),
the MPC benchmark's figure-eight, with ax = ay = 0 a position hold.  Episodes
start at the reference with a random attitude error (the recovery scenarios
of sim/mpc/scenarios.py) and velocity.

Observation (what the flight controller has, not the servo positions or the
ESC's PWM lowpass, as the MPC's `drop`): p - p_ref, v - v_ref, v_ref (world),
the body->world rotation matrix, body rates, motor rpm (bidirectional
DShot), the previous action -- with sensor noise.  Action (4, in [-1, 1]):
elevon L, R and PWM R, L about the hover trim.

Reward: the MPC's stage cost (fig8.PosTinyMPC's Q and R) mapped into (0, 1]
by exp(-J), so that surviving always pays and a crash (which ends the
episode) never does.
"""

from dataclasses import dataclass, field, replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sim.mpc import linearize as L
from sim.mpc.plant import ESC_DELAY, G, IF, IP, IQ, IR, IS, IV, IW, NX, Plant, qmul, qrot

WING = "sim/wings/pod_abs_trim.json"


# --- the randomized plant -------------------------------------------------------------

class Perturbed(Plant):
    """`base` with the episode's parameters `prm` (a dict of arrays, see
    `sample_params`) and the disturbances `dist` (wind, force, torque)."""

    def __init__(self, base, prm, dist):
        self.__dict__.update(base.__dict__)
        s = prm
        self.mass = base.mass * s["mass"]
        self.I = base.I * jnp.outer(jnp.sqrt(s["inertia"]), jnp.sqrt(s["inertia"]))
        self.Iinv = jnp.linalg.inv(self.I)
        self.thrust_scale = base.thrust_scale * s["thrust"]
        self.servo_tau = base.servo_tau * s["servo_tau"]
        self.servo_rate = base.servo_rate * s["servo_rate"]
        self.kv = base.kv * s["kv"]
        self.R = base.R * s["motor_r"]
        self.Jp = base.Jp * s["prop_inertia"]
        self.vfull = s["vfull"]
        self.Rb = base.Rb * s["bat_r"]
        self._resistive = base.Rb > 0.0
        self.k_elev = s["elevon"]
        self.wind, self.f_ext, self.m_ext = dist

    def vbat(self, pwm, rpm):
        # the base's branch on Rb, decided on the base's (concrete) value
        if self._resistive:
            d = jnp.clip(jnp.asarray(pwm), 0.0, 1.0)
            e = jnp.asarray(rpm) / self.kv
            num = self.vfull + self.Rb * jnp.sum(d * e) / self.R - self.Rb * self.I_av
            den = 1.0 + self.Rb * jnp.sum(d * d) / self.R
            return jnp.maximum(1.0, num / den)
        return Plant.vbat(self, pwm, rpm)

    def loads(self, x):
        # aero sees the air, not the ground, velocity; the elevons their effectiveness
        return Plant.loads(self, x.at[IV].add(-self.wind).at[IS].multiply(self.k_elev))

    def accel(self, x, mtorque):
        a, wd, Q, dQ = Plant.accel(self, x, mtorque)
        return a + self.f_ext / self.mass, wd + self.Iinv @ self.m_ext, Q, dQ


# --- configuration --------------------------------------------------------------------

@dataclass(frozen=True)
class Randomization:
    """Ranges for the per-episode model and disturbance draws.  Scales are
    log-uniform in [1/k, k] (`k` the field); the rest uniform in +-value.
    `none()` is the nominal model (for checking against the MPC)."""
    mass: float = 1.10
    inertia: float = 1.25           # per axis, independently
    thrust: float = 1.05
    servo_tau: float = 1.5
    servo_rate: float = 1.3
    kv: float = 1.05
    motor_r: float = 1.2
    prop_inertia: float = 1.3
    elevon: float = 1.3             # the effectiveness the pod_abs logs moved by 2x
    bat_r: float = 1.5
    # open-circuit V per cell.  Hover PWM is 0.69 on a full pack; heavy x
    # weak props x 3.7 V puts it near 0.85 -- 3.5 V left the MPC no headroom
    cell_v: tuple = (3.7, 4.2)
    esc_delay: tuple = (0.001, 0.004)   # s
    # pod_abs_trim (77 g) in hover: full elevon throw is ~3 mN m of pitch,
    # and a 3.5 m/s belly wind alone asks ~2.9 mN m and a 34 deg lean
    wind_mean: float = 1.0          # m/s, each world axis
    wind_gust: float = 0.5          # m/s, the OU gust's stationary std
    gust_tau: float = 0.5           # s
    force: float = 0.03             # N, constant per episode (each axis): ~4% of the weight
    torque: float = 0.0008          # N m, constant per episode (each axis): a ~1 mm CG error at hover thrust
    gyro_noise: float = 0.05        # rad/s, std
    att_noise: float = 0.01         # rad, std (small-angle, per axis)
    pos_noise: float = 0.02         # m
    vel_noise: float = 0.05         # m/s
    rpm_noise: float = 200.0        # rpm

    @staticmethod
    def none():
        return Randomization(mass=1.0, inertia=1.0, thrust=1.0, servo_tau=1.0, servo_rate=1.0, kv=1.0, motor_r=1.0,
                             prop_inertia=1.0, elevon=1.0, bat_r=1.0, cell_v=(None, None),
                             esc_delay=(ESC_DELAY, ESC_DELAY), wind_mean=0.0, wind_gust=0.0, force=0.0, torque=0.0,
                             gyro_noise=0.0, att_noise=0.0, pos_noise=0.0, vel_noise=0.0, rpm_noise=0.0)


@dataclass(frozen=True)
class Task:
    """The reference family and the episode start."""
    T: float = 6.0                   # s per episode
    p_fig8: float = 0.7              # probability of a figure-eight (else a position hold)
    period: tuple = (3.0, 8.0)       # s, the figure-eight's
    amp_x: tuple = (0.3, 1.2)        # m, long axis
    amp_y: tuple = (0.2, 0.6)        # m, short axis (twice as fast)
    # peak reference acceleration (m/s^2): amplitudes are shrunk to it.  The
    # MPC benchmark's 3 s lap peaks at 10.5 (the short axis), past what a sagged
    # pack can lean for; raise it for a capability study
    acc_max: float = 5.0
    # the start.  Mild by default: under the full randomization the MPC crashes
    # 1/12 episodes from a calm start, 5/12 from this one, 9/12 from 60 deg /
    # 2 rad/s / 1 m/s / 1 m (sim/rl/check_mpc.py) -- raise them as a curriculum
    hold_offset: float = 0.5         # m, start-to-setpoint distance for a hold (each axis)
    att0_deg: float = 20.0           # max initial attitude error (random axis)
    vel0: float = 0.3                # m/s, initial velocity (each axis)
    rate0: float = 0.5               # rad/s, initial body rate (each axis)
    max_pos_err: float = 3.0         # m: beyond is a crash, as fig8.fly
    max_tilt_deg: float = 150.0      # nose from vertical (fig8 uses 90 from a level start)
    # the MPC's stage cost (fig8.PosTinyMPC defaults): p, v, phi, om; elevon (deg), pwm
    q_p: tuple = (3e4, 3e4, 3e4)
    q_v: tuple = (4.0, 4.0, 4.0)
    q_phi: tuple = (40.0, 10.0, 40.0)
    q_om: tuple = (8.0, 64.0, 8.0)
    r_elevon: float = 1e-3
    r_pwm: float = 2.0
    cost_scale: float = 1.0 / 3e3    # J -> reward: exp(-scale J); 1/e at ~0.32 m of position error
    r_rate: float = 0.02             # action-rate penalty (per unit action change, squared)


@dataclass(frozen=True)
class Config:
    wing: str = WING
    sim_dt: float = 1.0 / 8000
    ctrl_dt: float = 0.004
    task: Task = field(default_factory=Task)
    rand: Randomization = field(default_factory=Randomization)
    pwm_min: float = 0.05


# --- state ----------------------------------------------------------------------------

class Ref(NamedTuple):
    c: jax.Array        # (3) centre
    ax: jax.Array
    ay: jax.Array
    w: jax.Array        # rad/s
    psi: jax.Array      # heading of the long axis about world y


class EnvState(NamedTuple):
    x: jax.Array        # plant state (19)
    buf: jax.Array      # (nd_max, 2) the PWMs in flight to the ESCs
    t: jax.Array
    ref: Ref
    prm: dict
    nd: jax.Array       # this episode's ESC delay in physics steps
    wind_mean: jax.Array
    gust: jax.Array
    f_ext: jax.Array
    m_ext: jax.Array
    a_prev: jax.Array
    key: jax.Array
    ret: jax.Array      # running return and length, for logging
    length: jax.Array


def ref_pv(ref, t):
    """Reference position and velocity at t."""
    s, c = jnp.sin(ref.w * t), jnp.cos(ref.w * t)
    s2, c2 = jnp.sin(2 * ref.w * t), jnp.cos(2 * ref.w * t)
    cp, sp = jnp.cos(ref.psi), jnp.sin(ref.psi)
    Ry = jnp.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    p = ref.c + Ry @ jnp.stack([ref.ax * s, 0.0, ref.ay * s2])
    v = Ry @ jnp.stack([ref.ax * ref.w * c, 0.0, 2 * ref.ay * ref.w * c2])
    return p, v


def ref_pva(ref, t):
    """Reference position, velocity and acceleration at t."""
    p, v = ref_pv(ref, t)
    s, s2 = jnp.sin(ref.w * t), jnp.sin(2 * ref.w * t)
    cp, sp = jnp.cos(ref.psi), jnp.sin(ref.psi)
    Ry = jnp.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    a = Ry @ jnp.stack([-ref.ax * ref.w ** 2 * s, 0.0, -4 * ref.ay * ref.w ** 2 * s2])
    return p, v, a


def _rotvec(q_ref, q):
    dq = qmul(q_ref * jnp.array([1.0, -1.0, -1.0, -1.0]), q)
    dq = jnp.where(dq[0] < 0, -dq, dq)
    s = jnp.linalg.norm(dq[1:])
    return dq[1:] * jnp.where(s > 1e-9, 2 * jnp.arctan2(s, dq[0]) / jnp.maximum(s, 1e-9), 2.0)


def _axis_angle_q(axis, ang):
    axis = axis / jnp.linalg.norm(axis)
    return jnp.concatenate([jnp.cos(ang / 2)[None], jnp.sin(ang / 2) * axis])


def _logu(key, k, shape=()):
    return jnp.exp(jax.random.uniform(key, shape, minval=-np.log(k), maxval=np.log(k)))


# --- the environment ------------------------------------------------------------------

class TailsitterEnv:
    obs_dim = 27
    act_dim = 4

    def __init__(self, cfg=Config(), plant=None, trim=None):
        self.cfg = cfg
        self.P = plant or Plant(cfg.wing)
        xs, us, _, _ = trim or L.hover_trim(self.P)
        self.xs, self.us = jnp.asarray(xs), jnp.asarray(us)
        self.nsub = int(round(cfg.ctrl_dt / cfg.sim_dt))
        self.nd_max = max(1, int(round(max(cfg.rand.esc_delay[1], ESC_DELAY) / cfg.sim_dt)))
        e = self.P.emax
        pw = float(us[2])
        self.a_lo = jnp.array([-e, -e, cfg.pwm_min, cfg.pwm_min])
        self.a_hi = jnp.array([e, e, 1.0, 1.0])
        # action -> command: elevons +-emax about trim; PWM down to pwm_min and
        # up to 1 about trim (piecewise-linear, so a = 0 is exactly the trim)
        self._pwm_dn, self._pwm_up = pw - cfg.pwm_min, 1.0 - pw
        t = cfg.task
        self.Q = jnp.asarray(np.r_[t.q_p, t.q_v, t.q_phi, t.q_om])
        self.R = jnp.asarray([t.r_elevon] * 2 + [t.r_pwm] * 2)
        self.n_steps = int(round(t.T / cfg.ctrl_dt))

    # --- helpers --------------------------------------------------------------------

    def command(self, a):
        """Policy action in [-1, 1]^4 -> the plant input u (elevon deg, PWM)."""
        a = jnp.clip(a, -1.0, 1.0)
        el = self.us[0:2] + a[0:2] * self.P.emax
        pw = self.us[2:4] + jnp.where(a[2:4] < 0, self._pwm_dn, self._pwm_up) * a[2:4]
        return jnp.clip(jnp.concatenate([el, pw]), self.a_lo, self.a_hi)

    def action(self, u):
        """The inverse of `command` (for driving the env with an MPC's u)."""
        u = jnp.clip(jnp.asarray(u), self.a_lo, self.a_hi)
        el = (u[0:2] - self.us[0:2]) / self.P.emax
        d = u[2:4] - self.us[2:4]
        pw = d / jnp.where(d < 0, self._pwm_dn, self._pwm_up)
        return jnp.concatenate([el, pw])

    def sample_params(self, key):
        r = self.cfg.rand
        k = jax.random.split(key, 12)
        ncell = self.P.cells
        if r.cell_v[0] is None:
            vfull = jnp.asarray(self.P.vfull)
        else:
            vfull = jax.random.uniform(k[10], (), minval=r.cell_v[0], maxval=r.cell_v[1]) * ncell
        return dict(mass=_logu(k[0], r.mass), inertia=_logu(k[1], r.inertia, (3,)), thrust=_logu(k[2], r.thrust),
                    servo_tau=_logu(k[3], r.servo_tau), servo_rate=_logu(k[4], r.servo_rate), kv=_logu(k[5], r.kv),
                    motor_r=_logu(k[6], r.motor_r), prop_inertia=_logu(k[7], r.prop_inertia),
                    elevon=_logu(k[8], r.elevon), bat_r=_logu(k[9], r.bat_r), vfull=vfull)

    def sample_ref(self, key, p0):
        t = self.cfg.task
        k = jax.random.split(key, 6)
        fig8 = jax.random.uniform(k[0]) < t.p_fig8
        period = jax.random.uniform(k[1], (), minval=t.period[0], maxval=t.period[1])
        ax = jax.random.uniform(k[2], (), minval=t.amp_x[0], maxval=t.amp_x[1])
        ay = jax.random.uniform(k[3], (), minval=t.amp_y[0], maxval=t.amp_y[1])
        psi = jax.random.uniform(k[4], (), minval=-np.pi, maxval=np.pi)
        off = jax.random.uniform(k[5], (3,), minval=-t.hold_offset, maxval=t.hold_offset)
        w = 2 * np.pi / period
        k_acc = jnp.minimum(1.0, t.acc_max / jnp.maximum(ax * w * w, 4 * ay * w * w))
        ax, ay = ax * k_acc, ay * k_acc
        # a figure-eight starts at p0 (sin 0 = 0); a hold is offset from it
        c = jnp.where(fig8, p0, p0 + off)
        return Ref(c=c, ax=jnp.where(fig8, ax, 0.0), ay=jnp.where(fig8, ay, 0.0), w=w, psi=psi)

    def reset(self, key):
        cfg, t, r = self.cfg, self.cfg.task, self.cfg.rand
        k = jax.random.split(key, 10)
        prm = self.sample_params(k[0])
        ref = self.sample_ref(k[1], jnp.zeros(3))
        # the start: the trim at the reference, rotated about a random axis
        ax = jax.random.normal(k[2], (3,))
        ang = jnp.radians(t.att0_deg) * jax.random.uniform(k[3])
        x = self.xs.at[IP].set(jnp.zeros(3))
        x = x.at[IQ].set(qmul(x[IQ], _axis_angle_q(ax, ang)))
        x = x.at[IV].set(jax.random.uniform(k[4], (3,), minval=-t.vel0, maxval=t.vel0))
        x = x.at[IW].set(jax.random.uniform(k[5], (3,), minval=-t.rate0, maxval=t.rate0))
        nd = jnp.round(jax.random.uniform(k[6], (), minval=r.esc_delay[0], maxval=r.esc_delay[1])
                       / cfg.sim_dt).astype(jnp.int32)
        nd = jnp.clip(nd, 1, self.nd_max)
        buf = jnp.tile(self.xs[IF][None, :], (self.nd_max, 1))
        wind_mean = jax.random.uniform(k[7], (3,), minval=-r.wind_mean, maxval=r.wind_mean)
        gust = r.wind_gust * jax.random.normal(k[8], (3,))
        kf, km = jax.random.split(k[9])
        f_ext = jax.random.uniform(kf, (3,), minval=-r.force, maxval=r.force)
        m_ext = jax.random.uniform(km, (3,), minval=-r.torque, maxval=r.torque)
        s = EnvState(x=x, buf=buf, t=jnp.zeros(()), ref=ref, prm=prm, nd=nd, wind_mean=wind_mean, gust=gust,
                     f_ext=f_ext, m_ext=m_ext, a_prev=jnp.zeros(4), key=key, ret=jnp.zeros(()),
                     length=jnp.zeros((), jnp.int32))
        return s, self.observe(s, jax.random.fold_in(key, 1))

    def observe(self, s, key):
        r = self.cfg.rand
        x = s.x
        p_ref, v_ref = ref_pv(s.ref, s.t)
        k = jax.random.split(key, 5)
        Rm = qrot(x[IQ])
        # attitude noise as a small body rotation
        dth = r.att_noise * jax.random.normal(k[0], (3,))
        Rm = Rm @ qrot(_axis_angle_q(dth + jnp.array([1e-12, 0.0, 0.0]), jnp.linalg.norm(dth)))
        ep = x[IP] - p_ref + r.pos_noise * jax.random.normal(k[1], (3,))
        ev = x[IV] - v_ref + r.vel_noise * jax.random.normal(k[2], (3,))
        om = x[IW] + r.gyro_noise * jax.random.normal(k[3], (3,))
        rpm = (x[IR] - self.xs[IR]) / 1e4 + r.rpm_noise / 1e4 * jax.random.normal(k[4], (2,))
        return jnp.concatenate([ep, ev, v_ref, Rm.reshape(-1), om / 5.0, rpm, s.a_prev])

    def cost(self, s, u):
        """The MPC's stage cost at the state (before the step) and input."""
        x = s.x
        p_ref, v_ref = ref_pv(s.ref, s.t)
        e = jnp.concatenate([x[IP] - p_ref, x[IV] - v_ref, _rotvec(self.xs[IQ], x[IQ]), x[IW]])
        du = u - self.us
        return jnp.sum(self.Q * e * e) + jnp.sum(self.R * du * du)

    def _physics(self, s, u):
        """One control period of physics: the command held, the PWM through
        the ESC delay line, the gust an OU process sampled once per period."""
        cfg, r = self.cfg, self.cfg.rand
        kg, key = jax.random.split(s.key)
        a = jnp.exp(-cfg.ctrl_dt / r.gust_tau)
        gust = a * s.gust + r.wind_gust * jnp.sqrt(1 - a * a) * jax.random.normal(kg, (3,))
        P = Perturbed(self.P, s.prm, (s.wind_mean + gust, s.f_ext, s.m_ext))
        idx = self.nd_max - s.nd

        def body(c, _):
            x, buf = c
            buf = jnp.concatenate([buf[1:], u[None, 2:4]], 0)
            x = P._step_impl(x, jnp.concatenate([u[0:2], buf[idx]]), cfg.sim_dt)
            return (x, buf), None

        (x, buf), _ = jax.lax.scan(body, (s.x, s.buf), None, length=self.nsub)
        return s._replace(x=x, buf=buf, gust=gust, key=key)

    def step(self, s, action):
        """(state, obs, reward, done, info); on done the state and obs are the
        next episode's first (auto-reset), info has the finished episode's."""
        t = self.cfg.task
        u = self.command(action)
        J = self.cost(s, u)
        da = action - s.a_prev
        reward = jnp.exp(-t.cost_scale * J) - t.r_rate * jnp.sum(da * da)
        s2 = self._physics(s, u)
        s2 = s2._replace(t=s.t + self.cfg.ctrl_dt, a_prev=jnp.clip(action, -1, 1), length=s.length + 1)
        x = s2.x
        p_ref, _ = ref_pv(s2.ref, s2.t)
        nose_up = qrot(x[IQ])[1, 0]
        crashed = (~jnp.all(jnp.isfinite(x))) | (jnp.linalg.norm(x[IP] - p_ref) > t.max_pos_err) \
            | (nose_up < jnp.cos(jnp.radians(t.max_tilt_deg)))
        timeout = s2.length >= self.n_steps
        reward = jnp.where(crashed, 0.0, reward)
        done = crashed | timeout
        ret = s.ret + reward
        info = dict(crashed=crashed, timeout=timeout & ~crashed, ep_return=ret, ep_length=s2.length,
                    cost=J, done=done)
        # a non-finite state must not reach the policy or the next scan step
        s2 = s2._replace(x=jnp.where(jnp.all(jnp.isfinite(x)), x, s.x), ret=ret)
        key_next = jax.random.split(s2.key)[0]
        s_reset, o_reset = self.reset(key_next)
        s_cont = s2._replace(key=jax.random.fold_in(s2.key, 7))
        o_cont = self.observe(s_cont, jax.random.fold_in(s2.key, 3))
        s_out = jax.tree.map(lambda a, b: jnp.where(done, a, b), s_reset, s_cont)
        o_out = jnp.where(done, o_reset, o_cont)
        return s_out, o_out, reward, done, info


def nominal(cfg=Config(), **kw):
    """The environment with no randomization (the MPC's setting)."""
    return TailsitterEnv(replace(cfg, rand=Randomization.none()), **kw)
