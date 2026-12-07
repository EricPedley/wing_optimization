"""Robustness benchmark on the oblong figure-eight: FlatINDI against a
PufferLib recurrent policy, on the JAX plant at 8 kHz (sim/mpc/plant.py, the
plant FlatINDI was developed on -- not the C port the policy trained on).

Each episode is the planned lap from the benchmark start (the hover trim at
the lap's heading, plan.py's), lap + 1 s, with a randomized plant and
disturbances drawn at a scale f of sim/rl/env.py's Randomization (the same
distributions as the C env's ts_sample): mass, inertia, thrust, servo lag and
slew, motor kv / R, prop inertia, elevon effectiveness, pack resistance and
charge, ESC delay, mean wind, an OU gust, a constant force and torque, and
sensor noise on everything the controllers measure (position, velocity,
attitude, gyro, rpm).  f = 0 is the nominal plant with true state (plan.py's
setting).  Both controllers see the same episodes.

Metrics: crash rate (position error > 5 m, as oblong.fly, or non-finite),
then rms / max position error.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.bench \
        --policy ~/code/PufferLib-tailsitter/checkpoints/tailsitter/<run>/<step>.bin \
        [--hidden 256 --layers 3] [--episodes 24 --scale 1.0] [--only rnn|indi] [--workers 8]
"""

import argparse
import ctypes
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CTRL_DT = 0.004
SIM_DT = 1.0 / 8000
NSUB = int(round(CTRL_DT / SIM_DT))
ND_MAX = 48                     # ESC delay line (substeps): up to 6 ms
MAX_ERR = 5.0
PUFFER = os.path.expanduser("~/code/PufferLib-tailsitter")       # 4.0 port (tailsitter_wp lives here)
DATA = os.path.join(PUFFER, "ocean/tailsitter/tailsitter.dat")
# the tracking env's observation / action code: the PufferLib 5.0 sources (the
# same as the 4.0 port's, plus path following)
PUFFER5 = os.path.expanduser(os.environ.get("TS_PUFFER5", "~/code/PufferLib5"))


# --- episodes ---------------------------------------------------------------------------

FACTORS = ("model", "delay", "wind", "force", "noise")


def sample_episode(seed, f, nominal, factors=FACTORS):
    """The C env's ts_sample in numpy (log-uniform scales, uniform offsets).
    `factors` keeps only some of them (the rest nominal): model (the plant's
    parameters and the pack), delay (ESC), wind (mean + gust), force (the
    constant force and torque), noise (sensors).  The draws are the same
    whichever are kept."""
    ep = _sample(seed, f, nominal)
    one = lambda k: k in factors
    if not one("model"):
        ep["prm"] = {k: (np.ones_like(v) if k != "vfull" else np.asarray(nominal["vfull"])) for k, v in ep["prm"].items()}
    if not one("delay"):
        ep["nd"] = int(round(nominal["esc_delay"] / SIM_DT))
    if not one("wind"):
        ep["wind_mean"], ep["gust_std"] = np.zeros(3), 0.0
    if not one("force"):
        ep["f_ext"], ep["m_ext"] = np.zeros(3), np.zeros(3)
    if not one("noise"):
        ep["noise"] = {k: 0.0 for k in ep["noise"]}
    ep["factors"] = ",".join(factors)
    return ep


def _sample(seed, f, nominal):
    rng = np.random.default_rng(seed)
    logu = lambda k, n=None: np.exp(rng.uniform(-np.log(k) * f, np.log(k) * f, n))
    prm = dict(mass=logu(1.10), inertia=logu(1.25, 3), thrust=logu(1.05), servo_tau=logu(1.5),
               servo_rate=logu(1.3), kv=logu(1.05), motor_r=logu(1.2), prop_inertia=logu(1.3),
               elevon=logu(1.3), bat_r=logu(1.5),
               vfull=nominal["vfull"] + f * (rng.uniform(3.7, 4.2) - nominal["vfull"]))
    delay = nominal["esc_delay"] + f * (rng.uniform(0.001, 0.004) - nominal["esc_delay"])
    return dict(seed=seed, f=f, prm={k: np.asarray(v, float) for k, v in prm.items()},
                wind_mean=f * rng.uniform(-1.0, 1.0, 3), f_ext=f * rng.uniform(-0.03, 0.03, 3),
                m_ext=f * rng.uniform(-0.0008, 0.0008, 3), gust_std=0.5 * f, gust_tau=0.5,
                nd=int(np.clip(round(delay / SIM_DT), 1, ND_MAX)),
                noise=dict(gyro=0.05 * f, att=0.01 * f, pos=0.02 * f, vel=0.05 * f, rpm=200.0 * f))


# --- the RNN policy (PufferLib 4.0 MinGRU, numpy) -------------------------------------------

class MinGRUPolicy:
    """Encoder (linear, no bias) -> MinGRU layers with highway -> linear
    (action means + value); deterministic action tanh(mean).  Weights are
    PufferLib's saved master weights: encoder (H, obs), decoder (A + 1, H),
    logstd (A), then each layer (3H, H), in registration order, each at a
    16-byte-aligned offset of the training precision (bf16: 8 elements)."""

    def __init__(self, path, obs, act, hidden, layers, bf16=False):
        w = np.fromfile(path, np.float32)
        al = 8 if bf16 else 4
        shapes = [(hidden, obs), (act + 1, hidden), (act,)] + [(3 * hidden, hidden)] * layers
        out, off = [], 0
        for s in shapes:
            off = (off + al - 1) // al * al
            n = int(np.prod(s))
            seg = w[off:off + n]
            if len(seg) < n:         # bf16 builds drop the padding from the saved length
                seg = np.r_[seg, np.zeros(n - len(seg), np.float32)]
            out.append(seg.reshape(s).astype(np.float64))
            off += n
        if not bf16 and off != len(w):
            raise ValueError(f"{path}: {len(w)} weights, layout needs {off} (check --hidden/--layers)")
        self.We, self.Wd, self.logstd = out[0], out[1], out[2]
        self.Wl = out[3:]
        self.act, self.hidden, self.layers = act, hidden, layers
        self.reset()

    def reset(self):
        self.h = np.zeros((self.layers, self.hidden))

    def __call__(self, o):
        x = self.We @ o
        for i, W in enumerate(self.Wl):
            c = W @ x
            hid, gate, proj = c[:self.hidden], c[self.hidden:2 * self.hidden], c[2 * self.hidden:]
            g = np.where(hid >= 0, hid + 0.5, 1.0 / (1.0 + np.exp(-hid)))
            z = 1.0 / (1.0 + np.exp(-gate))
            s = self.h[i] + z * (g - self.h[i])
            self.h[i] = s
            p = 1.0 / (1.0 + np.exp(-proj))
            x = p * s + (1.0 - p) * x
        y = self.Wd @ x
        return np.tanh(y[:self.act]), y[self.act]


class EnvLib:
    """The C env's observation and action mapping (bench_lib.c)."""

    def __init__(self, act_el, act_pwm, cflags=()):
        src = os.path.join(PUFFER5, "ocean/tailsitter/bench_lib.c")
        tag = "_".join(f.strip("-") for f in cflags)
        so = os.path.join(tempfile.gettempdir(), f"libtsbench_{os.getpid()}{tag}.so")
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", *cflags, "-o", so, src, "-lm"])
        self.lib = ctypes.CDLL(so)
        self.lib.tsb_load.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
        self.n_obs = self.lib.tsb_load(DATA.encode(), act_el, act_pwm)
        dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
        self.lib.tsb_obs.argtypes = [dp, ctypes.c_int, fp, fp]
        self.lib.tsb_command.argtypes = [fp, ctypes.c_int, dp]
        self.lib.tsb_obs_follow.argtypes = [dp, fp, ctypes.c_int, fp]
        self.lib.tsb_command_follow.argtypes = [fp, dp]

    def reset(self):
        self.lib.tsb_reset()
        self.lib.tsb_follow_reset()

    def obs_follow(self, x, a_prev, sync):
        """The obs at the episode's own reference phase, advanced a control step
        per call (and re-phased to the airframe with sync)."""
        x = np.ascontiguousarray(x, np.float64)
        a = np.ascontiguousarray(a_prev, np.float32)
        o = np.zeros(self.n_obs, np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.tsb_obs_follow(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), a.ctypes.data_as(fp),
                                int(sync), o.ctypes.data_as(fp))
        return o.astype(np.float64)

    def command_follow(self, a):
        a = np.ascontiguousarray(a, np.float32)
        u = np.zeros(4)
        self.lib.tsb_command_follow(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                    u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return u

    def obs(self, x, k, a_prev):
        x = np.ascontiguousarray(x, np.float64)
        a = np.ascontiguousarray(a_prev, np.float32)
        o = np.zeros(self.n_obs, np.float32)
        fp = ctypes.POINTER(ctypes.c_float)
        self.lib.tsb_obs(x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), k, a.ctypes.data_as(fp),
                         o.ctypes.data_as(fp))
        return o.astype(np.float64)

    def command(self, a, k):
        a = np.ascontiguousarray(a, np.float32)
        u = np.zeros(4)
        self.lib.tsb_command(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), k,
                             u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return u


class RNNController:
    """follow: the reference phase is the episode's own, advanced each call and
    (sync) re-phased to the airframe's progress (the env's ref_sync); else the
    clock's.  Call it once per control step."""

    def __init__(self, policy, lib, follow=False, sync=False):
        self.pi, self.lib, self.follow, self.sync = policy, lib, follow, sync
        self.a_prev = np.zeros(4)
        lib.reset()

    def __call__(self, t, x):
        if self.follow:
            a, _ = self.pi(self.lib.obs_follow(x, self.a_prev, self.sync))
            self.a_prev = a
            return self.lib.command_follow(a)
        k = int(round(t / CTRL_DT))
        a, _ = self.pi(self.lib.obs(x, k, self.a_prev))
        self.a_prev = a
        return self.lib.command(a, k)


# --- one episode -------------------------------------------------------------------------

_W = {}


def _setup():
    """Per-process: the plant, the reference, FlatINDI's model, the jitted physics."""
    if _W:
        return _W
    import jax
    import jax.numpy as jnp
    from sim.flat_indi.oblong import with_heading
    from sim.flat_indi.phi_model import fit_flight
    from sim.flat_indi.controller import FlatINDI
    from sim.flat_indi.plan import make_feasible, make_traj, thrust_max_table
    from sim.mpc import fig8 as F
    from sim.mpc import linearize as L
    from sim.mpc.plant import ESC_DELAY, Plant
    from sim.rl.env import Perturbed

    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    model = fit_flight(P)
    traj = make_traj()
    planner = FlatINDI(P, with_heading(xs0, traj.psi(0.0)), us, traj, model=model, heading="ref")
    traj.fit_time(make_feasible(planner, thrust_max_table(P)))
    xs = with_heading(xs0, traj.psi(0.0))

    def hold(x, buf, u, prm, wind, f_ext, m_ext, nd):
        Pp = Perturbed(P, prm, (wind, f_ext, m_ext))

        def body(c, _):
            x, buf = c
            pwm_now = buf[ND_MAX - nd]
            buf = jnp.concatenate([buf[1:], u[None, 2:4]], 0)
            x = Pp._step_impl(x, jnp.concatenate([u[0:2], pwm_now]), SIM_DT)
            return (x, buf), None

        (x, buf), _ = jax.lax.scan(body, (x, buf), None, length=NSUB)
        return x, buf

    _W.update(P=P, xs=np.asarray(xs), us=np.asarray(us), traj=traj, model=model, hold=jax.jit(hold),
              FlatINDI=FlatINDI, nominal=dict(vfull=float(P.vfull), esc_delay=ESC_DELAY))
    return _W


def make_controller(kind, W, pol_args):
    if kind == "indi":
        return W["FlatINDI"](W["P"], W["xs"], W["us"], W["traj"], model=W["model"], heading="ref", f_lpf=40.0,
                             servo_lead=0.5, k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3)
    if "lib" not in W:
        W["lib"] = EnvLib(pol_args["act_el"], pol_args["act_pwm"])
    pi = MinGRUPolicy(pol_args["path"], W["lib"].n_obs, 4, pol_args["hidden"], pol_args["layers"],
                      bf16=pol_args.get("bf16", False))
    return RNNController(pi, W["lib"])


def measure(x, ep, rng):
    """What the controllers see: the state with the episode's sensor noise."""
    from sim.mpc.plant import qmul
    n = ep["noise"]
    if not any(v > 0 for v in n.values()):
        return x
    y = x.copy()
    y[0:3] += n["pos"] * rng.normal(size=3)
    y[3:6] += n["vel"] * rng.normal(size=3)
    y[10:13] += n["gyro"] * rng.normal(size=3)
    y[15:17] += n["rpm"] * rng.normal(size=2)
    th = n["att"] * rng.normal(size=3)
    a = np.linalg.norm(th) + 1e-12
    y[6:10] = np.asarray(qmul(y[6:10], np.r_[np.cos(a / 2), np.sin(a / 2) * th / a]))
    return y


def run_episode(kind, ep, pol_args=None, laps_extra=1.0, record=False):
    W = _setup()
    import jax.numpy as jnp
    traj = W["traj"]
    T = traj.period + laps_extra
    n = int(round(T / CTRL_DT))
    ctrl = make_controller(kind, W, pol_args)
    rng = np.random.default_rng(10_000 + ep["seed"])
    x = W["xs"].copy()
    p0, v0, _ = traj(0.0)
    x[0:3], x[3:6] = p0, v0
    buf = jnp.tile(jnp.asarray(x[17:19])[None, :], (ND_MAX, 1))
    prm = {k: jnp.asarray(v) for k, v in ep["prm"].items()}
    f_ext, m_ext = jnp.asarray(ep["f_ext"]), jnp.asarray(ep["m_ext"])
    gust = ep["gust_std"] * rng.normal(size=3)
    ag = np.exp(-CTRL_DT / ep["gust_tau"])
    errs, crashed, path = [], False, []
    xj = jnp.asarray(x)
    for k in range(n):
        t = k * CTRL_DT
        xn = np.asarray(xj)
        e = np.linalg.norm(xn[0:3] - traj(t)[0])
        if not np.all(np.isfinite(xn)) or e > MAX_ERR:
            crashed = True
            break
        errs.append(e)
        u = np.asarray(ctrl(t, measure(xn, ep, rng)), float)
        if record:
            path.append(np.r_[t, xn[0:3], traj(t)[0], u])
        gust = ag * gust + ep["gust_std"] * np.sqrt(1 - ag * ag) * rng.normal(size=3)
        xj, buf = W["hold"](xj, buf, jnp.asarray(u), prm, jnp.asarray(ep["wind_mean"] + gust), f_ext, m_ext,
                            ep["nd"])
    e = np.array(errs)
    extra = dict(path=np.array(path)) if record else {}
    return dict(**extra, kind=kind, seed=ep["seed"], f=ep["f"], crashed=crashed, flown=len(e) * CTRL_DT / T,
                rms=float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan"),
                max=float(e.max()) if len(e) else float("nan"))


def _job(args):
    import os
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    return run_episode(*args)


def summarize(rows, label):
    r = [x for x in rows]
    crash = np.mean([x["crashed"] for x in r])
    ok = [x for x in r if not x["crashed"]]
    rms_ok = np.mean([x["rms"] for x in ok]) if ok else float("nan")
    max_ok = np.mean([x["max"] for x in ok]) if ok else float("nan")
    flown = np.mean([x["flown"] for x in r])
    print(f"{label:28s} crash {crash * 100:5.1f}% ({sum(x['crashed'] for x in r)}/{len(r)})  "
          f"lap flown {flown * 100:5.1f}%  survivors: rms {rms_ok:.3f} m, max {max_ok:.2f} m", flush=True)
    return dict(label=label, crash=float(crash), flown=float(flown), rms=float(rms_ok), max=float(max_ok), n=len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--act-el", type=float, default=25.0)
    ap.add_argument("--act-pwm", type=float, default=0.4)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--scale", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--only", default=None, choices=["rnn", "indi"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", default=None, help="json of the per-episode results")
    ap.add_argument("--factors", default=",".join(FACTORS), help="comma list of " + ", ".join(FACTORS))
    a = ap.parse_args()
    kinds = [k for k in ("indi", "rnn") if (a.only in (None, k)) and (k == "indi" or a.policy)]
    pol = dict(path=a.policy, hidden=a.hidden, layers=a.layers, bf16=a.bf16, act_el=a.act_el, act_pwm=a.act_pwm)
    from sim.mpc.plant import ESC_DELAY
    nominal = dict(vfull=4.251, esc_delay=ESC_DELAY)
    jobs = []
    for f in a.scale:
        neps = 1 if f == 0.0 else a.episodes
        for i in range(neps):
            ep = sample_episode(a.seed0 + i, f, nominal, tuple(a.factors.split(",")))
            for k in kinds:
                jobs.append((k, ep, pol))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s")
    out = []
    for f in a.scale:
        for k in kinds:
            out.append(summarize([r for r in rows if r["kind"] == k and r["f"] == f], f"{k} @ scale {f:g}"))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(summary=out, episodes=rows, args=vars(a)), fh, indent=1)


if __name__ == "__main__":
    main()
