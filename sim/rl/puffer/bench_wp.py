"""Waypoint racing on the JAX plant at 8 kHz: a recurrent policy given only
the next K of plan.py's sparse waypoints (PufferLib ocean/tailsitter_wp: the
planner replaced) against FlatINDI flying plan.py's min-snap lap -- both
scored through the same gates (bench_lib.c: a plane through each waypoint,
passed within the radius).

One lap from the start podium (the hover trim at waypoint 0) through gates
1..18 (18 the finish, on the start).  Episodes as bench.py (randomized plant,
disturbances, sensor noise at a scale; true state without --noise).

Per controller: failures (a crash -- > 5 m off the planned lap for FlatINDI, >
corridor from the leg for the policy, non-finite -- or a gate missed), lap
time of the clean laps, mean / max gate error.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.bench_wp --policy PATH \
        [--hidden 256 --layers 2] [--episodes 24 --scale 0 0.5 1.0] [--factors ...] [--only rnn|indi]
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

from sim.rl.puffer import bench as B

CORRIDOR = 5.0
T_MAX = 40.0


class WPLib:
    def __init__(self, act_el, act_pwm, radius):
        src = os.path.join(B.PUFFER, "ocean/tailsitter_wp/bench_lib.c")
        so = os.path.join(tempfile.gettempdir(), f"libtswp_{os.getpid()}.so")
        subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, src, "-lm"])
        L = ctypes.CDLL(so)
        dp, fp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)
        L.tsw_load.argtypes = [ctypes.c_char_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        L.tsw_obs.argtypes = [dp, fp, fp]
        L.tsw_command.argtypes = [fp, dp]
        L.tsw_gate.argtypes = [dp, dp, dp]
        self.n_obs = L.tsw_load(B.DATA.encode(), act_el, act_pwm, radius)
        self.n_wp = L.tsw_n_wp()
        self.L, self.dp, self.fp = L, dp, fp

    def reset(self):
        self.L.tsw_reset()

    def obs(self, x, a_prev):
        x = np.ascontiguousarray(x, np.float64)
        a = np.ascontiguousarray(a_prev, np.float32)
        o = np.zeros(self.n_obs, np.float32)
        self.L.tsw_obs(x.ctypes.data_as(self.dp), a.ctypes.data_as(self.fp), o.ctypes.data_as(self.fp))
        return o.astype(np.float64)

    def command(self, a):
        a = np.ascontiguousarray(a, np.float32)
        u = np.zeros(4)
        self.L.tsw_command(a.ctypes.data_as(self.fp), u.ctypes.data_as(self.dp))
        return u

    def gate(self, p0, p1):
        out = np.zeros(4)
        self.L.tsw_gate(np.ascontiguousarray(p0, np.float64).ctypes.data_as(self.dp),
                        np.ascontiguousarray(p1, np.float64).ctypes.data_as(self.dp), out.ctypes.data_as(self.dp))
        return int(out[0]), out[1], int(out[2]), out[3]


_LIB = {}


def run(kind, ep, pol, radius=1.0, record=False):
    W = B._setup()
    import jax.numpy as jnp
    if "lib" not in _LIB:
        _LIB["lib"] = WPLib(pol["act_el"], pol["act_pwm"], radius)
    lib = _LIB["lib"]
    lib.reset()
    traj = W["traj"]
    if kind == "indi":
        ctrl = B.make_controller("indi", W, None)
    else:
        pi = B.MinGRUPolicy(pol["path"], lib.n_obs, 4, pol["hidden"], pol["layers"])
        a_prev = np.zeros(4)
    rng = np.random.default_rng(10_000 + ep["seed"])
    x = W["xs"].copy()
    p0, v0, _ = traj(0.0)
    x[0:3], x[3:6] = p0, v0
    buf = jnp.tile(jnp.asarray(x[17:19])[None, :], (B.ND_MAX, 1))
    prm = {k: jnp.asarray(v) for k, v in ep["prm"].items()}
    f_ext, m_ext = jnp.asarray(ep["f_ext"]), jnp.asarray(ep["m_ext"])
    gust = ep["gust_std"] * rng.normal(size=3)
    ag = np.exp(-B.CTRL_DT / ep["gust_tau"])
    finish = lib.n_wp - 1
    errs, misses, crashed, lap_time, path = [], 0, False, None, []
    xj = jnp.asarray(x)
    xn = np.asarray(xj)
    for k in range(int(T_MAX / B.CTRL_DT)):
        t = k * B.CTRL_DT
        xm = B.measure(xn, ep, rng)
        if kind == "indi":
            u = np.asarray(ctrl(t, xm), float)
        else:
            a, _ = pi(lib.obs(xm, a_prev))
            a_prev = a
            u = lib.command(a)
        gust = ag * gust + ep["gust_std"] * np.sqrt(1 - ag * ag) * rng.normal(size=3)
        xj, buf = W["hold"](xj, buf, jnp.asarray(u), prm, jnp.asarray(ep["wind_mean"] + gust), f_ext, m_ext, ep["nd"])
        x1 = np.asarray(xj)
        if record:
            path.append(np.r_[t, x1[0:3]])
        st, err, g, leg = lib.gate(xn[0:3], x1[0:3])
        if st != 0:
            errs.append(err)
            misses += st < 0
        if not np.all(np.isfinite(x1)):
            crashed = True
        elif kind == "indi":
            crashed = np.linalg.norm(x1[0:3] - traj(t + B.CTRL_DT)[0]) > B.MAX_ERR
        else:
            crashed = leg > CORRIDOR or (st < 0)
        xn = x1
        if crashed:
            break
        if st != 0 and g == finish:
            lap_time = t + B.CTRL_DT
            break
    e = np.array(errs) if errs else np.array([np.nan])
    out = dict(kind=kind, seed=ep["seed"], f=ep["f"], crashed=bool(crashed), misses=int(misses),
               gates=len(errs), lap=lap_time, err_mean=float(np.nanmean(e)), err_max=float(np.nanmax(e)))
    if record:
        out["path"] = np.array(path)
    return out


def _job(args):
    return run(*args)


def summarize(rows, label):
    fail = [r["crashed"] or r["misses"] > 0 or r["lap"] is None for r in rows]
    ok = [r for r, f in zip(rows, fail) if not f]
    lap = np.mean([r["lap"] for r in ok]) if ok else float("nan")
    em = np.mean([r["err_mean"] for r in ok]) if ok else float("nan")
    ex = np.mean([r["err_max"] for r in ok]) if ok else float("nan")
    gates = np.mean([r["gates"] - r["misses"] for r in rows])
    print(f"{label:24s} failed {sum(fail)}/{len(rows)} (crash {sum(r['crashed'] for r in rows)}, missed a gate "
          f"{sum(r['misses'] > 0 for r in rows)})  gates {gates:4.1f}/18  clean laps: {lap:5.2f} s, gate err "
          f"mean {em:.2f} max {ex:.2f} m", flush=True)
    return dict(label=label, failed=int(sum(fail)), n=len(rows), lap=float(lap), err_mean=float(em), err_max=float(ex))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--act-el", type=float, default=29.3)
    ap.add_argument("--act-pwm", type=float, default=0.43)
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--scale", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--factors", default="model,delay,wind,force")
    ap.add_argument("--only", default=None, choices=["rnn", "indi"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kinds = [k for k in ("indi", "rnn") if a.only in (None, k) and (k == "indi" or a.policy)]
    pol = dict(path=a.policy, hidden=a.hidden, layers=a.layers, act_el=a.act_el, act_pwm=a.act_pwm)
    from sim.mpc.plant import ESC_DELAY
    nominal = dict(vfull=4.251, esc_delay=ESC_DELAY)
    jobs = []
    for f in a.scale:
        for i in range(1 if f == 0.0 else a.episodes):
            ep = B.sample_episode(a.seed0 + i, f, nominal, tuple(a.factors.split(",")))
            jobs += [(k, ep, pol, a.radius) for k in kinds]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s ({a.factors})")
    summ = [summarize([r for r in rows if r["kind"] == k and r["f"] == f], f"{k} @ scale {f:g}")
            for f in a.scale for k in kinds]
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(summary=summ, episodes=rows, args=vars(a)), fh, indent=1)


if __name__ == "__main__":
    main()
