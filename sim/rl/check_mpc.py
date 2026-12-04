"""Check the RL environment against the MPC's own closed loop: fig8.PosTinyMPC
flown through the nominal TailsitterEnv (its actions mapped back with
env.action) and through fig8.fly, on the same figure-eight.  The two should
agree (to the hold fig8.fly starts with) -- and the env's return for the MPC
is the baseline an RL policy has to beat on the same reward.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.check_mpc [--period 5] [--random 8]

--random N also flies the MPC (nominal model inside, as it would be on the
aircraft) on N randomized episodes of the RL task: its crash rate and return
there are the baseline on the distribution a policy is trained on.
"""

import argparse
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from sim.mpc import fig8 as F
from sim.mpc.plant import IP
from sim.rl.env import Config, Ref, TailsitterEnv, Task, nominal, ref_pv


def run_env(env, ctrl, period, laps):
    s, _ = env.reset(jax.random.PRNGKey(0))
    x0 = env.xs.at[IP].set(jnp.zeros(3))
    ref = Ref(c=jnp.zeros(3), ax=jnp.asarray(F.AX), ay=jnp.asarray(F.AY), w=jnp.asarray(2 * np.pi / period),
              psi=jnp.zeros(()))
    s = s._replace(x=x0, ref=ref)
    step = jax.jit(env.step)
    X, rew, J = [], [], []
    for k in range(int(round(laps * period / env.cfg.ctrl_dt))):
        u = ctrl(float(s.t), np.asarray(s.x))
        X.append(np.asarray(s.x))
        s, _, r, d, info = step(s, env.action(jnp.asarray(u)))
        rew.append(float(r)); J.append(float(info["cost"]))
        if bool(d):
            print(f"  env episode ended at {k * env.cfg.ctrl_dt:.2f} s, crashed={bool(info['crashed'])}")
            break
    return np.array(X), np.array(rew), np.array(J)


def run_random(n, seed=0):
    env = TailsitterEnv()
    P, xs, us = env.P, np.asarray(env.xs), np.asarray(env.us)
    step, reset = jax.jit(env.step), jax.jit(env.reset)
    out = []
    for i in range(n):
        s, _ = reset(jax.random.PRNGKey(seed + i))
        ref_i = s.ref
        ctrl = F.PosTinyMPC(P, xs, us, lambda t: np.asarray(ref_pv(ref_i, t)[0]))
        ret = 0.0
        while True:
            # the MPC sees the true state (no sensor noise): an upper bound for it
            s, _, r, d, info = step(s, env.action(jnp.asarray(ctrl(float(s.t), np.asarray(s.x)))))
            ret += float(r)
            if bool(d):
                break
        kind = "fig8" if float(ref_i.ax) > 0 else "hold"
        print(f"  episode {i}: {kind:4s} crashed={bool(info['crashed'])!s:5s} length {int(info['ep_length'])} "
              f"return {ret:.1f}")
        out.append((bool(info["crashed"]), ret))
    c = np.array(out)
    print(f"  MPC on {n} randomized episodes: crashed {100 * c[:, 0].mean():.0f}%, mean return {c[:, 1].mean():.1f}"
          f" (max possible {env.n_steps})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=float, default=5.0)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--random", type=int, default=0)
    a = ap.parse_args()
    env = nominal(replace(Config(), task=replace(Task(), T=a.laps * a.period + 1.0)))
    P, xs, us = env.P, np.asarray(env.xs), np.asarray(env.us)
    ref = lambda t: F.figure8(t, a.period)
    print(f"{env.cfg.wing}, figure-eight period {a.period:g} s, {a.laps} laps")
    X, rew, J = run_env(env, F.PosTinyMPC(P, xs, us, ref), a.period, a.laps)
    T = np.arange(len(X)) * env.cfg.ctrl_dt
    e = np.linalg.norm(X[:, IP] - np.array([ref(t) for t in T]), axis=1)
    print(f"  env:      err rms {np.sqrt(np.mean(e ** 2)):.3f} max {e.max():.3f} m   "
          f"return {rew.sum():.1f} / {len(rew)} steps (mean reward {rew.mean():.3f}, mean cost {J.mean():.0f})")
    r = F.fly(P, xs, F.PosTinyMPC(P, xs, us, ref), a.period, a.laps)
    F.summary("fig8.fly", a.period, r, None)
    if a.random:
        run_random(a.random)


if __name__ == "__main__":
    main()
