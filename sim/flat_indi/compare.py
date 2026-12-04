"""Tal & Karaman's flatness + INDI controller against the position TinyMPC:
the TinyMPC paper's figure-eight on the nominal plant (sim/mpc/fig8.py's
runner and metrics), then randomized episodes of the RL environment.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.compare [--periods 5 3] [--random 12]
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from sim.flat_indi.controller import FlatINDI
from sim.mpc import fig8 as F
from sim.mpc.ref_mpc import RefTinyMPC
from sim.rl.env import Ref, TailsitterEnv, ref_pv, ref_pva


def fig8_ref(period):
    r = Ref(c=jnp.zeros(3), ax=jnp.asarray(F.AX), ay=jnp.asarray(F.AY), w=jnp.asarray(2 * np.pi / period),
            psi=jnp.zeros(()))
    assert not F.SWAP
    return lambda t: tuple(np.asarray(z) for z in ref_pva(r, t))


def makers(P, xs, us, model, **kw):
    return {
        "TinyMPC": lambda ref: F.PosTinyMPC(P, xs, us, lambda t: ref(t)[0]),
        "TinyMPC+ref": lambda ref: RefTinyMPC(P, xs, us, ref),
        "FlatINDI": lambda ref: FlatINDI(P, xs, us, ref, model=model, **kw),
    }


def run_random(env, make, n, seed=0):
    xs, us = np.asarray(env.xs), np.asarray(env.us)
    step, reset = jax.jit(env.step), jax.jit(env.reset)
    out = []
    for i in range(n):
        s, _ = reset(jax.random.PRNGKey(seed + i))
        r_i = s.ref
        ctrl = make(lambda t: tuple(np.asarray(z) for z in ref_pva(r_i, t)))
        ret, errs = 0.0, []
        while True:
            p_ref = np.asarray(ref_pv(r_i, s.t)[0])
            errs.append(np.linalg.norm(np.asarray(s.x)[0:3] - p_ref))
            s, _, r, d, info = step(s, env.action(jnp.asarray(ctrl(float(s.t), np.asarray(s.x)))))
            ret += float(r)
            if bool(d):
                break
        out.append((bool(info["crashed"]), ret, np.sqrt(np.mean(np.square(errs)))))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="*", type=float, default=[5.0, 3.0])
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    env = TailsitterEnv()
    P, xs, us = env.P, np.asarray(env.xs), np.asarray(env.us)
    from sim.flat_indi.phi_model import fit
    model = fit(P, speed=(0.0, 4.0))
    mk = makers(P, xs, us, model)
    if a.only:
        mk = {k: v for k, v in mk.items() if k == a.only}
    for period in a.periods:
        ref = fig8_ref(period)
        for name, make in mk.items():
            c = make(ref)
            r = F.fly(P, xs, c, period, a.laps)
            F.summary(name, period, r, c)
    if a.random:
        print(f"randomized RL-env episodes ({a.random}), true state to both:")
        for name, make in mk.items():
            o = run_random(env, make, a.random)
            print(f"  {name:10s} crashed {int(o[:, 0].sum())}/{a.random}  mean return {o[:, 1].mean():6.1f} "
                  f"(of {env.n_steps})  pos err rms (median ep) {np.median(o[:, 2]):.3f} m", flush=True)


if __name__ == "__main__":
    main()
