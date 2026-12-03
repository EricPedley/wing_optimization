"""Faster driver for airfoil.optimize: same problem, same Adam, cheaper search.

    uv run python -m airfoil.optimize_fast [--starts 32] [--screen 0]
        [--steps 400] [--env airfoil/envelope_q32.json] [--warm airfoil/optimum_aero3d.json]

What changes against optimize._solve, and why:

  screening   Most box-uniform starts land where some constraint is violated by
              orders of magnitude (deflection_reachable ~1e9, cost ~1e22) and
              Adam never leaves the plateau: 13 of the first 16 starts end
              infeasible.  The forward cost is ~100x cheaper than a gradient
              step, so draw many candidates, keep the cheapest --starts.
  one graph   optimize._solve puts jaxopt's LBFGSB inside the same jit as the
              Adam scan; LBFGSB embeds the cost ~20 times (492k lines of HLO
              against 24k for one gradient), which is most of the 3.5 min
              compile.  Here Adam is a jitted chunk of scan steps reused for
              every chunk, and the polish is scipy's L-BFGS-B on the host
              calling one jitted value_and_grad.
  cache       two on-disk caches.  JAX's persistent compilation cache (grad(cost):
              59 s -> 6 s of XLA), and airfoil.export_cache, which keeps the
              traced model itself so a fresh process skips the ~14 s trace too.
              The second keys on the model code, its constants and the envelope,
              so nothing needs clearing after an edit.
  envelope    optionally run Adam on a reduced envelope (airfoil.
              envelope_quadrature) and polish/report on the full one.
"""

import argparse
import json
import os
import time

import jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# same persistent cache as the tests (conftest.py); JAX_COMPILATION_CACHE_DIR overrides
jax.config.update("jax_compilation_cache_dir", os.environ.get(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "flap_simulation", "jax")))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import airfoil.airfoil_model as am  # noqa: E402
from sim import wing_jax  # noqa: E402

# On a GPU, run the lifting-line solve in float32 (see wing_jax.SOLVE_DTYPE):
# GeForce fp64 is 1/64 rate, and the solve is most of the cost.
if jax.default_backend() == "gpu":
    wing_jax.use_fp32_solve(True)
from airfoil import aero3d  # noqa: E402
from airfoil import export_cache  # noqa: E402
from airfoil import optimize as ao  # noqa: E402

CHUNK = 50


def screen(lower, upper, n_keep, n_cand, warm=(), seed=0):
    lo, hi = np.asarray(lower), np.asarray(upper)
    rng = np.random.default_rng(seed)
    cand = [np.clip(np.asarray(am.BASELINE), lo, hi)[None]]
    for w in warm:
        cand.append(np.clip(w, lo, hi)[None])
        cand.append(np.clip(w + 0.05 * (hi - lo) * rng.standard_normal((15, lo.size)), lo, hi))
    if n_cand == 0:       # optimize.py's own 256 starts, screened
        scatter = np.array(ao._starts(lower, upper))[1:]
    else:
        scatter = rng.random((n_cand, lo.size)) * (hi - lo) + lo
    # Tame half the scatter: a straight leading edge at 10 deg, flat and
    # untwisted.  The objective prices the uncommanded moments sweep makes,
    # but Adam cannot climb out of the high-sweep basin once seeded into it
    # -- every earlier solve sat at 40 deg while a bounded run found a
    # strictly cheaper 1 deg design -- and a uniform draw of three free
    # section positions is a crank or a gull far more often than not.  The
    # other half stays wild, so the cranked shapes are still searched.
    tame = scatter[: len(scatter) // 2]
    ix = {k: am.DESIGN_VARS.index(k) for k in am.DESIGN_VARS}
    semi = 0.5 * tame[:, ix["span"]]
    yt = semi - 0.5 * tame[:, ix["root_width"]]
    tan10 = np.tan(np.radians(10.0))
    tame[:, ix["tip_le"]] = tan10 * yt
    tame[:, ix["break_le"]] = tan10 * yt * np.clip(tame[:, ix["break_frac"]], 0.0, 1.0)
    for k in ("break_z", "tip_z", "root_incidence_deg", "break_incidence_deg",
              "tip_incidence_deg"):
        tame[:, ix[k]] = 0.0
    cand.append(np.clip(scatter, lo, hi))
    cand = np.vstack(cand)
    cand = jnp.asarray(cand)
    f = export_cache.cached(jax.vmap(am.cost), "fast.cost_batch")
    c = np.concatenate([np.asarray(f(cand[k:k + 256])) for k in range(0, len(cand), 256)])
    c = np.where(np.isfinite(c), c, np.inf)
    return cand[np.argsort(c)[:n_keep]]


def _adam_chunk(state, lrs, lower, upper):
    """CHUNK Adam steps on every start.  Everything it uses is an argument or a
    module constant, so export_cache's digest covers it."""
    scale = jnp.maximum(upper - lower, 1e-9)
    vg = jax.vmap(jax.value_and_grad(am.cost))

    def step(st, lr):
        x, m, v, t = st
        c, g = vg(x)
        g = g / scale
        t = t + 1
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1.0 - 0.9 ** t)
        vh = v / (1.0 - 0.999 ** t)
        x = jnp.clip(x - lr * scale * mh / (jnp.sqrt(vh) + 1e-8), lower, upper)
        return (x, m, v, t), c
    return jax.lax.scan(step, state, lrs)


_adam_chunk_cached = export_cache.cached(_adam_chunk, "fast.adam_chunk")


def adam(x0, lower, upper, steps, env=None):
    k = np.arange(-(-steps // CHUNK) * CHUNK)
    lrs = np.where(k < steps, ao.ADAM_LR * 0.5 * (1.0 + np.cos(np.pi * k / steps)), 0.0)
    state = (x0, jnp.zeros_like(x0), jnp.zeros_like(x0), jnp.zeros((), jnp.int32))
    # the reduced envelope is read at trace time and stays in force for the
    # run, so the export is keyed on it (export_cache hashes aero3d.envelope())
    saved = aero3d._ENV
    if env is not None:
        aero3d._ENV = env
    try:
        for i in range(0, len(k), CHUNK):
            state, _ = _adam_chunk_cached(state, jnp.asarray(lrs[i:i + CHUNK]), lower, upper)
    finally:
        aero3d._ENV = saved
    return state[0]


def polish(xs, lower, upper, iters=ao.POLISH_ITERS):
    vg = am.cost_and_grad
    # copy: scipy reuses and mutates its x buffer, and jnp.asarray of a numpy
    # array can alias it on CPU while the computation is still in flight
    fun = lambda x: tuple(np.array(a, float) for a in vg(jnp.array(np.array(x, copy=True))))
    bounds = list(zip(np.asarray(lower), np.asarray(upper)))
    out = []
    for x in np.asarray(xs):
        r = minimize(fun, x, jac=True, method="L-BFGS-B", bounds=bounds,
                     options={"maxiter": iters})
        out.append((np.clip(r.x, np.asarray(lower), np.asarray(upper)), float(r.fun)))
    return out


def solve(n_starts=64, n_screen=4096, steps=ao.ADAM_STEPS, env=None, warm=(), log=print):
    lower, upper = ao._bounds_arrays()
    t0 = time.perf_counter()
    x0 = screen(lower, upper, n_starts, n_screen, warm)
    log(f"screened {n_screen} -> {n_starts} starts  {time.perf_counter() - t0:.0f} s")
    xs = adam(x0, lower, upper, steps, env)
    # the starts stay candidates too: Adam's first steps are large enough to
    # throw a warm start out of its basin, and a run should never end worse
    # than the best design it was seeded with
    xs = jnp.concatenate([xs, x0])
    costs = np.asarray(export_cache.cached(jax.vmap(am.cost), "fast.cost_batch")(xs))  # full envelope
    costs = np.where(np.isfinite(costs), costs, np.inf)
    log(f"adam {steps} steps  {time.perf_counter() - t0:.0f} s  best {costs.min():.4f}  "
        f"sorted {np.round(np.sort(costs)[:8], 3)}")
    top = np.argsort(costs)[:ao.N_POLISH]
    pol = polish(xs[top], lower, upper)
    # a polish from an inf-cost start returns nan, and min() keeps a leading nan
    # (nothing compares less than it), so rank non-finite costs last
    best = min(pol + [(np.asarray(xs[top[0]]), float(costs[top[0]]))],
               key=lambda r: r[1] if np.isfinite(r[1]) else np.inf)
    log(f"polish  {time.perf_counter() - t0:.0f} s  best {best[1]:.4f}  "
        f"polished {np.round(sorted(c for _, c in pol), 3)}")
    return best[0], best[1], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=32)
    # 0 by default: screening optimize.py's own 256 starts found the best
    # basin (0.531); 4096 random candidates found a worse one (0.92)
    ap.add_argument("--screen", type=int, default=0,
                    help="candidates to screen; 0 = optimize.py's 256 starts")
    ap.add_argument("--steps", type=int, default=ao.ADAM_STEPS)
    ap.add_argument("--env", default=os.path.join(ROOT, "airfoil", "envelope_q32.json"),
                    help="reduced envelope for the Adam phase ('' for the full one)")
    ap.add_argument("--warm", action="append", default=[], help="optimum json(s) to seed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    env = aero3d.load_envelope(args.env) if args.env else None
    warm = []
    for path in args.warm:
        d = json.load(open(path))
        warm.append(am.design_vector(dict(zip(d["design_vars"], d["x"]))))
    x, c, el = solve(args.starts, args.screen, args.steps, env, warm)
    a3 = am.aero3d_evaluate(jnp.asarray(x))
    print(f"done: cost {c:.4f}  score {float(a3['score']):.4f}  {el:.0f} s")
    if args.out:
        json.dump({"design_vars": list(am.DESIGN_VARS), "x": [float(v) for v in x],
                   "cost": c, "score": float(a3["score"]), "elapsed": el},
                  open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
