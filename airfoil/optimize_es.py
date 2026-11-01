"""Derivative-free search for the wing, and the seeding steps around it.

    uv run python -m airfoil.optimize_es multistart --out a.json [--starts 256] [--warm b.json ...]
    uv run python -m airfoil.optimize_es repair --warm a.json --out b.json [--set flap_y_mm=6.3 ...]
    uv run python -m airfoil.optimize_es es --warm b.json --out c.json [--minutes 20] [--seed 0]

The cost is stepped and walled: strips stall one by one, the flow over a strip
reverses, a state's elevon authority crosses zero and hits the ratio cap, and
the constraint penalties are stiff.  Gradient steps stall on that from a good
design (L-BFGS's line search gave up within two evaluations, and Adam from
jittered starts did not beat its seed), so the order that has worked is:

  multistart  Adam from many screened starts (optimize_fast), 64 at a time: one
              batch of 256 does not fit the GPU.  With --starts 0, only the
              --warm designs and JITTER_COPIES jittered copies of each.  This
              finds the planform.
  repair      The nearest feasible design to each --warm design, after any
              --set edits: L-BFGS-B on the constraint penalty and a small pull
              back to the start.  For a design a new constraint has made
              infeasible; a design already inside the walls needs no line
              search through them.
  es          Refines one design: POP samples around the best so far, keep the
              best, adapt the step.  It only compares costs, so steps and
              walls cost it nothing, and without gradients it is fast, ~300
              designs/s, so it uses the time left.  It is a local search: the
              start decides the basin.

The env var XLA_PYTHON_CLIENT_PREALLOCATE=false keeps JAX from taking the GPU
up front.  Each es process holds several GB of RAM: run one at a time on a
machine that is already swapping.
"""

import argparse
import json
import time

import numpy as np

POP = 32                  # samples per generation
SIGMA0 = 0.015            # first step, fraction of each variable's box
SIGMA_MIN = 0.001
SIGMA_MAX = 0.05
GROW, SHRINK = 1.15, 0.85   # step change on a success, on a failure
MEMORY = 0.3              # share of a success added to the step remembered
MIN_GAIN = 1e-5           # a cost drop smaller than this is not a success
STALE_GENS = 150          # failures in a row before looking further afield
RESTART_SIGMAS = (0.01, 0.02, 0.04)
BATCH = 64                # Adam starts at once
JITTER_COPIES = 15        # per seed, with --starts 0
JITTER = 0.02             # of each variable's box
REPAIR_ITERS = 200
REPAIR_PULL = 1e-2        # weight of the (box-scaled) pull back to the start


def evolve(cost_batch, x0, lo, hi, minutes=None, generations=None, seed=0,
           on_best=None, log=None):
    """Minimize cost_batch (POP designs -> POP costs) from x0 inside [lo, hi],
    for ``minutes`` of wall clock or ``generations``.  Half of each population
    also moves along the remembered successful step: a move of two coupled
    variables together (both leading edges, say) is one a diagonal sampler
    rarely draws.  Returns the best design and its cost."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    span = hi - lo
    best = np.clip(np.asarray(x0, float), lo, hi)
    rng = np.random.default_rng(seed)
    best_cost = float(np.asarray(cost_batch(np.repeat(best[None], POP, 0)))[0])
    sigma, stale, gen = SIGMA0, 0, 0
    memory = np.zeros_like(best)
    t0 = time.time()
    while True:
        if generations is not None and gen >= generations:
            break
        if minutes is not None and time.time() - t0 > 60.0 * minutes:
            break
        gen += 1
        step = rng.standard_normal((POP, best.size)) * span * sigma
        step[: POP // 2] += memory * rng.uniform(0.5, 1.5, (POP // 2, 1))
        X = np.clip(best + step, lo, hi)
        c = np.asarray(cost_batch(X))
        c = np.where(np.isfinite(c), c, np.inf)
        k = int(np.argmin(c))
        if c[k] < best_cost - MIN_GAIN:
            memory = (1.0 - MEMORY) * memory + MEMORY * (X[k] - best)
            best, best_cost = X[k].copy(), float(c[k])
            sigma, stale = min(sigma * GROW, SIGMA_MAX), 0
            if on_best is not None:
                on_best(best, best_cost)
        else:
            sigma, stale = max(sigma * SHRINK, SIGMA_MIN), stale + 1
            if stale >= STALE_GENS:      # stuck for small steps
                sigma, stale = float(rng.choice(RESTART_SIGMAS)), 0
                memory = np.zeros_like(best)
        if log is not None and gen % 500 == 0:
            log(f"gen {gen}: cost {best_cost:.4f}, step {sigma:.4f}, {time.time() - t0:.0f} s")
    return best, best_cost


def load_designs(paths):
    """Every point of the given design files, as design vectors."""
    import airfoil.airfoil_model as am
    out = []
    for path in paths:
        with open(path) as f:
            doc = json.load(f)
        out += [np.asarray(am.design_vector(dict(zip(doc["design_vars"], p["x"]))))
                for p in doc["points"]]
    return out


def write(path, xs, note=""):
    """Design file (airfoil.pareto's form): each design with its parts."""
    import jax.numpy as jnp
    import airfoil.airfoil_model as am
    from airfoil import pareto
    pts = [{"cost": float(am.cost(jnp.asarray(x))), "x": [float(v) for v in x], **pareto.describe(x)}
           for x in xs]
    with open(path, "w") as f:
        json.dump({"note": note, "design_vars": list(am.DESIGN_VARS), "points": pts}, f, indent=1)
    for p in pts:
        print(f"cost {p['cost']:.3f}  acro {p['acro']:.3f}  departure {p['departure']:.3f}  "
              f"growth {p['growth']:.3f}  cruise {p['cruise_power_w']:.2f} W  "
              f"{p['mass_g']:.1f} g  violations {p['violations']}", flush=True)
    print(f"wrote {path}", flush=True)


def cost_batcher():
    import jax
    import jax.numpy as jnp
    import airfoil.airfoil_model as am
    f = jax.jit(jax.vmap(am.cost))
    return lambda X: f(jnp.asarray(X))


def multistart(args):
    import jax.numpy as jnp
    import airfoil.optimize as ao
    from airfoil import aero3d, optimize_fast as of
    lo, hi = (np.asarray(v) for v in ao._bounds_arrays())
    seeds = load_designs(args.warm)
    rng = np.random.default_rng(args.seed)
    if args.starts:
        x0 = np.asarray(of.screen(lo, hi, args.starts + (JITTER_COPIES + 1) * len(seeds), 0, seeds))
    else:
        x0 = np.vstack([np.vstack([s[None], s + JITTER * (hi - lo)
                                   * rng.standard_normal((JITTER_COPIES, lo.size))]) for s in seeds])
    x0 = np.clip(x0, lo, hi)
    env = aero3d.load_envelope(args.env)
    cost = cost_batcher()
    xs, cs = [], []
    t0 = time.time()
    for k in range(0, len(x0), BATCH):
        xb = np.vstack([np.asarray(of.adam(jnp.asarray(x0[k:k + BATCH]), jnp.asarray(lo),
                                           jnp.asarray(hi), ao.ADAM_STEPS, env)), x0[k:k + BATCH]])
        c = np.concatenate([np.asarray(cost(xb[i:i + BATCH])) for i in range(0, len(xb), BATCH)])
        xs.append(xb), cs.append(np.where(np.isfinite(c), c, np.inf))
        print(f"batch {k // BATCH}: best {cs[-1].min():.4f}  {time.time() - t0:.0f} s", flush=True)
    xs, cs = np.vstack(xs), np.concatenate(cs)
    write(args.out, xs[np.argsort(cs)[:args.keep]], "multistart")


def repair(args):
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    import airfoil.airfoil_model as am
    import airfoil.optimize as ao
    lo, hi = (np.asarray(v) for v in ao._bounds_arrays())
    scale = np.maximum(hi - lo, 1e-9)
    names = list(am.DESIGN_VARS)

    def penalty(p, p0):
        return (sum(v ** 2 for v in am.constraints(p).values())
                + REPAIR_PULL * jnp.sum(((p - p0) / scale) ** 2))
    value_grad = jax.jit(jax.value_and_grad(penalty))
    out = []
    for x in load_designs(args.warm):
        for edit in args.set:
            name, value = edit.split("=")
            x[names.index(name)] = float(value)
        p0 = jnp.asarray(np.clip(x, lo, hi))
        fun = lambda z: tuple(np.array(v, float) for v in value_grad(jnp.asarray(z), p0))
        r = minimize(fun, np.asarray(p0), jac=True, method="L-BFGS-B",
                     bounds=list(zip(lo, hi)), options={"maxiter": REPAIR_ITERS})
        out.append(r.x)
    write(args.out, out, "repaired")


def es(args):
    import airfoil.airfoil_model as am
    import airfoil.optimize as ao
    lo, hi = (np.asarray(v) for v in ao._bounds_arrays())
    x0 = load_designs(args.warm)[0]

    def checkpoint(x, c):       # a long run can be stopped at any point
        with open(args.out, "w") as f:
            json.dump({"note": f"es checkpoint, cost {c:.4f}", "design_vars": list(am.DESIGN_VARS),
                       "points": [{"x": [float(v) for v in x]}]}, f)
    x, c = evolve(cost_batcher(), x0, lo, hi, minutes=args.minutes, seed=args.seed,
                  on_best=checkpoint, log=lambda m: print(m, flush=True))
    write(args.out, [x], f"es from {args.warm[0]}, seed {args.seed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("multistart", "repair", "es"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--warm", nargs="+", default=[], help="design file(s) to start from")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--starts", type=int, default=256, help="multistart: 0 for --warm only")
    ap.add_argument("--keep", type=int, default=3, help="multistart: designs written")
    ap.add_argument("--env", default="airfoil/envelope_q32.json", help="multistart: Adam's envelope")
    ap.add_argument("--set", nargs="*", default=[], metavar="VAR=VALUE",
                    help="repair: edit design variables first")
    ap.add_argument("--minutes", type=float, default=20.0, help="es: run time")
    args = ap.parse_args()
    if args.mode != "multistart" and not args.warm:
        ap.error(f"{args.mode} needs --warm")
    {"multistart": multistart, "repair": repair, "es": es}[args.mode](args)


if __name__ == "__main__":
    main()
