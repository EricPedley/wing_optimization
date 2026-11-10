"""One variable at a time: line searches on the full cost.

    uv run python -m airfoil.optimize_coord --warm a.json --out b.json [--v-stall 10] [--minutes 8]
                                            [--hold battery_station root_width ...]

A design that has been refined sits against several stiff constraint walls, so
a step that moves every variable at once nearly always breaks one of them, and
a gradient step is only good for ~1e-5 of the box (lateral constraints: the
penalty's curvature is ~1e7 times the objective's).  A move along one variable
stays inside walls that variable does not touch.  It took the root of
pod_growth from 36 to 20 mm and the cost from 0.82 to 0.74 in two minutes,
where neither L-BFGS nor a random search moved it.

It only compares costs, and is a local search: moves that need two variables
to change together are out of its reach, and the start decides the basin.

XLA_PYTHON_CLIENT_PREALLOCATE=false keeps JAX from taking the GPU up front.
"""

import argparse
import json
import time

import numpy as np

POP = 32                       # points per line
WIDTHS = (0.2, 0.03, 0.005)    # half-width of each line, fraction of the box
MIN_GAIN = 2e-4                # a sweep gaining less than this ends the search


def line(x, i, width, lo, hi):
    """POP copies of x along variable i."""
    X = np.repeat(x[None], POP, 0)
    X[:, i] = np.clip(x[i] + np.linspace(-width, width, POP) * (hi[i] - lo[i]), lo[i], hi[i])
    return X


def descend(cost_batch, x0, lo, hi, minutes=8.0, sweeps=40, seed=0, log=print, save=None,
            hold=()):
    """Sweeps of line searches over every free variable, in random order, from
    x0.  ``cost_batch`` maps (POP, n) to POP costs; the indices in ``hold``
    stay where they are.  Returns (x, cost)."""
    x = np.array(x0, dtype=float)
    free = np.array([i for i in np.flatnonzero(hi > lo) if i not in set(hold)])
    best = float(np.asarray(cost_batch(line(x, free[0], 0.0, lo, hi)))[0])
    log(f"start cost {best:.4f}")
    rng, t0 = np.random.default_rng(seed), time.time()
    for sweep in range(sweeps):
        start = best
        for i in rng.permutation(free):
            for width in WIDTHS:
                X = line(x, i, width, lo, hi)
                c = np.asarray(cost_batch(X))
                c = np.where(np.isfinite(c), c, np.inf)
                k = int(np.argmin(c))
                if c[k] < best - 1e-6:
                    best, x = float(c[k]), X[k].copy()
        log(f"sweep {sweep} cost {best:.4f} ({time.time() - t0:.0f} s)")
        if save is not None:
            save(x)
        if start - best < MIN_GAIN or time.time() - t0 > 60.0 * minutes:
            break
    return x, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", required=True, help="design file to start from (its first point)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--v-stall", type=float, default=None, help="stall speed ceiling, m/s")
    ap.add_argument("--score-weight", type=float, default=None, help="weight of the uncommanded-moment score")
    ap.add_argument("--roll-weight", type=float, default=None, help="weight of the roll-in-sideslip term")
    ap.add_argument("--plug-side", type=int, choices=(1, -1), default=None,
                    help="the board's USB plug beside the cell on the left (1) or right (-1)")
    ap.add_argument("--prop", default=None, help="airfoil_model.PROPS entry")
    ap.add_argument("--winglet", action="store_true", help="design with blended winglets")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hold", nargs="*", default=[], help="design variables to keep at their start")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import airfoil.airfoil_model as am
    import airfoil.optimize as ao
    from airfoil import pareto
    if args.v_stall is not None:
        am.MAX_V_STALL = args.v_stall       # before the cost is traced
    if args.score_weight is not None:
        am.SCORE_WEIGHT = args.score_weight
    if args.plug_side is not None:
        am.FC_PLUG_SIDE = args.plug_side
    if args.roll_weight is not None:
        am.ROLL_WEIGHT = args.roll_weight
    if args.prop is not None:
        am.use_prop(args.prop)
    am.WINGLET = args.winglet
    with open(args.warm) as f:
        d = json.load(f)
    lo, hi = (np.asarray(v) for v in ao._bounds_arrays())
    x0 = np.clip(np.asarray(am.design_vector(dict(zip(d["design_vars"], d["points"][0]["x"])))), lo, hi)
    batch = jax.jit(jax.vmap(am.cost))

    def write(x, describe=False):
        pt = {"x": [float(v) for v in x]}
        if describe:
            pt = {"cost": float(am.cost(jnp.asarray(x))), **pt, **pareto.describe(x)}
        with open(args.out, "w") as f:
            json.dump({"note": f"optimize_coord from {args.warm}, stall ceiling {am.MAX_V_STALL:g} m/s, "
                               f"score weight {am.SCORE_WEIGHT:g}, roll weight {am.ROLL_WEIGHT:g}, "
                               f"plug side {am.FC_PLUG_SIDE}, {am.PROP} prop",
                       "prop": am.PROP, "winglet": am.WINGLET, "design_vars": list(am.DESIGN_VARS), "points": [pt]}, f, indent=1)

    x, cost = descend(lambda X: batch(jnp.asarray(X)), x0, lo, hi, args.minutes, seed=args.seed,
                      log=lambda s: print(s, flush=True), save=write,
                      hold=[list(am.DESIGN_VARS).index(v) for v in args.hold])
    write(x, describe=True)
    print(f"cost {cost:.4f}; wrote {args.out}")


if __name__ == "__main__":
    main()
