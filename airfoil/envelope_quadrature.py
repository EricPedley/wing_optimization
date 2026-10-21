"""A reduced flight envelope for the aero3d objective: an empirical quadrature.

    uv run python -m airfoil.envelope_quadrature [--states 32] [--designs 560]

The aero3d score is a weighted sum over the envelope's states of a per-state
term (the softly capped worst-axis ratio, squared).  Most of the 114 states
carry information the others already do, so a handful of them, reweighted,
reproduces the sum.  Merging states (k-means, coarser bins) does not work: the
per-state term is far from linear in the state, and a merged state's term is
not the mean of its members' (20-30% score error at 16-48 states).  Choosing a
subset of the *real* states and fitting their weights does: sample designs
over the optimizer's box and around the known optima, record every state's
term for each, and pick states greedily, refitting non-negative weights by
least squares on the relative score error each time.

The result has envelope.json's format (states with weights), so
aero3d.load_envelope reads it as is.  Use it for the bulk of a search and the
full envelope for the final polish and for reporting; it is fitted to the
model as it is, so rebuild it when the aerodynamics change.
"""

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import nnls

import airfoil.airfoil_model as am
from airfoil import aero3d, lateral
from airfoil import optimize as ao
from sim import wing_jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _vec(path):
    d = json.load(open(path))
    x = np.asarray(am.BASELINE, float).copy()
    for k, v in zip(d["design_vars"], d["x"]):
        if k in am.DESIGN_VARS:
            x[am.DESIGN_VARS.index(k)] = v
    return x


def sample_designs(n_box=200, n_local=40, seed=5):
    """Box scatter plus Gaussian clouds around the optima and the baseline."""
    lower, upper = ao._bounds_arrays()
    lo, hi = np.asarray(lower), np.asarray(upper)
    rng = np.random.default_rng(seed)
    centres = [np.clip(np.asarray(am.BASELINE), lo, hi)]
    for name in ("optimum_aero3d.json", "optimum.json"):
        path = os.path.join(ROOT, "airfoil", name)
        if os.path.exists(path):
            centres.append(_vec(path))
    X = [rng.random((n_box, lo.size)) * (hi - lo) + lo]
    for c in centres:
        for sig in (0.03, 0.1, 0.25):
            X.append(np.clip(c + sig * (hi - lo) * rng.standard_normal((n_local, lo.size)), lo, hi))
    return np.vstack(X)


def state_terms(X, chunk=40):
    """(designs, states): each state's term in the score, before weighting."""
    def terms(x):
        r = am.evaluate(x)
        w = lateral.strip_wing(am, am.unpack(x), r)
        e = aero3d.evaluate(am, w, wing_jax.strips(w), aero3d.load_envelope())
        return aero3d.RATIO_CAP ** 2 * jnp.tanh(e["worst"] / aero3d.RATIO_CAP) ** 2
    f = jax.jit(jax.vmap(terms))
    return np.vstack([np.asarray(f(jnp.asarray(X[k:k + chunk]))) for k in range(0, len(X), chunk)])


def fit(C, weights, k):
    """Greedy subset of k states and their non-negative weights."""
    S = C @ weights
    A_all = C / S[:, None]
    b = np.ones(len(S))
    sel = []
    for _ in range(k):
        best = None
        for j in range(C.shape[1]):
            if j in sel:
                continue
            ww, res = nnls(A_all[:, sel + [j]], b)
            if best is None or res < best[0]:
                best = (res, j)
        sel.append(best[1])
    ww, _ = nnls(A_all[:, sel], b)
    return sel, ww


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "airfoil", f"envelope_q{args.states}.json")
    env = json.load(open(aero3d.ENVELOPE))
    wts = np.asarray([s["weight"] for s in env["states"]])
    t = time.perf_counter()
    X = sample_designs()
    C = state_terms(X)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    train, test = idx[::2], idx[1::2]
    sel, ww = fit(C[train], wts, args.states)
    S = C @ wts
    err = np.abs(C[test][:, sel] @ ww / S[test] - 1.0)
    states = [dict(env["states"][j], weight=float(v)) for j, v in zip(sel, ww) if v > 0]
    json.dump({"source": os.path.relpath(aero3d.ENVELOPE, ROOT), "quadrature_of": len(wts),
               "designs": len(X), "test_mean_rel_err": float(err.mean()),
               "test_max_rel_err": float(err.max()), "states": states},
              open(out, "w"), indent=1)
    print(f"{len(states)} states, held-out score error mean {err.mean() * 100:.1f}% "
          f"max {err.max() * 100:.1f}% ({time.perf_counter() - t:.0f} s) -> "
          f"{os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
