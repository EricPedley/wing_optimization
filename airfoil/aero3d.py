"""Design objective for 3D aerobatics: no uncommanded moments.

The blown-elevon tailsitter has control at any airspeed, so stall speed stops
being what limits it; what limits it in 3D flight is the airframe making
moments of its own -- roll from sideslip, one half stalling before the other
-- bigger than the controls can answer.  For every state of a real flight
(airfoil/envelope.json, from airfoil/envelope.py), with the strip
aerodynamics the simulator flies (sim/wing_jax.py), this compares:

  disturbance   the aero moment with the controls centred and both motors at
                the thrust flown there (so the prop wash is in it)
  authority     what the controls can make there, per axis:
                  roll   differential elevon, +-FLAP_STALL_DEG
                  pitch  symmetric elevon, +-FLAP_STALL_DEG
                  yaw    differential thrust within the motors' headroom

and scores each state by the worst axis's ratio, softly capped (a state where
authority vanishes counts as 2, not infinity), weighted by the time the flight
spent there.  Zero is an airframe that only goes where it is told; 1 is one
the controls can just hold.

Body rates are left out on purpose: damping is a moment the pilot expects.
"""

import json
import os

import jax
import jax.numpy as jnp
import numpy as np

from sim import wing_jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVELOPE = os.path.join(ROOT, "airfoil", "envelope.json")

RATIO_CAP = 2.0           # soft cap on a state's ratio
AXIS_SOFTMAX = 8.0        # p of the p-norm that takes the worst axis
G = 9.81


def load_envelope(path=ENVELOPE):
    with open(path) as f:
        env = json.load(f)
    S = env["states"]
    # numpy, not jnp: the cache is filled on first use, which can be inside a
    # jit trace, and a cached tracer would leak out of it
    col = lambda k: np.asarray([s[k] for s in S], dtype=np.float64)
    return {k: col(k) for k in ("airspeed", "alpha", "beta", "thrust", "weight")}


_ENV = None


def envelope():
    global _ENV
    if _ENV is None:
        _ENV = load_envelope()
    return _ENV


def evaluate(am, w, s, env=None):
    """Per-state disturbance/authority ratios and the weighted score."""
    env = envelope() if env is None else env
    D = am.FLAP_STALL_DEG
    t_max = am.THRUST_PER_MOTOR * G
    T = jnp.minimum(env["thrust"], t_max)
    dT = jnp.clip(jnp.minimum(T, t_max - T), 0.0, None)
    # seven conditions per state: neutral, roll +/-, pitch +/-, yaw +/-
    el = jnp.array([[0, 0], [-D, D], [D, -D], [D, D], [-D, -D], [0, 0], [0, 0]], dtype=jnp.float64)
    dt_sign = jnp.array([0, 0, 0, 0, 0, 1, -1], dtype=jnp.float64)

    def state(V, a, b, t, dt):
        vel = wing_jax.wind(V, a, b)

        def cond(e, k):
            thr = jnp.stack([t + k * dt, t - k * dt])         # {right, left}
            return wing_jax.forces_moments(w, s, vel, jnp.zeros(3), e, thr)[1]
        M = jax.vmap(cond)(el, dt_sign)                       # (7, 3)
        auth = jnp.stack([jnp.abs(M[1, 0] - M[2, 0]), jnp.abs(M[3, 1] - M[4, 1]),
                          jnp.abs(M[5, 2] - M[6, 2])]) / 2.0
        return jnp.abs(M[0]) / jnp.maximum(auth, 1e-6)

    ratios = jax.vmap(state)(env["airspeed"], env["alpha"], env["beta"], T, dT)   # (N, 3)
    worst = jnp.sum(ratios ** AXIS_SOFTMAX, axis=1) ** (1.0 / AXIS_SOFTMAX)
    capped = RATIO_CAP * jnp.tanh(worst / RATIO_CAP)
    wts = env["weight"]
    return {
        "score": jnp.sum(wts * capped ** 2),
        "ratios": ratios,
        "worst": worst,
        "share_over_half": jnp.sum(wts * (worst > 0.5)),
        "axis_mean": jnp.sum(wts[:, None] * (RATIO_CAP * jnp.tanh(ratios / RATIO_CAP)), axis=0),
    }


def score_json(path, env=None):
    """The score for a sim wing config (sim/as_built.json, sim/wings/*.json)."""
    import airfoil.airfoil_model as am
    from sim import wing_model
    p = wing_model.Params(json.load(open(path)))
    w = wing_jax.wing_from_params(p)
    return evaluate(am, w, wing_jax.strips(w, p.num_strips), env)


def main():
    import sys
    for path in sys.argv[1:]:
        r = score_json(path)
        lab = json.load(open(path)).get("label", "as built")
        ax = np.asarray(r["axis_mean"])
        print(f"{lab:58s} score {float(r['score']):.3f}  flight time over 0.5: "
              f"{float(r['share_over_half']) * 100:3.0f}%  mean ratio roll {ax[0]:.2f} "
              f"pitch {ax[1]:.2f} yaw {ax[2]:.2f}")


if __name__ == "__main__":
    main()
