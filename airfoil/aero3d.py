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
                  roll   differential elevon, +-ELEVON_THROW_DEG
                  pitch  symmetric elevon, +-ELEVON_THROW_DEG
                  (the authority peak, which the linkage is required to reach)
                  yaw    differential thrust, one motor at full and the other
                         off: airmode gives up thrust tracking for it
                         (airfoil_model.available_differential_thrust)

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

from airfoil import export_cache
from sim import wing_jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVELOPE = os.path.join(ROOT, "airfoil", "envelope.json")

RATIO_CAP = 2.0           # soft cap on a state's ratio
# A state whose worst axis is uncontrollable is not merely a bad ratio: what
# matters is the moment the airframe keeps making after the controls are maxed
# -- the residual that rolls or yaws it over regardless.  This is dimensional
# (N m) and penalized quadratically, so even at states where an axis has no
# authority at all a smaller residual is still the better airframe.
UNCONTROL_M = 0.1         # N m; the residual moment worth a unit of score
UNCONTROL_WEIGHT = 1.0
# Agility: time to rotate AGILITY_ANGLE about each axis with the authority left
# after cancelling the state's own disturbance, against AGILITY_T_REF -- the
# model's "crisp" standard (airfoil_model: 30 deg in 150 ms = 47 rad/s^2).
AGILITY_ANGLE = np.radians(30.0)
AGILITY_T_REF = 0.15      # s
AGILITY_T_CAP = 1.0       # s, soft cap (a state with no authority left)
AGILITY_SOFT = 1e-4       # N m, softplus width on (authority - disturbance)
# Cruise: trimmed level flight, lift = weight and no pitch moment, at this speed
CRUISE_SPEED = 10.0       # m/s, what the built wing cruises at (the pilot's estimate)
AXIS_SOFTMAX = 8.0        # p of the p-norm that takes the worst axis
# Straight flight through the stall, for the departure-growth check
STALL_SWEEP_V = (8.0, 12.5, 18.0)                 # m/s
STALL_SWEEP_ALPHA = (16.0, 20.0, 25.0, 30.0, 40.0, 60.0)   # deg
STALL_SWEEP_THRUST = 0.2                          # N per motor
G = 9.81
# Solve the lifting line once per state and thrust setting: the elevons do
# not enter its matrix (wing_jax.flow with (k, 2) elevons), so three solves
# (five right-hand sides at the state's thrust, one per yaw thrust split)
# serve the seven conditions.
SHARE_LU = True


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


_DEP = None


def departures():
    """The committed departure-entry states (airfoil/departures.json)."""
    global _DEP
    if _DEP is None:
        from airfoil import departures as dep
        _DEP = dep.load()
    return _DEP


# The envelope is swappable at run time (optimize_fast.adam) and the
# departure states are read from a file, so an export has to key on them.
export_cache.register_state("aero3d.envelope", lambda: envelope())
export_cache.register_state("aero3d.departures", lambda: departures())


def evaluate(am, w, s, env=None, inertia=None, deflection=None):
    """Per-state disturbance/authority ratios and the weighted score; with
    ``inertia`` (roll, pitch, yaw, kg m^2) also the agility term.  The
    elevons' authority is at ``deflection`` degrees, by default the built
    throw ELEVON_THROW_DEG."""
    env = envelope() if env is None else env
    D = am.ELEVON_THROW_DEG if deflection is None else deflection
    t_max = am.THRUST_PER_MOTOR * G
    T = jnp.minimum(env["thrust"], t_max)
    # seven conditions per state: neutral, roll +/-, pitch +/-, yaw +/-
    el = jnp.array([[0, 0], [-D, D], [D, -D], [D, D], [-D, -D], [0, 0], [0, 0]], dtype=jnp.float64)
    dt_sign = jnp.array([0, 0, 0, 0, 0, 1, -1], dtype=jnp.float64)

    def split(k):
        """{right, left} thrust of a full yaw demand of sign k."""
        return 0.5 * t_max * jnp.stack([1.0 + k, 1.0 - k])

    def state(V, a, b, t):
        vel = wing_jax.wind(V, a, b)
        z3 = jnp.zeros(3)
        if SHARE_LU:
            M5 = wing_jax.forces_moments(w, s, vel, z3, el[:5], jnp.stack([t, t]))[1]
            My = jax.vmap(lambda k: wing_jax.forces_moments(
                w, s, vel, z3, el[5:6], split(k))[1][0])(dt_sign[5:])
            M = jnp.concatenate([M5, My])                     # (7, 3)
        else:
            def cond(e, k):
                thr = jnp.where(k == 0.0, jnp.stack([t, t]), split(k))
                return wing_jax.forces_moments(w, s, vel, z3, e, thr)[1]
            M = jax.vmap(cond)(el, dt_sign)                   # (7, 3)
        auth = jnp.stack([jnp.abs(M[1, 0] - M[2, 0]), jnp.abs(M[3, 1] - M[4, 1]),
                          jnp.abs(M[5, 2] - M[6, 2])]) / 2.0
        return jnp.abs(M[0]), auth

    dist, auth = jax.vmap(state)(env["airspeed"], env["alpha"], env["beta"], T)       # (N, 3)
    ratios = dist / jnp.maximum(auth, 1e-6)
    worst = jnp.sum(ratios ** AXIS_SOFTMAX, axis=1) ** (1.0 / AXIS_SOFTMAX)
    capped = RATIO_CAP * jnp.tanh(worst / RATIO_CAP)
    over = jnp.maximum(dist - auth, 0.0)                       # N m, per axis
    # the p-norm's root has an infinite slope at zero, which is every state
    # with all three axes in hand: guard it, or the gradient is NaN
    over_p = jnp.sum(over ** AXIS_SOFTMAX, axis=1)
    pos = over_p > 0.0
    over = jnp.where(pos, jnp.where(pos, over_p, 1.0) ** (1.0 / AXIS_SOFTMAX), 0.0)
    wts = env["weight"]
    out = {}
    if inertia is not None:
        # authority left after holding the disturbance, as an acceleration
        net = AGILITY_SOFT * jnp.logaddexp(0.0, (auth - dist) / AGILITY_SOFT)
        accel = net / jnp.asarray(inertia)[None, :]
        t = jnp.sqrt(2.0 * AGILITY_ANGLE / jnp.maximum(accel, 1e-9))
        t = AGILITY_T_CAP * jnp.tanh(t / AGILITY_T_CAP)
        out["agility"] = jnp.sum(wts[:, None] * (t / AGILITY_T_REF) ** 2) / 3.0
        out["t30_mean"] = jnp.sum(wts[:, None] * t, axis=0)          # s, per axis
    return {
        **out,
        "score": jnp.sum(wts * (capped ** 2 + UNCONTROL_WEIGHT * (over / UNCONTROL_M) ** 2)),
        "ratios": ratios,
        "worst": worst,
        "share_over_half": jnp.sum(wts * (worst > 0.5)),
        # the roll axis alone: the airframe's roll from sideslip (and the
        # rest of the flight's) against the elevons' roll authority
        "roll": jnp.sum(wts * (RATIO_CAP * jnp.tanh(ratios[:, 0] / RATIO_CAP)) ** 2),
        "axis_mean": jnp.sum(wts[:, None] * (RATIO_CAP * jnp.tanh(ratios / RATIO_CAP)), axis=0),
    }


def growth_states():
    """The states the departure-growth check flies (lateral.envelope_growth):
    the flight, the entries it departed from (every third: they run 0.1 s
    apart), and a sweep of straight flight through and past the stall, which
    a clustered envelope has almost none of (a sharp pull goes there at no
    sideslip).  Each group weighs 1 in total."""
    env, dep = envelope(), departures()
    Vs, As = np.meshgrid(STALL_SWEEP_V, STALL_SWEEP_ALPHA)
    n = Vs.size
    sweep = {"airspeed": Vs.ravel(), "alpha": As.ravel(), "beta": np.zeros(n),
             "thrust": np.full(n, STALL_SWEEP_THRUST), "weight": np.full(n, 1.0 / n)}
    d = {k: v[::3] for k, v in dep.items()}
    d["weight"] = d["weight"] / np.sum(d["weight"])
    return {k: np.concatenate([g[k] for g in (env, d, sweep)])
            for k in ("airspeed", "alpha", "beta", "thrust", "weight")}


def cruise(am, w, s, mass, V=CRUISE_SPEED):
    """Trimmed level flight at V: angle of attack and symmetric elevon such
    that lift = weight and the pitch moment is zero (Newton on the strip
    model), and the power it takes: electrical, at the battery, through the
    props, motors and avionics of sim/powertrain.py ("power"), and the bare
    drag x speed ("power_aero")."""
    W = mass * G

    def resid(u):
        a, e = u
        vel = wing_jax.wind(V, a, 0.0)
        F, M = wing_jax.forces_moments(w, s, vel, jnp.zeros(3), jnp.stack([e, e]), jnp.zeros(2))
        # lift and drag in wind axes (perpendicular / along the airflow), not
        # body axes: at 8 deg the body-x force has a forward share of the lift
        drag = -jnp.dot(F, vel) / V
        lift = jnp.dot(F, jnp.stack([jnp.sin(jnp.radians(a)), 0.0, -jnp.cos(jnp.radians(a))]))
        return jnp.stack([(lift - W) / W, M[1] / (W * 0.1)]), drag

    # Newton, damped and kept in range: a step is limited to 3 deg, and alpha
    # / elevon stay in [-5, 15] / [-20, 20] deg, so an odd design cannot send
    # it off to a NaN that poisons the optimizer's whole batch
    u = jnp.array([3.0, 0.0])                       # alpha deg, elevon deg
    lo, hi = jnp.array([-5.0, -20.0]), jnp.array([15.0, 20.0])
    for _ in range(12):
        r, _ = resid(u)
        J = jax.jacfwd(lambda v: resid(v)[0])(u)
        J = J + 1e-6 * jnp.eye(2)
        du = jnp.clip(jnp.linalg.solve(J, r), -3.0, 3.0)
        u = jnp.clip(u - jnp.where(jnp.isfinite(du), du, 0.0), lo, hi)
    r, drag = resid(u)
    from sim import powertrain
    return {"power": powertrain.electrical_power(drag, V, xp=jnp), "power_aero": drag * V,
            "drag": drag, "alpha": u[0], "elevon": u[1],
            "l_over_d": W / jnp.maximum(drag, 1e-9), "trim_residual": jnp.max(jnp.abs(r))}


def score_json(path, env=None):
    """The score for a sim wing config (sim/as_built.json, sim/wings/*.json)."""
    import airfoil.airfoil_model as am
    from sim import wing_config
    p = wing_config.load(path)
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


def departure_term(am, w, s, deps, deflection=None):
    """How far past their controls the states a flight departed from leave
    the airframe (airfoil.departures): over the entry states, the mean of
    log(1 + the worst axis's overshoot of its authority), zero for a state
    held.  Uncapped, unlike the envelope score, which caps each state at a
    ratio of 2: a departure entry is a few milliseconds of the envelope and
    nothing like a hard-but-held state, and this is where it was lost."""
    r = evaluate(am, w, s, deps, deflection=deflection)["ratios"]
    worst = jnp.sum(r ** AXIS_SOFTMAX, axis=1) ** (1.0 / AXIS_SOFTMAX)
    return jnp.mean(jnp.log1p(jnp.maximum(worst - 1.0, 0.0)))
