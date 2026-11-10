"""airfoil.aero3d: the 3D-aerobatics objective (uncommanded moments over a
logged flight envelope)."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am
from airfoil import aero3d, lateral
from sim import wing_jax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _score_doc(doc):
    """The aero3d score for a wing config dict (not a file)."""
    import json as _json
    from sim import wing_config, wing_jax
    p = wing_config.Params(_json.loads(_json.dumps(doc)))
    w = wing_jax.wing_from_params(p)
    return aero3d.evaluate(am, w, wing_jax.strips(w, p.num_strips))


def test_sideslip_roll_matches_avl():
    """The derivative the objective leans on hardest -- roll from sideslip --
    agrees with AVL's vortex lattice (sim/avl_check.py) within 25% on the
    built wing.  This replaced a ranking test ("the 10 deg sweep variant
    flies far steadier in sideslip") whose evidence was flying that variant
    on the earlier strip model, which gave a straight wing almost no roll
    from sideslip; AVL, and the lattice that replaced it, give it plenty."""
    import shutil
    from sim import avl_check
    if not (os.path.exists(avl_check.AVL) or shutil.which("avl")):
        pytest.skip("AVL binary not installed")
    _, _, _, ours, avl = avl_check.check(os.path.join(ROOT, "sim", "as_built.json"))
    assert abs(ours["Clb"] / avl["Clb"] - 1.0) < 0.25, (ours["Clb"], avl["Clb"])
    assert abs(ours["CLa"] / avl["CLa"] - 1.0) < 0.1


def test_score_is_bounded_and_weighted():
    r = aero3d.score_json(os.path.join(ROOT, "sim", "as_built.json"))
    env = aero3d.envelope()
    assert abs(float(jnp.sum(env["weight"])) - 1.0) < 1e-9
    # every state contributes at most RATIO_CAP^2, even where authority is gone
    assert 0.0 < float(r["score"]) <= aero3d.RATIO_CAP ** 2


@pytest.mark.slow
def test_objective_gradient_is_finite():
    p = am.BASELINE.at[am.DESIGN_VARS.index("tip_incidence_deg")].set(-3.0)
    g = jax.grad(lambda x: am.aero3d_evaluate(x)["score"])(p)
    assert bool(jnp.all(jnp.isfinite(g)))


def _built():
    import json
    opt = json.load(open(os.path.join(ROOT, "airfoil", "optimum.json")))
    saved = dict(zip(opt["design_vars"], opt["x"]))
    return jnp.asarray([saved.get(n, float(am.BASELINE[i])) for i, n in enumerate(am.DESIGN_VARS)])


def test_outboard_motors_cost_roll_inertia():
    """Motors and booms are point masses at +-motor_y: m y^2 in roll."""
    p = _built()
    i = am.DESIGN_VARS.index("motor_frac")
    near = am.evaluate(p.at[i].set(0.2))["i_roll"]
    far = am.evaluate(p.at[i].set(0.6))["i_roll"]
    assert float(far) > float(near)


def test_cruise_trim_matches_the_sim():
    """Trimmed level flight at the cruise speed: lift = weight, no pitch
    moment, the built wing's L/D in the high single digits once the booms
    and motors' drag is in (the wing alone is ~11), and electrical power in
    the band the flight logs measured in level cruise (7-9 W)."""
    c = am.aero3d_evaluate(_built())["cruise"]
    assert float(c["trim_residual"]) < 1e-6
    assert 6.0 < float(c["l_over_d"]) < 12.0
    assert 5.0 < float(c["power"]) < 12.0
    assert float(c["power"]) > 4.0 * float(c["power_aero"])


def test_agility_counts_inertia():
    """Same moments, more inertia: slower to rotate, worse agility."""
    from sim import wing_jax
    from airfoil import lateral
    p = _built()
    r = am.evaluate(p)
    w = lateral.strip_wing(am, am.unpack(p), r)
    s = wing_jax.strips(w)
    I = jnp.stack([r["i_roll"], r["i_pitch"], r["i_yaw"]])
    a1 = aero3d.evaluate(am, w, s, inertia=I)["agility"]
    a2 = aero3d.evaluate(am, w, s, inertia=2.0 * I)["agility"]
    assert bool(jnp.isfinite(a1)) and float(a2) > float(a1)


def test_departure_entries_are_scored_uncapped():
    """The logged departure entries (airfoil/departures.json) are in the
    objective: a term that is zero for a state held and grows without the
    envelope's cap past it, and with more authority it falls."""
    from airfoil import departures
    deps = departures.load()
    assert len(deps["airspeed"]) > 0 and abs(float(np.sum(deps["weight"])) - 1.0) < 1e-12
    p = _built()
    a = am.aero3d_evaluate(p)
    assert np.isfinite(float(a["departure"])) and float(a["departure"]) > 0.0
    r = am.evaluate(p); g = am.unpack(p)
    w = lateral.strip_wing(am, g, r); s = wing_jax.strips(w)
    lo, hi = (float(aero3d.departure_term(am, w, s, deps, d)) for d in (15.0, 30.0))
    assert hi < lo


def test_yaw_authority_does_not_depend_on_the_throttle():
    """Airmode gives up thrust tracking for attitude, so the differential is
    the motors' whole range at any throttle.  With the headroom to the nearer
    limit, a state at full thrust had no yaw authority, and its ratio was
    small only where the yaw moment happened to vanish: a notch the optimizer
    found."""
    import json
    from sim import wing_config
    with open(os.path.join(os.path.dirname(__file__), "..", "sim", "as_built.json")) as f:
        w = wing_jax.wing_from_params(wing_config.Params(json.load(f)))
    s = wing_jax.strips(w)
    t_max = am.THRUST_PER_MOTOR * aero3d.G
    env = {"airspeed": np.full(3, 12.0), "alpha": np.full(3, 8.0), "beta": np.full(3, 10.0),
           "thrust": np.array([0.0, 0.5 * t_max, 1.5 * t_max]), "weight": np.full(3, 1.0 / 3.0)}
    ratios = np.asarray(aero3d.evaluate(am, w, s, env)["ratios"])
    assert np.all(np.isfinite(ratios)) and np.all(ratios[:, 2] < 5.0)
