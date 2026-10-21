"""airfoil.aero3d: the 3D-aerobatics objective (uncommanded moments over a
logged flight envelope)."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am
from airfoil import aero3d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_ranks_the_low_sweep_wing_first():
    """Flying showed the 10-degree-sweep variant far steadier in sideslip than
    the built 41-degree wing; the objective has to agree."""
    built = aero3d.score_json(os.path.join(ROOT, "sim", "as_built.json"))
    low = aero3d.score_json(os.path.join(ROOT, "sim", "wings", "sweep10.json"))
    assert float(low["score"]) < 0.7 * float(built["score"])
    # roll is where the built wing loses it
    assert float(built["axis_mean"][0]) > float(low["axis_mean"][0])


def test_score_is_bounded_and_weighted():
    r = aero3d.score_json(os.path.join(ROOT, "sim", "as_built.json"))
    env = aero3d.envelope()
    assert abs(float(jnp.sum(env["weight"])) - 1.0) < 1e-9
    # every state contributes at most RATIO_CAP^2, even where authority is gone
    assert 0.0 < float(r["score"]) <= aero3d.RATIO_CAP ** 2


@pytest.mark.slow
def test_objective_gradient_is_finite():
    p = am.BASELINE.at[am.DESIGN_VARS.index("twist_tip_deg")].set(-3.0)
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
    """Trimmed level flight at 12 m/s: lift = weight, no pitch moment, and the
    built wing's L/D ~11 (what the simulator's polar gives)."""
    c = am.aero3d_evaluate(_built())["cruise"]
    assert float(c["trim_residual"]) < 1e-6
    assert 9.0 < float(c["l_over_d"]) < 14.0
    assert float(c["power"]) > 0.0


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
