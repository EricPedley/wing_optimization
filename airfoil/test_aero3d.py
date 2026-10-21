"""airfoil.aero3d: the 3D-aerobatics objective (uncommanded moments over a
logged flight envelope)."""

import os

import jax
import jax.numpy as jnp
import numpy as np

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


def test_objective_gradient_is_finite():
    p = am.BASELINE.at[am.DESIGN_VARS.index("twist_tip_deg")].set(-3.0)
    g = jax.grad(lambda x: am.aero3d_evaluate(x)["score"])(p)
    assert bool(jnp.all(jnp.isfinite(g)))
