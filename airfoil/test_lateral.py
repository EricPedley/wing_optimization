"""airfoil.lateral: the departure constraints on the built design, and what
twist does to them.  The aerodynamics is sim/wing_jax.py, which
sim/test_wing_jax.py ties to the simulator's model."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import airfoil.airfoil_model as am
from airfoil import lateral

OPTIMUM = Path(__file__).parent / "optimum.json"


@pytest.fixture(scope="module")
def built():
    """The design vector the wing was built from, untwisted."""
    opt = json.loads(OPTIMUM.read_text())
    saved = dict(zip(opt["design_vars"], opt["x"]))
    return jnp.asarray([saved.get(n, float(am.BASELINE[i]))
                        for i, n in enumerate(am.DESIGN_VARS)])


def with_twist(p, deg):
    return p.at[am.DESIGN_VARS.index("twist_tip_deg")].set(deg)


def test_built_wing_departs(built):
    """The built wing stalls behind the CG, outer panel first-ish, and cannot
    hold a wing up in 15 deg of sideslip at the stall -- the logged snap."""
    lat = am.lateral_evaluate(built)
    c = lateral.constraints(am, lat)
    assert lat["stall_break_arm"] < 0, "first stall is behind the CG (nose-up break)"
    assert c["stall_break"] > 0 and c["outer_stall"] > 0 and c["roll_margin_sideslip"] > 0


def test_washout_moves_the_stall_forward_and_inboard(built):
    lat0 = am.lateral_evaluate(built)
    lat1 = am.lateral_evaluate(with_twist(built, -8.0))
    assert lat1["stall_start_y"] < lat0["stall_start_y"]
    assert lat1["stall_break_arm"] > 0, "8 deg of washout gives a nose-down break"
    assert lat1["outer_stall_margin"] > lat0["outer_stall_margin"]
    assert lat1["roll_ratio"] > lat0["roll_ratio"]


def test_twist_is_priced(built):
    """Washout is not free: it changes the wing's lift at first stall and
    shifts the cruise trim, which the analytic model cannot see."""
    lat = am.lateral_evaluate(with_twist(built, -6.0))
    assert abs(float(lat["cl_max_twist_ratio"]) - 1.0) > 1e-3
    assert abs(float(lat["d_eta_twist"])) > 0.1


@pytest.mark.slow
def test_cost_gradient_is_finite(built):
    g = jax.grad(am.cost)(with_twist(built, -3.0))
    assert bool(jnp.all(jnp.isfinite(g)))


def with_vars(p, **kw):
    for k, v in kw.items():
        p = p.at[am.DESIGN_VARS.index(k)].set(v)
    return p


def test_elevon_yaw(built):
    """The built wing yaws adversely to its elevons in cruise; enough linear
    washout makes it proverse even with the elevon deflection drag."""
    assert float(am.lateral_evaluate(built)["elevon_yaw_cruise"]) < 0
    lat = am.lateral_evaluate(with_vars(built, twist_tip_deg=-8.0))
    assert float(lat["elevon_yaw_cruise"]) > 0


def test_tip_camber_floor(built):
    """Decambering the tip is allowed; a negatively cambered tip is not."""
    ok = with_vars(built, camber_a1=0.12, tip_camber_da1=-0.12)
    bad = with_vars(built, camber_a1=0.05, tip_camber_da1=-0.12)
    assert float(am.constraints(ok)["tip_camber_floor"]) == 0.0
    assert float(am.constraints(bad)["tip_camber_floor"]) > 0.0


BREAK_VARS = ("break_frac", "break_chord_frac", "break_thickness_frac",
              "break_camber_frac", "outer_sweep_delta_deg")


def test_shape_gradients(built):
    """Finite gradients for the twist shape and every break variable, with a
    break off the straight line (a body that tapers fast past 40% span)."""
    p = with_vars(built, twist_tip_deg=-4.0, twist_exponent=1.5, break_frac=0.4,
                  break_chord_frac=0.8, break_thickness_frac=0.7,
                  break_camber_frac=0.3, outer_sweep_delta_deg=-5.0)
    g = jax.grad(am.cost)(p)
    for n in ("twist_exponent",) + BREAK_VARS:
        assert bool(jnp.isfinite(g[am.DESIGN_VARS.index(n)])), n


def test_break_on_the_line_changes_nothing(built):
    """Moving the break along the straight root-to-tip line is the same wing:
    mass, balance, trim and the strip model's lateral checks all agree."""
    moved = with_vars(built, break_frac=0.3, break_chord_frac=0.7,
                      break_thickness_frac=0.7, break_camber_frac=0.7)
    a, b = am.evaluate(built), am.evaluate(moved)
    for k in ("mass", "cg_station", "static_margin", "i_roll", "area", "mac", "alpha_trim"):
        assert abs(float(a[k]) - float(b[k])) <= 1e-9 * max(1.0, abs(float(a[k]))), k
    la, lb = am.lateral_evaluate(built), am.lateral_evaluate(moved)
    for k in ("elevon_yaw_cruise",):
        assert abs(float(la[k]) - float(lb[k])) < 1e-9, k


def test_step_break_is_rejected(built):
    """A break that drops the chord from root to tip over a few millimetres
    is a side-on 'panel' sweep theory cannot describe: panel_sweep binds."""
    step = with_vars(built, break_frac=0.05, break_chord_frac=0.0)
    assert float(am.constraints(step)["panel_sweep"]) > 0.0
    assert float(am.constraints(built)["panel_sweep"]) == 0.0
