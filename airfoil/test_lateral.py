"""airfoil.lateral: the departure constraints on the built design, and what
twist does to them.  The aerodynamics is sim/wing_jax.py, which
sim/test_wing_equiv.py ties to the simulator's model."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am
from airfoil import lateral

OPTIMUM = Path(__file__).parent / "optimum.json"


@pytest.fixture(scope="module")
def built():
    """The design vector the wing was built from, untwisted."""
    opt = json.loads(OPTIMUM.read_text())
    return jnp.asarray(am.design_vector(dict(zip(opt["design_vars"], opt["x"]))))


def with_twist(p, deg):
    """Linear washout to ``deg`` at the tip: the break section on the line."""
    tb = p[am.DESIGN_VARS.index("break_frac")]
    return with_vars(p, tip_incidence_deg=deg, break_incidence_deg=deg * tb)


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
    # ...and forward, toward a nose-down break.  (On the earlier lifting
    # line 8 deg was enough to put it ahead of the CG; the vortex lattice
    # loads a swept wing's tips harder, so it takes more.)
    assert lat1["stall_break_arm"] > lat0["stall_break_arm"]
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
    lat = am.lateral_evaluate(with_twist(built, -8.0))
    assert float(lat["elevon_yaw_cruise"]) > 0


def test_tip_camber_floor(built):
    """Decambering the tip is allowed; a negatively cambered tip is not."""
    ok = with_vars(built, camber_a1=0.12, tip_camber_a1=0.0)
    bad = with_vars(built, camber_a1=0.05, tip_camber_a1=-0.07)
    assert float(am.constraints(ok)["tip_camber_floor"]) == 0.0
    assert float(am.constraints(bad)["tip_camber_floor"]) > 0.0


SECTION_VARS = ("break_frac", "break_chord", "break_thickness", "break_camber_a1",
                "break_camber_a2", "break_le", "tip_le", "break_z", "tip_z",
                "root_incidence_deg", "break_incidence_deg", "tip_incidence_deg",
                "tip_camber_a1", "tip_camber_a2")


def on_the_line(p, tb):
    """The break moved to ``tb`` along the straight root-to-tip line (the
    thickness ratio is what is linear: airfoil_model.pf_at)."""
    v = lambda k: p[am.DESIGN_VARS.index(k)]
    line = lambda r, t: r + tb * (t - r)
    chord = line(v("root_chord"), v("tip_chord"))
    return with_vars(p, break_frac=tb,
                     break_chord=chord,
                     break_thickness=chord * line(v("root_thickness") / v("root_chord"),
                                                  v("tip_thickness") / v("tip_chord")),
                     break_camber_a1=line(v("camber_a1"), v("tip_camber_a1")),
                     break_camber_a2=line(v("camber_a2"), v("tip_camber_a2")),
                     break_le=tb * v("tip_le"), break_z=tb * v("tip_z"),
                     break_incidence_deg=line(v("root_incidence_deg"), v("tip_incidence_deg")))


def nose_out(p):
    """A short, deep inner panel carrying the nose well ahead of the wing,
    with dihedral and twist on the outer panel: the shape the three free
    sections exist for."""
    rc = float(p[am.DESIGN_VARS.index("root_chord")])
    return with_vars(p, root_chord=1.4 * rc, root_thickness=0.02, break_frac=0.25,
                     break_chord=0.9 * rc, break_thickness=0.011,
                     break_le=0.03, tip_le=0.06, break_z=0.0, tip_z=0.012,
                     root_incidence_deg=1.0, break_incidence_deg=0.0,
                     tip_incidence_deg=-3.0, break_camber_a1=0.06)


def test_shape_gradients(built):
    """Finite gradients for every section variable, on a wing far from the
    straight taper (a nose fairing, dihedral and twist)."""
    g = jax.grad(am.cost)(nose_out(built))
    for n in SECTION_VARS:
        assert bool(jnp.isfinite(g[am.DESIGN_VARS.index(n)])), n


def test_break_on_the_line_changes_nothing(built):
    """Moving the break along the straight root-to-tip line is the same wing:
    mass, balance, trim and the strip model's lateral checks all agree."""
    # the built wing's break was on the line linear in thickness, which is
    # not straight in the thickness ratio (pf_at): put it on the line first
    built = on_the_line(built, float(built[am.DESIGN_VARS.index("break_frac")]))
    moved = on_the_line(built, 0.3)
    a, b = am.evaluate(built), am.evaluate(moved)
    for k in ("mass", "cg_station", "static_margin", "i_roll", "area", "mac", "alpha_trim"):
        assert abs(float(a[k]) - float(b[k])) <= 1e-9 * max(1.0, abs(float(a[k]))), k
    la, lb = am.lateral_evaluate(built), am.lateral_evaluate(moved)
    for k in ("elevon_yaw_cruise",):
        assert abs(float(la[k]) - float(lb[k])) < 1e-3 * abs(float(la[k])), k


def test_a_side_on_panel_lifts_nothing(built):
    """A break that drops the chord from root to tip over a few millimetres
    is a side-on 'panel' sweep theory cannot describe.  It is allowed, but
    past MAX_PANEL_SWEEP_DEG it carries no lift: the strip model gives its
    strips none and the analytic area leaves it out, while its skin still
    counts on the scale."""
    tc = built[am.DESIGN_VARS.index("tip_chord")]
    step = with_vars(built, break_frac=0.05, break_chord=tc)
    g, r = am.unpack(step), am.evaluate(step)
    pf = am.planform_of(g)
    assert abs(float(am.pf_panel_sweeps(pf, 0.25)[0])) > am.MAX_PANEL_SWEEP_DEG + 5.0
    assert [float(v) for v in am.pf_lift_factors(pf)][1] == 0.0
    assert float(r["area"]) < float(am.surface_area(pf))
    from sim import wing_jax
    s = wing_jax.strips(lateral.strip_wing(am, g, r))
    inner = (jnp.abs(s["y"]) > 0.5 * am.ROOT_SECTION_WIDTH) & (s["t"] <= 0.05)
    assert bool(jnp.all(jnp.where(inner, s["lift"], 0.0) == 0.0))
    assert "panel_sweep" not in am.constraints(step)


def test_the_break_section_is_free(built):
    """Nothing ties the break to the root or the tip: it can be longer than
    the root, sit ahead of it, and be thinner than the tip, and the planform
    carries exactly that."""
    rc = float(built[am.DESIGN_VARS.index("root_chord")])
    p = with_vars(built, break_chord=1.2 * rc, break_le=-0.01, break_thickness=0.004)
    pf = am.planform_of(am.unpack(p))
    assert abs(float(pf.chord[2]) - 1.2 * rc) < 1e-12
    assert abs(float(pf.le[2]) + 0.01) < 1e-12
    assert abs(float(pf.thick[2]) - 0.004) < 1e-12


def test_a_nose_carries_the_battery_ahead_of_the_wing(built):
    """Growing a nose forward of the same wing -- a longer root on a short,
    steep inner panel, the break and tip where they were -- carries the
    battery with it, ahead of the aerodynamic centre, with no more outer
    sweep: the reason the free sections exist."""
    d = 0.03
    ix = am.DESIGN_VARS.index
    rc, bs = float(built[ix("root_chord")]), float(built[ix("battery_station")])
    nose = with_vars(built, root_chord=rc + d, break_frac=0.25,
                     break_le=built[ix("break_le")] + d, tip_le=built[ix("tip_le")] + d,
                     battery_station=bs * rc / (rc + d))
    pf = am.planform_of(am.unpack(nose))
    sweeps_in, sweeps_out = (float(v) for v in am.pf_panel_sweeps(pf, 0.0))
    assert sweeps_in > 2 * sweeps_out > 0.0
    r0, r1 = am.evaluate(built), am.evaluate(nose)
    # stations from each wing's own root LE: the nose moved that d forward
    x_bat = lambda p, r: (am.mass_items(*(float(am.unpack(p)[k]) for k in (
        "span", "root_chord", "tip_chord", "root_thickness", "tip_thickness",
        "le_sweep_deg", "battery_station", "servo_chord_frac", "servo_span_frac",
        "motor_standoff", "motor_y")), pf=am.planform_of(am.unpack(p)))["battery"][1]
        - r["ac_station"])
    assert float(x_bat(nose, r1)) < float(x_bat(built, r0)) - 0.5 * d
    assert float(r1["ac_station"] - r1["cg_station"]) > float(r0["ac_station"] - r0["cg_station"])


def test_dihedral_rolls_away_from_sideslip(built):
    """Dihedral's one job: sliding right raises the right wing's angle of
    attack and rolls the aircraft left -- a more negative roll-from-sideslip
    derivative than the flat wing's."""
    semi = 0.5 * float(built[am.DESIGN_VARS.index("span")])
    up = with_vars(built, break_z=0.25 * semi * 0.1763, tip_z=semi * 0.1763)   # ~10 deg
    l0 = float(am.lateral_evaluate(built)["l_beta"])
    l1 = float(am.lateral_evaluate(up)["l_beta"])
    assert l1 < l0 - 1e-6


def test_legacy_designs_convert_to_the_same_wing():
    """An old design vector (sweeps, fractions, twist exponent) converts to
    current variables that draw the same planform and twist at the stations."""
    old = {"span": 0.3, "root_chord": 0.12, "tip_chord": 0.06, "root_thickness": 0.016,
           "tip_thickness": 0.006, "camber_a1": 0.05, "camber_a2": 0.04,
           "tip_camber_da1": -0.02, "tip_camber_da2": 0.0, "le_sweep_deg": 25.0,
           "twist_tip_deg": -4.0, "twist_exponent": 2.0, "break_frac": 0.4,
           "break_chord_frac": 0.8, "break_thickness_frac": 0.5,
           "break_camber_frac": 0.3, "outer_sweep_delta_deg": -10.0}
    pf = am.planform_of(am.unpack(jnp.asarray(am.design_vector(old))))
    semi = 0.15
    f0 = 0.5 * am.ROOT_SECTION_WIDTH / semi
    yb = 0.4 * (1 - f0) * semi
    le_b = jnp.tan(jnp.radians(25.0)) * yb
    assert abs(float(pf.le[2]) - float(le_b)) < 1e-12
    assert abs(float(pf.le[3]) - float(le_b + jnp.tan(jnp.radians(15.0)) * ((1 - f0) * semi - yb))) < 1e-12
    assert abs(float(pf.chord[2]) - (0.06 + 0.8 * 0.06)) < 1e-12
    assert abs(float(pf.inc[2]) - (-4.0 * 0.4 ** 2)) < 1e-12
    assert abs(float(pf.a1[3]) - 0.03) < 1e-12


def test_a_delta_cannot_hide_behind_the_sweep_cutoff(built):
    """A panel swept past the fade across much of the span is a delta wing
    the model does not describe: its lift is left out, so it reads as
    harmless.  The aspect ratio is taken on the whole planform, and the
    share of the span so faded is capped -- while a short side-on step (a
    pod's nose) is still allowed."""
    semi = 0.5 * float(built[am.DESIGN_VARS.index("span")])
    rc = float(built[am.DESIGN_VARS.index("root_chord")])
    # an inner panel 40% of the span at ~60 degrees, chord growing outboard
    delta = with_vars(built, break_frac=0.4, break_chord=1.3 * rc,
                      break_le=0.4 * semi * float(jnp.tan(jnp.radians(60.0))))
    pf = am.planform_of(am.unpack(delta))
    assert float(am.pf_lift_factors(pf)[1]) == 0.0
    r = am.evaluate(delta)
    assert float(r["aspect_ratio"]) < float(am.unpack(delta)["span"]) ** 2 / float(r["area"])
    assert float(am.constraints(delta)["lift_free_span"]) > 0.0
    tc = built[am.DESIGN_VARS.index("tip_chord")]
    step = with_vars(built, break_frac=0.05, break_chord=tc)
    assert float(am.constraints(step)["lift_free_span"]) == 0.0


def test_elevon_roll_does_not_reverse_through_the_stall(built):
    """A deflected flap raises the section's Cl_max (FLAP_CLMAX_KEEP), so roll
    from differential elevon weakens through the stall but keeps its sign:
    Betaflight's roll loop has one sign, and an elevon that reverses makes
    it positive feedback."""
    g, r = am.unpack(built), am.evaluate(built)
    at = lateral._env_lat_system(am, g, r)
    ld = [float(at(V, float(a), 0.0, 0.2)["ld"]) for V in (12.5, 18.0)
          for a in (0, 12, 16, 18, 20, 25, 30, 45, 60)]
    assert all(v < 0.0 for v in ld) or all(v > 0.0 for v in ld)


def test_growth_sees_the_actuator_limits(built):
    """The kick test saturates: the same state with hardly any elevon left to
    command holds the kick less well than with the full throw."""
    g, r = am.unpack(built), am.evaluate(built)
    n = 3
    state = {"airspeed": np.full(n, 12.5), "alpha": np.array([5.0, 10.0, 14.0]),
             "beta": np.zeros(n), "thrust": np.full(n, 0.2)}
    full = np.asarray(lateral.envelope_growth(am, g, r, state, 30.0))
    tiny = np.asarray(lateral.envelope_growth(am, g, r, state, 0.02))
    assert np.all(tiny > full + 0.1)


def test_pole_margin_is_the_dominant_root_with_its_gradient():
    """Value against numpy's roots, and the gradient against finite
    differences: a bisection gets the first and returns zero for the second,
    which hid every pole constraint from the optimizer."""
    rng = np.random.default_rng(0)
    for _ in range(6):
        poles = rng.uniform(-30.0, 3.0, 4)
        wn, zeta = rng.uniform(1.0, 15.0), rng.uniform(-0.2, 0.8)
        c = np.real(np.poly(np.concatenate([poles, np.roots([1.0, 2 * zeta * wn, wn ** 2])])))
        assert float(lateral._pole_margin_n(list(c))) == pytest.approx(
            -np.max(np.roots(c).real), abs=1e-6)
        f = lambda v: lateral._pole_margin_n([v[i] for i in range(c.size)])
        g = np.asarray(jax.grad(f)(jnp.asarray(c)))
        u = rng.standard_normal(c.size) * np.abs(c)
        u[0] = 0.0
        h = 1e-6 / np.max(np.abs(u / c.clip(1e-9)))
        fd = (float(f(jnp.asarray(c + h * u))) - float(f(jnp.asarray(c - h * u)))) / (2 * h)
        assert g @ u == pytest.approx(fd, rel=1e-3, abs=1e-6)


@pytest.fixture
def winglet_on():
    am.WINGLET = True
    yield
    am.WINGLET = False


def test_winglet_starts_on_the_tip_and_weighs(built, winglet_on):
    """The winglet's first station is the wing's tip section; it is a hollow
    shell like the wing (a few grams, not tens), counted in the mass and the
    roll inertia; and the strip model carries it."""
    g = am.unpack(built)
    pf = am.planform_of(g)
    st = am.winglet_stations(pf)
    assert float(st["y"][0]) == pytest.approx(0.5 * float(g["span"]))
    assert float(st["z"][0]) == pytest.approx(float(pf.z[3]))
    assert float(st["chord"][0]) == pytest.approx(float(pf.chord[3]))
    assert float(st["twist_deg"][0]) == pytest.approx(float(pf.inc[3]))
    m_w = float(am.winglet_items(pf)[0])
    assert 0.5e-3 < m_w < 10e-3
    r_on = am.evaluate(built)
    am.WINGLET = False
    r_off = am.evaluate(built)
    assert float(r_on["mass"] - r_off["mass"]) == pytest.approx(m_w, rel=1e-6)
    assert float(r_on["i_roll"]) > float(r_off["i_roll"])
    am.WINGLET = True
    s = lateral.wing_jax.strips(lateral.strip_wing(am, g, r_on))
    assert int(jnp.sum(~s["wing"])) == 2 * am.WINGLET_STRIPS


def test_downward_winglet_opposes_roll_from_sideslip(built, winglet_on):
    """A winglet hanging down rolls the wing into the slide, against the
    swept wing's roll away from it; turned up (cant past 180 is not in the
    box, so a flat one stands in) it does less."""
    def roll(cant):
        p = with_vars(built, winglet_cant_deg=cant, winglet_height=0.03)
        g, r = am.unpack(p), am.evaluate(p)
        w = lateral.strip_wing(am, g, r)
        s = lateral.wing_jax.strips(w)
        F, M = lateral.wing_jax.forces_moments(w, s, lateral.wing_jax.wind(10.0, 3.0, 10.0),
                                               jnp.zeros(3), jnp.zeros(2))
        return float(M[0])
    assert roll(90.0) > roll(0.0)
