"""Lateral-directional stability for the design optimizer, from the same strip
+ lifting-line aerodynamics the simulator flies (sim/wing_jax.py).

The rest of airfoil_model is analytic about the planform and has no sideslip
in it at all, so nothing used to charge for what sweep does sideways: static
margin pulls the wing aft, and the roll moment from sideslip grows with it
until, near the stall, the elevons can no longer hold a wing up.  That is the
snap roll the simulator showed (sim/README.md, "Flight logs").  This module
states the two requirements that departure breaks, as constraints:

  stall break   the strips that stall first sit ahead of the CG, so the
                stall pitches the nose down instead of up.  On the built wing
                the first stall is at ~55% semi-span, 18 mm behind the CG: the
                break pitches *up*, which is the angle-of-attack jump in the
                logged snap.  This is what MIN_WASHOUT was a stand-in for;
                decambering the tip lowers its Cl_max about as much as its
                lift, so it moves the stall very little.

  outer panel   when the first strip stalls, the outer third of the span (the
                outboard elevons) still has OUTER_STALL_MARGIN of angle left,
                so roll control outlives the stall.

  roll margin   at that same edge of stall, in DESIGN_SIDESLIP_DEG of
                sideslip, the elevons -- after paying pitch trim, within the
                deflection where they still work -- out-roll the airframe by
                ROLL_MARGIN.

Both are evaluated unpowered at a slow-flight airspeed: prop wash only adds
elevon authority on the washed strips, so leaving it out is conservative.  The
weathervane stiffness and the roll from sideslip are reported but not
constrained: with no fin or winglet in the design vector, nothing could buy
more of the first except less of everything else.
"""

import jax
import jax.numpy as jnp

from sim import wing_jax

# Sideslip the wing has to keep roll control in at the edge of stall.  A 3 m/s
# lateral gust at 12 m/s is atan(3/12) = 14 deg; held rudder reached 25 deg in
# the logged snap, but piloting is not something the airframe can be sized to.
DESIGN_SIDESLIP_DEG = 15.0
# Elevon roll moment over the airframe's, minus one, at that condition.
ROLL_MARGIN = 0.25
# Angle of attack the outer third of the span must have left when the first
# strip stalls, degrees.
OUTER_STALL_MARGIN = 1.0
# Where the first-stalling strips must sit relative to the CG, as a fraction
# of the mean aerodynamic chord ahead of it.  Zero: anywhere ahead pitches the
# nose down; the normalization below prices a shortfall per 5% of MAC.
STALL_BREAK_MARGIN = 0.0
# Airspeed the lateral checks are flown at.  Moments scale with q and every
# requirement here is a ratio, so this only sets the Reynolds number of the
# Cl_max correlation -- slow flight, where this matters.
V_CHECK = 9.0
# Elevon deflection drag, dCd = K cf/c sin^2(delta): a plain flap with a gap,
# ~0.025 at 25% chord and 20 deg.  Assumed; it is what makes deflecting an
# elevon yaw the wing adversely, so without it proverse yaw comes free.
FLAP_DRAG_K = 0.9
# Elevon yaw per unit of elevon roll, (N/L for a differential deflection),
# at cruise and at the edge of stall.  Zero: no adverse yaw.  Positive is
# proverse (the bell-shaped-load behaviour that lets a finless wing turn
# coordinated); the normalization prices a shortfall per 0.02.
MIN_ELEVON_YAW_RATIO = 0.0
# Differential elevon used to measure it, degrees.
YAW_PROBE_DEG = 3.0

# Width of the soft minimum over strips, degrees.  Smooth so the optimizer
# sees a gradient from every strip near the minimum, not only the current one.
SOFTMIN_DEG = 0.15


def strip_wing(am, g, r):
    """The optimizer's geometry as a sim/wing_jax wing dict."""
    span, rc, tc = g["span"], g["root_chord"], g["tip_chord"]
    rhw = 0.5 * am.ROOT_SECTION_WIDTH
    pf = am.planform_of(g)
    c4_in, c4_out = am.pf_panel_sweeps(pf, 0.25)
    # hinge line: x_hinge of the local chord behind the local leading edge
    h_in, h_out = am.pf_panel_sweeps(pf, g["x_hinge"])
    motor_le = am.leading_edge_x(span, jnp.abs(g["motor_y"]) / (0.5 * span),
                                 g["le_sweep_deg"], pf=pf)
    # the strips interpolate the thickness ratio linearly; the break's is that
    # line's value plus the break section's departure from the straight wing
    # (whose thickness and chord, not their ratio, are linear)
    tb = g["break_frac"]
    tau_r, tau_t = g["root_thickness"] / rc, g["tip_thickness"] / tc
    line = lambda r_, t_: r_ + (t_ - r_) * tb
    tc_break = (line(tau_r, tau_t) + pf.thick[2] / pf.chord[2]
                - line(g["root_thickness"], g["tip_thickness"]) / line(rc, tc))
    return {
        "span": span, "root_chord": rc, "tip_chord": tc, "root_half_width": rhw,
        "le_sweep_deg": g["le_sweep_deg"],
        "sweep_c4_deg": c4_in, "hinge_sweep_deg": h_in,
        "twist_tip_deg": g["twist_tip_deg"],
        "twist_exponent": g["twist_exponent"],
        "camber_blend_exponent": 1.0,
        "tc_root": tau_r, "tc_tip": tau_t,
        "a1_root": g["camber_a1"], "a2_root": g["camber_a2"],
        "a1_tip": g["tip_camber_a1"], "a2_tip": g["tip_camber_a2"],
        # the break section and the outer panel
        "break_t": g["break_frac"], "break_chord": pf.chord[2],
        "tc_break": tc_break,
        "a1_break": pf.a1[2], "a2_break": pf.a2[2],
        "le_sweep_outer_deg": g["le_sweep_deg"] + g["outer_sweep_delta_deg"],
        "sweep_c4_outer_deg": c4_out, "hinge_sweep_outer_deg": h_out,
        "x_hinge": g["x_hinge"],
        "elevon_in": g["elevon_inboard_y"], "elevon_out": g["elevon_outboard_y"],
        "motor_y": g["motor_y"], "motor_x_aft": motor_le - g["motor_standoff"],
        "motor_z": 0.0, "cgX": r["cg_station"], "prop_diameter": am.PROP_DIAMETER,
        "cl_max_base": am.CL_MAX_BASE, "cl_max_camber_gain": am.CL_MAX_CAMBER_GAIN,
        "cl_max_tc_gain": am.CL_MAX_TC_GAIN, "cl_max_tc_ref": am.CL_MAX_TC_REF,
        "cl_max_re_gain": am.CL_MAX_RE_GAIN, "cl_max_re_ref": am.CL_MAX_RE_REF,
        "cl_max_ceiling": am.CL_MAX_CEILING,
        "flap_effectiveness": am.FLAP_EFFECTIVENESS_FACTOR,
        "flap_stall_deg": am.FLAP_STALL_DEG, "flap_sat_deg": am.FLAP_SATURATION_DEG,
        "slipstream_dev": 0.5, "slipstream_width": 1.0, "cd0": 0.02,
        "flap_drag_k": FLAP_DRAG_K,
        "cdmax": jnp.minimum(1.11 + 0.018 * span ** 2 / r["area"], 2.0),
    }


def _softmin(x, tau=SOFTMIN_DEG):
    return -tau * jnp.log(jnp.sum(jnp.exp(-(x - jnp.min(x)) / tau))) + jnp.min(x)


def _batch(w, s, alpha, beta, elevons, twisted):
    """Force and moment for a batch of flight conditions, in one vectorized
    call so the strip model appears once in the compiled graph rather than
    once per condition.  ``twisted`` (0 or 1) scales the wing's twist, so the
    same strips serve the untwisted comparison."""
    tw = s["twist"]

    def one(a, b, e, k):
        return wing_jax.forces_moments(w, dict(s, twist=tw * k),
                                       wing_jax.wind(V_CHECK, a, b), jnp.zeros(3), e)
    f = lambda x: jnp.asarray(x, float)
    return jax.vmap(one)(f(alpha), f(beta), f(elevons), f(twisted))


def stall_alphas(w, s):
    """Wing angle of attack (deg) at which each strip reaches its stall angle,
    with the elevons neutral and no sideslip, for the wing as twisted and
    untwisted.  Below stall every strip's effective angle is linear in the
    wing's (lifting line included), so two evaluations give each strip's
    crossing exactly."""
    a0, a1 = 0.0, 4.0
    tw = s["twist"]

    def eff(a, k):
        q = wing_jax.flow(w, dict(s, twist=tw * k), wing_jax.wind(V_CHECK, a, 0.0),
                          jnp.zeros(3), jnp.zeros(2), jnp.zeros(2))
        return q["a_eff"], q["a_stall"]
    e, st = jax.vmap(eff)(jnp.array([a0, a1, a0, a1]), jnp.array([1.0, 1.0, 0.0, 0.0]))
    slope = (e[1::2] - e[0::2]) / (a1 - a0)                  # rad per deg
    a_star = a0 + (st[0::2] - e[0::2]) / jnp.maximum(slope, 1e-9)
    return a_star[0], a_star[1]                              # twisted, untwisted


def evaluate(am, g, r):
    """The lateral quantities for one design: stall angles and order, the roll
    margin in sideslip at the edge of stall, and the sideslip derivatives."""
    w = strip_wing(am, g, r)
    s = wing_jax.strips(w)
    semi = 0.5 * g["span"]
    a_star, a_star0 = stall_alphas(w, s)
    outer = jnp.abs(s["y"]) >= 2.0 / 3.0 * semi
    alpha_stall = _softmin(a_star)
    alpha_outer = _softmin(jnp.where(outer, a_star, 1e3))
    # where the stall starts: quarter-chord of the first-stalling strips,
    # weighted by how close each is to being first
    wgt = jnp.exp(-(a_star - jnp.min(a_star)) / SOFTMIN_DEG)
    wgt = wgt / jnp.sum(wgt)
    x_first = jnp.sum(wgt * (s["leX"] + 0.25 * s["chord"]))
    y_first = jnp.sum(wgt * jnp.abs(s["y"])) / semi

    # Everything that only needs the stall and cruise angles, in one batch:
    #   0, 1  pitch moment at the edge of stall, elevons 0 and 5 deg (trim)
    #   2, 3  cruise, sideslip +-2 deg (derivatives, reported)
    #   4, 5  cruise pitch moment twisted / untwisted (what twist does to trim)
    #   6     cruise, untwisted, elevons 5 deg (pitch moment per degree)
    #   7     untwisted wing at its own first stall (lift, for stall speed)
    #   8, 9  cruise, differential elevon -/+ (elevon yaw per roll)
    a_d, a_c = alpha_stall, r["alpha_trim"]
    e0, e5 = jnp.zeros(2), jnp.full(2, 5.0)
    yp = jnp.array([-YAW_PROBE_DEG, YAW_PROBE_DEG])
    F, M = _batch(w, s,
                  jnp.stack([a_d, a_d, a_c, a_c, a_c, a_c, a_c, _softmin(a_star0), a_c, a_c]),
                  jnp.array([0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                  jnp.stack([e0, e5, e0, e0, e0, e0, e5, e0, yp, -yp]),
                  jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]))
    nz = lambda x: jnp.where(jnp.abs(x) > 1e-12, x, 1e-12)
    eta = -5.0 * M[0, 1] / nz(M[1, 1] - M[0, 1])            # pitch trim at stall
    my_per_deg = (M[6, 1] - M[5, 1]) / 5.0

    # Roll in sideslip (wind from the left) with the elevons at trim; then the
    # most the elevons can do against it within the deflection where they
    # still work; and that same deflection with no sideslip, for reference.
    b = -DESIGN_SIDESLIP_DEG
    d = jnp.maximum(am.FLAP_STALL_DEG - jnp.abs(eta), 0.0)
    ctrl = jnp.stack([eta - d, eta + d])
    # (rows 3, 4: differential elevon about trim at the edge of stall, for
    # the elevon yaw there)
    trim = jnp.stack([eta, eta])
    _, Mr = _batch(w, s, jnp.stack([a_d] * 5), jnp.array([b, b, 0.0, 0.0, 0.0]),
                   jnp.stack([trim, ctrl, ctrl, trim + yp, trim - yp]), jnp.ones(5))
    l_air = Mr[0, 0]
    l_ctrl = l_air - Mr[1, 0]                  # positive: opposes a right roll

    # Elevon yaw per unit of elevon roll: + = proverse.  Both are divided by
    # the *cruise* roll the differential makes, because at the edge of stall
    # the roll it makes can collapse towards zero (the roll margin constraint
    # is what watches that) and a ratio to it would blow up.
    dl_cruise = M[8, 0] - M[9, 0]
    dl_cruise = jnp.where(jnp.abs(dl_cruise) > 1e-12, dl_cruise, 1e-12)
    return {
        # twisted wing's lift at its first stall over the untwisted wing's
        "cl_max_twist_ratio": F[0, 2] / jnp.minimum(F[7, 2], -1e-9),
        "d_eta_twist": -(M[4, 1] - M[5, 1]) / nz(my_per_deg),
        "alpha_stall": alpha_stall,
        "alpha_stall_outer": alpha_outer,
        "outer_stall_margin": alpha_outer - alpha_stall,
        "stall_start_y": y_first,                       # fraction of semi-span
        # + = ahead of the CG (nose-down break), fraction of the MAC
        "stall_break_arm": (r["cg_station"] - x_first) / r["mac"],
        "eta_trim_stall": eta,
        "roll_air": l_air,
        "roll_ctrl": l_ctrl,
        "roll_ctrl_no_slip": jnp.abs(Mr[2, 0]),
        "roll_ratio": l_ctrl / jnp.maximum(jnp.abs(l_air), 1e-9),
        "elevon_yaw_cruise": (M[8, 2] - M[9, 2]) / dl_cruise,
        "elevon_yaw_stall": (Mr[3, 2] - Mr[4, 2]) / dl_cruise,
        "l_beta": (M[2, 0] - M[3, 0]) / 4.0,       # N m / deg, at cruise alpha
        "n_beta": (M[2, 2] - M[3, 2]) / 4.0,
    }


def constraints(am, lat):
    """Fractional shortfalls, the same convention as airfoil_model.constraints."""
    need = (1.0 + ROLL_MARGIN) * jnp.maximum(lat["roll_air"], 0.0)
    return {
        "stall_break": jnp.maximum(0.0, STALL_BREAK_MARGIN - lat["stall_break_arm"]) / 0.05,
        "outer_stall": jnp.maximum(0.0, OUTER_STALL_MARGIN - lat["outer_stall_margin"])
                       / OUTER_STALL_MARGIN,
        "roll_margin_sideslip": jnp.maximum(0.0, need - lat["roll_ctrl"])
                                / jnp.maximum(need, 1e-9),
        # no adverse elevon yaw, in cruise or at the edge of stall
        "elevon_yaw": (jnp.maximum(0.0, MIN_ELEVON_YAW_RATIO - lat["elevon_yaw_cruise"])
                       + jnp.maximum(0.0, MIN_ELEVON_YAW_RATIO - lat["elevon_yaw_stall"]))
                      / 0.02,
    }
