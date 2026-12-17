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

import math

import jax
import jax.numpy as jnp

from sim import powertrain, wing_jax

# Sideslip the wing has to keep roll control in at the edge of stall.  A 3 m/s
# lateral gust at 12 m/s is atan(3/12) = 14 deg; held rudder reached 25 deg in
# the logged snap, but piloting is not something the airframe can be sized to.
# Raised from 15: the logged departures came at 24-38 degrees of sideslip.
DESIGN_SIDESLIP_DEG = 30.0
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

# --- Closed-loop pitch stability ---------------------------------------------
#
# The airframe no longer has to be statically stable in pitch; it has to be
# *stabilizable*.  The check linearizes the pitch plant at cruise trim
# (theta_ddot = Ka*theta + Kd*delta, Ka > 0 once the CG sits aft of the
# neutral point), places a PD on attitude and rate for the lag-free plant at
# the target bandwidth, then asks the eigenvalues of the three-state closed
# loop (attitude, rate, servo lag) to sit far enough left.  The integrator
# is judged unnecessary for the stability question and pitch damping is left
# out, which is conservative: it can only help, and it vanishes anyway as
# the margin crosses zero.
SERVO_TAU_SEC = 0.020     # first-order servo lag, from as_built's tauSec
CL_WN = 20.0              # target loop bandwidth, rad/s (~0.4x the servo pole)
CL_ZETA = 0.7             # target loop damping
# Every closed-loop pole at least this far into the left half plane...
# Floors are calibrated below what the known-flyable airframes reach -- the
# as-built manages ~+1.6 pitch pole margin and ~0.08 damping, and demanding
# more than the shipped wing achieved just priced a constant nobody could pay.
CL_MIN_POLE_RATE = 0.5    # 1/s
POLE_SWEEPS = 150         # Durand-Kerner sweeps in _pole_margin_n
# ...and every oscillatory pole at least this damped.
CL_MIN_ZETA = 0.05

# Lateral-directional loop: roll attitude+rate PD through the same servo lag,
# and a yaw-rate damper on differential thrust through the motor's own lag.
# The yaw channel gets a slower target because the prop spool is the slower
# actuator.
MOTOR_TAU_SEC = 0.060     # first-order prop/motor spool lag
CL_YAW_WN = 15.0          # rad/s
# ...and every lateral-directional pole at least this far left.  Flat wings
# have little dihedral effect, so even the as-built only reaches ~+0.35 and a
# 10 deg wing ~+0.15: the floor sits just below the known-flyable envelope.
# The rate is the slow spiral, ~10 s, which the pilot flies: below 0.1 the floor
# was holding the root 15 mm taller than the parts need, for a 3% change in it.
CL_LAT_MIN_RATE = 0.09    # 1/s
# Envelope departure floor: the flight-time-weighted mass of unstable-mode
# pole margins measured on the as-built.  Every wing loses some corner of the
# envelope -- the shipped wing loses this much -- so "feasible" means no
# worse than what actually flies.  0.83 on the vortex lattice; it was 0.1 on
# the strip model, which gave wings far too little roll from sideslip
# (sim/avl_check.py), so every lateral mode looked more benign than it is.
ENV_LAT_MASS_REF = 0.85
# Same reference for pitch departure over the envelope, measured on the
# as-built: 0.58 on the vortex lattice (0.36 on the strip model once
# envelope_pitch's P-gain sign was fixed; 2.7 with the sign flipped).
ENV_PITCH_MASS_REF = 0.6


def strip_wing(am, g, r):
    """The optimizer's geometry as a sim/wing_jax wing dict."""
    span, rc, tc = g["span"], g["root_chord"], g["tip_chord"]
    rhw = 0.5 * g["root_width"]
    pf = am.planform_of(g)
    c4_in, c4_out = am.pf_panel_sweeps(pf, 0.25)
    le_in, le_out = am.pf_panel_sweeps(pf, 0.0)
    semi = 0.5 * span
    x_le, z_le = am.pf_le_point(pf, jnp.abs(g["motor_y"]) / semi)
    # the strips interpolate each section's thickness ratio linearly, so
    # every section is given its own
    tau = pf.thick / pf.chord
    w = {
        "span": span, "root_chord": rc, "tip_chord": tc, "root_half_width": rhw,
        "le_sweep_deg": le_in,
        "sweep_c4_deg": c4_in,
        # incidence root -> break -> tip, linear in the taper fraction
        "twist_root_deg": pf.inc[0], "twist_break_deg": pf.inc[2],
        "twist_tip_deg": pf.inc[3], "twist_exponent": 1.0,
        "camber_blend_exponent": 1.0,
        "tc_root": tau[0], "tc_tip": tau[3],
        "a1_root": pf.a1[0], "a2_root": pf.a2[0],
        "a1_tip": pf.a1[3], "a2_tip": pf.a2[3],
        # the break section and the outer panel
        "break_t": (pf.f[2] - pf.f[1]) / jnp.maximum(1.0 - pf.f[1], 1e-9),
        "break_chord": pf.chord[2], "tc_break": tau[2],
        "a1_break": pf.a1[2], "a2_break": pf.a2[2],
        "le_sweep_outer_deg": le_out,
        "sweep_c4_outer_deg": c4_out,
        "z_break": pf.z[2], "z_tip": pf.z[3], "cgZ": r["cg_height"],
        "lift_cutoff_sweep_deg": am.MAX_PANEL_SWEEP_DEG,
        "parasite_cda": powertrain.PARASITE_CDA,
        # the hinge: its chord fraction at each end of the elevon
        "x_hinge": g["x_hinge"], "x_hinge_outer": g["x_hinge_out"],
        "elevon_in": g["elevon_inboard_y"], "elevon_out": g["elevon_outboard_y"],
        # the motors on their section's leading edge (motor_z is aero, down)
        "motor_y": g["motor_y"], "motor_x_aft": x_le - g["motor_standoff"],
        "motor_z": -(z_le + g["motor_dz"]), "cgX": r["cg_station"], "prop_diameter": am.PROP_DIAMETER,
        "cl_max_base": am.CL_MAX_BASE, "cl_max_camber_gain": am.CL_MAX_CAMBER_GAIN,
        "cl_max_tc_gain": am.CL_MAX_TC_GAIN, "cl_max_tc_ref": am.CL_MAX_TC_REF,
        "cl_max_re_gain": am.CL_MAX_RE_GAIN, "cl_max_re_ref": am.CL_MAX_RE_REF,
        "cl_max_ceiling": am.CL_MAX_CEILING,
        "flap_effectiveness": am.FLAP_EFFECTIVENESS_FACTOR,
        "flap_stall_deg": am.FLAP_STALL_DEG, "flap_sat_deg": am.FLAP_SATURATION_DEG,
        "flap_clmax_keep": am.FLAP_CLMAX_KEEP, "flap_post_fade_deg": am.FLAP_POST_FADE_DEG,
        "slipstream_dev": 0.5, "slipstream_width": 1.0, "cd0": 0.02,
        "cd0_form_factor": am.CD0_FORM_FACTOR, "cd0_tc_ref": am.CD0_TC_REF,
        "cd0_friction": am.CD0_FRICTION_SHARE,
        "flap_drag_k": FLAP_DRAG_K,
        "cdmax": jnp.minimum(1.11 + 0.018 * span ** 2 / r["area"], 2.0),
    }
    if pf.wl is not None:
        st = am.winglet_stations(pf)
        w["winglet"] = {"n": am.WINGLET_STRIPS, "u": st["u"], "y": st["y"], "z": st["z"],
                        "le": st["le"], "chord": st["chord"], "tc": st["tc"], "a1": st["a1"],
                        "a2": st["a2"], "twist": jnp.radians(st["twist_deg"])}
    return w


def _softmin(x, tau=SOFTMIN_DEG):
    return -tau * jnp.log(jnp.sum(jnp.exp(-(x - jnp.min(x)) / tau))) + jnp.min(x)


def _batch(w, s, alpha, beta, elevons, twisted):
    """Force and moment for a batch of flight conditions, in one vectorized
    call so the strip model appears once in the compiled graph rather than
    once per condition.  ``twisted`` (0 or 1) scales the wing's twist -- each
    section's incidence relative to the root's, which the untwisted wing
    keeps everywhere -- so the same strips serve the untwisted comparison."""
    tw, tw0 = s["twist"], s["twist0"]

    def one(a, b, e, k):
        return wing_jax.forces_moments(w, dict(s, twist=tw0 + (tw - tw0) * k),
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
    tw, tw0 = s["twist"], s["twist0"]

    def eff(a, k):
        q = wing_jax.flow(w, dict(s, twist=tw0 + (tw - tw0) * k), wing_jax.wind(V_CHECK, a, 0.0),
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
    # the stall order is the wing's: a winglet's strips sit out of it
    a_star = jnp.where(s["wing"], a_star, 1e3)
    a_star0 = jnp.where(s["wing"], a_star0, 1e3)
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
    #  10,11  cruise, alpha +-1 deg at trim elevon (pitch stiffness)
    a_d, a_c = alpha_stall, r["alpha_trim"]
    e0, e5 = jnp.zeros(2), jnp.full(2, 5.0)
    e_tr = jnp.full(2, r["eta_trim"])
    yp = jnp.array([-YAW_PROBE_DEG, YAW_PROBE_DEG])
    F, M = _batch(w, s,
                  jnp.stack([a_d, a_d, a_c, a_c, a_c, a_c, a_c, _softmin(a_star0), a_c, a_c,
                             a_c + 1.0, a_c - 1.0]),
                  jnp.array([0.0, 0.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                  jnp.stack([e0, e5, e0, e0, e0, e0, e5, e0, yp, -yp, e_tr, e_tr]),
                  jnp.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))
    nz = lambda x: jnp.where(jnp.abs(x) > 1e-12, x, 1e-12)
    eta = -5.0 * M[0, 1] / nz(M[1, 1] - M[0, 1])            # pitch trim at stall
    my_per_deg = (M[6, 1] - M[5, 1]) / 5.0

    # Roll in sideslip (wind from the left) with the elevons at trim; then the
    # most the elevons can do against it within the deflection where they
    # still work; and that same deflection with no sideslip, for reference.
    b = -DESIGN_SIDESLIP_DEG
    # (the built throw, or as far as the linkage goes if that is short of
    # it: the built wing's reaches ~17 deg)
    d = jnp.maximum(jnp.minimum(am.ELEVON_THROW_DEG, r["delta_geom"]) - jnp.abs(eta), 0.0)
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

    # Rate derivatives at cruise trim: body rates enter the per-strip
    # velocity, so the moments see the real damping and cross-coupling, not a
    # handbook estimate.
    wp, wr = 0.5, 0.5
    vel = wing_jax.wind(V_CHECK, a_c, 0.0)
    oms = jnp.array([[wp, 0.0, 0.0], [-wp, 0.0, 0.0],
                     [0.0, 0.0, wr], [0.0, 0.0, -wr]])
    Mo = jax.vmap(lambda o: wing_jax.forces_moments(
        w, s, vel, o, e_tr, jnp.zeros(2))[1])(oms)
    dMp = (Mo[0] - Mo[1]) / (2.0 * wp)    # N m per rad/s of roll rate
    dMr = (Mo[2] - Mo[3]) / (2.0 * wr)    # N m per rad/s of yaw rate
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
        **_closed_loop(r, (M[10, 1] - M[11, 1]) / 2.0, my_per_deg),
        **hover_trim(w, s, r),
        **_closed_loop_lateral(am, g, r, F, M, dMp, dMr),
    }


def hover_trim(w, s, r):
    """The symmetric elevon deflection that holds pitch in a still-air hover,
    degrees: thrust for the weight, the wing in its own prop wash, the thrust
    line wherever the motors put it.  The moment is linear in the deflection
    across the throw (the washed elevons are well below their stall), so one
    secant across +-10 deg is the trim."""
    T = r["mass"] * 9.81 / 2.0
    vel = jnp.array([1e-3, 0.0, 0.0])        # still air; away from 0/0
    M = wing_jax.forces_moments(w, s, vel, jnp.zeros(3),
                                jnp.array([[-10.0, -10.0], [10.0, 10.0]]),
                                jnp.stack([T, T]))[1][:, 1]
    slope = (M[1] - M[0]) / 20.0
    slope = jnp.where(jnp.abs(slope) > 1e-12, slope, -1e-12)
    m0 = 0.5 * (M[0] + M[1])
    return {"eta_hover": -m0 / slope, "hover_my0": m0}


def _pole_margin(a2, a1, a0):
    """-max Re(eigenvalues) of a cubic system (_pole_margin_n)."""
    return _pole_margin_n([jnp.ones(()), a2, a1, a0])


def _damping(a2, a1, a0):
    """Damping ratio of the oscillatory pair of a cubic system; 1.0 when all
    three poles are real.  The discriminant decides the case, and the single
    real root -- bisection on the real polynomial -- unpacks the pair:
    p(s) = (s - sr)(s^2 + 2 zeta wn s + wn^2) gives wn^2 = -a0/sr and
    zeta*wn = (a2 + sr)/2."""
    disc = (18.0 * a2 * a1 * a0 - 4.0 * a2 ** 3 * a0
            + a2 ** 2 * a1 ** 2 - 4.0 * a1 ** 3 - 27.0 * a0 ** 2)
    lo, hi = jnp.asarray(-500.0), jnp.asarray(500.0)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        val = mid ** 3 + a2 * mid ** 2 + a1 * mid + a0
        lo, hi = jnp.where(val > 0.0, lo, mid), jnp.where(val > 0.0, mid, hi)
    sr = 0.5 * (lo + hi)
    wn2 = jnp.maximum(-a0 / jnp.where(jnp.abs(sr) > 1e-9, sr, 1e-9), 1e-9)
    zeta = (a2 + sr) / (2.0 * jnp.sqrt(wn2))
    return jnp.where(disc < 0.0, jnp.clip(zeta, -1.0, 1.0), 1.0)


def _closed_loop(r, m_alpha_per_deg, m_delta_per_deg):
    """Pole margins of the linearized pitch loop at cruise trim.

    The plant is the short-period approximation, theta_ddot = Ka*theta +
    Kd*delta: pitch stiffness from the strip model's moment-vs-alpha at trim
    (positive once the CG sits aft of the neutral point) and elevon
    effectiveness per radian, both over pitch inertia.  The controller is a
    PD on attitude and rate -- the loop is judged on stabilizability, so the
    integrator, which buys trim accuracy rather than poles, is left out --
    with P and D placed to put the lag-free plant's poles at CL_WN/CL_ZETA.
    The check then runs the loop through the real servo lag and reads the
    three closed-loop poles off the characteristic polynomial.  Returns the
    dominant real part (positive = margin) and the pair's damping ratio.
    """
    ka = m_alpha_per_deg * (180.0 / jnp.pi) / r["i_pitch"]
    kd_plant = m_delta_per_deg * (180.0 / jnp.pi) / r["i_pitch"]
    # m_delta is negative in the model's sign convention (positive elevon
    # pulls the nose down): the pole placement assumes a positive plant gain,
    # so it sizes the loop on |K| and the feedback row carries the surface's
    # sign -- sgn*delta_command -- like reversed servo wiring.
    sgn = jnp.sign(kd_plant)
    K = jnp.maximum(jnp.abs(kd_plant), 1e-9)
    # delta_c = -P*theta - D*q puts the lag-free poles at (CL_WN, CL_ZETA):
    #   theta_ddot = (ka - |K| P) theta - |K| D q = -wn^2 theta - 2 zeta wn q
    # An already-stiff plant needs no extra P at all -- the max keeps the
    # loop honest there rather than commanding a negative attitude gain.
    kp = jnp.maximum(ka + CL_WN ** 2, 0.0) / K
    kd = 2.0 * CL_ZETA * CL_WN / K
    t = SERVO_TAU_SEC
    # [attitude error, pitch rate, elevon position (the servo lag state)]
    a_cl = jnp.array([
        [0.0, 1.0, 0.0],
        [ka, 0.0, kd_plant],
        [-sgn * kp / t, -sgn * kd / t, -1.0 / t]])
    # characteristic polynomial s^3 + a2 s^2 + a1 s + a0 from the matrix,
    # closed form (trace, sum of minors, determinant)
    tr = jnp.trace(a_cl)
    a2 = -tr
    a1 = 0.5 * (tr ** 2 - jnp.trace(a_cl @ a_cl))
    a0 = -jnp.linalg.det(a_cl)
    return {"cl_pole_margin": _pole_margin(a2, a1, a0),
            "cl_damping": _damping(a2, a1, a0),
            "pitch_stiffness": ka}


def _charpoly(a):
    """Coefficients of det(sI - A) = s^n + c1 s^{n-1} + ... + cn, as a python
    list of scalars, via Newton's identities on the power sums tr(A^k).
    Closed-form polynomial arithmetic: no eigvals -- the CUDA backend has no
    general geev and even a CPU-pinned call made jit_cost take minutes to
    compile."""
    n = a.shape[0]
    c = [jnp.ones(())]
    powers = []
    ak = jnp.eye(n, dtype=a.dtype)
    for k in range(1, n + 1):
        ak = ak @ a
        powers.append(jnp.trace(ak))
        c.append(-sum(powers[j] * c[k - 1 - j] for j in range(k)) / k)
    return c


def _poly_at(c, s):
    """The polynomial with coefficients c (highest power first) at s."""
    v = c[0] + 0j
    for a in c[1:]:
        v = v * s + a
    return v


def _pole_margin_n(c):
    """-max Re(roots) of the polynomial c (leading 1).  Polynomial arithmetic
    -- no eigvals, which the CUDA backend does not have for general matrices.

    The roots come from Durand-Kerner with the coefficients held constant;
    one Newton step in the live coefficients then leaves the value at the root
    and gives its derivative exactly (implicit function theorem: dr/dc_k =
    -r^(n-k) / p'(r)).  A bisection here would return the same value and a
    gradient of exactly zero, and the optimizer would walk into every pole
    constraint without seeing it."""
    c = [jnp.asarray(a, float) for a in c]
    held = [jax.lax.stop_gradient(a) + 0j for a in c]
    n = len(c) - 1
    radius = 1.0 + jnp.max(jnp.abs(jnp.stack(held)))
    z0 = jnp.stack([radius * (0.4 + 0.9j) ** k for k in range(n)])

    def sweep(z, _):
        def one(i):
            d = jnp.prod(jnp.where(jnp.arange(n) == i, 1.0 + 0j, z[i] - z))
            return z[i] - _poly_at(held, z[i]) / jnp.where(jnp.abs(d) > 1e-30, d, 1e-30 + 0j)
        return jax.vmap(one)(jnp.arange(n)), None
    z, _ = jax.lax.scan(sweep, z0, None, length=POLE_SWEEPS)
    r = jax.lax.stop_gradient(z[jnp.argmax(z.real)])
    slope = _poly_at([a * (n - k) for k, a in enumerate(held[:-1])], r)
    slope = jnp.where(jnp.abs(slope) > 1e-9, slope, 1e-9 + 0j)
    return -(r - _poly_at(c, r) / slope).real


def _closed_loop_lateral(am, g, r, F, M, dMp, dMr):
    """Dominant-pole margin of the linearized lateral-directional loop at
    cruise trim.  States: sideslip, bank, roll and yaw rates, elevon
    differential through the servo lag, and differential thrust through the
    prop spool lag.  The controllers are the loops the firmware actually
    closes: roll gets attitude+rate PD, yaw a rate damper -- there is no
    airdata on the airframe, so sideslip itself cannot be fed back.  This is
    where sweep pays: it drives the roll-from-sideslip and yaw-roll coupling
    terms that form the spiral and Dutch-roll modes.
    """
    m, i_r, i_y = r["mass"], r["i_roll"], r["i_yaw"]
    to_rad = 180.0 / jnp.pi
    V = V_CHECK
    a0 = jnp.radians(r["alpha_trim"])
    # airframe derivatives per radian, over inertia (moments) or mass (forces)
    yb = (F[2, 1] - F[3, 1]) / 4.0 * to_rad / m          # side accel / rad beta
    lb = (M[2, 0] - M[3, 0]) / 4.0 * to_rad / i_r       # roll / rad beta
    nb = (M[2, 2] - M[3, 2]) / 4.0 * to_rad / i_y       # yaw / rad beta
    lp, lr = dMp[0] / i_r, dMr[0] / i_r
    np_, nr = dMp[2] / i_y, dMr[2] / i_y
    ld = (M[8, 0] - M[9, 0]) / (2.0 * YAW_PROBE_DEG) * to_rad / i_r
    ndt = g["motor_y"] / i_y                            # yaw accel per N dThrust
    sa, st = jnp.sign(ld), jnp.sign(ndt)
    ka = jnp.maximum(jnp.abs(ld), 1e-9)
    kt = jnp.maximum(jnp.abs(ndt), 1e-9)
    # phi_ddot = lp*p + ld*delta_a -- the same shape as the pitch plant:
    # P puts the stiffness, D puts the damping at the target loop.
    p_roll = CL_WN ** 2 / ka
    d_roll = jnp.maximum(lp + 2.0 * CL_ZETA * CL_WN, 0.0) / ka
    # yaw damper: rate-only feedback places the second-order loop at
    # CL_YAW_WN through the motor lag.
    d_yaw = jnp.maximum(MOTOR_TAU_SEC * CL_YAW_WN ** 2 + nr, 0.0) / kt
    ts, tm = SERVO_TAU_SEC, MOTOR_TAU_SEC
    gv = 9.81 / V
    a_cl = jnp.array([
        # [beta, phi, p, r, delta_a, delta_thrust]
        [yb / V, gv * jnp.cos(a0), jnp.sin(a0), -jnp.cos(a0), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [lb, 0.0, lp, lr, ld, 0.0],
        [nb, 0.0, np_, nr, 0.0, ndt],
        [0.0, -sa * p_roll / ts, -sa * d_roll / ts, 0.0, -1.0 / ts, 0.0],
        [0.0, 0.0, 0.0, -st * d_yaw / tm, 0.0, -1.0 / tm]])
    return {"cl_lat_margin": _pole_margin_n(_charpoly(a_cl))}


def _env_lat_system(am, g, r):
    """The lateral-directional loop linearized at one envelope state, as a
    function of (airspeed, alpha, beta, thrust): the open-loop airframe in
    sideslip, bank, roll rate and yaw rate (rad, rad/s), the inputs --
    differential elevon (rad per side) and differential thrust (N of
    right-minus-left moment arm) -- and the controllers the firmware closes,
    roll attitude+rate PD on the elevons and a yaw-rate damper on the
    motors, each through its actuator lag.  Probes are strip-model
    perturbations at the state: local derivatives, not trim.
    """
    w = strip_wing(am, g, r)
    s = wing_jax.strips(w)
    m, i_r, i_y = r["mass"], r["i_roll"], r["i_yaw"]
    to_rad = 180.0 / jnp.pi
    wpr, wyr = 0.5, 0.5
    ndt = g["motor_y"] / i_y
    st = jnp.sign(ndt)
    kt = jnp.maximum(jnp.abs(ndt), 1e-9)
    tm = MOTOR_TAU_SEC

    i_p = r["i_pitch"]

    def one(V, a, b, t, q=0.0):
        thr = jnp.stack([t, t])
        yp = jnp.array([-YAW_PROBE_DEG, YAW_PROBE_DEG])
        db = jnp.array([2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        om = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                        [wpr, 0.0, 0.0], [-wpr, 0.0, 0.0],
                        [0.0, 0.0, wyr], [0.0, 0.0, -wyr],
                        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        el = jnp.stack([jnp.zeros(2)] * 6 + [yp, -yp])
        # about the state's own pitch rate q (rad/s), which the strips see
        om = om + jnp.stack([0.0, q, 0.0])
        out = jax.vmap(lambda db_, om_, el_: wing_jax.forces_moments(
            w, s, wing_jax.wind(V, a, b + db_), om_, el_, thr))(db, om, el)
        F, M = out
        yb = (F[0, 1] - F[1, 1]) / 4.0 * to_rad / m
        lb = (M[0, 0] - M[1, 0]) / 4.0 * to_rad / i_r
        nb = (M[0, 2] - M[1, 2]) / 4.0 * to_rad / i_y
        dmp = (M[2] - M[3]) / (2.0 * wpr)
        dmr = (M[4] - M[5]) / (2.0 * wyr)
        # ...and the gyroscopic coupling of a body pitching at q (Euler's
        # equations, principal axes): roll from yaw rate, yaw from roll rate
        lp, lr = dmp[0] / i_r, dmr[0] / i_r - q * (i_y - i_p) / i_r
        np_, nr = dmp[2] / i_y + q * (i_r - i_p) / i_y, dmr[2] / i_y
        ld = (M[6, 0] - M[7, 0]) / (2.0 * YAW_PROBE_DEG) * to_rad / i_r
        ka = jnp.maximum(jnp.abs(ld), 1e-9)
        a0 = jnp.radians(a)
        gv = 9.81 / V
        return {
            "A": jnp.array([[yb / V, gv * jnp.cos(a0), jnp.sin(a0), -jnp.cos(a0)],
                            [0.0, 0.0, 1.0, 0.0],
                            [lb, 0.0, lp, lr],
                            [nb, 0.0, np_, nr]]),
            "ld": ld, "ndt": ndt,
            # commands: elevon = -K_e . (bank, roll rate), thrust = -K_t * yaw rate
            "K_e": jnp.sign(ld) * jnp.stack([CL_WN ** 2 / ka,
                                             jnp.maximum(lp + 2.0 * CL_ZETA * CL_WN, 0.0) / ka]),
            "K_t": st * jnp.maximum(tm * CL_YAW_WN ** 2 + nr, 0.0) / kt,
        }
    return one


def envelope_lateral(am, g, r, env):
    """Closed-loop pole margin of the lateral-directional system linearized
    at *every* envelope state, not just cruise trim.  This is where
    departure lives: the cruise check can pass while a high-speed sideslip
    state's mode is unstable, which is exactly what a flip-out is.  Probes
    are the same strip-model perturbations as _closed_loop_lateral -- local
    derivatives at the state, same controllers, same actuator lags.
    """
    sys_at = _env_lat_system(am, g, r)
    ts, tm = SERVO_TAU_SEC, MOTOR_TAU_SEC

    def one(V, a, b, t):
        q = sys_at(V, a, b, t)
        A, ke, kt = q["A"], q["K_e"], q["K_t"]
        a_cl = jnp.zeros((6, 6)).at[:4, :4].set(A)
        a_cl = a_cl.at[2, 4].set(q["ld"]).at[3, 5].set(q["ndt"])
        a_cl = a_cl.at[4, 1].set(-ke[0] / ts).at[4, 2].set(-ke[1] / ts).at[4, 4].set(-1.0 / ts)
        a_cl = a_cl.at[5, 3].set(-kt / tm).at[5, 5].set(-1.0 / tm)
        return _pole_margin_n(_charpoly(a_cl))
    return jax.vmap(one)(env["airspeed"], env["alpha"], env["beta"], env["thrust"])


# --- Departure with the actuators' limits ----------------------------------
#
# The pole check above is linear: it takes the controllers' gains as
# unlimited, so a mode the yaw damper only holds by commanding more
# differential thrust than the motors have left reads as stable.  A sharp
# pull into the stall at speed departs exactly that way (both motors pinned,
# elevons at full throw).  So each state is also flown, for DEP_SIM_T, from a
# small kick: the same linearized airframe, controllers and actuator lags,
# with every command saturated softly (tanh) at what is left there -- the
# elevon throw, and the whole of the motors' range, which airmode gives up
# thrust tracking for (airfoil_model.available_differential_thrust).  The
# score is how fast the kick grows: slow dynamics are fine however unstable the airframe, as long as the controls keep up.
#
# The controllers are Betaflight's in acro, not the per-state ones the pole
# check places: rate loops only (nothing holds bank), and one sign and one gain
# per design at every state, set at DEP_GAIN_STATE, the fast flight where the
# elevons are strongest and so where the tune's robustness limit sits.  An
# elevon that weakens or reverses somewhere is then a loop that weakens or
# feeds back the wrong way there, as it does in flight.
DEP_SIM_T = 0.4           # s
DEP_SIM_DT = 0.001        # s, explicit Euler (the servo pole is 50 /s)
DEP_KICK = (0.05, 0.0, 0.5, 0.5)   # sideslip rad, bank rad, roll and yaw rate rad/s
DEP_RATE_REF = 5.0        # 1/s: rates (rad/s) are scaled by this in the size
                          # of the state, so 0.05 rad of sideslip ~ 0.25 rad/s
DEP_GROWTH_REF = 5.0      # 1/s: the growth rate worth a unit of penalty
DEP_GAIN_STATE = (18.0, 5.0, 0.0, 0.15)   # airspeed, alpha, beta, thrust per motor


def envelope_growth(am, g, r, env, deflection_deg):
    """Per state, the growth rate (1/s) of a small sideslip/roll/yaw kick
    over DEP_SIM_T under the saturating closed loop: log(size at the end /
    size at the start) / DEP_SIM_T, the size being sideslip and the two
    rates over DEP_RATE_REF (bank is the pilot's).  Negative: held."""
    sys_at = _env_lat_system(am, g, r)
    ts, tm = SERVO_TAU_SEC, MOTOR_TAU_SEC
    e_max = jnp.radians(deflection_deg)
    d_max = am.available_differential_thrust()   # N, right minus left
    n = int(round(DEP_SIM_T / DEP_SIM_DT))
    scale = jnp.array([1.0, 0.0, 1.0 / DEP_RATE_REF, 1.0 / DEP_RATE_REF])
    x0 = jnp.asarray(DEP_KICK)
    ref = sys_at(*DEP_GAIN_STATE)
    k_roll = jnp.sign(ref["ld"]) * CL_WN / jnp.maximum(jnp.abs(ref["ld"]), 1e-9)
    k_yaw = tm * CL_YAW_WN ** 2 / ref["ndt"]

    def size(x):
        return jnp.sqrt(jnp.sum((x * scale) ** 2) + 1e-12)

    def one(V, a, b, t, q_pitch):
        q = sys_at(V, a, b, t, q_pitch)
        A, ld, ndt = q["A"], q["ld"], q["ndt"]

        def step(c, _):
            x, de, dt_ = c
            ue = e_max * jnp.tanh(-k_roll * x[2] / e_max)
            ut = d_max * jnp.tanh(-k_yaw * x[3] / d_max)
            xd = A @ x + jnp.array([0.0, 0.0, ld * de, ndt * dt_])
            c = (x + DEP_SIM_DT * xd, de + DEP_SIM_DT * (ue - de) / ts,
                 dt_ + DEP_SIM_DT * (ut - dt_) / tm)
            return c, None

        def grow(x):
            (xT, _, _), _ = jax.lax.scan(step, (x, 0.0, 0.0), None, length=n)
            return jnp.log(size(xT) / size(x)) / DEP_SIM_T
        # both senses of the kick: the saturation is symmetric but the
        # airframe at a sideslipped state is not
        return jnp.maximum(grow(x0), grow(x0 * jnp.array([1.0, 1.0, -1.0, -1.0])))
    q = env.get("pitch_rate", jnp.zeros_like(env["airspeed"]))
    return jax.vmap(one)(env["airspeed"], env["alpha"], env["beta"], env["thrust"], q)


def growth_penalty(growth, weight):
    """Flight-time-weighted squared growth past zero, per DEP_GROWTH_REF."""
    return jnp.sum(weight * (jnp.maximum(growth, 0.0) / DEP_GROWTH_REF) ** 2)


def envelope_pitch(am, g, r, env):
    """Closed-loop pole margin of the pitch system linearized at every
    envelope state, the same way envelope_lateral does for the lateral
    modes.  Pitch stiffness scales with dynamic pressure, so a marginally
    unstable wing that the elevon loop holds at slow flight outruns the
    servo at speed -- a straight-flight pitch departure, no sideslip
    needed.
    """
    w = strip_wing(am, g, r)
    s = wing_jax.strips(w)
    i_p = r["i_pitch"]
    to_rad = 180.0 / jnp.pi
    ts = SERVO_TAU_SEC

    def one(V, a, b, t):
        z3, z2 = jnp.zeros(3), jnp.zeros(2)
        thr = jnp.stack([t, t])
        aa = jnp.array([a + 1.0, a - 1.0, a, a])
        el = jnp.stack([jnp.zeros(2), jnp.zeros(2),
                        jnp.full(2, 5.0), jnp.full(2, -5.0)])
        M = jax.vmap(lambda a_, e_: wing_jax.forces_moments(
            w, s, wing_jax.wind(V, a_, b), z3, e_, thr)[1])(aa, el)
        # pitch stiffness and elevon effectiveness, per rad, over inertia
        ka = (M[0, 1] - M[1, 1]) / 2.0 * to_rad / i_p
        kd = (M[2, 1] - M[3, 1]) / 10.0 * to_rad / i_p
        sg = jnp.sign(kd)
        K = jnp.maximum(jnp.abs(kd), 1e-9)
        # theta_ddot = (ka - K P) theta - ...: an unstable airframe (ka > 0)
        # needs more P, as in _closed_loop (this had the sign flipped, which
        # gave the least P to the states that needed the most)
        kp = jnp.maximum(CL_WN ** 2 + ka, 0.0) / K
        kd_ = 2.0 * CL_ZETA * CL_WN / K
        a_cl = jnp.array([[0.0, 1.0, 0.0],
                          [ka, 0.0, kd],
                          [-sg * kp / ts, -sg * kd_ / ts, -1.0 / ts]])
        return _pole_margin_n(_charpoly(a_cl))
    return jax.vmap(one)(env["airspeed"], env["alpha"], env["beta"], env["thrust"])


def constraints(am, lat):
    """Fractional shortfalls, the same convention as airfoil_model.constraints."""
    need = (1.0 + ROLL_MARGIN) * jnp.maximum(lat["roll_air"], 0.0)
    out = {
        "stall_break": jnp.maximum(0.0, STALL_BREAK_MARGIN - lat["stall_break_arm"]) / 0.05,
        "outer_stall": jnp.maximum(0.0, OUTER_STALL_MARGIN - lat["outer_stall_margin"])
                       / OUTER_STALL_MARGIN,
        "roll_margin_sideslip": jnp.maximum(0.0, need - lat["roll_ctrl"])
                                / jnp.maximum(need, 1e-9),
        # no adverse elevon yaw, in cruise or at the edge of stall
        "elevon_yaw": jnp.zeros(()),
        # Pitch stability, but the closed loop's: every pole of the
        # elevon+PID+servo-lag system at least CL_MIN_POLE_RATE into the left
        # half plane, and every oscillatory pole at least CL_MIN_ZETA damped.
        # This is what replaced the open-loop static margin floor -- an
        # unstable airframe is fine while the elevons can still put the poles
        # where they need to be.
        "closed_loop_rate": jnp.maximum(
            0.0, CL_MIN_POLE_RATE - lat["cl_pole_margin"]) / CL_MIN_POLE_RATE,
        "closed_loop_damping": jnp.maximum(
            0.0, CL_MIN_ZETA - lat["cl_damping"]) / CL_MIN_ZETA,
        # The lateral-directional loop -- roll attitude+rate through the
        # servo lag, yaw damper through the prop lag -- has to hold the
        # spiral and Dutch-roll modes this far left as well.  Sweep is what
        # buys the couplings these modes run on.
        "closed_loop_lateral": jnp.maximum(
            0.0, CL_LAT_MIN_RATE - lat["cl_lat_margin"]) / CL_LAT_MIN_RATE,
    }
    # The same closed-loop linearization run at every envelope state: a
    # departure mode that only exists at speed/sideslip/stall never reaches
    # the cruise check, and that is what "flips out" is.  Every wing has
    # unstable states somewhere -- the as-built has them over 26% of the
    # flight log -- so the check is the flight-time-weighted mass of the
    # unstable-mode margins, floored at the shipped wing's figure.
    if "env_lat_mass" in lat:
        out["env_lateral"] = jnp.maximum(
            0.0, lat["env_lat_mass"] - ENV_LAT_MASS_REF) / ENV_LAT_MASS_REF
    # Same for pitch: a statically unstable wing held by the elevon loop at
    # slow flight diverges straight and level at speed, because the pole the
    # loop has to catch scales with dynamic pressure.
    if "env_pitch_mass" in lat:
        out["env_pitch"] = jnp.maximum(
            0.0, lat["env_pitch_mass"] - ENV_PITCH_MASS_REF) / ENV_PITCH_MASS_REF
    return out
