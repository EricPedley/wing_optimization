"""JAX port of the strip + vortex-lattice aero model (sim/wing_model.py).

Same equations, vectorized over the strips and differentiable, so the design
optimizer (airfoil/airfoil_model.py) can evaluate a candidate wing with the
aerodynamics the simulator flies it with -- sideslip, stall progression and
elevon authority included.  test_wing_jax.py holds it to the numpy reference
(and so, through test_wing_equiv.py, to the C++ TailsitterPhysics).

A wing is a dict of scalars (`wing_from_params` builds one from the numpy
Params, `airfoil_model.strip_wing` from optimizer variables); `strips` turns
it into per-strip arrays.  Everything is in the aero frame (x forward, y
right, z down), moments about the CG.
"""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# The vortex lattice's influence matrix depends only on the planform, so it is
# built and factored once per wing (strips) and every flight state costs only
# back-substitutions -- no per-state O(n^3) solve, so there is nothing left
# for float32 to speed up.  Kept so the optimizer drivers' call still works.
SOLVE_DTYPE = None


def use_fp32_solve(on=True):
    global SOLVE_DTYPE
    SOLVE_DTYPE = None

# Vortex lattice layout: every spanwise strip carries N_FRONT chordwise panels
# ahead of the elevon hinge and N_AFT behind it (so the hinge is a panel edge
# on every strip), each a horseshoe vortex with its bound leg at the panel's
# quarter chord and its flow-tangency point at three quarters -- the standard
# (AVL) lattice.  The legs trail straight aft along the body x axis.
N_FRONT = 3
N_AFT = 2
N_CHORD = N_FRONT + N_AFT
WAKE_LENGTH = 1000.0      # m, how far the trailing legs run

RHO = 1.225
MU = 1.81e-5
DEG2RAD = np.pi / 180.0

WING_KEYS = (
    "span", "root_chord", "tip_chord", "root_half_width", "le_sweep_deg",
    "sweep_c4_deg", "hinge_sweep_deg", "twist_tip_deg", "twist_exponent",
    "camber_blend_exponent", "tc_root", "tc_tip",
    "a1_root", "a2_root", "a1_tip", "a2_tip", "x_hinge", "elevon_in",
    "elevon_out", "motor_y", "motor_x_aft", "motor_z", "cgX", "prop_diameter",
    "cl_max_base", "cl_max_camber_gain", "cl_max_tc_gain", "cl_max_tc_ref",
    "cl_max_re_gain", "cl_max_re_ref", "cl_max_ceiling", "flap_effectiveness",
    "flap_stall_deg", "flap_sat_deg", "flap_clmax_keep", "flap_post_fade_deg",
    "slipstream_dev", "slipstream_width",
    "cd0", "flap_drag_k", "cdmax", "cd0_form_factor", "cd0_tc_ref",
    # the break section between root and tip (wing_model.Params fills in the
    # straight line when a config has none)
    "break_t", "break_chord", "tc_break", "a1_break", "a2_break",
    "le_sweep_outer_deg", "sweep_c4_outer_deg", "hinge_sweep_outer_deg",
    # incidence at the root and the break (the tip's is twist_tip_deg), on
    # the same t^n scale as the camber, and the leading-edge heights of the
    # break and tip sections above the root chord plane (m, up), and the
    # CG's (wing_model.Params defaults: untwisted root, a flat wing, CG on
    # the root plane)
    "twist_root_deg", "twist_break_deg", "z_break", "z_tip", "cgZ",
    # quarter-chord sweep past which a panel stops lifting (see LIFT_FADE_DEG)
    "lift_cutoff_sweep_deg",
    # drag area of everything that is not wing -- booms, motor bells, the
    # props' own drag, a pod -- m^2, acting at the CG against the airspeed
    "parasite_cda")

# A panel swept past lift_cutoff_sweep_deg is outside what sweep theory (and
# this model) describes, so instead of being forbidden it is made not to
# lift: section lift, circulation and moment fade linearly to zero across
# +-LIFT_FADE_DEG of the cutoff, while its drag stays.  wing_model.py and
# TailsitterPhysics use the same ramp.
LIFT_FADE_DEG = 5.0


def lift_scale(lam_rad, cutoff_deg):
    """Fraction of its lift a strip keeps at quarter-chord sweep lam."""
    return jnp.clip((cutoff_deg + LIFT_FADE_DEG - jnp.abs(lam_rad) / DEG2RAD)
                    / (2.0 * LIFT_FADE_DEG), 0.0, 1.0)


def wing_from_params(p):
    """The numpy model's Params as a JAX wing dict."""
    return {k: float(getattr(p, k)) for k in WING_KEYS}


def span_cover(ay, dy, lo, hi):
    """Fraction of a strip of width dy centred at ay inside [lo, hi].  The
    elevon's ends and the prop wash's edges fall inside strips, so their
    effect is weighted by it rather than switched per strip: a design moved
    by less than a strip's width has to change smoothly, or the objective
    is a staircase the optimizer stalls on."""
    y0 = ay - 0.5 * dy
    return jnp.clip((hi - y0) / dy, 0.0, 1.0) - jnp.clip((lo - y0) / dy, 0.0, 1.0)


def strips(w, n=33):
    """Per-strip arrays, same layout as wing_model.build_strips."""
    n = max(3, n | 1)
    semi = 0.5 * w["span"]
    f0 = jnp.clip(w["root_half_width"] / semi, 0.0, 1.0)
    dy = w["span"] / n
    y = -semi + (jnp.arange(n) + 0.5) * dy
    t = jnp.clip((jnp.abs(y) / semi - f0) / jnp.maximum(1.0 - f0, 1e-9), 0.0, 1.0)
    ay = jnp.abs(y)
    flap = span_cover(ay, dy, w["elevon_in"], w["elevon_out"])

    def tpow(n):     # t^n, with a finite gradient in n where t = 0
        pos = t > 0.0
        return jnp.where(pos, jnp.where(pos, t, 1.0) ** n, 0.0)
    tb = w["break_t"]
    outer = t > tb

    def pw(u, ub, root, brk, tip):
        """Piecewise linear in u through (0, root), (ub, brk), (1, tip)."""
        inner = root + (brk - root) * u / jnp.maximum(ub, 1e-9)
        out = brk + (tip - brk) * (u - ub) / jnp.maximum(1.0 - ub, 1e-9)
        return jnp.where(u > ub, out, inner)
    # camber and twist blend by t^n: the break sits at tb^n on that scale
    tcb = tpow(w["camber_blend_exponent"])
    tbb = jnp.where(tb > 0.0, jnp.where(tb > 0.0, tb, 1.0) ** w["camber_blend_exponent"], 0.0)
    ttw = tpow(w["twist_exponent"])
    tbt = jnp.where(tb > 0.0, jnp.where(tb > 0.0, tb, 1.0) ** w["twist_exponent"], 0.0)
    semi_t = semi - w["root_half_width"]
    yb = tb * semi_t
    yt = jnp.maximum(ay - w["root_half_width"], 0.0)
    tan_in = jnp.tan(w["le_sweep_deg"] * DEG2RAD)
    tan_out = jnp.tan(w["le_sweep_outer_deg"] * DEG2RAD)
    tapered = ay > w["root_half_width"]

    def loft(a):
        """(chord, leading edge m aft of the root LE, leading-edge height m
        up) at |y| = a, the way the strips are lofted."""
        tt = jnp.clip((a / semi - f0) / jnp.maximum(1.0 - f0, 1e-9), 0.0, 1.0)
        at = jnp.maximum(a - w["root_half_width"], 0.0)
        return (pw(tt, tb, w["root_chord"], w["break_chord"], w["tip_chord"]),
                tan_in * jnp.minimum(at, yb) + tan_out * jnp.maximum(at - yb, 0.0),
                pw(tt, tb, 0.0, w["z_break"], w["z_tip"]))
    # dihedral of the strip's panel, from the leading-edge heights (0 on the
    # centre strip, which is a flat prism of the root)
    gam_in = jnp.arctan2(w["z_break"], jnp.maximum(yb, 1e-9))
    gam_out = jnp.arctan2(w["z_tip"] - w["z_break"], jnp.maximum(semi_t - yb, 1e-9))
    s = dict(
        y=y, dy=jnp.full(n, dy), t=t,
        chord=pw(t, tb, w["root_chord"], w["break_chord"], w["tip_chord"]),
        tc=pw(t, tb, w["tc_root"], w["tc_break"], w["tc_tip"]),
        leX=tan_in * jnp.minimum(yt, yb) + tan_out * jnp.maximum(yt - yb, 0.0),
        a1=pw(tcb, tbb, w["a1_root"], w["a1_break"], w["a1_tip"]),
        a2=pw(tcb, tbb, w["a2_root"], w["a2_break"], w["a2_tip"]),
        twist=pw(ttw, tbt, w["twist_root_deg"], w["twist_break_deg"], w["twist_tip_deg"]) * DEG2RAD,
        # the root's incidence: the twist an "untwisted" comparison keeps
        twist0=jnp.full(n, w["twist_root_deg"] * DEG2RAD),
        # leading-edge height above the root chord plane, m (up)
        zUp=pw(t, tb, 0.0, w["z_break"], w["z_tip"]),
        gam=jnp.where(tapered, jnp.where(outer, gam_out, gam_in), 0.0),
        # quarter-chord and hinge sweep of the strip's panel (0 on the centre strip)
        lam=jnp.where(tapered, jnp.where(outer, w["sweep_c4_outer_deg"], w["sweep_c4_deg"]), 0.0) * DEG2RAD,
        lam_h=jnp.where(outer, w["hinge_sweep_outer_deg"], w["hinge_sweep_deg"]) * DEG2RAD,
        flap=flap, right=y > 0.0)
    s["lift"] = lift_scale(s["lam"], w["lift_cutoff_sweep_deg"])
    # The centre strip lifts only over the part of its chord that overlaps
    # the first lifting section outboard: the root itself while the inner
    # panel lifts, the break once the inner panel is past the cutoff -- so a
    # nose or pod carried ahead of the wing is a body (drag and mass), not
    # wing.  Blended by the inner panel's own lift factor.  xLift is where a
    # strip's lift acts, m aft of the root LE: the quarter chord of the
    # lifting part.
    rc = w["root_chord"]
    lf_in = lift_scale(w["sweep_c4_deg"] * DEG2RAD, w["lift_cutoff_sweep_deg"])
    b_le = tan_in * yb
    lap = jnp.clip(jnp.minimum(rc, b_le + w["break_chord"]) - jnp.maximum(0.0, b_le), 0.0, rc)
    c_frac = lf_in + (1.0 - lf_in) * lap / jnp.maximum(rc, 1e-9)
    c_x = lf_in * 0.25 * rc + (1.0 - lf_in) * (jnp.maximum(0.0, b_le) + 0.25 * lap)
    c_x = c_x / jnp.maximum(c_frac, 1e-9)
    s["lift"] = jnp.where(tapered, s["lift"], c_frac)
    s["xLift"] = jnp.where(tapered, s["leX"] + 0.25 * s["chord"], c_x)
    s["camber_max"] = camber_max(s["a1"], s["a2"])
    s.update(_lattice(w, s, loft))
    return s


def _frames(lam, gam, side):
    """Unit vectors of each strip's untwisted section frame (aero axes):
    s-hat along the quarter-chord line outboard (swept by lam, raised by the
    dihedral gam), z-down the section normal, perpendicular to it and to body
    x, and c-flat the chord, perpendicular to both.  For a flat panel
    (cos lam, +-sin lam, 0) and straight down."""
    tl, tg = jnp.tan(lam), jnp.tan(gam)
    s_hat = jnp.stack([-tl, side, -tg], -1) / jnp.sqrt(1.0 + tl * tl + tg * tg)[..., None]
    n_yz = jnp.sqrt(s_hat[..., 1] ** 2 + s_hat[..., 2] ** 2)[..., None]
    z_down = side[..., None] * jnp.stack([jnp.zeros_like(lam), -s_hat[..., 2], s_hat[..., 1]], -1) / n_yz
    c_flat = side[..., None] * jnp.cross(s_hat, z_down)
    return s_hat, z_down, c_flat


def _segment(p, a, b):
    """Velocity at p induced by a unit vortex segment a -> b (Biot-Savart,
    right-hand rule), with a vanishing core so a point on the segment's line
    gets nothing.  Broadcasts over leading axes; the last is xyz."""
    r1, r2 = p - a, p - b
    r0 = b - a
    cx = jnp.cross(r1, r2)
    c2 = jnp.sum(cx * cx, -1)
    n1 = jnp.linalg.norm(r1, axis=-1)
    n2 = jnp.linalg.norm(r2, axis=-1)
    bad = (c2 < 1e-14) | (n1 < 1e-9) | (n2 < 1e-9)
    k = jnp.sum(r0 * (r1 / jnp.where(bad, 1.0, n1)[..., None]
                      - r2 / jnp.where(bad, 1.0, n2)[..., None]), -1)
    return jnp.where(bad[..., None], 0.0,
                     cx * (k / (4.0 * jnp.pi * jnp.where(bad, 1.0, c2)))[..., None])


def chord_stations(x_hinge):
    """Chord fractions of the lattice: panel edges (N_CHORD + 1), bound legs
    and flow-tangency points (N_CHORD each), and which panels are elevon."""
    front = jnp.linspace(0.0, 1.0, N_FRONT + 1) * x_hinge
    aft = x_hinge + jnp.linspace(0.0, 1.0, N_AFT + 1)[1:] * (1.0 - x_hinge)
    edges = jnp.concatenate([front, aft])
    d = edges[1:] - edges[:-1]
    return (edges, edges[:-1] + 0.25 * d, edges[:-1] + 0.75 * d,
            jnp.arange(N_CHORD) >= N_FRONT)


def _lattice(w, s, loft):
    """The vortex lattice of a wing: panel points, the influence matrix and
    its factorization, and the strip-sum operators the stall correction runs
    on.  Geometry only -- twist, camber and elevon deflection enter the
    flow-tangency condition (AVL's small-angle convention), not the
    geometry, so this is built once per wing.

    Points are in aero axes relative to the CG (x forward, y right, z down),
    panels flat on each strip's chord plane at its leading-edge height.
    """
    y, dy = s["y"], s["dy"]
    n = y.shape[0]
    _, xi_b, xi_c, flap_panel = chord_stations(w["x_hinge"])

    def pts(yy, xi):
        c, le, z = loft(jnp.abs(yy))
        return jnp.stack(jnp.broadcast_arrays(
            w["cgX"] - (le[:, None] + xi[None, :] * c[:, None]),
            yy[:, None] + 0.0 * xi[None, :],
            w["cgZ"] - z[:, None] + 0.0 * xi[None, :]), -1)        # (n, N_CHORD, 3)
    A = pts(y - 0.5 * dy, xi_b).reshape(-1, 3)
    B = pts(y + 0.5 * dy, xi_b).reshape(-1, 3)
    # where each horseshoe's trailing legs leave the wing (its edges' TE)
    one = jnp.ones(N_CHORD)
    TEa = pts(y - 0.5 * dy, one).reshape(-1, 3)
    TEb = pts(y + 0.5 * dy, one).reshape(-1, 3)
    P = pts(y, xi_c).reshape(-1, 3)
    far = jnp.array([-WAKE_LENGTH, 0.0, 0.0])
    # horseshoe: in from far downstream to A, along the bound leg A -> B
    # (+y on both halves, so positive circulation is lift), back out from B
    Pi = P[:, None, :]
    v = (_segment(Pi, (A + far)[None], A[None]) + _segment(Pi, A[None], B[None])
         + _segment(Pi, B[None], (B + far)[None]))                 # (N, N, 3)
    side = jnp.where(y > 0.0, 1.0, -1.0)
    _, z_down, _ = _frames(s["lam"], s["gam"], side)
    n0 = jnp.repeat(z_down, N_CHORD, axis=0)                       # (N, 3)
    aic = jnp.sum(v * n0[:, None, :], -1)
    # its explicit inverse: 165 x 165, so every per-state solve is a plain
    # matrix product -- the GPU's best case, and the batched LU solve's
    # gradient produced a transpose XLA's GPU backend could not tile
    inv = jnp.linalg.inv(aic)
    # E sums a strip's panels; H maps a uniform change in a strip's flow-
    # tangency right-hand side to every strip's total circulation
    E = jnp.repeat(jnp.eye(n), N_CHORD, axis=0)                    # (N, n)
    G = inv @ E                                                    # (N, n)
    H = E.T @ G
    # control-point arms and the camber slope / elevon mask at each panel
    xi_cp = jnp.broadcast_to(xi_c, (n, N_CHORD))
    # slope of airfoil_model.camber_line, the drawn section: the Glauert
    # series plus the A2/3 ramp that puts its trailing edge on the chord line
    th_cp = jnp.arccos(jnp.clip(1.0 - 2.0 * xi_cp, -1.0, 1.0))
    slope = (s["a1"][:, None] * jnp.cos(th_cp) + s["a2"][:, None] * jnp.cos(2.0 * th_cp)
             + s["a2"][:, None] / 3.0)
    # The trailing legs' run over the wing, bound leg to trailing edge: the
    # air crossing them in sideslip (or yaw rate) makes force where the
    # circulation steps from strip to strip -- most of a wing's roll from
    # sideslip that is not sweep (AVL counts it the same way).  Each leg as
    # (vortex-direction vector, midpoint): in from the TE at the a edge,
    # out to the TE at the b edge.
    legs = dict(vlm_la=A - TEa, vlm_ma=0.5 * (A + TEa),
                vlm_lb=TEb - B, vlm_mb=0.5 * (B + TEb))
    return dict(vlm_inv=inv, vlm_H=H, vlm_G=G, vlm_P=P, vlm_slope=jnp.arctan(slope).reshape(-1),
                **legs,
                vlm_flap=jnp.broadcast_to(flap_panel, (n, N_CHORD)).reshape(-1),
                vlm_w2d=_w2d(w["x_hinge"]))


def _w2d(x_hinge):
    """Row vector w with Gamma_2D = chord * (w . rhs): the circulation the
    same chordwise lattice carries as an infinite (2D) strip, per unit chord
    -- the strip's circulation with no 3D flow.  The difference to its real
    circulation is the induced angle.  A flat plate (rhs uniform = V alpha)
    gives w . 1 = pi, thin-airfoil theory's Gamma = pi c V alpha."""
    _, xb, xc, _ = chord_stations(x_hinge)
    a2d = 1.0 / (2.0 * jnp.pi * (xc[:, None] - xb[None, :]))
    return jnp.linalg.solve(a2d.T, jnp.ones(N_CHORD))


def camber_max(a1, a2):
    x = jnp.linspace(0.0, 1.0, 41)
    th = jnp.arccos(jnp.clip(1.0 - 2.0 * x, -1.0 + 1e-9, 1.0 - 1e-9))
    ct = jnp.cos(th)
    z = (a1[:, None] * jnp.sin(th) ** 2 / 4.0
         + a2[:, None] * (-ct ** 3 / 3.0 + ct / 2.0 - 1.0 / 6.0)
         + a2[:, None] * x / 3.0)
    return jnp.max(jnp.abs(z), axis=1)


def cl_max(w, s, re):
    cl = (w["cl_max_base"] + w["cl_max_camber_gain"] * s["camber_max"]
          + w["cl_max_tc_gain"] * (s["tc"] - w["cl_max_tc_ref"])
          + w["cl_max_re_gain"] * jnp.log(jnp.maximum(re, 1e3) / w["cl_max_re_ref"]))
    return jnp.clip(cl, 0.2, w["cl_max_ceiling"])


def cd0_for(w, tc):
    """A strip's attached-flow profile drag (wing_model.cd0_for)."""
    ff = lambda t: 1.0 + 2.7 * t + 100.0 * t ** 4
    return w["cd0"] * (1.0 + w["cd0_form_factor"] * (ff(tc) / ff(w["cd0_tc_ref"]) - 1.0))


def flap_fade(w, a_curve, a_s):
    """The share of the flap's Cl_max shift a section keeps: 1 to its stall,
    0 flap_post_fade_deg past it (wing_model.flap_fade)."""
    return jnp.clip(1.0 - (jnp.abs(a_curve) - a_s) / (w["flap_post_fade_deg"] * DEG2RAD), 0.0, 1.0)


def section_cl_cd(w, clmax, a_eff, tc):
    """Attached slope to Cl_max, Viterna-Corrigan past it (section_cl_cd_cm)."""
    slope = 2.0 * jnp.pi
    a_s = clmax / slope
    sgn = jnp.where(a_eff >= 0.0, 1.0, -1.0)
    a_abs = jnp.abs(a_eff)
    attached = a_abs <= a_s
    cdmax = w["cdmax"]
    a2 = (clmax - cdmax * jnp.sin(a_s) * jnp.cos(a_s)) * jnp.sin(a_s) / jnp.cos(a_s) ** 2
    a_post = jnp.maximum(a_abs, a_s)          # keeps the unused branch finite
    cl_post = sgn * (0.5 * cdmax * jnp.sin(2.0 * a_post)
                     + a2 * jnp.cos(a_post) ** 2 / jnp.maximum(jnp.sin(a_post), 1e-6))
    s2, s2s = jnp.sin(a_post) ** 2, jnp.sin(a_s) ** 2
    cd0 = cd0_for(w, tc)
    cd_post = jnp.maximum(cd0 + (cdmax - cd0) * (s2 - s2s)
                          / jnp.maximum(1.0 - s2s, 1e-6), 0.0)
    cl = jnp.where(attached, slope * a_eff, cl_post)
    cd = jnp.where(attached, cd0, cd_post)
    return cl, cd


def induced_velocity(thrust_n, v_inf, disk_area):
    half_v = 0.5 * v_inf
    return -half_v + jnp.sqrt(half_v ** 2 + jnp.maximum(thrust_n, 0.0) / (2.0 * RHO * disk_area))


def _frame(w, s, vel, omega, thrust_rl):
    """Per-strip velocity in the section frames: the part of flow() that the
    elevons do not enter."""
    disk_area = 0.25 * jnp.pi * w["prop_diameter"] ** 2
    half_wash = 0.5 * w["slipstream_width"] * w["prop_diameter"]
    y, chord = s["y"], s["chord"]
    r = jnp.stack([w["cgX"] - (s["leX"] + 0.25 * chord), y, w["cgZ"] - s["zUp"]], 1)
    v = vel[None, :] + jnp.cross(omega[None, :], r)

    ay = jnp.abs(y)
    in_wash = span_cover(ay, s["dy"], w["motor_y"] - half_wash, w["motor_y"] + half_wash)
    thrust = jnp.where(s["right"], thrust_rl[0], thrust_rl[1])
    wash = induced_velocity(thrust, v[:, 0], disk_area)
    v = v.at[:, 0].add(in_wash * w["slipstream_dev"] * 2.0 * wash)

    lam = s["lam"]
    side = jnp.where(s["right"], 1.0, -1.0)
    # the section frame (see _frames): dihedral tilts the normal outboard,
    # which is what makes sideslip load the two halves unequally in roll
    s_hat, z_down, c_flat = _frames(lam, s["gam"], side)
    ct, stw = jnp.cos(s["twist"])[:, None], jnp.sin(s["twist"])[:, None]
    c_hat = c_flat * ct - z_down * stw
    n_hat = c_flat * stw + z_down * ct
    un = jnp.sum(v * c_hat, 1)
    wn = jnp.sum(v * n_hat, 1)
    vs = jnp.sum(v * s_hat, 1)
    v2 = un * un + wn * wn
    vn = jnp.sqrt(v2)
    rev = un < 0.0
    # the same onset flow at every panel's flow-tangency point: body motion,
    # rotation about the CG there, and the strip's prop wash
    vp = vel[None, :] + jnp.cross(omega[None, :], s["vlm_P"])
    vp = vp.at[:, 0].add(jnp.repeat(in_wash * w["slipstream_dev"] * 2.0 * wash, N_CHORD))
    return dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, un=un, wn=wn, vs=vs,
                v2=v2, vn=vn, rev=rev, lam=lam, vp=vp, c_flat=c_flat, z_down=z_down)


def flow(w, s, vel, omega, elevons, thrust_rl):
    """Passes 1 and 2: per-strip flow, section parameters and the vortex
    lattice.  Returned separately so the stall margin of each strip can be
    read without the forces.

    The lattice gives each strip's circulation and so its induced angle --
    what the 3D flow takes off the angle the section would have in 2D; the
    nonlinear section model -- stall, post-stall, reversed flow, the
    elevon's roll-off -- takes the section's geometric angle less that.
    Where a strip is stalled, reversed, or not lifting (the sweep cutoff, a
    nose), its 2D input is clipped to what the section can carry and the
    neighbours see the downwash of that, not of the linear answer.

    ``elevons`` may be (k, 2): k conditions that differ only in the elevons,
    sharing the frame (and, as always, the factored lattice)."""
    elevons = jnp.asarray(elevons, float)
    q = _frame(w, s, vel, omega, thrust_rl)
    y, chord = s["y"], s["chord"]
    c_hat, s_hat, n_hat, lam = q["c_hat"], q["s_hat"], q["n_hat"], q["lam"]
    un, wn, vs, v2, vn, rev = q["un"], q["wn"], q["vs"], q["v2"], q["vn"], q["rev"]
    alpha = jnp.where(rev, jnp.arctan2(wn, -un), jnp.arctan2(wn, un))
    clmax = cl_max(w, s, RHO * vn * chord / MU)
    vfl = jnp.maximum(vn, 0.5)
    a_s = clmax / (2.0 * jnp.pi)
    # circulation -> 2D effective angle: Kutta-Joukowski on the swept,
    # raised bound leg (length dy*k) against the section's force on its area
    tl, tg = jnp.tan(lam), jnp.tan(s["gam"])
    k_len = jnp.sqrt(1.0 + tl * tl + tg * tg) * jnp.cos(s["gam"])
    gam_to_alpha = k_len / (jnp.pi * vfl * chord)
    lift = s["lift"]
    H = s["vlm_H"]

    def section(elevons):
        deg = jnp.where(s["right"], elevons[1], elevons[0])
        # effective over actual deflection: full to the stall, each degree
        # past it worth exp(-excess / width) (airfoil_model.flap_deflection_efficiency)
        wid = w["flap_sat_deg"] - w["flap_stall_deg"]
        excess = jnp.maximum(jnp.abs(deg) - w["flap_stall_deg"], 0.0)
        lost = excess - wid * (1.0 - jnp.exp(-excess / wid))
        eff = w["flap_effectiveness"] * (1.0 - lost / jnp.maximum(jnp.abs(deg), w["flap_stall_deg"]))
        th = jnp.arccos(jnp.clip(1.0 - 2.0 * w["x_hinge"], -1.0 + 1e-9, 1.0 - 1e-9))
        th_r = jnp.arccos(jnp.clip(1.0 - 2.0 * (1.0 - w["x_hinge"]), -1.0 + 1e-9, 1.0 - 1e-9))
        lift_fwd = 2.0 * (jnp.pi - th + jnp.sin(th)) * eff
        mom_fwd = 0.25 * (jnp.sin(2.0 * th) - 2.0 * jnp.sin(th)) * eff
        lift_rev = -2.0 * (th_r - jnp.sin(th_r)) * eff
        fls = jnp.where(rev, lift_rev, lift_fwd)
        fms = jnp.where(rev, 0.0, mom_fwd)
        ch = jnp.cos(s["lam_h"]) / jnp.cos(lam)
        scale = jnp.where(lam != 0.0, ch * ch, 1.0)
        fls = s["flap"] * fls * scale           # s["flap"]: the strip's share on the elevon
        fms = s["flap"] * fms * scale
        delta = deg * DEG2RAD

        # zero-lift angle against the chord line the section is drawn on
        # (leading edge to trailing edge, airfoil_model.alpha_zero_lift)
        alpha_l0 = jnp.where(rev, 0.0, -0.5 * s["a1"] + s["a2"] / 3.0)
        shift = fls * delta / (2.0 * jnp.pi) - alpha_l0
        # the flap's share that shifts the lift curve (Cl_max) rather than
        # the incidence (airfoil_model.FLAP_CLMAX_KEEP)
        kf = jnp.where(rev, 0.0, w["flap_clmax_keep"] * fls * delta / (2.0 * jnp.pi))
        flap_m = fms * delta
        # deflected plain flap profile drag (none in reversed flow)
        flap_cd = jnp.where(~rev, s["flap"] * w["flap_drag_k"] * (1.0 - w["x_hinge"])
                            * jnp.sin(delta) ** 2, 0.0)

        # lattice right-hand side: the onset flow through each panel's
        # surface, the panel turned by the strip's twist, its camber slope
        # and (elevon panels) the effective deflection
        d_eff = s["flap"] * eff * scale * deg * DEG2RAD
        theta = (jnp.repeat(s["twist"], N_CHORD) - s["vlm_slope"]
                 + jnp.where(s["vlm_flap"], jnp.repeat(d_eff, N_CHORD), 0.0))
        nrm = (jnp.repeat(q["c_flat"], N_CHORD, axis=0) * jnp.sin(theta)[:, None]
               + jnp.repeat(q["z_down"], N_CHORD, axis=0) * jnp.cos(theta)[:, None])
        rhs = jnp.sum(q["vp"] * nrm, -1)
        gam_lin = s["vlm_inv"] @ rhs
        gam0 = gam_lin.reshape(-1, N_CHORD).sum(1)
        # the same strip as an infinite 2D section: its angle with no 3D flow
        a_2d = (rhs.reshape(-1, N_CHORD) @ s["vlm_w2d"]) / (jnp.pi * vfl)

        # Stall: clip each strip's 2D input at its section's stall angle (all
        # of it when reversed; the share it keeps past the lift cutoff or on
        # a nose) and let the lattice carry the rest -- the lifting line's
        # "stall-level downwash", forward.  (Solving instead for the
        # incidence that would give a clipped circulation is an ill-posed
        # inverse wherever the stall alternates strip to strip: a tumble.)
        a_c = alpha + shift - kf
        kept = jnp.where(rev, 0.0, lift * (jnp.clip(a_c, -a_s, a_s) + kf * flap_fade(w, a_c, a_s)))
        dal = a_2d - kept
        # 3D angles with that taken off: the lattice's response to a uniform
        # change in each strip's incidence (H), scaled by its speed
        a_3d = (gam0 - H @ (vfl * dal)) * gam_to_alpha
        # induced angle: what the 3D flow takes off the capped 2D angle; the
        # section sees its own, nonlinear, geometric angle less that.
        # Reversed strips: no induction, as before.
        a_ind = jnp.where(rev, 0.0, (a_2d - dal) - a_3d)
        a_eff = alpha + shift - a_ind
        # every panel's circulation, stall correction included (for the
        # trailing legs' force)
        gam = gam_lin - s["vlm_G"] @ (vfl * dal)
        return dict(shift=shift, kf=kf, flap_m=flap_m, flap_cd=flap_cd, a_eff=a_eff, gam=gam)

    if elevons.ndim == 2:
        e = jax.vmap(section)(elevons)
        k = elevons.shape[0]
        shared = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, vs=vs, v2=v2, rev=rev,
                      alpha=alpha, clmax=clmax, a_stall=a_s)
        out = {kk: jnp.broadcast_to(v, (k,) + v.shape) for kk, v in shared.items()}
    else:
        e = section(elevons)
        out = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, vs=vs, v2=v2, rev=rev,
                   alpha=alpha, clmax=clmax, a_stall=a_s)
    out.update(a_ind=alpha + e["shift"] - e["a_eff"], shift=e["shift"], kf=e["kf"],
               flap_m=e["flap_m"], flap_cd=e["flap_cd"], a_eff=e["a_eff"], gam=e["gam"])
    out["vel"] = jnp.broadcast_to(vel, (elevons.shape[0], 3)) if elevons.ndim == 2 else vel
    out["vp"] = jnp.broadcast_to(q["vp"], (elevons.shape[0],) + q["vp"].shape) \
        if elevons.ndim == 2 else q["vp"]
    return out


def forces_moments(w, s, vel, omega, elevons, thrust_rl=(0.0, 0.0)):
    """Aero force and moment about the CG (wing_model.forces_moments).  With
    ``elevons`` (k, 2), k conditions sharing one lifting-line solve (see
    flow); F and M are then (k, 3)."""
    vel, omega = jnp.asarray(vel, float), jnp.asarray(omega, float)
    elevons, thrust_rl = jnp.asarray(elevons, float), jnp.asarray(thrust_rl, float)
    q = flow(w, s, vel, omega, elevons, thrust_rl)
    if elevons.ndim == 2:
        return jax.vmap(lambda q: _forces(w, s, q, thrust_rl))(q)
    return _forces(w, s, q, thrust_rl)


def _forces(w, s, q, thrust_rl):
    chord, dy = s["chord"], s["dy"]
    a_flow = q["alpha"] - q["a_ind"]
    a_c = a_flow + q["shift"] - q["kf"]
    cl, cd = section_cl_cd(w, q["clmax"], a_c, s["tc"])
    cl = cl + 2.0 * jnp.pi * q["kf"] * flap_fade(w, a_c, q["a_stall"])
    cl = cl * s["lift"]                     # drag stays: see LIFT_FADE_DEG
    cd = cd + q["flap_cd"]
    cm = jnp.where(q["rev"], 0.0, 0.25 * jnp.pi * (s["a2"] - s["a1"]) + q["flap_m"]) * s["lift"]
    qd = 0.5 * RHO * q["v2"]
    dA = chord * dy / jnp.cos(s["gam"])          # along the panel
    sa, ca = jnp.sin(a_flow)[:, None], jnp.cos(a_flow)[:, None]
    xs = jnp.where(q["rev"], -1.0, 1.0)[:, None]
    f_dir = q["c_hat"] * (sa * xs) + q["n_hat"] * (-ca)
    d_dir = q["c_hat"] * (-ca * xs) + q["n_hat"] * (-sa)
    f_span = q["s_hat"] * (-0.5 * RHO * jnp.abs(q["vs"]) * q["vs"] * 0.5 * w["cd0"] * dA)[:, None]
    f_l = f_dir * (qd * dA * cl)[:, None]
    f_d = d_dir * (qd * dA * cd)[:, None] + f_span
    f = f_l + f_d
    xa = jnp.where(q["rev"], 0.75, 0.25)
    rf = jnp.stack([w["cgX"] - (s["leX"] + xa * chord), s["y"], w["cgZ"] - s["zUp"]], 1)
    # lift at the lifting part's quarter chord (xLift; the quarter chord
    # except on a centre strip carrying a nose), drag on the whole section
    rl = rf.at[:, 0].set(jnp.where(q["rev"], rf[:, 0], w["cgX"] - s["xLift"]))
    M = jnp.sum(jnp.cross(rl, f_l) + jnp.cross(rf, f_d), 0)
    M = M.at[1].add(jnp.sum(qd * chord * dA * cm))
    F = jnp.sum(f, 0)
    # Kutta-Joukowski on the trailing legs over the wing: rho (air velocity
    # relative to the wing) x Gamma dl, with the panel's onset flow
    air = -q["vp"]
    for dl, mid in ((s["vlm_la"], s["vlm_ma"]), (s["vlm_lb"], s["vlm_mb"])):
        fl = RHO * jnp.cross(air, q["gam"][:, None] * dl)
        F = F + jnp.sum(fl, 0)
        M = M + jnp.sum(jnp.cross(mid, fl), 0)
    # parasitic drag of the non-wing parts, at the CG against the airspeed
    vel = q["vel"]
    F = F - 0.5 * RHO * jnp.linalg.norm(vel) * vel * w["parasite_cda"]
    # motor thrust along +x at the prop stations {right, left}
    mx = w["cgX"] - w["motor_x_aft"]
    for i, side in enumerate((1.0, -1.0)):
        ft = jnp.stack([thrust_rl[i], 0.0, 0.0])
        F = F + ft
        M = M + jnp.cross(jnp.stack([mx, side * w["motor_y"], w["motor_z"] + w["cgZ"]]), ft)
    return F, M


def wind(V, alpha_deg, beta_deg):
    """Body-frame air velocity for airspeed, angle of attack and sideslip."""
    a, b = alpha_deg * DEG2RAD, beta_deg * DEG2RAD
    return V * jnp.stack([jnp.cos(b) * jnp.cos(a), jnp.sin(b), jnp.cos(b) * jnp.sin(a)])
