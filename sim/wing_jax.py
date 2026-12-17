"""The strip + vortex-lattice aero model, in JAX.

The simulator flies the same equations in C++ (TailsitterPhysics,
SimITL/src/sim/tailsitter.cpp); this one is vectorized and differentiable, so
the design optimizer (airfoil/airfoil_model.py) evaluates a candidate wing
with the aerodynamics it will be flown with -- sideslip, stall progression and
elevon authority included.  test_wing_equiv.py holds the two to each other.

A wing is a dict of scalars (`wing_from_params` builds one from a config's
Params, sim/wing_config.py; `airfoil_model.strip_wing` from optimizer
variables); `strips` turns it into per-strip arrays.  Everything is in the
aero frame (x forward, y right, z down), moments about the CG.  `load` and
`forces` are for one wing and one state at a time, as numpy.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# Compiled programs are kept on disk between runs (everything that imports
# this, which is the optimizer and every tool on it): compiling the design
# cost takes ~40 s, loading it ~1 s.  The key is the program itself, so a
# change to the model or to a constant traced into it compiles afresh and an
# unchanged one never does.  Least recently used entries go past the size
# cap.  JAX_COMPILATION_CACHE_DIR moves it; set it empty to turn it off.
_CACHE = os.environ.get("JAX_COMPILATION_CACHE_DIR",
                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     ".jax_cache"))
if _CACHE:
    jax.config.update("jax_compilation_cache_dir", _CACHE)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    jax.config.update("jax_compilation_cache_max_size", 4 * 1024 ** 3)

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
# A strip's hinge chord fraction is held inside these, so neither side of
# the hinge loses its panels (TailsitterPhysics clamps the same).
XH_MIN, XH_MAX = 0.05, 0.95
WAKE_LENGTH = 1000.0      # m, how far the trailing legs run

RHO = 1.225
MU = 1.81e-5
DEG2RAD = np.pi / 180.0

WING_KEYS = (
    "span", "root_chord", "tip_chord", "root_half_width", "le_sweep_deg",
    "sweep_c4_deg", "twist_tip_deg", "twist_exponent",
    "camber_blend_exponent", "tc_root", "tc_tip",
    "a1_root", "a2_root", "a1_tip", "a2_tip",
    # the hinge: chord fractions at the elevon's inboard and outboard ends,
    # a straight line between them (strips)
    "x_hinge", "x_hinge_outer", "elevon_in",
    "elevon_out", "motor_y", "motor_x_aft", "motor_z", "cgX", "prop_diameter",
    "cl_max_base", "cl_max_camber_gain", "cl_max_tc_gain", "cl_max_tc_ref",
    "cl_max_re_gain", "cl_max_re_ref", "cl_max_ceiling", "flap_effectiveness",
    "flap_stall_deg", "flap_sat_deg", "flap_clmax_keep", "flap_post_fade_deg",
    "slipstream_dev", "slipstream_width",
    "cd0", "flap_drag_k", "cdmax", "cd0_form_factor", "cd0_tc_ref",
    # the break section between root and tip (wing_config.Params fills in the
    # straight line when a config has none)
    "break_t", "break_chord", "tc_break", "a1_break", "a2_break",
    "le_sweep_outer_deg", "sweep_c4_outer_deg",
    # incidence at the root and the break (the tip's is twist_tip_deg), on
    # the same t^n scale as the camber, and the leading-edge heights of the
    # break and tip sections above the root chord plane (m, up), and the
    # CG's (wing_config.Params defaults: untwisted root, a flat wing, CG on
    # the root plane)
    "twist_root_deg", "twist_break_deg", "z_break", "z_tip", "cgZ",
    # quarter-chord sweep past which a panel stops lifting (see LIFT_FADE_DEG)
    "lift_cutoff_sweep_deg",
    # drag area of everything that is not wing -- booms, motor bells, the
    # props' own drag, a pod -- m^2, acting at the CG against the airspeed
    "parasite_cda",
    # the airframe moving along its span: cross-flow drag area (m^2) of the
    # side the body and the wing's cut tips present, and where it acts (m fwd
    # of the CG, m below it) -- body_side_forces; 0 (the default) leaves the
    # strips' spanwise skin friction as the only sideways drag
    "body_side_cda", "body_side_x", "body_side_z")

# A panel swept past lift_cutoff_sweep_deg is outside what sweep theory (and
# this model) describes, so instead of being forbidden it is made not to
# lift: section lift, circulation and moment fade linearly to zero across
# +-LIFT_FADE_DEG of the cutoff, while its drag stays.  TailsitterPhysics
# uses the same ramp.
LIFT_FADE_DEG = 5.0


def lift_scale(lam_rad, cutoff_deg):
    """Fraction of its lift a strip keeps at quarter-chord sweep lam."""
    return jnp.clip((cutoff_deg + LIFT_FADE_DEG - jnp.abs(lam_rad) / DEG2RAD)
                    / (2.0 * LIFT_FADE_DEG), 0.0, 1.0)


def wing_from_params(p):
    """The numpy model's Params as a JAX wing dict."""
    w = {k: float(getattr(p, k)) for k in WING_KEYS}
    if p.fins:
        w["fins"] = jnp.asarray(p.fins, float)
    if p.winglet is not None:
        w["winglet"] = {k: (v if k == "n" else jnp.asarray(v, float)) for k, v in p.winglet.items()}
    return w


def span_cover(ay, dy, lo, hi):
    """Fraction of a strip of width dy centred at ay inside [lo, hi].  The
    elevon's ends and the prop wash's edges fall inside strips, so their
    effect is weighted by it rather than switched per strip: a design moved
    by less than a strip's width has to change smoothly, or the objective
    is a staircase the optimizer stalls on."""
    y0 = ay - 0.5 * dy
    return jnp.clip((hi - y0) / dy, 0.0, 1.0) - jnp.clip((lo - y0) / dy, 0.0, 1.0)


def strips(w, n=33, edges=None):
    """Per-strip arrays, same layout as TailsitterPhysics::buildStrips.
    ``edges``: instead of n equal strips, the right half's strip edges |y|
    (increasing, the last the tip): a centre strip over [-edges[0], edges[0]]
    and the rest mirrored -- a coarse lattice with its edges on the elevon's
    ends and the prop wash's (sim.rl.puffer.coarse_dat)."""
    semi = 0.5 * w["span"]
    f0 = jnp.clip(w["root_half_width"] / semi, 0.0, 1.0)
    if edges is None:
        n = max(3, n | 1)
        dy = w["span"] / n
        y = -semi + (jnp.arange(n) + 0.5) * dy
    else:
        e = jnp.asarray(edges, float)
        yr, dr = 0.5 * (e[1:] + e[:-1]), e[1:] - e[:-1]
        y = jnp.concatenate([-yr[::-1], jnp.zeros(1), yr])
        dy = jnp.concatenate([dr[::-1], 2.0 * e[:1], dr])
        n = y.shape[0]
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
    # The hinge: straight in plan from x_hinge of the chord at the elevon's
    # inboard end to x_hinge_outer at its outboard end -- the line
    # sim.wing_mesh draws and sim.wing_cad builds.  Each strip's elevon is
    # what lies behind it there, so its chord fraction varies along the
    # span; a strip off the elevon takes the nearer end's (it has no flap,
    # the fraction only places its lattice's panel edge).
    e_in, e_out = w["elevon_in"], w["elevon_out"]
    c_in, le_in, _ = loft(e_in)
    c_out, le_out, _ = loft(e_out)
    hx_in = le_in + w["x_hinge"] * c_in
    tan_h = (le_out + w["x_hinge_outer"] * c_out - hx_in) / jnp.maximum(e_out - e_in, 1e-9)
    ah = jnp.clip(ay, e_in, e_out)
    c_h, le_h, _ = loft(ah)
    xh = jnp.clip((hx_in + tan_h * (ah - e_in) - le_h) / jnp.maximum(c_h, 1e-9),
                  XH_MIN, XH_MAX)
    # dihedral of the strip's panel, from the leading-edge heights (0 on the
    # centre strip, which is a flat prism of the root)
    gam_in = jnp.arctan2(w["z_break"], jnp.maximum(yb, 1e-9))
    gam_out = jnp.arctan2(w["z_tip"] - w["z_break"], jnp.maximum(semi_t - yb, 1e-9))
    s = dict(
        y=y, dy=jnp.broadcast_to(dy, (n,)), t=t,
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
        # quarter-chord sweep of the strip's panel (0 on the centre strip),
        # and the hinge's sweep and chord fraction there
        lam=jnp.where(tapered, jnp.where(outer, w["sweep_c4_outer_deg"], w["sweep_c4_deg"]), 0.0) * DEG2RAD,
        lam_h=jnp.full(n, jnp.arctan(tan_h)), xh=xh,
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
    side = jnp.where(s["right"], 1.0, -1.0)
    s["s_hat"], s["z_down"], s["c_flat"] = _frames(s["lam"], s["gam"], side)
    s["ds"] = s["dy"] / jnp.cos(s["gam"])
    tl, tg = jnp.tan(s["lam"]), jnp.tan(s["gam"])
    s["k_len"] = jnp.sqrt(1.0 + tl * tl + tg * tg) * jnp.cos(s["gam"])
    s["wing"] = jnp.ones(n, bool)
    wl = w.get("winglet")
    if wl is not None:
        wr, wl_ = winglet_strips(w, 1.0), winglet_strips(w, -1.0)
        s = {k: jnp.concatenate([v, wr[k], wl_[k]]) for k, v in s.items()}
        # where each winglet strip sits on its curve, for the lattice
        s.update({k: jnp.concatenate([wr[k], wl_[k]]) for k in ("u0", "u1", "uc")})
    s.update(_lattice(w, s, loft))
    return s


def winglet_loft(wl, u):
    """(chord, le, y, z, tc, a1, a2, twist) of the right winglet at u, linear
    between its stations (wing_config.Params.winglet)."""
    return tuple(jnp.interp(u, wl["u"], wl[k])
                 for k in ("chord", "le", "y", "z", "tc", "a1", "a2", "twist"))


def winglet_point(w, u, side, xi):
    """Aero points about the CG xi along the winglet's chord at u (broadcast
    over u's and xi's leading axes: u (m,), xi (k,) or (m, k) -> (m, k, 3))."""
    c, le, y, z = winglet_loft(w["winglet"], u)[:4]
    xi = jnp.broadcast_to(xi, (u.shape[0], xi.shape[-1]))
    u_ = lambda a: a[:, None] + 0.0 * xi
    return jnp.stack([w["cgX"] - (le[:, None] + xi * c[:, None]),
                      u_(side * y), u_(w["cgZ"] - z)], -1)


def winglet_strips(w, side):
    """One winglet's strips, inboard to outboard:
    frames from the curve, so a fin at 90 deg needs no tangent of it."""
    wl = w["winglet"]
    m, L = wl["n"], wl["u"][-1]
    k = jnp.arange(m)
    u0, u1 = L * k / m, L * (k + 1) / m
    uc = 0.5 * (u0 + u1)
    c, le, y, z, tc, a1, a2, tw = winglet_loft(wl, uc)
    q = jnp.array([0.25])
    d = (winglet_point(w, u1, side, q) - winglet_point(w, u0, side, q))[:, 0]
    nd = jnp.linalg.norm(d, axis=-1)
    s_hat = d / nd[:, None]
    hyz = jnp.sqrt(s_hat[:, 1] ** 2 + s_hat[:, 2] ** 2)
    z_down = side * jnp.stack([jnp.zeros(m), -s_hat[:, 2], s_hat[:, 1]], -1) / hyz[:, None]
    ds = jnp.sqrt(d[:, 1] ** 2 + d[:, 2] ** 2)
    lam = jnp.arctan2(-s_hat[:, 0], hyz)
    full = lambda v: jnp.full(m, v)
    return dict(
        y=side * y, dy=jnp.abs(d[:, 1]), t=full(1.0), chord=c, tc=tc, leX=le, a1=a1, a2=a2,
        twist=tw, twist0=full(w["twist_root_deg"] * DEG2RAD), zUp=z,
        gam=jnp.arctan2(-d[:, 2], jnp.abs(d[:, 1])), lam=lam, lam_h=lam, xh=full(w["x_hinge"]),
        flap=full(0.0), right=full(side > 0), lift=lift_scale(lam, w["lift_cutoff_sweep_deg"]),
        xLift=le + 0.25 * c, camber_max=camber_max(a1, a2),
        s_hat=s_hat, z_down=z_down, c_flat=side * jnp.cross(s_hat, z_down), ds=ds, k_len=nd / ds,
        wing=full(False), u0=u0, u1=u1, uc=uc)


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
    and flow-tangency points (N_CHORD each), and which panels are elevon.
    x_hinge may be per strip, (n,): then each is (n, ...)."""
    xh = jnp.asarray(x_hinge)[..., None]
    front = jnp.linspace(0.0, 1.0, N_FRONT + 1) * xh
    aft = xh + jnp.linspace(0.0, 1.0, N_AFT + 1)[1:] * (1.0 - xh)
    edges = jnp.concatenate([front, aft], -1)
    d = edges[..., 1:] - edges[..., :-1]
    return (edges, edges[..., :-1] + 0.25 * d, edges[..., :-1] + 0.75 * d,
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
    nw = s["u0"].shape[0] // 2 if "u0" in s else 0
    nm = n - 2 * nw
    # each strip's own chord stations: the hinge is a panel edge
    _, xi_b, xi_c, flap_panel = chord_stations(s["xh"])

    def pts(yy, xi):
        """xi (N_CHORD,) or per strip (n, N_CHORD)."""
        c, le, z = loft(jnp.abs(yy))
        xi = jnp.broadcast_to(xi, (yy.shape[0], N_CHORD))
        return jnp.stack(jnp.broadcast_arrays(
            w["cgX"] - (le[:, None] + xi * c[:, None]),
            yy[:, None] + 0.0 * xi,
            w["cgZ"] - z[:, None] + 0.0 * xi), -1)                 # (n, N_CHORD, 3)
    one = jnp.ones(N_CHORD)
    ym, dym = y[:nm], dy[:nm]
    xb_m, xc_m = xi_b[:nm], xi_c[:nm]
    # edges a and b of each strip's bound legs (+y on both halves), and
    # where its trailing legs leave the wing (the edges' TE)
    edge = {"A": pts(ym - 0.5 * dym, xb_m), "B": pts(ym + 0.5 * dym, xb_m),
            "TEa": pts(ym - 0.5 * dym, one), "TEb": pts(ym + 0.5 * dym, one), "P": pts(ym, xc_m)}
    if nw:
        # (u0, u1, uc are the winglet strips' alone: right, then left)
        for k, side in ((0, 1.0), (1, -1.0)):
            sl = slice(k * nw, (k + 1) * nw)
            u0, u1, uc = s["u0"][sl], s["u1"][sl], s["uc"][sl]
            ua, ub = (u0, u1) if side > 0 else (u1, u0)
            xb_w, xc_w = xi_b[nm + k * nw:nm + (k + 1) * nw], xi_c[nm + k * nw:nm + (k + 1) * nw]
            add = {"A": winglet_point(w, ua, side, xb_w), "B": winglet_point(w, ub, side, xb_w),
                   "TEa": winglet_point(w, ua, side, one), "TEb": winglet_point(w, ub, side, one),
                   "P": winglet_point(w, uc, side, xc_w)}
            edge = {k: jnp.concatenate([edge[k], add[k]]) for k in edge}
    A, B, TEa, TEb, P = (edge[k].reshape(-1, 3) for k in ("A", "B", "TEa", "TEb", "P"))
    far = jnp.array([-WAKE_LENGTH, 0.0, 0.0])
    # horseshoe: in from far downstream to A, along the bound leg A -> B
    # (+y on both halves, so positive circulation is lift), back out from B
    Pi = P[:, None, :]
    v = (_segment(Pi, (A + far)[None], A[None]) + _segment(Pi, A[None], B[None])
         + _segment(Pi, B[None], (B + far)[None]))                 # (N, N, 3)
    n0 = jnp.repeat(s["z_down"], N_CHORD, axis=0)                  # (N, 3)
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
    xi_cp = xi_c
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
                vlm_w2d=jax.vmap(_w2d)(s["xh"]))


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
    """A strip's attached-flow profile drag: cd0, quoted at cd0_tc_ref, grown
    with the section's thickness when cd0_form_factor is on."""
    ff = lambda t: 1.0 + 2.7 * t + 100.0 * t ** 4
    return w["cd0"] * (1.0 + w["cd0_form_factor"] * (ff(tc) / ff(w["cd0_tc_ref"]) - 1.0))


def flap_fade(w, a_curve, a_s):
    """The share of the flap's Cl_max shift a section keeps: 1 to its stall,
    0 flap_post_fade_deg past it."""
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
    in_wash = jnp.where(s["wing"], span_cover(ay, jnp.maximum(s["dy"], 1e-9), w["motor_y"] - half_wash,
                                              w["motor_y"] + half_wash), 0.0)    # none on a winglet
    thrust = jnp.where(s["right"], thrust_rl[0], thrust_rl[1])
    wash = induced_velocity(thrust, v[:, 0], disk_area)
    v = v.at[:, 0].add(in_wash * w["slipstream_dev"] * 2.0 * wash)

    lam = s["lam"]
    # the section frame (see _frames): dihedral tilts the normal outboard,
    # which is what makes sideslip load the two halves unequally in roll
    s_hat, z_down, c_flat = s["s_hat"], s["z_down"], s["c_flat"]
    ct, stw = jnp.cos(s["twist"])[:, None], jnp.sin(s["twist"])[:, None]
    c_hat = c_flat * ct - z_down * stw
    n_hat = c_flat * stw + z_down * ct
    un = jnp.sum(v * c_hat, 1)
    wn = jnp.sum(v * n_hat, 1)
    vs = jnp.sum(v * s_hat, 1)
    v2 = un * un + wn * wn
    vn = jnp.sqrt(v2)
    rev = un < 0.0
    # Pitch rate turns the onset flow along the chord: a cambered flow, which
    # thin-airfoil theory answers with the lift of the 3/4-chord angle (a_q
    # past the c/4 one) and a Cm_c/4 of -pi/4 a_q -- the tailless wing's
    # pitch damping.  The lattice sees it in its right-hand side, but the
    # stall clip below replaces each strip's 2D input with the section's
    # angle, so the section has to carry it (none in reversed flow)
    dv = jnp.cross(omega[None, :], jnp.stack([-0.5 * chord, 0.0 * chord, 0.0 * chord], 1))
    a_q = jnp.where(rev, 0.0, jnp.sum(dv * n_hat, 1) / jnp.maximum(vn, 0.5))
    # the same onset flow at every panel's flow-tangency point: body motion,
    # rotation about the CG there, and the strip's prop wash
    vp = vel[None, :] + jnp.cross(omega[None, :], s["vlm_P"])
    vp = vp.at[:, 0].add(jnp.repeat(in_wash * w["slipstream_dev"] * 2.0 * wash, N_CHORD))
    return dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, un=un, wn=wn, vs=vs,
                v2=v2, vn=vn, rev=rev, lam=lam, vp=vp, c_flat=c_flat, z_down=z_down, a_q=a_q)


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
    k_len = s["k_len"]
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
        th = jnp.arccos(jnp.clip(1.0 - 2.0 * s["xh"], -1.0 + 1e-9, 1.0 - 1e-9))
        th_r = jnp.arccos(jnp.clip(1.0 - 2.0 * (1.0 - s["xh"]), -1.0 + 1e-9, 1.0 - 1e-9))
        lift_fwd = 2.0 * (jnp.pi - th + jnp.sin(th)) * eff
        mom_fwd = 0.25 * (jnp.sin(2.0 * th) - 2.0 * jnp.sin(th)) * eff
        lift_rev = -2.0 * (th_r - jnp.sin(th_r)) * eff
        fls = jnp.where(rev, lift_rev, lift_fwd)
        fms = jnp.where(rev, 0.0, mom_fwd)
        # The section is the flow normal to the c/4 line; the elevon turns
        # about its own hinge.  Turned delta about a hinge swept lam_h, its
        # surface takes delta cos(lam_h) out of the onset flow (the
        # streamwise deflection), which in the section's frame (speed
        # V cos lam) is an angle delta cos(lam_h) / cos(lam): the factor.
        # The lattice below turns its elevon panels about the c/4 line by
        # the same effective angle, which puts that same normal velocity
        # through them.  A hinge on the c/4 line gives simple sweep
        # theory's cos^2 lam overall.
        scale = jnp.cos(s["lam_h"]) / jnp.cos(lam)
        fls = s["flap"] * fls * scale           # s["flap"]: the strip's share on the elevon
        fms = s["flap"] * fms * scale
        delta = deg * DEG2RAD

        # zero-lift angle against the chord line the section is drawn on
        # (leading edge to trailing edge, airfoil_model.alpha_zero_lift)
        alpha_l0 = jnp.where(rev, 0.0, -0.5 * s["a1"] + s["a2"] / 3.0)
        shift = fls * delta / (2.0 * jnp.pi) - alpha_l0 + q["a_q"]
        # the flap's share that shifts the lift curve (Cl_max) rather than
        # the incidence (airfoil_model.FLAP_CLMAX_KEEP)
        kf = jnp.where(rev, 0.0, w["flap_clmax_keep"] * fls * delta / (2.0 * jnp.pi))
        flap_m = fms * delta
        # deflected plain flap profile drag (none in reversed flow)
        flap_cd = jnp.where(~rev, s["flap"] * w["flap_drag_k"] * (1.0 - s["xh"])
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
        a_2d = jnp.sum(rhs.reshape(-1, N_CHORD) * s["vlm_w2d"], -1) / (jnp.pi * vfl)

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
        shared = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, un=un, vs=vs, v2=v2, rev=rev,
                      alpha=alpha, clmax=clmax, a_stall=a_s)
        out = {kk: jnp.broadcast_to(v, (k,) + v.shape) for kk, v in shared.items()}
    else:
        e = section(elevons)
        out = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, un=un, vs=vs, v2=v2, rev=rev,
                   alpha=alpha, clmax=clmax, a_stall=a_s)
    out.update(a_ind=alpha + e["shift"] - e["a_eff"], shift=e["shift"], kf=e["kf"],
               flap_m=e["flap_m"], flap_cd=e["flap_cd"], a_eff=e["a_eff"], gam=e["gam"])
    out["a_q"] = jnp.broadcast_to(q["a_q"], out["alpha"].shape)
    out["vel"] = jnp.broadcast_to(vel, (elevons.shape[0], 3)) if elevons.ndim == 2 else vel
    out["vp"] = jnp.broadcast_to(q["vp"], (elevons.shape[0],) + q["vp"].shape) \
        if elevons.ndim == 2 else q["vp"]
    return out


def forces_moments(w, s, vel, omega, elevons, thrust_rl=(0.0, 0.0)):
    """Aero force and moment about the CG (TailsitterPhysics::computeForces).  With
    ``elevons`` (k, 2), k conditions sharing one lifting-line solve (see
    flow); F and M are then (k, 3)."""
    vel, omega = jnp.asarray(vel, float), jnp.asarray(omega, float)
    elevons, thrust_rl = jnp.asarray(elevons, float), jnp.asarray(thrust_rl, float)
    q = flow(w, s, vel, omega, elevons, thrust_rl)
    if elevons.ndim == 2:
        F, M = jax.vmap(lambda q: _forces(w, s, q, thrust_rl))(q)
    else:
        F, M = _forces(w, s, q, thrust_rl)
    if w.get("fins") is not None:
        Ff, Mf = fin_forces(w, vel, omega)
        F, M = F + Ff, M + Mf
    if w.get("body_side_cda") is not None:
        Fb, Mb = body_side_forces(w, vel, omega)
        F, M = F + Fb, M + Mb
    return F, M


def body_side_forces(w, vel, omega):
    """The airframe moving along its span (sideslip): the strips' spanwise
    flow gets only skin friction (_forces' f_span), but the body and the
    wing's cut tips present a bluff side to it.  Cross-flow drag on the
    span-wise velocity at the point r = (body_side_x fwd of the CG, 0,
    body_side_z below it): -0.5 rho |v_y| v_y body_side_cda, along -y
    (TailsitterPhysics, ocean/tailsitter/plant.h ts_body_side)."""
    r = jnp.stack([w["body_side_x"], 0.0, w["body_side_z"]])
    vy = vel[1] + jnp.cross(omega, r)[1]
    f = jnp.stack([0.0, -0.5 * RHO * jnp.abs(vy) * vy * w["body_side_cda"], 0.0])
    return f, jnp.cross(r, f)


def fin_forces(w, vel, omega):
    """Vertical fins / winglets, w["fins"] rows of (x fwd of the CG, y right
    of it, z below it, area, aspect h^2/S): flat plates in the body x-z plane,
    an attached lift slope plus cross-flow drag on the side flow and skin
    friction on both faces; no wing interference, no prop wash
    (TailsitterPhysics)."""
    fins = w["fins"]
    r, S, ar = fins[:, :3], fins[:, 3], fins[:, 4]
    v = vel[None, :] + jnp.cross(omega[None, :], r)
    a = 2.0 * jnp.pi * ar / (2.0 + jnp.sqrt(ar * ar + 4.0))
    b = jnp.arctan2(v[:, 1], jnp.abs(v[:, 0]) + 1e-6)
    cn = a * jnp.sin(b) * jnp.cos(b) + 1.2 * jnp.sin(b) * jnp.abs(jnp.sin(b))
    f = jnp.stack([-0.5 * RHO * jnp.abs(v[:, 0]) * v[:, 0] * 2.0 * w["cd0"] * S,
                   -0.5 * RHO * (v[:, 0] ** 2 + v[:, 1] ** 2) * S * cn,
                   jnp.zeros_like(S)], 1)
    return jnp.sum(f, 0), jnp.sum(jnp.cross(r, f), 0)


def _forces(w, s, q, thrust_rl):
    chord, dy = s["chord"], s["dy"]
    a_flow = q["alpha"] - q["a_ind"]
    a_c = a_flow + q["shift"] - q["kf"]
    cl, cd = section_cl_cd(w, q["clmax"], a_c, s["tc"])
    cl = cl + 2.0 * jnp.pi * q["kf"] * flap_fade(w, a_c, q["a_stall"])
    cl = cl * s["lift"]                     # drag stays: see LIFT_FADE_DEG
    cd = cd + q["flap_cd"]
    cm = jnp.where(q["rev"], 0.0, 0.25 * jnp.pi * (s["a2"] - s["a1"] - q["a_q"]) + q["flap_m"]) * s["lift"]
    qd = 0.5 * RHO * q["v2"]
    dA = chord * s["ds"]                          # along the panel
    sa, ca = jnp.sin(a_flow)[:, None], jnp.cos(a_flow)[:, None]
    xs = jnp.where(q["rev"], -1.0, 1.0)[:, None]
    f_dir = q["c_hat"] * (sa * xs) + q["n_hat"] * (-ca)
    d_dir = q["c_hat"] * (-ca * xs) + q["n_hat"] * (-sa)
    # Skin friction.  The section drag above acts on the flow normal to the
    # quarter-chord line only (simple sweep theory), and the spanwise flow
    # gets half of cd0 as friction on its own, so a panel swept by lam has
    # cd0 (cos^3 lam + sin^3 lam / 2) of the unswept panel's profile drag:
    # 0.71 at 30 deg, 0.58 at 40.  Friction does not work that way -- a
    # yawed flat plate drags as an unyawed one -- so with cd0_friction (the
    # share of cd0 that is friction) that share acts on the whole surface
    # velocity instead, chordwise and spanwise, and leaves only the rest
    # (pressure drag) to the section and its own spanwise half-cd0 term.
    # 0, the default, is TailsitterPhysics' model exactly.
    phi = w.get("cd0_friction", 0.0)
    span_k = 0.5 - jnp.minimum(phi, 0.5)
    f_span = q["s_hat"] * (-0.5 * RHO * jnp.abs(q["vs"]) * q["vs"] * span_k * w["cd0"] * dA)[:, None]
    cf = phi * cd0_for(w, s["tc"])
    cd = cd - cf
    vt = jnp.sqrt(q["un"] ** 2 + q["vs"] ** 2)
    f_fric = -(0.5 * RHO * cf * dA * vt)[:, None] * (q["un"][:, None] * q["c_hat"]
                                                     + q["vs"][:, None] * q["s_hat"])
    f_l = f_dir * (qd * dA * cl)[:, None]
    f_d = d_dir * (qd * dA * cd)[:, None] + f_span + f_fric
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


class Model:
    """One wing, its strips, and its forces at one state jitted: `load`."""

    def __init__(self, params):
        self.params = params
        self.w = wing_from_params(params)
        self.s = strips(self.w, params.num_strips)
        w, s = self.w, self.s
        self._f = jax.jit(lambda v, o, e, t: forces_moments(w, s, v, o, e, t))


def load(path=None):
    """The Model of a config file (sim/as_built.json by default)."""
    from sim import wing_config
    return Model(wing_config.load(path or wing_config.AS_BUILT))


def forces(model, vel, omega, elevon_l_deg, elevon_r_deg, thrust_rl=(0.0, 0.0)):
    """(F, M) as numpy, aero frame about the CG, for a body velocity and rate,
    the left and right elevons in degrees and the {right, left} thrust (N)."""
    F, M = model._f(jnp.asarray(vel, float), jnp.asarray(omega, float),
                    jnp.array([elevon_l_deg, elevon_r_deg], float), jnp.asarray(thrust_rl, float))
    return np.asarray(F), np.asarray(M)
