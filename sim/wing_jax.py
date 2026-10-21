"""JAX port of the strip + lifting-line aero model (sim/wing_model.py).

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

# Precision of the lifting-line solve, the O(n^3) part and most of the cost.
# None keeps float64.  float32 is what makes a GeForce GPU fast (fp64 runs at
# 1/64 rate there): only the 33x33 solve drops to float32, everything around it
# stays float64, and the score / gradient errors measured against all-float64
# were 1e-9..4e-7 / <1e-5 (a whole-sweep float32 broke the gradient near the
# optimum instead).  The optimizer drivers turn it on when running on a GPU;
# set it with use_fp32_solve().
SOLVE_DTYPE = None


def use_fp32_solve(on=True):
    global SOLVE_DTYPE
    SOLVE_DTYPE = jnp.float32 if on else None


def _solve(A, b):
    if SOLVE_DTYPE is None or SOLVE_DTYPE == A.dtype:
        return jnp.linalg.solve(A, b)
    return jnp.linalg.solve(A.astype(SOLVE_DTYPE), b.astype(SOLVE_DTYPE)).astype(A.dtype)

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
    "flap_stall_deg", "flap_sat_deg", "slipstream_dev", "slipstream_width",
    "cd0", "flap_drag_k", "cdmax",
    # the break section between root and tip (wing_model.Params fills in the
    # straight line when a config has none)
    "break_t", "break_chord", "tc_break", "a1_break", "a2_break",
    "le_sweep_outer_deg", "sweep_c4_outer_deg", "hinge_sweep_outer_deg")


def wing_from_params(p):
    """The numpy model's Params as a JAX wing dict."""
    return {k: float(getattr(p, k)) for k in WING_KEYS}


def strips(w, n=33):
    """Per-strip arrays, same layout as wing_model.build_strips."""
    n = max(3, n | 1)
    semi = 0.5 * w["span"]
    f0 = jnp.clip(w["root_half_width"] / semi, 0.0, 1.0)
    dy = w["span"] / n
    y = -semi + (jnp.arange(n) + 0.5) * dy
    t = jnp.clip((jnp.abs(y) / semi - f0) / jnp.maximum(1.0 - f0, 1e-9), 0.0, 1.0)
    ay = jnp.abs(y)
    flap = (ay >= w["elevon_in"]) & (ay <= w["elevon_out"])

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
    # camber blends by t^n: the break sits at tb^n on that scale
    tcb = tpow(w["camber_blend_exponent"])
    tbb = jnp.where(tb > 0.0, jnp.where(tb > 0.0, tb, 1.0) ** w["camber_blend_exponent"], 0.0)
    semi_t = semi - w["root_half_width"]
    yb = tb * semi_t
    yt = jnp.maximum(ay - w["root_half_width"], 0.0)
    tan_in = jnp.tan(w["le_sweep_deg"] * DEG2RAD)
    tan_out = jnp.tan(w["le_sweep_outer_deg"] * DEG2RAD)
    tapered = ay > w["root_half_width"]
    s = dict(
        y=y, dy=jnp.full(n, dy), t=t,
        chord=pw(t, tb, w["root_chord"], w["break_chord"], w["tip_chord"]),
        tc=pw(t, tb, w["tc_root"], w["tc_break"], w["tc_tip"]),
        leX=tan_in * jnp.minimum(yt, yb) + tan_out * jnp.maximum(yt - yb, 0.0),
        a1=pw(tcb, tbb, w["a1_root"], w["a1_break"], w["a1_tip"]),
        a2=pw(tcb, tbb, w["a2_root"], w["a2_break"], w["a2_tip"]),
        twist=w["twist_tip_deg"] * DEG2RAD * tpow(w["twist_exponent"]),
        # quarter-chord and hinge sweep of the strip's panel (0 on the centre strip)
        lam=jnp.where(tapered, jnp.where(outer, w["sweep_c4_outer_deg"], w["sweep_c4_deg"]), 0.0) * DEG2RAD,
        lam_h=jnp.where(outer, w["hinge_sweep_outer_deg"], w["hinge_sweep_deg"]) * DEG2RAD,
        flap=flap, right=y > 0.0)
    s["K"] = downwash_matrix(y, dy)
    s["camber_max"] = camber_max(s["a1"], s["a2"])
    return s


def _segment_w(px, py, ax, ay, bx, by):
    """z-velocity at (px, py) from a unit vortex segment a->b (Biot-Savart)."""
    r0x, r0y = bx - ax, by - ay
    r1x, r1y = px - ax, py - ay
    r2x, r2y = px - bx, py - by
    cr = r1x * r2y - r1y * r2x
    n1, n2 = jnp.hypot(r1x, r1y), jnp.hypot(r2x, r2y)
    bad = (cr * cr < 1e-12) | (n1 < 1e-9) | (n2 < 1e-9)
    crs = jnp.where(bad, 1.0, cr)
    dot = r0x * (r1x / jnp.where(bad, 1.0, n1) - r2x / jnp.where(bad, 1.0, n2)) \
        + r0y * (r1y / jnp.where(bad, 1.0, n1) - r2y / jnp.where(bad, 1.0, n2))
    return jnp.where(bad, 0.0, crs / (crs * crs) * dot / (4.0 * jnp.pi))


def downwash_matrix(y, dy):
    """Prandtl lifting line on the unswept planform (wing_model.downwash_matrix)."""
    far = 1000.0
    py = y[:, None]
    a, b = (y - 0.5 * dy)[None, :], (y + 0.5 * dy)[None, :]
    K = (_segment_w(0.0, py, -far, a, 0.0, a)
         + _segment_w(0.0, py, 0.0, a, 0.0, b)
         + _segment_w(0.0, py, 0.0, b, -far, b))
    return jnp.where(jnp.trace(K) < 0, -K, K)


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


def section_cl_cd(w, clmax, a_eff):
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
    cd_post = jnp.maximum(w["cd0"] + (cdmax - w["cd0"]) * (s2 - s2s)
                          / jnp.maximum(1.0 - s2s, 1e-6), 0.0)
    cl = jnp.where(attached, slope * a_eff, cl_post)
    cd = jnp.where(attached, w["cd0"], cd_post)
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
    r = jnp.stack([w["cgX"] - (s["leX"] + 0.25 * chord), y, jnp.zeros_like(y)], 1)
    v = vel[None, :] + jnp.cross(omega[None, :], r)

    ay = jnp.abs(y)
    in_wash = jnp.abs(ay - w["motor_y"]) <= half_wash
    thrust = jnp.where(s["right"], thrust_rl[0], thrust_rl[1])
    wash = induced_velocity(thrust, v[:, 0], disk_area)
    v = v.at[:, 0].add(jnp.where(in_wash, w["slipstream_dev"] * 2.0 * wash, 0.0))

    lam = s["lam"]
    side = jnp.where(s["right"], 1.0, -1.0)
    zeros = jnp.zeros_like(y)
    s_hat = jnp.stack([-jnp.sin(lam), side * jnp.cos(lam), zeros], 1)
    c_flat = jnp.stack([jnp.cos(lam), side * jnp.sin(lam), zeros], 1)
    z_down = jnp.stack([zeros, zeros, jnp.ones_like(y)], 1)
    ct, stw = jnp.cos(s["twist"])[:, None], jnp.sin(s["twist"])[:, None]
    c_hat = c_flat * ct - z_down * stw
    n_hat = c_flat * stw + z_down * ct
    un = jnp.sum(v * c_hat, 1)
    wn = jnp.sum(v * n_hat, 1)
    vs = jnp.sum(v * s_hat, 1)
    v2 = un * un + wn * wn
    vn = jnp.sqrt(v2)
    rev = un < 0.0
    return dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, un=un, wn=wn, vs=vs,
                v2=v2, vn=vn, rev=rev, lam=lam)


def flow(w, s, vel, omega, elevons, thrust_rl):
    """Passes 1 and 2: per-strip flow, section parameters and the lifting
    line.  Returned separately so the stall margin of each strip can be read
    without the forces.

    ``elevons`` may be (k, 2): k conditions that differ only in the elevons.
    The elevons do not enter the lifting-line matrix, so the k share one
    factorization (a solve with k right-hand sides, several times cheaper than
    k solves), and every per-strip result gets a leading k axis."""
    elevons = jnp.asarray(elevons, float)
    q = _frame(w, s, vel, omega, thrust_rl)
    y, chord = s["y"], s["chord"]
    c_hat, s_hat, n_hat, lam = q["c_hat"], q["s_hat"], q["n_hat"], q["lam"]
    un, wn, vs, v2, vn, rev = q["un"], q["wn"], q["vs"], q["v2"], q["vn"], q["rev"]
    alpha = jnp.where(rev, jnp.arctan2(wn, -un), jnp.arctan2(wn, un))
    clmax = cl_max(w, s, RHO * vn * chord / MU)
    vfl = jnp.maximum(vn, 0.5)
    a_s = clmax / (2.0 * jnp.pi)
    g = 0.5 * chord * 2.0 * jnp.pi
    g_eff = jnp.where(rev, 0.0, g)

    def section(elevons):
        deg = jnp.where(s["right"], elevons[1], elevons[0])
        excess = jnp.maximum(jnp.abs(deg) - w["flap_stall_deg"], 0.0)
        eff = w["flap_effectiveness"] * jnp.exp(-excess / (w["flap_sat_deg"] - w["flap_stall_deg"]))
        th = jnp.arccos(jnp.clip(1.0 - 2.0 * w["x_hinge"], -1.0 + 1e-9, 1.0 - 1e-9))
        th_r = jnp.arccos(jnp.clip(1.0 - 2.0 * (1.0 - w["x_hinge"]), -1.0 + 1e-9, 1.0 - 1e-9))
        lift_fwd = 2.0 * (jnp.pi - th + jnp.sin(th)) * eff
        mom_fwd = 0.25 * (jnp.sin(2.0 * th) - 2.0 * jnp.sin(th)) * eff
        lift_rev = -2.0 * (th_r - jnp.sin(th_r)) * eff
        fls = jnp.where(rev, lift_rev, lift_fwd)
        fms = jnp.where(rev, 0.0, mom_fwd)
        ch = jnp.cos(s["lam_h"]) / jnp.cos(lam)
        scale = jnp.where(lam != 0.0, ch * ch, 1.0)
        fls = jnp.where(s["flap"], fls * scale, 0.0)
        fms = jnp.where(s["flap"], fms * scale, 0.0)
        delta = jnp.where(s["flap"], deg * DEG2RAD, 0.0)

        alpha_l0 = jnp.where(rev, 0.0, -0.5 * s["a1"])
        shift = fls * delta / (2.0 * jnp.pi) - alpha_l0
        flap_m = fms * delta
        # deflected plain flap profile drag (none in reversed flow)
        flap_cd = jnp.where(s["flap"] & ~rev,
                            w["flap_drag_k"] * (1.0 - w["x_hinge"]) * jnp.sin(delta) ** 2, 0.0)
        # lifting line right-hand side, angles clamped to stall
        a_c = jnp.clip(alpha + shift, -a_s, a_s)
        rhs = jnp.where(rev, 0.0, g * vfl * a_c)
        return dict(shift=shift, flap_m=flap_m, flap_cd=flap_cd, rhs=rhs)

    A = jnp.eye(len(y)) + g_eff[:, None] * s["K"]
    if elevons.ndim == 2:
        e = jax.vmap(section)(elevons)
        gamma = _solve(A, e["rhs"].T).T                            # (k, n)
        a_ind = jnp.where(rev, 0.0, (gamma @ s["K"].T) / vfl)
        k = elevons.shape[0]
        shared = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, vs=vs, v2=v2, rev=rev,
                      alpha=alpha, clmax=clmax, a_stall=a_s)
        out = {kk: jnp.broadcast_to(v, (k,) + v.shape) for kk, v in shared.items()}
    else:
        e = section(elevons)
        gamma = _solve(A, e["rhs"])
        a_ind = jnp.where(rev, 0.0, (s["K"] @ gamma) / vfl)
        out = dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, vs=vs, v2=v2, rev=rev,
                   alpha=alpha, clmax=clmax, a_stall=a_s)
    out.update(a_ind=a_ind, shift=e["shift"], flap_m=e["flap_m"], flap_cd=e["flap_cd"],
               a_eff=alpha - a_ind + e["shift"])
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
    cl, cd = section_cl_cd(w, q["clmax"], a_flow + q["shift"])
    cd = cd + q["flap_cd"]
    cm = jnp.where(q["rev"], 0.0, 0.25 * jnp.pi * (s["a2"] - s["a1"]) + q["flap_m"])
    qd = 0.5 * RHO * q["v2"]
    dA = chord * dy
    sa, ca = jnp.sin(a_flow)[:, None], jnp.cos(a_flow)[:, None]
    xs = jnp.where(q["rev"], -1.0, 1.0)[:, None]
    f_dir = q["c_hat"] * (sa * xs) + q["n_hat"] * (-ca)
    d_dir = q["c_hat"] * (-ca * xs) + q["n_hat"] * (-sa)
    f_span = q["s_hat"] * (-0.5 * RHO * jnp.abs(q["vs"]) * q["vs"] * 0.5 * w["cd0"] * dA)[:, None]
    f = f_dir * (qd * dA * cl)[:, None] + d_dir * (qd * dA * cd)[:, None] + f_span
    xa = jnp.where(q["rev"], 0.75, 0.25)
    rf = jnp.stack([w["cgX"] - (s["leX"] + xa * chord), s["y"], jnp.zeros_like(chord)], 1)
    M = jnp.sum(jnp.cross(rf, f), 0)
    M = M.at[1].add(jnp.sum(qd * chord ** 2 * dy * cm))
    F = jnp.sum(f, 0)
    # motor thrust along +x at the prop stations {right, left}
    mx = w["cgX"] - w["motor_x_aft"]
    for i, side in enumerate((1.0, -1.0)):
        ft = jnp.stack([thrust_rl[i], 0.0, 0.0])
        F = F + ft
        M = M + jnp.cross(jnp.stack([mx, side * w["motor_y"], w["motor_z"]]), ft)
    return F, M


def wind(V, alpha_deg, beta_deg):
    """Body-frame air velocity for airspeed, angle of attack and sideslip."""
    a, b = alpha_deg * DEG2RAD, beta_deg * DEG2RAD
    return V * jnp.stack([jnp.cos(b) * jnp.cos(a), jnp.sin(b), jnp.cos(b) * jnp.sin(a)])
