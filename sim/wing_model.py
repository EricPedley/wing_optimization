"""Python reference implementation of the TailsitterPhysics aero model.

Mirrors SimITL/src/sim/tailsitter.cpp equation-for-equation so the
`test_wing_equiv` equivalence test can diff the two implementations on a
state grid.  Everything runs in the aerospace frame (x fwd, y right, z
down); the C++<->sim-body axis remap is exercised separately in the C++
`forces` mode which accepts aero-frame inputs directly.

Run:  uv run python -m sim.wing_model   (prints a small sanity table)
"""

import json
import os

import numpy as np

RHO = 1.225
MU = 1.81e-5
G = 9.81
DEG2RAD = np.pi / 180.0

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS_BUILT = os.path.join(ROOT, "sim", "as_built.json")


class Params:
    def __init__(self, doc):
        self.mass = doc["mass"]
        self.cgX = doc["cgX"]
        # CG height above the root chord plane, m (up); 0 for a flat wing
        self.cgZ = doc.get("cgZ", 0.0)
        I = doc["inertia"]
        self.inertia = np.array(
            [[I["xx"], -I["xy"], -I["xz"]],
             [-I["xy"], I["yy"], -I["yz"]],
             [-I["xz"], -I["yz"], I["zz"]]])
        self.inv_inertia = np.linalg.inv(self.inertia)

        self.span = doc["span"]
        self.root_chord = doc["rootChord"]
        self.tip_chord = doc["tipChord"]
        self.root_half_width = doc["rootHalfWidth"]
        self.le_sweep_deg = doc["leSweepDeg"]
        self.sweep_c4_deg = doc.get("quarterChordSweepDeg", 0.0)
        self.hinge_sweep_deg = doc.get("hingeSweepDeg", 0.0)
        # geometric twist at the tip, linear from the root; washout < 0
        self.twist_tip_deg = doc.get("twistTipDeg", 0.0)
        # spanwise shape of the twist and of the root->tip camber blend: t^n
        self.twist_exponent = doc.get("twistExponent", 1.0)
        self.camber_blend_exponent = doc.get("camberBlendExponent", 1.0)
        self.tc_root = doc["thicknessRatioRoot"]
        self.tc_tip = doc["thicknessRatioTip"]

        c = doc["camber"]
        self.a1_root, self.a2_root = c["a1Root"], c["a2Root"]
        self.a1_tip, self.a2_tip = c["a1Tip"], c["a2Tip"]

        # Optional break section a fraction breakT along the tapered span:
        # chord, thickness, camber, incidence and leading-edge height there,
        # and the outer panel's sweeps.  Without one, the straight line from
        # root to tip (the same wing).  Incidence blends on the twist's t^n
        # scale, so the default break twist is exactly the old t^n twist.
        b = doc.get("break", {})
        tb = self.break_t = b.get("t", 0.5)
        tbb = tb ** self.camber_blend_exponent
        lin = lambda r, t, u=tb: r + (t - r) * u
        self.twist_root_deg = doc.get("twistRootDeg", 0.0)
        self.twist_break_deg = b.get("twistDeg", lin(self.twist_root_deg, self.twist_tip_deg,
                                                     tb ** self.twist_exponent))
        # leading-edge heights above the root chord plane, m (up)
        self.z_break = b.get("z", 0.0)
        self.z_tip = doc.get("tipZ", 0.0)
        self.break_chord = b.get("chord", lin(self.root_chord, self.tip_chord))
        self.tc_break = b.get("thicknessRatio", lin(self.tc_root, self.tc_tip))
        self.a1_break = b.get("a1", lin(self.a1_root, self.a1_tip, tbb))
        self.a2_break = b.get("a2", lin(self.a2_root, self.a2_tip, tbb))
        self.le_sweep_outer_deg = b.get("leSweepOuterDeg", self.le_sweep_deg)
        self.sweep_c4_outer_deg = b.get("quarterChordSweepOuterDeg", self.sweep_c4_deg)
        self.hinge_sweep_outer_deg = b.get("hingeSweepOuterDeg", self.hinge_sweep_deg)

        self.x_hinge = doc["xHinge"]
        self.elevon_in = doc["elevonInboardY"]
        self.elevon_out = doc["elevonOutboardY"]
        self.elevon_max_deg = doc["elevonMaxDeg"]

        self.motor_y = doc["motorY"]
        self.motor_x_aft = doc["motorXAft"]
        self.motor_z = doc["motorZ"]
        self.spin_dir = np.array([doc["motorSpinDir"]["right"],
                                  doc["motorSpinDir"]["left"]])
        self.thrust_scale = doc["thrustScale"]
        self.prop_diameter = doc["propDiameter"]

        # defaults mirror packets.h TailsitterInit
        a = doc.get("aero", {})
        self.cl_max_base = a.get("clMaxBase", 0.80)
        self.cl_max_camber_gain = a.get("clMaxCamberGain", 8.0)
        self.cl_max_tc_gain = a.get("clMaxTcGain", 1.5)
        self.cl_max_tc_ref = a.get("clMaxTcRef", 0.085)
        self.cl_max_re_gain = a.get("clMaxReGain", 0.12)
        self.cl_max_re_ref = a.get("clMaxReRef", 40000.0)
        self.cl_max_ceiling = a.get("clMaxCeiling", 1.35)
        self.flap_effectiveness = a.get("flapEffectiveness", 0.65)
        self.flap_stall_deg = a.get("flapStallDeg", 15.0)
        self.flap_sat_deg = a.get("flapSaturationDeg", 30.0)
        # share of the flap's lift kept through the section stall, and the
        # angle past stall it fades over (airfoil_model.FLAP_CLMAX_KEEP)
        self.flap_clmax_keep = a.get("flapClmaxKeep", 0.6)
        self.flap_post_fade_deg = a.get("flapPostFadeDeg", 15.0)
        self.slipstream_dev = a.get("slipstreamDevelopment", 0.5)
        self.slipstream_width = a.get("slipstreamWidthFactor", 1.0)
        self.cd0 = a.get("cd0", 0.02)
        # 1: each strip's cd0 scales with its thickness ratio (see cd0_for)
        self.cd0_form_factor = a.get("cd0FormFactor", 0.0)
        self.cd0_tc_ref = a.get("cd0TcRef", 0.10)
        self.flap_drag_k = a.get("flapDragK", 0.9)
        self.cd_induced = a.get("cdInduced", 0.0)
        self.cdmax_viterna = a.get("cdmaxViterna", 0.0)
        self.num_strips = int(a.get("numStrips", 33))
        # quarter-chord sweep past which a panel stops lifting (wing_jax)
        self.lift_cutoff_sweep_deg = a.get("liftCutoffSweepDeg", 45.0)
        # drag area of the non-wing parts (booms, motors, props, pod), m^2
        self.parasite_cda = a.get("parasiteCdA", 0.0)
        # vertical fins / winglets, flat plates in the body x-z plane:
        # {name: {x m fwd of CG, z m below CG, area m^2, aspect h^2/S}}
        self.fins = [(f.get("x", 0.0), f.get("z", 0.0), f.get("area", 0.0), f.get("aspect", 1.0))
                     for f in list(doc.get("fins", {}).values())[:2]]

        # derived
        semi = 0.5 * self.span
        f0 = np.clip(self.root_half_width / semi, 0.0, 1.0)
        st = semi - f0 * semi
        area = 2.0 * (self.root_chord * f0 * semi
                      + 0.5 * (self.root_chord + self.break_chord) * tb * st
                      + 0.5 * (self.break_chord + self.tip_chord) * (1.0 - tb) * st)
        self.wing_area = area
        self.aspect = self.span ** 2 / area
        self.cdmax = self.cdmax_viterna or min(1.11 + 0.018 * self.aspect, 2.0)


def span_cover(ay, dy, lo, hi):
    """Fraction of a strip of width dy centred at ay inside [lo, hi]
    (wing_jax.span_cover)."""
    y0 = ay - 0.5 * dy
    return float(np.clip((hi - y0) / dy, 0.0, 1.0) - np.clip((lo - y0) / dy, 0.0, 1.0))


def _pw(u, ub, root, brk, tip):
    """Piecewise linear in u through (0, root), (ub, brk), (1, tip)."""
    if u > ub:
        return brk + (tip - brk) * (u - ub) / max(1.0 - ub, 1e-9)
    return root + (brk - root) * u / max(ub, 1e-9)


def build_strips(p):
    """Same strip layout as TailsitterPhysics::buildStrips."""
    n = max(3, p.num_strips | 1)
    semi = 0.5 * p.span
    f0 = np.clip(p.root_half_width / semi, 0.0, 1.0)
    sweep = np.tan(p.le_sweep_deg * DEG2RAD)
    sweep_out = np.tan(p.le_sweep_outer_deg * DEG2RAD)
    dy = p.span / n
    # the centre strip lifts only where its chord overlaps the first lifting
    # section outboard (see wing_jax.strips): c_frac of its lift, at c_x
    rc = p.root_chord
    lf_in = lift_scale(p.sweep_c4_deg * DEG2RAD, p.lift_cutoff_sweep_deg)
    b_le = sweep * p.break_t * (semi - p.root_half_width)
    lap = float(np.clip(min(rc, b_le + p.break_chord) - max(0.0, b_le), 0.0, rc))
    c_frac = lf_in + (1.0 - lf_in) * lap / max(rc, 1e-9)
    c_x = (lf_in * 0.25 * rc + (1.0 - lf_in) * (max(0.0, b_le) + 0.25 * lap)) / max(c_frac, 1e-9)
    rows = []
    for i in range(n):
        y = -semi + (i + 0.5) * dy
        f = abs(y) / semi
        t = np.clip((f - f0) / max(1.0 - f0, 1e-9), 0.0, 1.0)
        chord = _pw(t, p.break_t, p.root_chord, p.break_chord, p.tip_chord)
        tc = _pw(t, p.break_t, p.tc_root, p.tc_break, p.tc_tip)
        yt = max(abs(y) - p.root_half_width, 0.0)
        yb = p.break_t * (semi - p.root_half_width)
        le_x = sweep * min(yt, yb) + sweep_out * max(yt - yb, 0.0)
        tcb = t ** p.camber_blend_exponent
        tbb = p.break_t ** p.camber_blend_exponent
        a1 = _pw(tcb, tbb, p.a1_root, p.a1_break, p.a1_tip)
        a2 = _pw(tcb, tbb, p.a2_root, p.a2_break, p.a2_tip)
        outer = t > p.break_t
        lam = (p.sweep_c4_outer_deg if outer else p.sweep_c4_deg) * DEG2RAD
        lam = lam if abs(y) > p.root_half_width else 0.0
        # panel dihedral from the leading-edge heights (centre strip flat)
        semi_t = semi - p.root_half_width
        gam = (np.arctan2(p.z_tip - p.z_break, max(semi_t - yb, 1e-9)) if outer
               else np.arctan2(p.z_break, max(yb, 1e-9)))
        gam = gam if abs(y) > p.root_half_width else 0.0
        ttw = t ** p.twist_exponent
        tbt = p.break_t ** p.twist_exponent
        lam_h = (p.hinge_sweep_outer_deg if outer else p.hinge_sweep_deg) * DEG2RAD
        ay = abs(y)
        flap_side = -1
        flap_frac = span_cover(ay, dy, p.elevon_in, p.elevon_out)
        if flap_frac > 0.0:
            flap_side = 0 if y < 0 else 1     # 0 = left (y<0), 1 = right
        rows.append(dict(y=y, dy=dy, chord=chord, tc=tc, leX=le_x,
                         a1=a1, a2=a2, flap_side=flap_side, flap_frac=flap_frac,
                         lam=lam, lam_h=lam_h,
                         gam=gam, zUp=_pw(t, p.break_t, 0.0, p.z_break, p.z_tip),
                         lift=(lift_scale(lam, p.lift_cutoff_sweep_deg)
                               if abs(y) > p.root_half_width else c_frac),
                         xLift=(le_x + 0.25 * chord if abs(y) > p.root_half_width
                                else c_x),
                         twist=_pw(ttw, tbt, p.twist_root_deg, p.twist_break_deg,
                                   p.twist_tip_deg) * DEG2RAD))
    build_lattice(p, rows)
    return rows


LIFT_FADE_DEG = 5.0


def lift_scale(lam, cutoff_deg):
    """Fraction of its lift a strip keeps at quarter-chord sweep lam (rad):
    1 below cutoff - LIFT_FADE_DEG, 0 above cutoff + LIFT_FADE_DEG, linear
    between.  A panel swept past what sweep theory describes is drag and
    mass, not wing (see wing_jax.LIFT_FADE_DEG)."""
    return float(np.clip((cutoff_deg + LIFT_FADE_DEG - abs(lam) / DEG2RAD)
                         / (2.0 * LIFT_FADE_DEG), 0.0, 1.0))


# Vortex lattice (see wing_jax): N_FRONT + N_AFT chordwise panels per strip,
# the elevon hinge a panel edge, horseshoes with bound legs at the panel
# quarter chord, flow tangency at three quarters, legs trailing along -x.
N_FRONT = 3
N_AFT = 2
N_CHORD = N_FRONT + N_AFT
WAKE_LENGTH = 1000.0


def chord_stations(x_hinge):
    front = np.linspace(0.0, 1.0, N_FRONT + 1) * x_hinge
    aft = x_hinge + np.linspace(0.0, 1.0, N_AFT + 1)[1:] * (1.0 - x_hinge)
    edges = np.concatenate([front, aft])
    d = edges[1:] - edges[:-1]
    return edges, edges[:-1] + 0.25 * d, edges[:-1] + 0.75 * d, np.arange(N_CHORD) >= N_FRONT


def flap_fade(a_curve, a_s, fade_deg):
    """1 up to the stall angle, falling to 0 FLAP_POST_FADE_DEG past it: how
    much of the flap's Cl_max shift a section still has."""
    return np.clip(1.0 - (np.abs(a_curve) - a_s) / (fade_deg * DEG2RAD), 0.0, 1.0)


def stall_correction(a_2d, a_geo, a_s, lift, rev, kf=0.0, fade_deg=15.0):
    """How much of each strip's 2D angle the stall takes away, rad: the part
    of its geometric angle (with the elevon and camber shift) beyond the
    section's stall angle, all of it when the strip is reversed, and the
    share it does not keep when it is past the lift cutoff or a nose.
    Clipping the 2D input and letting the lattice carry the rest -- the
    lifting line's "stall-level downwash" -- rather than solving for the
    incidence that would give a clipped circulation, which is an ill-posed
    inverse wherever the stall pattern alternates strip to strip (wing_jax)."""
    a_c = a_geo - kf          # the incidence part; kf shifts the curve itself
    kept = np.where(rev, 0.0, lift * (np.clip(a_c, -a_s, a_s) + kf * flap_fade(a_c, a_s, fade_deg)))
    return a_2d - kept


def segment_velocity(pt, a, b):
    """Velocity at pt from a unit vortex segment a -> b (Biot-Savart,
    right-hand rule); zero on the segment's line."""
    r1, r2, r0 = pt - a, pt - b, b - a
    cx = np.cross(r1, r2)
    c2 = cx @ cx
    n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
    if c2 < 1e-14 or n1 < 1e-9 or n2 < 1e-9:
        return np.zeros(3)
    return cx * (r0 @ (r1 / n1 - r2 / n2)) / (4.0 * np.pi * c2)


def strip_frames(lam, gam, side):
    """(s_hat, z_down, c_flat) of an untwisted strip (wing_jax._frames)."""
    tl, tg = np.tan(lam), np.tan(gam)
    s_hat = np.array([-tl, side, -tg]) / np.sqrt(1.0 + tl * tl + tg * tg)
    z_down = side * np.array([0.0, -s_hat[2], s_hat[1]]) / np.hypot(s_hat[1], s_hat[2])
    return s_hat, z_down, side * np.cross(s_hat, z_down)


def loft(p, ay):
    """(chord, leading edge m aft of the root LE, LE height m up) at |y|."""
    semi = 0.5 * p.span
    f0 = np.clip(p.root_half_width / semi, 0.0, 1.0)
    t = np.clip((ay / semi - f0) / max(1.0 - f0, 1e-9), 0.0, 1.0)
    yt = max(ay - p.root_half_width, 0.0)
    yb = p.break_t * (semi - p.root_half_width)
    le = (np.tan(p.le_sweep_deg * DEG2RAD) * min(yt, yb)
          + np.tan(p.le_sweep_outer_deg * DEG2RAD) * max(yt - yb, 0.0))
    return (_pw(t, p.break_t, p.root_chord, p.break_chord, p.tip_chord), le,
            _pw(t, p.break_t, 0.0, p.z_break, p.z_tip))


def build_lattice(p, strips):
    """The vortex lattice: panel points (aero axes about the CG), the
    influence matrix on each strip's untwisted normal, its inverse, the
    strip-sum operators of the stall correction, the 2D reference row and
    the trailing legs' run over the wing.  Geometry only (wing_jax._lattice).
    """
    n = len(strips)
    _, xb, xc, flap_panel = chord_stations(p.x_hinge)

    def pt(y, xi):
        c, le, z = loft(p, abs(y))
        return np.array([p.cgX - (le + xi * c), y, p.cgZ - z])
    A, B, P, TEa, TEb, n0, slope, flap = [], [], [], [], [], [], [], []
    for s in strips:
        y0, y1 = s["y"] - 0.5 * s["dy"], s["y"] + 0.5 * s["dy"]
        _, z_down, _ = strip_frames(s["lam"], s["gam"], 1.0 if s["y"] > 0 else -1.0)
        for k in range(N_CHORD):
            A.append(pt(y0, xb[k]))
            B.append(pt(y1, xb[k]))
            P.append(pt(s["y"], xc[k]))
            TEa.append(pt(y0, 1.0))
            TEb.append(pt(y1, 1.0))
            n0.append(z_down)
            th = np.arccos(np.clip(1.0 - 2.0 * xc[k], -1.0, 1.0))
            # slope of the drawn camber line (airfoil_model.camber_line)
            slope.append(np.arctan(s["a1"] * np.cos(th) + s["a2"] * np.cos(2.0 * th)
                                   + s["a2"] / 3.0))
            flap.append(bool(flap_panel[k]))
    A, B, P, TEa, TEb, n0 = map(np.array, (A, B, P, TEa, TEb, n0))
    N = len(P)
    far = np.array([-WAKE_LENGTH, 0.0, 0.0])
    aic = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            v = (segment_velocity(P[i], A[j] + far, A[j])
                 + segment_velocity(P[i], A[j], B[j])
                 + segment_velocity(P[i], B[j], B[j] + far))
            aic[i, j] = v @ n0[i]
    inv = np.linalg.inv(aic)
    E = np.repeat(np.eye(n), N_CHORD, axis=0)
    G = inv @ E
    xb_, xc_ = xb, xc
    a2d = 1.0 / (2.0 * np.pi * (xc_[:, None] - xb_[None, :]))
    p.vlm = dict(inv=inv, G=G, H=E.T @ G, P=P, slope=np.array(slope), flap=np.array(flap),
                 w2d=np.linalg.solve(a2d.T, np.ones(N_CHORD)),
                 la=A - TEa, ma=0.5 * (A + TEa), lb=TEb - B, mb=0.5 * (B + TEb))


def camber_max(a1, a2):
    """41-point scan of the camber line, same as clMaxFor."""
    x = np.linspace(0.0, 1.0, 41)
    th = np.arccos(np.clip(1.0 - 2.0 * x, -1.0 + 1e-9, 1.0 - 1e-9))
    ct = np.cos(th)
    z = (a1 * np.sin(th) ** 2 / 4.0
         + a2 * (-ct ** 3 / 3.0 + ct / 2.0 - 1.0 / 6.0)
         + a2 * x / 3.0)
    return np.max(np.abs(z))


def cl_max_for(p, strip, re):
    cl = (p.cl_max_base
          + p.cl_max_camber_gain * camber_max(strip["a1"], strip["a2"])
          + p.cl_max_tc_gain * (strip["tc"] - p.cl_max_tc_ref)
          + p.cl_max_re_gain * np.log(max(re, 1e3) / p.cl_max_re_ref))
    return float(np.clip(cl, 0.2, p.cl_max_ceiling))


def form_factor(tc):
    """Profile drag form factor of a section, Torenbeek: 1 + 2.7 t/c + 100 (t/c)^4."""
    return 1.0 + 2.7 * tc + 100.0 * tc ** 4


def cd0_for(p, tc):
    """A strip's attached-flow profile drag: cd0, quoted at cd0_tc_ref, grown
    with the section's thickness when cd0_form_factor is on."""
    return p.cd0 * (1.0 + p.cd0_form_factor * (form_factor(tc) / form_factor(p.cd0_tc_ref) - 1.0))


def section_cl_cd_cm(p, cl_max, alpha_eff, tc=None):
    """Attached-slope + flat-plate post-stall model (sectionClCdCm)."""
    slope = 2.0 * np.pi
    a_s = cl_max / slope
    sgn = 1.0 if alpha_eff >= 0.0 else -1.0
    a_abs = abs(alpha_eff)
    # no Cl^2/(pi A e) term: induced drag comes from the lifting line
    # (each strip's lift is tilted back by its induced angle)
    cd0 = p.cd0 if tc is None else cd0_for(p, tc)
    if a_abs <= a_s:
        cl = slope * alpha_eff
        cd = cd0
    else:
        cl_s = cl_max
        cd_s = cd0
        # Viterna-Corrigan: flat-plate 1/2 Cdmax sin 2a plus a term that
        # matches cl_s at the stall angle and decays (cl used to be
        # cl_s sin 2a / sin 2a_s, peaking ~3x cl_s at 45 deg)
        a2 = (cl_s - p.cdmax * np.sin(a_s) * np.cos(a_s)) * np.sin(a_s) / np.cos(a_s) ** 2
        cl = sgn * (0.5 * p.cdmax * np.sin(2.0 * a_abs)
                    + a2 * np.cos(a_abs) ** 2 / max(np.sin(a_abs), 1e-6))
        s2 = np.sin(a_abs) ** 2
        s2s = np.sin(a_s) ** 2
        cd = cd_s + (p.cdmax - cd_s) * (s2 - s2s) / max(1.0 - s2s, 1e-6)
        cd = max(cd, 0.0)
    return cl, cd


def flap_deflection_efficiency(deg, p):
    """Effective over actual elevon deflection: full to the flap stall, each
    degree past it worth exp(-excess / width), so the moment keeps growing
    (airfoil_model.flap_deflection_efficiency)."""
    wid = p.flap_sat_deg - p.flap_stall_deg
    excess = max(abs(deg) - p.flap_stall_deg, 0.0)
    lost = excess - wid * (1.0 - np.exp(-excess / wid))
    return 1.0 - lost / max(abs(deg), p.flap_stall_deg)


def induced_velocity(thrust_n, v_inf, disk_area):
    half_v = 0.5 * v_inf
    return -half_v + np.sqrt(half_v ** 2 + max(thrust_n, 0.0)
                             / (2.0 * RHO * disk_area))


def forces_moments(p, strips, vel_aero, omega_aero, elevon_l_deg,
                   elevon_r_deg, thrust_rl):
    """Body-force/moment in the aerospace frame.  thrust_rl is (right,left).
    Same algorithm as TailsitterPhysics::computeForces (see comments there)."""
    disk_area = 0.25 * np.pi * p.prop_diameter ** 2
    half_wash = 0.5 * p.slipstream_width * p.prop_diameter
    elevon = (elevon_l_deg, elevon_r_deg)
    n = len(strips)

    # --- pass 1: per-strip flow and section parameters ----------------------
    st = []
    for s in strips:
        r = np.array([p.cgX - (s["leX"] + 0.25 * s["chord"]), s["y"], p.cgZ - s["zUp"]])
        v = vel_aero + np.cross(omega_aero, r)
        ay = abs(s["y"])
        wash_frac = span_cover(ay, s["dy"], p.motor_y - half_wash, p.motor_y + half_wash)
        if wash_frac > 0.0:
            mi = 0 if s["y"] > 0 else 1     # motor 0 = right (y>0)
            w = induced_velocity(thrust_rl[mi], v[0], disk_area)
            wash = wash_frac * p.slipstream_dev * 2.0 * w
            v[0] += wash
        else:
            wash = 0.0

        lam = s["lam"]
        side = 1.0 if s["y"] > 0 else -1.0
        # s_hat along the c/4 line, outboard, raised by the dihedral; the
        # untwisted normal (down) perpendicular to it and to body x, the
        # chord perpendicular to both (see wing_jax._frame)
        tl, tg = np.tan(lam), np.tan(s["gam"])
        s_hat = np.array([-tl, side, -tg]) / np.sqrt(1.0 + tl * tl + tg * tg)
        z_down = side * np.array([0.0, -s_hat[2], s_hat[1]]) / np.hypot(s_hat[1], s_hat[2])
        c_flat = side * np.cross(s_hat, z_down)
        # geometric twist turns the section about s_hat (nose-up positive)
        ct, stw = np.cos(s["twist"]), np.sin(s["twist"])
        c_hat = c_flat * ct - z_down * stw
        n_hat = c_flat * stw + z_down * ct
        un, wn, vs = float(v @ c_hat), float(v @ n_hat), float(v @ s_hat)
        v2 = un * un + wn * wn
        reversed_flow = un < 0.0
        alpha = np.arctan2(wn, -un) if reversed_flow else np.arctan2(wn, un)

        delta_rad = 0.0
        flap_lift_slope = 0.0
        flap_moment_slope = 0.0
        if s["flap_side"] >= 0:
            deg = elevon[s["flap_side"]]
            eff = s["flap_frac"] * p.flap_effectiveness * flap_deflection_efficiency(deg, p)
            delta_rad = deg * DEG2RAD
            if not reversed_flow:
                th = np.arccos(np.clip(1.0 - 2.0 * p.x_hinge, -1.0 + 1e-9, 1.0 - 1e-9))
                flap_lift_slope = 2.0 * (np.pi - th + np.sin(th)) * eff
                flap_moment_slope = 0.25 * (np.sin(2.0 * th) - 2.0 * np.sin(th)) * eff
            else:
                th = np.arccos(np.clip(1.0 - 2.0 * (1.0 - p.x_hinge), -1.0 + 1e-9, 1.0 - 1e-9))
                flap_lift_slope = -2.0 * (th - np.sin(th)) * eff
        scale = 1.0
        if s["flap_side"] >= 0 and lam != 0.0:
            ch = np.cos(s["lam_h"]) / np.cos(lam)
            scale = ch * ch
            flap_lift_slope *= scale
            flap_moment_slope *= scale
        # the elevon's turn of its panels in the lattice: the deflection,
        # through the same effectiveness and hinge-sweep factors
        d_eff = 0.0
        if s["flap_side"] >= 0:
            deg = elevon[s["flap_side"]]
            d_eff = (s["flap_frac"] * p.flap_effectiveness * flap_deflection_efficiency(deg, p)
                     * scale * deg * DEG2RAD)

        # zero-lift angle against the drawn chord line (LE to TE)
        alpha_l0 = 0.0 if reversed_flow else -0.5 * s["a1"] + s["a2"] / 3.0
        re = RHO * np.sqrt(v2) * s["chord"] / MU
        st.append(dict(c_hat=c_hat, s_hat=s_hat, n_hat=n_hat, vs=vs, v2=v2, vn=np.sqrt(v2),
                       reversed=reversed_flow, alpha=alpha, wash=wash, d_eff=d_eff,
                       shift=flap_lift_slope * delta_rad / (2.0 * np.pi) - alpha_l0,
                       # the flap's share that shifts the lift curve (Cl_max) itself
                       kf=(p.flap_clmax_keep * flap_lift_slope * delta_rad / (2.0 * np.pi)
                           if not reversed_flow else 0.0),
                       flap_m=flap_moment_slope * delta_rad,
                       # deflected plain flap profile drag (none in reversed flow)
                       flap_cd=(s["flap_frac"] * p.flap_drag_k * (1.0 - p.x_hinge)
                                * np.sin(delta_rad) ** 2
                                if s["flap_side"] >= 0 and not reversed_flow else 0.0),
                       cl_max=cl_max_for(p, s, re)))

    # --- pass 2: vortex lattice ------------------------------------------------
    # Right-hand side: the onset flow (body motion, rotation, prop wash)
    # through each panel turned by twist, camber slope and the effective
    # elevon; the lattice gives each strip's circulation and so its effective
    # angle; stalled / reversed / non-lifting strips are decambered until
    # they carry what their section can (wing_jax.flow, step for step).
    L = p.vlm
    vfl = np.array([max(q["vn"], 0.5) for q in st])
    rhs = np.zeros(n * N_CHORD)
    for i, (s, q) in enumerate(zip(strips, st)):
        side = 1.0 if s["y"] > 0 else -1.0
        _, z_down, c_flat = strip_frames(s["lam"], s["gam"], side)
        for k in range(N_CHORD):
            j = i * N_CHORD + k
            pv = vel_aero + np.cross(omega_aero, L["P"][j])
            pv[0] += q["wash"]
            th = s["twist"] - L["slope"][j] + (q["d_eff"] if L["flap"][j] else 0.0)
            rhs[j] = pv @ (c_flat * np.sin(th) + z_down * np.cos(th))
    gam0 = (L["inv"] @ rhs).reshape(n, N_CHORD).sum(1)
    a_2d = (rhs.reshape(n, N_CHORD) @ L["w2d"]) / (np.pi * vfl)
    k_len = np.array([np.sqrt(1.0 + np.tan(s["lam"]) ** 2 + np.tan(s["gam"]) ** 2)
                      * np.cos(s["gam"]) for s in strips])
    g2a = k_len / (np.pi * vfl * np.array([s["chord"] for s in strips]))
    a_s = np.array([q["cl_max"] / (2.0 * np.pi) for q in st])
    rev = np.array([q["reversed"] for q in st])
    lift = np.array([s["lift"] for s in strips])
    a_geo = np.array([q["alpha"] + q["shift"] for q in st])
    kf = np.array([q["kf"] for q in st])
    dal = stall_correction(a_2d, a_geo, a_s, lift, rev, kf, p.flap_post_fade_deg)
    # the strips' 3D angles with that much taken off each: the lattice's
    # response to a uniform change in a strip's incidence (H), scaled
    a_3d = gam0 * g2a - g2a * (L["H"] @ (vfl * dal))
    # induced angle: what the 3D flow takes off the (stall-capped) 2D angle
    a_ind = np.where(rev, 0.0, (a_2d - dal) - a_3d)
    gam = L["inv"] @ rhs - L["G"] @ (vfl * dal)

    # --- pass 3: forces, lift perpendicular to the downwashed inflow --------
    F = np.zeros(3)
    M = np.zeros(3)
    for i, (s, q) in enumerate(zip(strips, st)):
        a_flow = q["alpha"] - a_ind[i]
        a_c = a_flow + q["shift"] - q["kf"]
        cl, cd = section_cl_cd_cm(p, q["cl_max"], a_c, s["tc"])
        cl += 2.0 * np.pi * q["kf"] * flap_fade(a_c, a_s[i], p.flap_post_fade_deg)
        cl *= s["lift"]
        cd = cd + q["flap_cd"]
        cm = 0.0 if q["reversed"] else 0.25 * np.pi * (s["a2"] - s["a1"]) + q["flap_m"]
        cm *= s["lift"]
        qd = 0.5 * RHO * q["v2"]
        dA = s["chord"] * s["dy"] / np.cos(s["gam"])     # along the panel
        sa, ca = np.sin(a_flow), np.cos(a_flow)
        xs = -1.0 if q["reversed"] else 1.0
        # lift is perpendicular to the relative wind (-cos a, -sin a in the
        # section plane): (+sin a, -cos a), mirrored for reversed flow.  (The
        # model used to have -sin a here, tilting lift back by 2 alpha.)
        f_dir = q["c_hat"] * (sa * xs) + q["n_hat"] * (-ca)
        d_dir = q["c_hat"] * (-ca * xs) + q["n_hat"] * (-sa)
        f_span = q["s_hat"] * (-0.5 * RHO * abs(q["vs"]) * q["vs"] * 0.5 * p.cd0 * dA)
        f_l = f_dir * (qd * dA * cl)
        f_d = d_dir * (qd * dA * cd) + f_span
        f = f_l + f_d
        xa = 0.75 if q["reversed"] else 0.25
        rf = np.array([p.cgX - (s["leX"] + xa * s["chord"]), s["y"], p.cgZ - s["zUp"]])
        # lift at the lifting part's quarter chord, drag on the whole section
        rl = rf.copy()
        if not q["reversed"]:
            rl[0] = p.cgX - s["xLift"]
        F += f
        M += np.cross(rl, f_l) + np.cross(rf, f_d)
        M[1] += qd * s["chord"] * dA * cm

    # Kutta-Joukowski on the trailing legs' run over the wing (wing_jax)
    for i in range(n):
        for k in range(N_CHORD):
            j = i * N_CHORD + k
            air = -(vel_aero + np.cross(omega_aero, L["P"][j]))
            air[0] -= st[i]["wash"]
            for dl, mid in ((L["la"][j], L["ma"][j]), (L["lb"][j], L["mb"][j])):
                fl = RHO * np.cross(air, gam[j] * dl)
                F += fl
                M += np.cross(mid, fl)

    # parasitic drag of the non-wing parts, at the CG against the airspeed
    F += -0.5 * RHO * np.linalg.norm(vel_aero) * vel_aero * p.parasite_cda

    # vertical fins: attached lift slope plus cross-flow drag on the side
    # flow, skin friction on both faces; no wing interference, no prop wash
    for x, z, S, ar in p.fins:
        r = np.array([x, 0.0, z])
        v = vel_aero + np.cross(omega_aero, r)
        a = 2.0 * np.pi * ar / (2.0 + np.sqrt(ar * ar + 4.0))
        b = np.arctan2(v[1], abs(v[0]) + 1e-6)
        cn = a * np.sin(b) * np.cos(b) + 1.2 * np.sin(b) * abs(np.sin(b))
        f = np.array([-0.5 * RHO * abs(v[0]) * v[0] * 2.0 * p.cd0 * S,
                      -0.5 * RHO * (v[0] ** 2 + v[1] ** 2) * S * cn, 0.0])
        F += f
        M += np.cross(r, f)

    # motor thrust along +x and its moment arms
    motor_x_aero = p.cgX - p.motor_x_aft
    # motorZ is below the root chord plane; the CG is cgZ above it
    arms = [np.array([motor_x_aero, p.motor_y, p.motor_z + p.cgZ]),
            np.array([motor_x_aero, -p.motor_y, p.motor_z + p.cgZ])]
    for i in range(2):
        ft = np.array([thrust_rl[i], 0.0, 0.0])
        F += ft
        M += np.cross(arms[i], ft)

    return F, M


def load_as_built(path=AS_BUILT):
    with open(path) as f:
        doc = json.load(f)
    p = Params(doc)
    return p, build_strips(p)


def main():
    p, strips = load_as_built()
    print(f"span {p.span:.3f} m  area {p.wing_area:.4f} m^2  "
          f"AR {p.aspect:.2f}  mass {p.mass*1000:.0f} g")
    print("alpha_deg   Cl_eff      Fz (N)   Mx")
    for a_deg in (-150, -90, -30, -5, 0, 5, 15, 45, 90, 150):
        a = a_deg * DEG2RAD
        v = 6.0 * np.array([np.cos(a), 0.0, np.sin(a)])
        F, M = forces_moments(p, strips, v, np.zeros(3), 0.0, 0.0,
                              (0.0, 0.0))
        print(f"{a_deg:8d}  {float(-F[2]) / (0.5*RHO*36*p.wing_area):8.3f}"
              f"  {F[2]:8.3f}  {M[0]:8.4f}")


if __name__ == "__main__":
    main()
