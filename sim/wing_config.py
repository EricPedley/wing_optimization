"""A wing config (sim/as_built.json, sim/wings/*.json) as the aero model
reads it: every parameter with its default, the way TailsitterPhysics
(SimITL/src/sim/tailsitter.cpp) fills in a config that does not say.  The
model itself is sim/wing_jax.py (wing_from_params), which
sim/test_wing_equiv.py holds to the C++.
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

        # the hinge: straight from xHinge of the chord at the elevon's
        # inboard end to xHingeOuter at its outboard end (one fraction: the
        # same at both)
        self.x_hinge = doc["xHinge"]
        self.x_hinge_outer = doc.get("xHingeOuter", self.x_hinge)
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
        self.flap_effectiveness = a.get("flapEffectiveness", 0.325)   # airfoil_model.FLAP_EFFECTIVENESS_FACTOR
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
        # the airframe moving along its span: cross-flow drag area (m^2) of the
        # side the body and the wing's cut tips present -- its projected area
        # along the span times a bluff-body Cd -- acting at bodySideX m fwd of
        # the CG and bodySideZ m below it (wing_jax.body_side_forces); 0: none
        self.body_side_cda = a.get("bodySideCdA", 0.0)
        self.body_side_x = a.get("bodySideX", 0.0)
        self.body_side_z = a.get("bodySideZ", 0.0)
        # vertical fins / winglets, flat plates in the body x-z plane:
        # {name: {x m fwd of CG, y m right of it, z m below it, area m^2,
        # aspect h^2/S}}, at most four
        self.fins = [(f.get("x", 0.0), f.get("y", 0.0), f.get("z", 0.0), f.get("area", 0.0),
                      f.get("aspect", 1.0))
                     for f in list(doc.get("fins", {}).values())[:4]]
        # Blended winglets: the wing carried on past its tip along a curve in
        # the y-z plane (down into a fin, or anything else), as stations the
        # strips loft through linearly in u, the curve's length from the tip
        # (station 0 is the tip itself).  Right wing, mirrored for the left;
        # y out from the centreline, z up from the root chord plane, le aft
        # of the root LE, all m.  numStrips strips per side, even in u.
        wl = doc.get("winglet")
        self.winglet = None
        st = (wl or {}).get("stations", [])
        # an object of numbered stations, in order (the C++ JSON reader has
        # no arrays), or a list
        st = list(st.values()) if isinstance(st, dict) else list(st)
        if len(st) >= 2:
            key = lambda k: np.array([float(s_[k]) for s_ in st])
            self.winglet = dict(n=int(wl.get("numStrips", 6)), u=key("u"), y=key("y"), z=key("z"),
                                le=key("le"), chord=key("chord"), tc=key("tc"),
                                a1=key("a1"), a2=key("a2"), twist=key("twistDeg") * DEG2RAD)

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


def _pw(u, ub, root, brk, tip):
    """Piecewise linear in u through (0, root), (ub, brk), (1, tip)."""
    if u > ub:
        return brk + (tip - brk) * (u - ub) / max(1.0 - ub, 1e-9)
    return root + (brk - root) * u / max(ub, 1e-9)


def load(path=AS_BUILT):
    """The Params of a config file."""
    with open(path) as f:
        return Params(json.load(f))
