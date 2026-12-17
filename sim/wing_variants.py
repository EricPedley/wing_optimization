"""Design variants of the built wing, for the front end's wing selector (M).

Each variant is sim/as_built.json with a few design changes applied, written
to sim/wings/<name>.json with a "label" for the HUD, plus a simplified 3D
model generated from its own parameters (sim/wing_mesh.py, in
sim/wings/<name>/), so each looks like what it flies.  They share the built
airframe's mass and inertia (and its CG, except where a variant moves it),
so they isolate what the changed parameters do.

    uv run python -m sim.wing_variants

Every optimizer design is three free sections (root, break, tip: see
airfoil_model.make_planform), so each variant carries its break, twist and
dihedral; the as-built wing stays as the fixed reference the selector starts
on.  Earlier straight-taper variants (redesign, sweep10, sweep20) were
removed, and break_wire85 with them once every design had a free break.
"""

import copy
import json
import os

import numpy as np
from scipy.optimize import brentq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS_BUILT = os.path.join(ROOT, "sim", "as_built.json")
OUT_DIR = os.path.join(ROOT, "sim", "wings")


def redesign(doc):
    d = copy.deepcopy(doc)
    d["label"] = "redesign: -10 deg washout, 40% elevons, tip camber +0.02"
    d["twistTipDeg"] = -10.0
    d["twistExponent"] = 1.0
    d["xHinge"] = 0.60
    d["camber"]["a1Tip"] = d["camber"]["a1Root"] + 0.02
    d["camber"]["a2Tip"] = d["camber"]["a2Root"] + 0.02
    return d


def _mac(d):
    lam = d["tipChord"] / d["rootChord"]
    return 2.0 / 3.0 * d["rootChord"] * (1 + lam + lam ** 2) / (1 + lam)


def neutral_point(d):
    """CG station (m aft of the root LE) where the pitch moment stops
    changing with angle of attack, from the sim's own aerodynamics."""
    from sim import wing_config, wing_jax

    def slope(cg):
        m = wing_jax.Model(wing_config.Params(dict(d, cgX=cg)))

        def my(a):
            v = 12.0 * np.array([np.cos(np.radians(a)), 0.0, np.sin(np.radians(a))])
            return wing_jax.forces(m, v, np.zeros(3), 0.0, 0.0)[1][1]
        return my(4.0) - my(0.0)
    return brentq(slope, 0.0, 0.3)


def sweep(le_deg, static_margin=0.05):
    """The built airframe at a different leading-edge sweep.  The motors ride
    the leading edge, the hinge keeps its chord fraction at each end, and the
    CG is moved (battery forward) to hold the static margin -- less sweep
    brings the neutral point forward a long way, so this is a real packaging
    change, not just a planform one."""
    def make(doc):
        import airfoil.airfoil_model as am
        d = copy.deepcopy(doc)
        rhw = d["rootHalfWidth"]
        t_old, t_new = np.tan(np.radians(d["leSweepDeg"])), np.tan(np.radians(le_deg))
        d["leSweepDeg"] = le_deg
        d["quarterChordSweepDeg"] = float(am.quarter_chord_sweep_deg(
            d["span"], d["rootChord"], d["tipChord"], le_deg))
        d["motorXAft"] -= (t_old - t_new) * max(d["motorY"] - rhw, 0.0)
        d["cgX"] = neutral_point(d) - static_margin * _mac(d)
        d["label"] = (f"{le_deg:.0f} deg sweep (CG {d['cgX'] * 1e3:.0f} mm, "
                      f"{static_margin * 100:.0f}% margin)")
        return d
    return make


def from_design(design, label, prop=None, winglet=False, direct_drive=False, material=None):
    """A wing straight out of the optimizer (``design``: design variable name
    -> value, airfoil_model.DESIGN_VARS or an older list, converted by
    airfoil_model.convert_legacy): geometry, mass, CG and inertia from the
    optimizer's own model, motors on the leading edge at their standoff, the
    hinge line from the planform.  Everything the design does not set (aero
    constants, motor/battery models, servo mapping) stays as built; the prop
    is ``prop`` (airfoil_model.PROPS, the one it was optimized with), or the
    as-built one, and it has winglets if it was optimized with them, and its
    servos on the hinge (airfoil_model.DIRECT_DRIVE) if it was designed so,
    printed in ``material`` (airfoil_model.MATERIALS; LW-PLA if None)."""
    def make(doc):
        import airfoil.airfoil_model as am
        was, was_wl, was_dd, was_m = am.PROP, am.WINGLET, am.DIRECT_DRIVE, am.MATERIAL
        # the prop as set, which may not be one of PROPS (fpv_cruiser's)
        was_p = (am.PROP_DIAMETER, am.THRUST_PER_MOTOR)
        if prop:
            am.use_prop(prop)
        am.use_material(material or "lwpla")
        am.WINGLET = bool(winglet)
        am.DIRECT_DRIVE = bool(direct_drive)
        try:
            d = _make(doc, am)
            if direct_drive:
                d["layout"]["servo"]["directDrive"] = True
            d["material"] = am.MATERIAL
            return d
        finally:
            am.PROP = was
            am.PROP_DIAMETER, am.THRUST_PER_MOTOR = was_p
            am.use_material(was_m)
            am.WINGLET = was_wl
            am.DIRECT_DRIVE = was_dd

    def _make(doc, am):
        import jax.numpy as jnp
        p = jnp.asarray(am.design_vector(design))
        g, r = am.unpack(p), am.evaluate(p)
        pf = am.planform_of(g)
        f = lambda k: float(g[k])
        d = copy.deepcopy(doc)
        # the hinge is its two ends' fractions now, not a sweep
        d.pop("hingeSweepDeg", None)
        span = f("span")
        semi, rhw = 0.5 * span, 0.5 * f("root_width")
        # each panel's leading-edge and quarter-chord sweep
        le_in, le_out = (float(v) for v in am.pf_panel_sweeps(pf, 0.0))
        c4_in, c4_out = (float(v) for v in am.pf_panel_sweeps(pf, 0.25))
        x_le, z_le = (float(v) for v in am.pf_le_point(pf, f("motor_y") / semi))
        i_roll, i_pitch, i_yaw = (float(v) for v in (r["i_roll"], r["i_pitch"], r["i_yaw"]))
        sec = lambda v, k: float(v[k])
        tau = pf.thick / pf.chord
        d.update({
            "label": label, "mass": float(r["mass"]), "cgX": float(r["cg_station"]),
            "cgZ": float(r["cg_height"]),
            "inertia": {"xx": i_roll, "yy": i_pitch, "zz": i_yaw, "xy": 0.0, "xz": 0.0, "yz": 0.0},
            "span": span, "rootChord": sec(pf.chord, 0), "tipChord": sec(pf.chord, 3),
            "rootHalfWidth": rhw,
            "leSweepDeg": le_in,
            "quarterChordSweepDeg": c4_in,
            "thicknessRatioRoot": sec(tau, 0),
            "thicknessRatioTip": sec(tau, 3),
            "camber": {"a1Root": sec(pf.a1, 0), "a2Root": sec(pf.a2, 0),
                       "a1Tip": sec(pf.a1, 3), "a2Tip": sec(pf.a2, 3)},
            # incidence root -> break -> tip, linear in the taper fraction
            "twistRootDeg": sec(pf.inc, 0), "twistTipDeg": sec(pf.inc, 3),
            "twistExponent": 1.0, "camberBlendExponent": 1.0,
            "tipZ": sec(pf.z, 3),
            "aero": dict(d.get("aero", {}), liftCutoffSweepDeg=am.MAX_PANEL_SWEEP_DEG,
                         cd0FormFactor=am.CD0_FORM_FACTOR, cd0TcRef=am.CD0_TC_REF,
                         flapStallDeg=am.FLAP_STALL_DEG,
                         flapSaturationDeg=am.FLAP_SATURATION_DEG,
                         flapClmaxKeep=am.FLAP_CLMAX_KEEP,
                         flapPostFadeDeg=am.FLAP_POST_FADE_DEG),
            # the hinge, straight: its chord fraction at the elevon's
            # inboard and outboard ends
            "xHinge": f("x_hinge"), "xHingeOuter": f("x_hinge_out"),
            # the elevon's travel is the design's own linkage's, and Betaflight's
            # servo range maps onto all of it, as in sim.as_built
            "elevonMaxDeg": float(r["delta_geom"]),
            "servo": dict(d["servo"], degPerUs=float(r["delta_geom"]) / 450.0),
            "elevonInboardY": f("elevon_inboard_y"), "elevonOutboardY": f("elevon_outboard_y"),
            "motorY": f("motor_y"),
            # the prop disk, standoff ahead of its section's leading edge,
            # and the shaft on that edge (motorZ is aero, down)
            "motorXAft": x_le - f("motor_standoff"),
            "motorZ": -(z_le + f("motor_dz")),
            # the break section: its own chord, thickness ratio, camber,
            # incidence and leading-edge height, and the outer panel's sweeps
            # (the physics interpolates the thickness ratio, so it gets the
            # section's own; see lateral.strip_wing)
            "break": {
                "t": float((pf.f[2] - pf.f[1]) / (1.0 - pf.f[1])), "chord": sec(pf.chord, 2),
                "thicknessRatio": sec(tau, 2),
                "a1": sec(pf.a1, 2), "a2": sec(pf.a2, 2),
                "twistDeg": sec(pf.inc, 2), "z": sec(pf.z, 2),
                "leSweepOuterDeg": le_out,
                "quarterChordSweepOuterDeg": c4_out},
            # where the hardware goes, for sim.wing_cad: the optimizer's own
            # placement, the one its CG and packaging constraints used
            "layout": cad_layout(am.hardware_layout(p)),
            "propDiameter": am.PROP_DIAMETER,
        })
        # the winglets (airfoil_model.winglet_stations), as the stations the
        # sim lofts its strips through: an object of numbered ones, as the
        # C++ JSON reader has no arrays
        if pf.wl is not None:
            st = am.winglet_stations(pf)
            names = ("u", "y", "z", "le", "chord", "tc", "a1", "a2", "twistDeg")
            cols = [st[k if k != "twistDeg" else "twist_deg"] for k in names]
            d["winglet"] = {"numStrips": am.WINGLET_STRIPS, "stations": {
                str(i): {k: float(c[i]) for k, c in zip(names, cols)} for i in range(len(cols[0]))}}
        sim = am.PROPS[am.PROP].get("sim")
        if sim:
            d["propeller"] = dict(d["propeller"], **sim)
        else:
            # the as-built prop model makes ~63 g at full throttle; the
            # thrust stand measured 50 g (airfoil_model.THRUST_PER_MOTOR)
            d["thrustScale"] = SIM_THRUST_SCALE
        return d
    return make


# Until the sim's prop model is refit to the thrust stand: what scales its
# 63 g full-throttle thrust to the measured 50 g.
SIM_THRUST_SCALE = 0.79


def cad_layout(h):
    """airfoil_model.hardware_layout (model frame: m aft of the root LE, out
    from the centreline, up) as a config "layout" block (the CAD frame,
    sim.components.as_built_layout's): the right-hand servo and motor."""
    return {
        "frame": "CAD: m, x forward from the root LE, y left, z up; the right "
                 "servo and motor (y < 0), the left ones are their mirror",
        "source": "optimizer (airfoil_model.hardware_layout)",
        "battery": {"xFwd": -h["battery"]["x0"], "xAft": -h["battery"]["x1"],
                    "zFloor": h["battery"]["zFloor"], "pitchDeg": h["battery"]["pitchDeg"]},
        "fc": {"x": -h["fc"]["x"], "zFloor": h["fc"]["zFloor"], "stacked": h["fc"]["stacked"],
               "pitchDeg": h["fc"]["pitchDeg"], "plugSide": h["fc"].get("plugSide", _plug_side())},
        # stroke square to the hinge: wing_cad turns it from the hinge line
        "servo": {"x": -h["servo"]["x"], "y": -h["servo"]["y"],
                  "zFloor": h["servo"]["zFloor"], "yawDeg": None,
                  "pitchDeg": h["servo"]["pitchDeg"]},
        "motor": {"mountX": -h["motor"]["mountX"], "y": -h["motor"]["y"], "z": h["motor"]["z"]},
        "horn": h["horn"],
        **({"camera": {"faceX": -h["camera"]["faceX"],
                       "pivot": [-h["camera"]["pivot"][0], h["camera"]["pivot"][1]]}}
           if "camera" in h else {}),
        **({"vtx": {"xFwd": -h["vtx"]["x0"], "xAft": -h["vtx"]["x1"],
                    "zFloor": h["vtx"]["zFloor"], "pitchDeg": h["vtx"]["pitchDeg"],
                    "onCell": h["vtx"].get("onCell", 0.0)}}
           if "vtx" in h else {}),
        **({"gps": {"x": -h["gps"]["x"], "onFc": h["gps"]["onFc"]}} if "gps" in h else {}),
    }


def _plug_side():
    import airfoil.airfoil_model as am
    return am.FC_PLUG_SIDE


def _best_feasible(doc, key):
    """The point of a sweep with no constraint violated that is lowest in
    ``key`` ("acro" or "cruise_power_w"), or None."""
    ok = [p for p in doc["points"] if not p["violations"]
          and len(p["x"]) == len(doc["design_vars"])]
    return min(ok, key=lambda p: p[key]) if ok else None


def _pareto_designs():
    """Designs from the acro-vs-efficiency sweeps (airfoil/pareto.py), if run:
    the best feasible acro design with the current motor leads, and the best
    feasible acro and efficient designs with leads long enough for the booms
    the optimizer wants.  Feasible rather than a fixed weight: the multi-start
    search does not always find the best basin at every weight, and a point
    violating a constraint is not a design."""
    picks = (("pareto.json", "acro", "acro_wire85", "acro, 85 mm leads"),)
    out = {}
    for fname, key, name, what in picks:
        path = os.path.join(ROOT, "airfoil", fname)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            doc = json.load(f)
        pt = _best_feasible(doc, key)
        if pt is None:
            continue
        label = (f"{what}: acro {pt['acro']:.2f}, {pt['cruise_power_w']:.2f} W, "
                 f"boom {pt['geometry']['motor_standoff_mm']:.0f} mm")
        out[name] = from_design(dict(zip(doc["design_vars"], pt["x"])), label, doc.get("prop"),
                                   doc.get("winglet", False))
    # Pinned layouts (airfoil/pinned_layout.py): a given planform with
    # everything else optimized.  Flown to see what the layout does, so they
    # are included feasible or not, with what they violate on the label.
    for name, what in (("straight_roundtip", "straight, raked tips"),
                       ("pod_straight45", "pod + straight wing, 45 deg elevons"),
                       ("pod_growth", "pod + straight wing, departure-growth optimized"),
                       ("pod_thin2", "thin pod + straight wing, stall sweep clear"),
                       ("pod_fwd", "pod + straight wing, forward battery"),
                       ("pod_long_s25", "long wing, score weight 0.25"),
                       ("pod_long_noscore", "long wing, no score"),
                       ("pod_build", "long wing, as built"),
                       ("pod_lead", "short motor leads, 50 g motors, plug right"),
                       ("pod_slip", "spliced motor leads, roll in sideslip weighted"),
                       ("pod_slip65", "pod_slip on 65 mm biblades, 60 g"),
                       ("pod_sweep", "less sweep, tip anhedral, no winglets"),
                       ("pod_wl", "pod_sweep with blended winglets"),
                       ("pod_wl15", "15 mm blended winglets, shorter span"),
                       ("pod_neutral", "roll in sideslip near neutral: forward sweep, winglets"),
                       ("pod_neutral2", "pod_neutral with a pod wide enough for the FC plate"),
                       ("pod_direct", "pod_neutral2 with the servos on the hinge, no linkage"),
                       ("pod_abs", "pod_direct's family re-optimized for PolyLite ABS")):
        path = os.path.join(ROOT, "airfoil", f"{name}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            doc = json.load(f)
        pt = doc["points"][0]
        bad = ", ".join(sorted(pt["violations"])) or "feasible"
        label = (f"{what}: acro {pt['acro']:.2f}, {pt['cruise_power_w']:.2f} W ({bad})")
        out[name] = from_design(dict(zip(doc["design_vars"], pt["x"])), label, doc.get("prop"),
                                   doc.get("winglet", False), doc.get("direct_drive", False),
                                   doc.get("material"))
    return out


# Hand layouts: a planform set by hand, not optimized, with the battery
# placed for STATIC_MARGIN and everything else as given.  For flying a
# configuration to see what it does.
HAND_STATIC_MARGIN = 0.05
HAND = {
    # A Wingtra-style tailsitter: a fuselage pod (the centre strip, wide,
    # long and deep, its nose well ahead of the wing), a 3 mm inner panel
    # swept past the lift cutoff down to the wing, and a straight wing with
    # slightly tapered tips.  Reflexed camber (A2 = A1, no pitching moment),
    # no twist.
    "pod_wing": ("pod + straight wing", dict(
        span=0.34, root_width=0.045, root_chord=0.16, root_thickness=0.035,
        camber_a1=0.0, camber_a2=0.0,
        break_frac=0.003 / (0.17 - 0.0225), break_chord=0.08,
        break_thickness=0.010, break_le=0.05,
        break_camber_a1=0.04, break_camber_a2=0.04,
        tip_chord=0.07, tip_thickness=0.008, tip_le=0.055,
        tip_camber_a1=0.04, tip_camber_a2=0.04,
        break_z=0.0, tip_z=0.0, root_incidence_deg=0.0,
        break_incidence_deg=0.0, tip_incidence_deg=0.0,
        x_hinge=0.75, elevon_inboard_frac=0.16, motor_frac=0.45,
        servo_chord_frac=0.45, servo_span_frac=0.35)),
}
# ...and with Wingtra-sized elevons: 45% of the chord instead of 25%.
HAND["pod_wing_bigelevon"] = ("pod + straight wing, 45% elevons",
                              dict(HAND["pod_wing"][1], x_hinge=0.55))
# A swept flying wing with a notched centre: a short root chord on a narrow
# body, a longer break chord at a quarter of the taper (so the trailing edge
# steps forward at the centre), 35 deg leading edge throughout, elevons on
# the outer panels, motors on booms at 35% semi-span.  Battery placed by
# hand for +3% static margin, where the pitch envelope is clean.  (The
# photo's tip fins would need a fourth section.)
_T35 = float(np.tan(np.radians(35.0)))
HAND["notch_wing"] = ("notched swept wing", dict(
    span=0.30, root_width=0.030, root_chord=0.090, root_thickness=0.016,
    camber_a1=0.0, camber_a2=0.0,
    break_frac=0.25, break_chord=0.115, break_thickness=0.010,
    break_le=_T35 * 0.25 * 0.135, break_camber_a1=0.04, break_camber_a2=0.05,
    tip_chord=0.055, tip_thickness=0.006, tip_le=_T35 * 0.135,
    tip_camber_a1=0.03, tip_camber_a2=0.04,
    break_z=0.0, tip_z=0.0, root_incidence_deg=0.0, break_incidence_deg=0.0,
    tip_incidence_deg=-3.0, x_hinge=0.75, elevon_inboard_frac=0.35,
    motor_frac=0.35, servo_chord_frac=0.45, servo_span_frac=0.5,
    battery_station=0.05))
# A foam-board flying wing: every section a 5 mm flat plate (no camber, no
# twist, no dihedral), straight-tapered with a 40 deg leading edge, so it
# could be cut from one sheet.  The break sits on the straight line, so the
# two panels are one.  With no reflex it trims on up-elevon.  The sweep is
# what lets the battery reach the margin: at 30 deg, even in the nose, it
# leaves the wing at -2%.
_FLAT_T = 0.005
_FLAT_LE = float(np.tan(np.radians(40.0))) * (0.15 - 0.005)   # at the tip
HAND["flat_plate"] = ("flat-plate panels, 5 mm sheet", dict(
    span=0.30, root_width=0.010, root_chord=0.13, root_thickness=_FLAT_T,
    camber_a1=0.0, camber_a2=0.0,
    break_frac=0.5, break_chord=0.0975, break_thickness=_FLAT_T,
    break_le=0.5 * _FLAT_LE, break_camber_a1=0.0, break_camber_a2=0.0,
    tip_chord=0.065, tip_thickness=_FLAT_T, tip_le=_FLAT_LE,
    tip_camber_a1=0.0, tip_camber_a2=0.0,
    break_z=0.0, tip_z=0.0, root_incidence_deg=0.0, break_incidence_deg=0.0,
    tip_incidence_deg=0.0, x_hinge=0.75, elevon_inboard_frac=0.30,
    motor_frac=0.40, servo_chord_frac=0.45, servo_span_frac=0.35))
# ...and with the nose 30 mm longer (battery further forward): the same
# layout just on the stable side of the pitch-departure edge.
HAND["pod_wing_longnose"] = ("pod + straight wing, nose +30 mm",
                             dict(HAND["pod_wing"][1], root_chord=0.19,
                                  break_le=0.08, tip_le=0.085))


def _hand_designs():
    import jax.numpy as jnp
    import airfoil.airfoil_model as am
    out = {}
    for name, (what, design) in HAND.items():
        if "battery_station" in design:      # placed by hand
            r = am.evaluate(jnp.asarray(am.design_vector(design)))
            label = (f"{what} (hand): {float(r['mass']) * 1e3:.0f} g, "
                     f"static margin {float(r['static_margin']) * 100:+.0f}%")
            out[name] = from_design(design, label)
            continue
        def margin(bs, design=design):
            return float(am.evaluate(jnp.asarray(am.design_vector(
                dict(design, battery_station=bs))))["static_margin"]) - HAND_STATIC_MARGIN
        try:
            bs = brentq(margin, 0.0, 0.6, xtol=1e-4)
        except ValueError:       # the battery alone cannot reach the margin
            bs = min((0.0, 0.6), key=lambda b: abs(margin(b)))
        d = dict(design, battery_station=bs)
        r = am.evaluate(jnp.asarray(am.design_vector(d)))
        label = (f"{what} (hand): {float(r['mass']) * 1e3:.0f} g, "
                 f"static margin {float(r['static_margin']) * 100:+.0f}%")
        out[name] = from_design(d, label)
    return out


def variants():
    """The optimizer's designs and the hand layouts, and fins on one of them;
    the as-built wing stays as the fixed reference the selector starts on.
    Built on call, not import: the hand layouts each solve for a battery
    station, and importing this for from_design should not pay for that."""
    out = {**_pareto_designs(), **_hand_designs()}
    for n, (lab, f) in FINS.items():
        out[f"{FIN_BASE}_{n}"] = with_fins(FIN_BASE, lab, f)
    return out


# Vertical fins on a variant already written to sim/wings/, to fly what the aero3d objective says
# about them (sim/wing_jax.fin_forces: flat plates, no wing interference, no prop
# wash; not drawn).  A FIN_CHORD-long plate whose quarter chord sits FIN_CHORD/4
# behind the root trailing edge; the aspect ratio is the effective one, with
# the wing surface as its endplate.
FIN_BASE = "acro_wire85"
FIN_CHORD = 0.04          # m
FIN_ASPECT = 1.0
FINS = {                  # name: (label, [(above / below the wing, area m^2)])
    "fin_top": ("dorsal fin 16 cm2", [("top", 16e-4)]),
    "fin_ventral": ("ventral fin 16 cm2", [("bottom", 16e-4)]),
    "fin_both": ("fin above and below, 8 + 8 cm2", [("top", 8e-4), ("bottom", 8e-4)]),
}


def with_fins(base, label, fins):
    # on the base's config as written, so the comparison is against the wing
    # the selector already flies, whatever the optimizer has done since
    def make(doc):
        with open(os.path.join(OUT_DIR, f"{base}.json")) as f:
            d = json.load(f)
        x = d["cgX"] - d["rootChord"] - 0.25 * FIN_CHORD
        out = {}
        for where, area in fins:
            h = area / FIN_CHORD
            # aero z (down) about the CG of the fin's mid-height; cgZ is the
            # CG's height above the root chord plane
            z = d.get("cgZ", 0.0) + (-0.5 * h if where == "top" else 0.5 * h)
            out[where] = {"x": x, "z": z, "area": area, "aspect": FIN_ASPECT}
        d["fins"] = out
        d["label"] = f"{d['label']} + {label}"
        return d
    return make



def main(names=None):
    with open(AS_BUILT) as f:
        doc = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    from sim import wing_mesh
    for name, make in variants().items():
        if names and name not in names:
            continue
        path = os.path.join(OUT_DIR, f"{name}.json")
        d = make(doc)
        # its own simplified model (sim/wing_mesh.py), and the hinge line that
        # model and the physics share
        d["hinge"] = wing_mesh.generate(d, os.path.join(OUT_DIR, name))
        d["meshDir"] = name
        with open(path, "w") as f:
            json.dump(d, f, indent=2)
            f.write("\n")
        print(f"wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
