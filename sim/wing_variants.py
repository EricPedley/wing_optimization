"""Design variants of the built wing, for the front end's wing selector (M).

Each variant is sim/as_built.json with a few design changes applied, written
to sim/wings/<name>.json with a "label" for the HUD, plus a simplified 3D
model generated from its own parameters (sim/wing_mesh.py, in
sim/wings/<name>/), so each looks like what it flies.  They share the built
airframe's mass and inertia (and its CG, except where a variant moves it),
so they isolate what the changed parameters do.

    uv run python -m sim.wing_variants

"sweep20" / "sweep10" are the built airframe at less leading-edge sweep
(41 deg as built), CG moved forward to keep 5% static margin.  In the snap
replay they cut the roll from sideslip to ~45% / ~10% of the built wing's;
at 10 deg the yaw stiffness from sweep is gone too, so it slides sideways
instead of rolling.

"redesign" is the set of levers the lateral-constrained optimizer reached
(airfoil/lateral.py; commit 88ade48): geometric washout at its -10 deg
bound, elevons at the 40%-chord bound, and a tip 0.02 more cambered in A1
than the root.  The optimizer's own planform is not flown here: it is
infeasible on thrust-to-weight with the current mass model and has no CAD.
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
    from sim import wing_model as wm

    def slope(cg):
        p = wm.Params(dict(d, cgX=cg))
        s = wm.build_strips(p)

        def my(a):
            v = 12.0 * np.array([np.cos(np.radians(a)), 0.0, np.sin(np.radians(a))])
            return wm.forces_moments(p, s, v, np.zeros(3), 0.0, 0.0, (0.0, 0.0))[1][1]
        return my(4.0) - my(0.0)
    return brentq(slope, 0.0, 0.3)


def sweep(le_deg, static_margin=0.05):
    """The built airframe at a different leading-edge sweep.  The motors ride
    the leading edge, the hinge line keeps its sweep relative to it, and the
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
        d["hingeSweepDeg"] = float(np.degrees(np.arctan(
            np.tan(np.radians(d["hingeSweepDeg"])) - t_old + t_new)))
        d["motorXAft"] -= (t_old - t_new) * max(d["motorY"] - rhw, 0.0)
        d["cgX"] = neutral_point(d) - static_margin * _mac(d)
        d["label"] = (f"{le_deg:.0f} deg sweep (CG {d['cgX'] * 1e3:.0f} mm, "
                      f"{static_margin * 100:.0f}% margin)")
        return d
    return make


def from_design(design, label):
    """A wing straight out of the optimizer (``design``: design variable name
    -> value, airfoil_model.DESIGN_VARS or an older list): geometry, mass, CG
    and inertia from the optimizer's own model, motors on the leading edge at
    their standoff, the hinge line from the planform.  Everything the design
    does not set (aero constants, motor/prop/battery models, servo mapping)
    stays as built."""
    def make(doc):
        import jax.numpy as jnp
        import airfoil.airfoil_model as am
        x = np.asarray(am.BASELINE, float).copy()
        for k, v in design.items():
            if k in am.DESIGN_VARS:
                x[am.DESIGN_VARS.index(k)] = v
        has_break = "break_frac" in design
        p = jnp.asarray(x)
        g, r = am.unpack(p), am.evaluate(p)
        pf = am.planform_of(g)
        f = lambda k: float(g[k])
        d = copy.deepcopy(doc)
        span, cr, ct, le = f("span"), f("root_chord"), f("tip_chord"), f("le_sweep_deg")
        semi, rhw = 0.5 * span, 0.5 * am.ROOT_SECTION_WIDTH
        # each panel's quarter-chord and hinge-line sweep
        c4_in, c4_out = (float(v) for v in am.pf_panel_sweeps(pf, 0.25))
        h_in, h_out = (float(v) for v in am.pf_panel_sweeps(pf, f("x_hinge")))
        i_roll, i_pitch, i_yaw = (float(v) for v in (r["i_roll"], r["i_pitch"], r["i_yaw"]))
        d.update({
            "label": label, "mass": float(r["mass"]), "cgX": float(r["cg_station"]),
            "inertia": {"xx": i_roll, "yy": i_pitch, "zz": i_yaw, "xy": 0.0, "xz": 0.0, "yz": 0.0},
            "span": span, "rootChord": cr, "tipChord": ct, "rootHalfWidth": rhw,
            "leSweepDeg": le,
            "quarterChordSweepDeg": c4_in,
            "hingeSweepDeg": h_in,
            "thicknessRatioRoot": f("root_thickness") / cr,
            "thicknessRatioTip": f("tip_thickness") / ct,
            "camber": {"a1Root": f("camber_a1"), "a2Root": f("camber_a2"),
                       "a1Tip": f("tip_camber_a1"), "a2Tip": f("tip_camber_a2")},
            "twistTipDeg": f("twist_tip_deg"), "twistExponent": f("twist_exponent"),
            # older designs blended camber root->tip by t^n; the optimizer now
            # shapes it with the break section instead
            "camberBlendExponent": float(design.get("camber_blend_exponent", 1.0)),
            "xHinge": f("x_hinge"),
            "elevonInboardY": f("elevon_inboard_y"), "elevonOutboardY": f("elevon_outboard_y"),
            "motorY": f("motor_y"),
            "motorXAft": float(am.leading_edge_x(span, f("motor_y") / semi, le, pf=pf)) - f("motor_standoff"),
            "motorZ": 0.0,
        })
        d.pop("break", None)
        if has_break:
            # the physics interpolates the thickness ratio linearly, so give
            # it the break section's own (see lateral.strip_wing)
            d["break"] = {
                "t": f("break_frac"), "chord": float(pf.chord[2]),
                "thicknessRatio": float(pf.thick[2] / pf.chord[2]),
                "a1": float(pf.a1[2]), "a2": float(pf.a2[2]),
                "leSweepOuterDeg": le + f("outer_sweep_delta_deg"),
                "quarterChordSweepOuterDeg": c4_out, "hingeSweepOuterDeg": h_out}
        return d
    return make


def _pareto_designs():
    """Designs from the acro-vs-efficiency sweeps (airfoil/pareto.py), if run:
    the best acro design with the current motor leads, and the acro and
    efficient ends with leads long enough for the booms the optimizer wants."""
    picks = (("pareto.json", 0.0, "acro_wire85", "acro, 85 mm leads"),
             ("pareto_free_wire.json", 1.0, "acro_longleads", "acro, long leads"),
             ("pareto_free_wire.json", 4.0, "efficient_longleads", "efficient, long leads"),
             # the three-section planform: tapers fast to a narrow outer panel
             ("pareto_break.json", 0.0, "break_wire85", "break, 85 mm leads"))
    out = {}
    for fname, w, name, what in picks:
        path = os.path.join(ROOT, "airfoil", fname)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            doc = json.load(f)
        pts = doc["points"]
        names = doc["design_vars"]
        pt = next((p for p in pts if p["efficiency_weight"] == w), None)
        if pt is None:
            continue
        label = (f"{what}: acro {pt['acro']:.2f}, {pt['cruise_power_w']:.2f} W, "
                 f"boom {pt['geometry']['motor_standoff_mm']:.0f} mm")
        out[name] = from_design(dict(zip(names, pt["x"])), label)
    return out


VARIANTS = {"redesign": redesign, "sweep20": sweep(20.0), "sweep10": sweep(10.0),
            **_pareto_designs()}


def main():
    with open(AS_BUILT) as f:
        doc = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    from sim import wing_mesh
    for name, make in VARIANTS.items():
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
    main()
