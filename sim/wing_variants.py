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


VARIANTS = {"redesign": redesign, "sweep20": sweep(20.0), "sweep10": sweep(10.0)}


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
