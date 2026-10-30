"""Optimize everything but a pinned planform: the best version of a given
layout, to fly rather than to rank.

    uv run python -m airfoil.pinned_layout straight_roundtip --out airfoil/straight_roundtip.json

Each layout fixes the planform variables (degenerate boxes in
optimize.BOUNDS, which the optimizer already supports -- see
servo_travel_mm) and leaves camber, twist, hinge, battery, servo and motor
placement to airfoil.optimize_fast.
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A straight, unswept wing with raked, rounded tips (the hand-built wing in
# the user's photo): constant chord to 82% of the taper, then a short tip
# panel raked back past the lift cutoff, so it is drag and mass, not wing.
LAYOUTS = {
    "straight_roundtip": dict(
        span=0.40, root_chord=0.12, root_thickness=0.014,
        break_frac=0.82, break_chord=0.12, break_thickness=0.012, break_le=0.0,
        tip_chord=0.04, tip_thickness=0.004, tip_le=0.065,
        break_z=0.0, tip_z=0.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", choices=sorted(LAYOUTS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--free-wire", action="store_true")
    ap.add_argument("--env", default=os.path.join(ROOT, "airfoil", "envelope_q32.json"))
    args = ap.parse_args()
    import airfoil.airfoil_model as am
    import airfoil.optimize as ao
    from airfoil import aero3d, optimize_fast as of, pareto
    if args.free_wire:
        am.MAX_MOTOR_WIRE = 1.0
    pin = LAYOUTS[args.layout]
    for k, v in pin.items():
        ao.BOUNDS[k] = (v, v)
    base = dict(zip(am.DESIGN_VARS, np.asarray(am.BASELINE, float)), **pin)
    warm = [np.clip(am.design_vector(base), *(np.asarray(b) for b in ao._bounds_arrays()))]
    x, cost, el = of.solve(32, 0, ao.ADAM_STEPS, aero3d.load_envelope(args.env), warm)
    pt = {"layout": args.layout, "cost": float(cost), "seconds": el,
          "x": [float(v) for v in x], **pareto.describe(x)}
    print(f"{args.layout}: acro {pt['acro']:.3f} cruise {pt['cruise_power_w']:.3f} W "
          f"L/D {pt['l_over_d']:.1f}  violations {pt['violations']}")
    with open(args.out, "w") as f:
        json.dump({"design_vars": list(am.DESIGN_VARS), "points": [pt]}, f, indent=1)


if __name__ == "__main__":
    main()
