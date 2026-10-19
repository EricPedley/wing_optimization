"""Design variants of the built wing, for the front end's wing selector (M).

Each variant is sim/as_built.json with a few design changes applied, written
to sim/wings/<name>.json with a "label" for the HUD.  They share the built
airframe's CAD, mass and CG, so they isolate what the changed parameters do;
the renderer still draws the built wing (twist and elevon chord are not
visible).

    uv run python -m sim.wing_variants

"redesign" is the set of levers the lateral-constrained optimizer reached
(airfoil/lateral.py; commit 88ade48): geometric washout at its -10 deg
bound, elevons at the 40%-chord bound, and a tip 0.02 more cambered in A1
than the root.  The optimizer's own planform is not flown here: it is
infeasible on thrust-to-weight with the current mass model and has no CAD.
"""

import copy
import json
import os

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


VARIANTS = {"redesign": redesign}


def main():
    with open(AS_BUILT) as f:
        doc = json.load(f)
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, make in VARIANTS.items():
        path = os.path.join(OUT_DIR, f"{name}.json")
        with open(path, "w") as f:
            json.dump(make(doc), f, indent=2)
            f.write("\n")
        print(f"wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
