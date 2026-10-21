"""The flight envelope the design is judged over, taken from a flight log.

    uv run python -m airfoil.envelope sim/logs/<flight>   [--out airfoil/envelope.json]

Bins the flight's states (airspeed, angle of attack, sideslip) and keeps each
occupied bin as one state, weighted by the time spent in it, with the mean
thrust flown there (it sets how hard the props blow the elevons).  Sideslip
is folded to |beta|: the wing is symmetric, so the two signs load it the
same.  Body rates are not kept: the objective asks what the airframe does on
its own at a state, not how it damps a manoeuvre.

The result is committed (airfoil/envelope.json) so an optimization is
reproducible without the log.
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "airfoil", "envelope.json")

V_EDGES = [0.0, 4.0, 8.0, 12.0, 18.0, 25.0, 40.0]
A_EDGES = [-180.0, -60.0, -30.0, -10.0, 0.0, 10.0, 20.0, 40.0, 60.0, 90.0, 180.0]
B_EDGES = [0.0, 10.0, 25.0, 45.0, 70.0, 90.0]
MIN_WEIGHT = 0.0015       # bins with less of the flight than this are dropped


def build(flight_dir):
    from sim import bbl2mcap
    meta, c = bbl2mcap.read_truth(os.path.join(flight_dir, "truth.bin"))
    fly = (c["held"] < 0.5) & (c["crashed"] < 0.5)
    V, a, b = c["airspeed"][fly], c["alpha"][fly], np.abs(c["beta"][fly])
    T = 0.5 * (c["thrust_r"] + c["thrust_l"])[fly]
    iv = np.clip(np.digitize(V, V_EDGES) - 1, 0, len(V_EDGES) - 2)
    ia = np.clip(np.digitize(a, A_EDGES) - 1, 0, len(A_EDGES) - 2)
    ib = np.clip(np.digitize(b, B_EDGES) - 1, 0, len(B_EDGES) - 2)
    key = (iv * len(A_EDGES) + ia) * len(B_EDGES) + ib
    states = []
    for k in np.unique(key):
        m = key == k
        w = m.mean()
        if w < MIN_WEIGHT:
            continue
        states.append({"airspeed": float(V[m].mean()), "alpha": float(a[m].mean()),
                       "beta": float(b[m].mean()), "thrust": float(max(T[m].mean(), 0.0)),
                       "weight": float(w)})
    total = sum(s["weight"] for s in states)
    for s in states:
        s["weight"] /= total
    return {"source": os.path.relpath(flight_dir, ROOT), "wing": meta.get("wing"),
            "flying_seconds": float(fly.sum() * np.median(np.diff(c["t"]))),
            "kept_fraction": float(total), "states": states}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flight", help="sim/logs/<flight> folder")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    env = build(args.flight)
    with open(args.out, "w") as f:
        json.dump(env, f, indent=1)
        f.write("\n")
    print(f"{len(env['states'])} states covering {env['kept_fraction'] * 100:.0f}% of "
          f"{env['flying_seconds']:.0f} s of flight -> {os.path.relpath(args.out, ROOT)}")


if __name__ == "__main__":
    main()
