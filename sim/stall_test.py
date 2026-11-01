"""Does a wing depart from a hard pull?  Flown in SimITL through Betaflight.

    uv run --with websocket-client python -m sim.stall_test sim/wings/pod_growth.json \\
        [--eeprom sim/wings/pod_growth.bin] [--keep 0 0.2 0.4 0.6]

From 18 m/s, each pull is held for HOLD_S (through the stall and on round a
loop), alone and with a short roll stick KICK_AFTER_S into it.  The sim is
symmetric, so a pull alone only departs from rounding noise; the kick is the
asymmetry a gust would bring.  --keep repeats the flights at other values of
the flap lift kept through the stall (airfoil_model.FLAP_CLMAX_KEEP), the
assumption in the model that a departure depends on most.

A line is a departure when a roll or yaw rate passes DEPART_DEG_S.  Roll and
yaw are the rates to read: the pull itself commands only pitch.
"""

import argparse
import json
import os
import tempfile

import numpy as np

from sim import wing_tune as wt

PULLS = (0.7, 1.0)        # pitch stick
HOLD_S = 1.5
START_S = 0.8             # stick time the pull starts
KICK_AFTER_S = 0.15
KICK_S = 0.1
KICK = 0.15               # roll stick
THROTTLE = -0.5
SPEED = 18.0              # m/s
DEPART_DEG_S = 300.0


def sticks(pull, kick):
    """Replay rows (t, roll, pitch, throttle, yaw); replay interpolates
    between rows, so each change is a pair a millisecond apart."""
    t1 = START_S + KICK_AFTER_S
    end = START_S + HOLD_S
    rows = [[0.0, 0, 0, -1, 0], [0.5, 0, 0, -1, 0], [0.51, 0, 0, THROTTLE, 0],
            [START_S - 0.001, 0, 0, THROTTLE, 0], [START_S, 0, pull, THROTTLE, 0]]
    if kick:
        rows += [[t1 - 0.001, 0, pull, THROTTLE, 0], [t1, kick, pull, THROTTLE, 0],
                 [t1 + KICK_S - 0.001, kick, pull, THROTTLE, 0], [t1 + KICK_S, 0, pull, THROTTLE, 0]]
    return rows + [[end, 0, pull, THROTTLE, 0], [end + 0.001, 0, 0, THROTTLE, 0],
                   [end + 0.7, 0, 0, THROTTLE, 0]]


def fly(wing, eeprom, pull, kick):
    d = wt.replay(wing, eeprom, sticks(pull, kick), vel=SPEED)
    m = (d["ts"] > START_S) & (d["ts"] < START_S + HOLD_S)
    fast = np.flatnonzero(m & ((np.abs(d["gyro0"]) > DEPART_DEG_S) | (np.abs(d["gyro2"]) > DEPART_DEG_S)))
    return {"roll": float(np.abs(d["gyro0"][m]).max()), "yaw": float(np.abs(d["gyro2"][m]).max()),
            "split": float(np.abs(d["m0"][m] - d["m1"][m]).max()),
            "elevon": float(max(np.abs(d["elevL"][m]).max(), np.abs(d["elevR"][m]).max())),
            "depart_s": float(d["ts"][fast[0]] - START_S) if len(fast) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wing")
    ap.add_argument("--eeprom", default=None, help="default: the .bin next to the wing")
    ap.add_argument("--keep", type=float, nargs="*", default=[],
                    help="flap lift kept through stall, default the config's")
    args = ap.parse_args()
    eeprom = args.eeprom or os.path.splitext(args.wing)[0] + ".bin"
    with open(args.wing) as f:
        doc = json.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        for keep in args.keep or [None]:
            path = args.wing
            if keep is not None:
                doc["aero"]["flapClmaxKeep"] = keep
                path = os.path.join(tmp, "wing.json")
                with open(path, "w") as f:
                    json.dump(doc, f)
            print("config's flap keep" if keep is None else f"flap keep {keep:g}", flush=True)
            for pull in PULLS:
                for kick in (0.0, KICK):
                    r = fly(path, eeprom, pull, kick)
                    end = f"DEPARTS at {r['depart_s']:.2f} s" if r["depart_s"] is not None else "held"
                    print(f"  pull {pull:.1f}{' + roll kick' if kick else '':12s} roll {r['roll']:4.0f}, "
                          f"yaw {r['yaw']:4.0f} deg/s, motor split {r['split']:.2f}, "
                          f"elevon {r['elevon']:.0f} deg: {end}", flush=True)


if __name__ == "__main__":
    main()
