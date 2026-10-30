"""The states a flight departed from, taken from its log: what the design is
asked to hold on top of the envelope.

    uv run python -m airfoil.departures sim/logs/<flight>   [--out airfoil/departures.json]

A departure is a body rate past RATE_DEG_S with the elevons pinned (within
5% of their travel): the controls were already giving everything and the
airframe kept going.  Each one's entry -- the ENTRY_S before it, sampled
every STEP_S -- is kept as states (airspeed, angle of attack, sideslip, the
thrust flown there), because that is where it could still have been caught.

The envelope (airfoil/envelope.py) weights states by the time spent in them,
and the objective caps each state's ratio, so a departure is a few
milliseconds that count no more than a hard-but-held state.  These are
scored separately and uncapped (aero3d.departure_term).

The result is committed (airfoil/departures.json) so an optimization is
reproducible without the log.
"""

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "airfoil", "departures.json")

RATE_DEG_S = 600.0        # a body rate the pilot did not ask for
PINNED = 0.95             # elevons within this fraction of their travel
ENTRY_S = 0.5             # how far before the departure its entry runs
STEP_S = 0.1              # sampling of the entry
GAP_S = 0.5               # rates apart by more than this are separate departures


def build(flight_dir, elevon_max_deg):
    from sim import bbl2mcap
    meta, c = bbl2mcap.read_truth(os.path.join(flight_dir, "truth.bin"))
    t = c["t"]
    fly = (c["held"] < 0.5) & (c["crashed"] < 0.5)
    om = np.degrees(np.stack([c["omega_x"], c["omega_y"], c["omega_z"]], 1))
    el = np.max(np.abs(np.stack([c["elevon_l"], c["elevon_r"]], 1)), 1)
    hit = np.flatnonzero(fly & (np.max(np.abs(om), 1) > RATE_DEG_S) & (el > PINNED * elevon_max_deg))
    starts = [i for k, i in enumerate(hit) if k == 0 or t[i] - t[hit[k - 1]] > GAP_S]
    states = []
    for i in starts:
        for tt in np.arange(t[i] - ENTRY_S, t[i] + 1e-9, STEP_S):
            j = int(np.argmin(np.abs(t - tt)))
            states.append({
                "airspeed": float(c["airspeed"][j]), "alpha": float(c["alpha"][j]),
                "beta": float(c["beta"][j]),
                "thrust": float(0.5 * (c["thrust_r"][j] + c["thrust_l"][j])),
                "t": float(t[j]), "departure_t": float(t[i]),
            })
    return {"source": os.path.relpath(flight_dir, ROOT), "wing": meta.get("wing", ""),
            "departures": len(starts), "rate_deg_s": RATE_DEG_S, "entry_s": ENTRY_S,
            "states": states}


def load(path=OUT):
    """The departure-entry states as arrays (aero3d.load_envelope's form),
    equally weighted."""
    with open(path) as f:
        S = json.load(f)["states"]
    col = lambda k: np.asarray([s[k] for s in S], dtype=np.float64)
    out = {k: col(k) for k in ("airspeed", "alpha", "beta", "thrust")}
    out["weight"] = np.full(len(S), 1.0 / len(S))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("flight")
    ap.add_argument("--wing", default=None,
                    help="the wing config flown (for its elevon travel); default: the log's")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    from sim import bbl2mcap
    meta, _ = bbl2mcap.read_truth(os.path.join(args.flight, "truth.bin"))
    wing = args.wing
    if wing is None:                  # find the config by the label the log recorded
        import glob
        for f in [os.path.join(ROOT, "sim", "as_built.json")] + glob.glob(os.path.join(ROOT, "sim", "wings", "*.json")):
            with open(f) as fh:
                d = json.load(fh)
            if d.get("label", "") == meta.get("wing") or (meta.get("wing") == "" and f.endswith("as_built.json")):
                wing = f
                break
    with open(wing) as f:
        emax = json.load(f)["elevonMaxDeg"]
    out = build(args.flight, emax)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{out['departures']} departures, {len(out['states'])} entry states from {out['source']} -> {args.out}")


if __name__ == "__main__":
    main()
