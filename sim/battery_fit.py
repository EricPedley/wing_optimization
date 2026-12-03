"""The pack's open-circuit curve and resistance, fitted to the flight logs, as
the wing configs' "battery" block (SimITL's tailsitter and sim/mpc/plant.py).

    uv run python sim/battery_fit.py [--logs '~/Documents/BTFL_BLACKBOX_*.BBL'] [--write sim/wings/x.json ...]

Model, per cell:

    loaded V = OCV(mAh drawn from full) - R0 I - Vp,   dVp/dt = (R1 I - Vp) / tau

V is the FC's pack voltage (vbatLatest, the raw 50 Hz sample) and I its
current sensor (amperageLatest), both in 0.2 s medians; mAh drawn integrates
I.  OCV is piecewise linear in mAh drawn, decreasing and smooth; each
flight's starting charge is fitted (packs were swapped and topped up between
flights).  Only flights whose current sensor reads: some logs have it at zero
throughout.

Findings (the six 2026-11-26..28 logs, 25 flights with current, ~17 min):
  - the current sensor reads low: against the motor model's draw (logged
    duty, rpm and voltage through the wing's kV and R) true = 1.28 x logged
    - 0.60 A, the ratio rising 1.05 -> 1.23 with duty (gain and offset, not
    a gain alone).  Corrected, the packs reach their knee at ~430-475 mAh,
    which their 480 mAh rating says they should; raw, at ~330 mAh.  (The
    FC's ibata_scale / ibata_offset want recalibrating against a meter.)
  - corrected: R0 42 mOhm + R1 15 mOhm, tau 3.1 s, loaded voltage to 34 mV
    rms (raw current: 50 + 16 mOhm, 30 mV).  ~0.45 V of sag at hover, not
    the ~1 V of sim/propulsion_fit's 120 mOhm (fitted to the rpm response,
    it cannot tell the pack from the ESC and wiring, and it held the
    open-circuit voltage constant, so it took the discharge for sag).
    Hover in the plant then needs duty 0.79 at 3.34 V loaded; the logs show
    0.76 at 3.32 V.
  - OCV 4.25 V full (the packs are charged to ~4.3), 3.63 V at 400 mAh drawn,
    then the knee.
  - two packs were flown, unlabelled: per-flight R0 spreads 40-61 mOhm (raw
    current), about twice what the halves of each flight disagree by, but
    the spread follows the day and drops through each flight (warming), so
    it is not cleanly two packs; +-6 mOhm is +-0.04 V at hover, under the
    fit's error.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

BIN = 0.2
KNOTS = np.array([0, 50, 100, 150, 200, 250, 300, 350, 400, 425, 450, 475, 500.0])   # mAh drawn
WING = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wings", "pod_abs_65.json")


def load(pattern, wing=WING):
    """Flights with a reading current sensor: [{tag, t, V, I, Im, d}] in BIN
    medians, Im the motor model's draw (the wing's kV and R, both windings
    through their duty, plus the avionics) at the logged duty, rpm and V."""
    doc = json.load(open(wing))
    kv, R, i_av = doc["motor"]["kv"], doc["motor"]["r"], doc.get("avionicsCurrent", 0.0)
    cols = ("time (us)", "vbatLatest (V)", "amperageLatest (A)", "motor[0]", "motor[1]", "eRPM[0]", "eRPM[1]")
    parts = []
    for f in sorted(glob.glob(os.path.expanduser(pattern))):
        d = tempfile.mkdtemp(prefix="batfit_")
        dst = os.path.join(d, "log.bbl")
        shutil.copy(f, dst)
        subprocess.run(["blackbox_decode", dst], check=True, capture_output=True)
        for c in sorted(glob.glob(os.path.join(d, "log.*.csv"))):
            x = pd.read_csv(c, skipinitialspace=True,
                            usecols=lambda k: k.strip() in cols)
            x.columns = [k.strip() for k in x.columns]
            if "amperageLatest (A)" not in x:
                continue
            t = (x["time (us)"].values - x["time (us)"].values[0]) * 1e-6
            if t[-1] < 5.0 or (x["amperageLatest (A)"] > 0.05).mean() < 0.9:
                continue
            V = x["vbatLatest (V)"].values
            dd = [((x[f"motor[{i}]"].values - 48) / 1999).clip(0, 1) for i in range(2)]
            im = sum(dd[i] * np.maximum(dd[i] * V - x[f"eRPM[{i}]"].values * 100 / 6 / kv, 0) / R
                     for i in range(2)) + i_av
            g = pd.DataFrame({"b": np.floor(t / BIN).astype(int), "V": V, "I": x["amperageLatest (A)"].values,
                              "Im": im, "d": 0.5 * (dd[0] + dd[1])}).groupby("b").median()
            parts.append(dict(tag=f"{os.path.basename(f)[20:35]}/{os.path.basename(c)[4:6]}",
                              t=g.index.values * BIN, V=g["V"].values, I=g["I"].values,
                              Im=g["Im"].values, d=g["d"].values))
        shutil.rmtree(d, ignore_errors=True)
    return parts


def current_correction(parts):
    """The current sensor as gain and offset: true = gain x logged + offset,
    regressing the motor model's draw on the logged current where the motors
    are working (duty > 0.3, > 1.5 A)."""
    Il = np.concatenate([p["I"] for p in parts]); Im = np.concatenate([p["Im"] for p in parts])
    d = np.concatenate([p["d"] for p in parts])
    k = (d > 0.3) & (Il > 1.5)
    gain, offset = np.polyfit(Il[k], Im[k], 1)
    return float(gain), float(offset)


def simulate(ocv, r0, r1, tau, q0, part):
    I, t = part["I"], part["t"]
    q = q0 + np.concatenate([[0.0], np.cumsum(0.5 * (I[1:] + I[:-1]) * np.diff(t))]) / 3.6
    a = np.exp(-BIN / max(tau, 1e-3))
    vp = np.zeros_like(I)
    for k in range(1, len(I)):
        vp[k] = a * vp[k - 1] + (1 - a) * r1 * I[k]
    return np.interp(q, KNOTS, ocv) - r0 * I - vp, q


def fit(parts):
    K, n = len(KNOTS), len(parts)
    p0 = np.concatenate([np.linspace(4.3, 3.3, K), [0.10, 0.05, 10.0],
                         [max(0.0, (4.3 - np.median(p["V"][:10])) * 400) for p in parts]])
    lo = np.concatenate([np.full(K, 1.5), [0.0, 0.0, 0.5], np.zeros(n)])
    hi = np.concatenate([np.full(K, 4.5), [0.5, 0.5, 120.0], np.full(n, KNOTS[-1])])

    def res(p):
        r = []
        for i, pp in enumerate(parts):
            v, q = simulate(p[:K], *p[K:K + 3], p[K + 3 + i], pp)
            r.append(v - pp["V"])          # (past the last knot the curve holds its last value)
        r.append(10.0 * np.maximum(0.0, np.diff(p[:K])))      # decreasing
        r.append(0.3 * np.diff(p[:K], 2))                     # smooth
        return np.concatenate(r)
    p = least_squares(res, np.clip(p0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=400).x
    rms = [np.sqrt(np.mean((simulate(p[:K], *p[K:K + 3], p[K + 3 + i], pp)[0] - pp["V"]) ** 2))
           for i, pp in enumerate(parts)]
    return p[:K], p[K], p[K + 1], p[K + 2], float(np.sqrt(np.mean(np.square(rms))))


def battery_block(ocv, r0, r1, tau):
    """The wing json's battery block (one cell; SimITL scales by cellCount)."""
    return {"cellCount": 1, "capacity": float(KNOTS[-1]), "capacityCharged": float(KNOTS[-1]),
            "internalResistance": round(float(r0), 4), "polarizationResistance": round(float(r1), 4),
            "polarizationTau": round(float(tau), 2),
            "ocv": {str(i): {"mAh": float(q), "v": round(float(v), 3)} for i, (q, v) in enumerate(zip(KNOTS, ocv))},
            # unused while internalResistance is set (SimITL's older model)
            "maxVoltageSag": 0.35}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", default="~/Documents/BTFL_BLACKBOX_*.BBL")
    ap.add_argument("--write", nargs="*", default=[], help="wing jsons to give the fitted battery block")
    ap.add_argument("--raw-current", action="store_true", help="the current sensor as logged, uncorrected")
    a = ap.parse_args()
    parts = load(a.logs)
    print(f"{len(parts)} flights with current")
    if not a.raw_current:
        gain, offset = current_correction(parts)
        print(f"current sensor: true = {gain:.3f} x logged {offset:+.2f} A (motor model vs log)")
        for p in parts:
            p["I"] = np.maximum(gain * p["I"] + offset, 0.0)
    ocv, r0, r1, tau, rms = fit(parts)
    print(f"R0 {r0*1e3:.1f} mOhm  R1 {r1*1e3:.1f} mOhm  tau {tau:.2f} s  loaded-voltage rms {rms*1e3:.0f} mV")
    print("OCV (mAh drawn: V):", " ".join(f"{q:.0f}:{v:.3f}" for q, v in zip(KNOTS, ocv)))
    blk = battery_block(ocv, r0, r1, tau)
    for w in a.write:
        text = open(w).read()
        doc = json.loads(text)
        doc["battery"] = blk
        lines = text.splitlines()
        indent = len(lines[1]) - len(lines[1].lstrip()) if len(lines) > 1 else 1   # keep the file's
        with open(w, "w") as f:
            json.dump(doc, f, indent=indent or 1)
        print("wrote the battery block into", w)


if __name__ == "__main__":
    main()
