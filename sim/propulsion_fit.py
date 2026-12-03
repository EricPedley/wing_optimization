"""Rotor dynamics and battery sag of the built wing, fitted to its hover logs,
against the theoretical chain in sim/mpc/plant.py (= TailsitterPhysics).

    uv run python sim/propulsion_fit.py [--log path.BBL]

Model (both motors on one battery bus, per 1.26 ms log frame):

    V    = Voc - Rb I,   I = sum_i d_i (d_i V - w_i/kV)/R + I_av     (solved for V)
    w_i' = a d_i(t - delay) V - b w_i - e w_i^2 - c_{window,i}

d = (DShot value - 48)/1999, w = eRPM x 100 / 6 (12 poles).  Voc is the
logged raw 50 Hz pack voltage plus Rb x the logged current, lowpassed at
2 Hz, so slow sag is measured and only the fast part is modelled.  c is
refitted per 1 s window per motor: it soaks up what drifts slowly (prop
inflow from climb and descent, I0, the static offset), so a, b, e, the delay
and Rb are fitted on the dynamics.  Output error: each window is simulated
from its measured start.

Findings (flight_20261127.BBL, 65 mm props, the three hover stretches, ~64 s):
  - rpm time constant at the 25.4k rpm hover 55-56 ms in every
    leave-one-flight-out fold; theory 85 ms.  Prop inertia x0.69
    (1.37e-7 -> 9.5e-8) reproduces both the gain and the time constant
    (rpm data cannot tell that from a larger torque constant / R).
  - pack ~120 mOhm: ~0.7 V of sag at hover, against 0.17 V from the sim's
    maxVoltageSag 0.35.  1.2 matches it.  SUPERSEDED by sim/battery_fit.py:
    fitted here from the rpm response with Voc held constant, it takes the
    discharge for sag and the ESC/wiring for the pack; the FC's own voltage
    and current give 50 + 16 mOhm, and the wings now carry that model.  Sag acts on the collective only:
    collective gain 12k rpm/duty, differential 21k (theory 26k / 28k).
  - the ESC delay is not resolvable: 0-3 ms fit the same (the eRPM signal's
    white noise, ~166 rpm, is most of the 187 rpm residual).  The sim's
    2 ms + 100 Hz lowpass is consistent with the logs, not confirmed by them.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt
from scipy.sparse import lil_matrix

REPO = Path(__file__).resolve().parent.parent
LOG = Path.home() / "code/flap_simulation-wt/_shared/flight_20261127.BBL"
WING = REPO / "sim/wings/pod_abs_65.json"
# (log part, t0, t1) where the nose is within ~10 deg of vertical; the rest is forward flight
HOVER = [(2, 8, 45), (6, 46, 61), (7, 79, 88)]
DT, PRE = 0.00126, 40
KV, R, IAV = 22550.0, 0.313, 0.47            # sim/powertrain.py
SOS = butter(2, 2.0, fs=1 / DT, output="sos")


def decode(log):
    out = Path(tempfile.mkdtemp(prefix="propfit_"))
    dst = out / "log.bbl"
    dst.write_bytes(Path(log).read_bytes())
    subprocess.run(["blackbox_decode", str(dst)], check=True, capture_output=True)
    return out


def segment(d, t0, t1):
    t = d["time (us)"].values * 1e-6
    t = t - t[0]
    k = (t > t0) & (t < t1)
    duty = np.stack([(d[f"motor[{i}]"].values[k] - 48) / 1999 for i in range(2)], 1)
    rpm = np.stack([d[f"eRPM[{i}]"].values[k] * 100 / 6 for i in range(2)], 1)
    return duty, rpm, d["vbatLatest (V)"].values[k], d["amperageLatest (A)"].values[k]


def windows(segs, W=1.0):
    out = []
    n = int(W / DT)
    for tag, (duty, rpm, vb, am) in segs:
        for a0 in range(PRE, len(rpm) - n, n):
            sl = slice(a0 - PRE, a0 + n)
            out.append((tag, duty[sl], rpm[sl], vb[sl], am[sl]))
    return out


def stack(ws):
    return [np.array([w[k] for w in ws]) for k in range(1, 5)]


def sim(g, D, Y, VB, AM, c):
    a, b, e, dly, Rb = g[0] * 1e4, g[1], g[2] * 1e-5, g[3] * 1e-3, g[4] * 1e-3
    voc = sosfiltfilt(SOS, VB + Rb * AM, axis=1)
    k = dly / DT
    i0 = int(np.floor(k))
    fr = k - i0
    n = D.shape[1] - PRE
    idx = np.arange(PRE, PRE + n)
    dd = (1 - fr) * D[:, idx - i0] + fr * D[:, idx - i0 - 1]
    w = Y[:, PRE:PRE + 3].mean(1)
    out = np.empty((D.shape[0], n, 2))
    for j in range(n):
        du, vo = dd[:, j], voc[:, PRE + j]
        V = (vo + Rb * np.sum(du * w / KV, 1) / R - Rb * IAV) / (1 + Rb * np.sum(du * du, 1) / R)
        out[:, j] = w
        w = w + DT * (a * du * V[:, None] - b * w - e * w * w - c * 1e4)
    return out


def _sparsity(nw, n, nf):
    S = lil_matrix((nw * n * 2, nf + nw * 2), dtype=int)
    S[:, :nf] = 1
    for i in range(nw):
        rows = np.arange(i * n * 2, (i + 1) * n * 2)
        for m in range(2):
            S[rows[m::2], nf + 2 * i + m] = 1
    return S


def fit_offsets(g, D, Y, VB, AM):
    nw, n = len(D), D.shape[1] - PRE
    c0 = np.concatenate([(g[0] * 1e4 * D[i, PRE:].mean(0) * VB[i].mean() - g[1] * Y[i].mean(0)
                          - g[2] * 1e-5 * (Y[i] ** 2).mean(0)) / 1e4 for i in range(nw)])
    return least_squares(lambda c: (sim(g, D, Y, VB, AM, c.reshape(nw, 2)) - Y[:, PRE:]).ravel() / 100,
                         c0, jac_sparsity=_sparsity(nw, n, 0), x_scale="jac")


def fit(ws, g0, free):
    D, Y, VB, AM = stack(ws)
    nw, n, nf = len(D), D.shape[1] - PRE, len(free)

    def full(q):
        g = np.array(g0, float)
        g[free] = q[:nf]
        return g, q[nf:].reshape(nw, 2)

    def res(q):
        g, c = full(q)
        return (sim(g, D, Y, VB, AM, c) - Y[:, PRE:]).ravel() / 100

    lo, hi = [0, -1e3, -1e3, 0, 0], [np.inf, 1e3, 1e3, 10, 500]
    c0 = fit_offsets(g0, D, Y, VB, AM).x
    sol = least_squares(res, np.r_[np.array(g0, float)[free], c0], jac_sparsity=_sparsity(nw, n, nf),
                        bounds=([lo[k] for k in free] + [-np.inf] * nw * 2, [hi[k] for k in free] + [np.inf] * nw * 2),
                        x_scale="jac", max_nfev=100)
    return full(sol.x)[0], np.sqrt(np.mean(sol.fun ** 2)) * 100, Y[:, PRE:].mean()


def modes(f, d, w0):
    """tau (ms) and dc gain (rpm per unit duty) of collective and differential duty."""
    h, hw = 1e-5, 1.0
    e = np.eye(2)
    A = np.array([(f(d, d, w0 + hw * e[j, 0], w0 + hw * e[j, 1]) - f(d, d, w0 - hw * e[j, 0], w0 - hw * e[j, 1])) / (2 * hw)
                  for j in range(2)]).T
    B = np.array([(f(d + h * e[j, 0], d + h * e[j, 1], w0, w0) - f(d - h * e[j, 0], d - h * e[j, 1], w0, w0)) / (2 * h)
                  for j in range(2)]).T
    out = {}
    for name, v in (("collective", np.array([1, 1]) / np.sqrt(2)), ("differential", np.array([1, -1]) / np.sqrt(2))):
        lam = v @ A @ v
        out[name] = (-1e3 / lam, -(v @ B @ v) / lam)
    return out


def theory(w0, wing=WING, vfull=4.2):
    """The plant's chain (8.3/kV torque constant, prop torque, vsag x mean duty^2)."""
    doc = json.load(open(wing))
    mo, pr = doc["motor"], doc["propeller"]
    kv, Rm, I0 = mo["kv"], mo["r"], mo["i0"]
    Kt, rpn = 8.3 / kv, 60 / (2 * np.pi) / pr["inertia"]
    kQ = 1.225 * doc["propDiameter"] ** 5 / (2 * np.pi) * doc["thrustScale"] * pr["cp"]["x"] / 3600
    vsag = doc["battery"]["maxVoltageSag"]

    def f(d1, d2, w1, w2):
        V = vfull - vsag * (0.5 * (d1 + d2)) ** 2
        return np.array([rpn * (Kt / Rm * (d * V - w / kv) - Kt * I0 - kQ * w * w) for d, w in ((d1, w1), (d2, w2))])

    lo, hi = 0.2, 1.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(m, m, w0, w0)[0] < 0 else (lo, m)
    return m, modes(f, m, w0)


def fitted(g, w0, d0, voc=4.05):
    a, b, e, Rb = g[0] * 1e4, g[1], g[2] * 1e-5, g[4] * 1e-3

    def f(d1, d2, w1, w2):
        V = (voc + Rb * (d1 * w1 + d2 * w2) / (KV * R) - Rb * IAV) / (1 + Rb * (d1 * d1 + d2 * d2) / R)
        return np.array([a * d * V - b * w - e * w * w for d, w in ((d1, w1), (d2, w2))])

    return modes(f, d0, w0)


def show(label, m):
    for k, (tau, gain) in m.items():
        print(f"  {label:28s} {k:12s} tau {tau:5.1f} ms  gain {gain:6.0f} rpm/duty")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--profile", action="store_true", help="also refit with the delay fixed at 0..5 ms")
    a = ap.parse_args()
    tmp = decode(a.log)
    segs = []
    for part, t0, t1 in HOVER:
        d = pd.read_csv(tmp / f"log.{part:02d}.csv", skipinitialspace=True)
        d.columns = [c.strip() for c in d.columns]
        segs.append(((part, t0, t1), segment(d, t0, t1)))
    ws = windows(segs)
    D, Y, VB, AM = stack(ws)
    print(f"hover: {len(ws)} windows, duty {D.mean():.3f}, pack {VB.mean():.2f} V, {Y.mean():.0f} rpm, {AM.mean():.2f} A; "
          f"eRPM white noise ~{np.diff(Y[:, PRE:], axis=1).std() / np.sqrt(2):.0f} rpm")
    g, rms, w0 = fit(ws, [9.0, 10.0, 1.0, 1.0, 30.0], [0, 1, 2, 3, 4])
    print(f"fit: a {g[0] * 1e4:.0f}  b {g[1]:.2f}  e {g[2] * 1e-5:.2e}  delay {g[3]:.2f} ms  Rb {g[4]:.0f} mOhm  rms {rms:.0f} rpm")
    for tag, _ in segs:
        tr = [w for w in ws if w[0] != tag]
        te = [w for w in ws if w[0] == tag]
        h, _, wb = fit(tr, g, [0, 1, 2, 3, 4])
        s = fit_offsets(h, *stack(te))
        tau = 1e3 / (h[1] + 2 * h[2] * 1e-5 * wb)
        print(f"  hold out part {tag[0]}: tau {tau:.1f} ms  Rb {h[4]:.0f} mOhm  delay {h[3]:.2f} ms  "
              f"test rms {np.sqrt(np.mean(s.fun ** 2)) * 100:.0f} rpm")
    if a.profile:
        for dly in (0.0, 1.0, 2.0, 3.6, 5.0):
            gg = g.copy()
            gg[3] = dly
            _, r, _ = fit(ws, gg, [0, 1, 2, 4])
            print(f"  delay fixed {dly:.1f} ms: rms {r:.1f} rpm")
    print(f"reduced order at {w0:.0f} rpm:")
    show("logs", fitted(g, w0, D.mean()))
    d0, m = theory(w0)
    show(f"{WING.name} (trim duty {d0:.2f})", m)


if __name__ == "__main__":
    main()
