"""Closed-loop replays of a flight in SITL: the flashed firmware flies a wing model from a logged
state with the logged sticks, and the result is compared with the log.

    uv run python -m sim.sysid.replay make sim/logs/20261216_170709/flight.03.flight.npz OUT_DIR \\
        [--fit FIT.npz] [--windows 37:106:3] [--len 5]

writes, per window starting at t0, start_W<t0>.txt (simitl-wing replay --start: body->world rows
of the sim body, world velocity, world rate, height) and sticks_W<t0>.csv (t, roll, pitch,
throttle, yaw, AUX1 arm, AUX2 tailsitter-angle, AUX3 angle, AUX4 INDI; sticks -1..1), for an
eeprom with those aux ranges (the flight's modes: acro, INDI where the log had it).  The air
velocity at the start is the INS's ground velocity less the fitted wind (--fit) or the INS's own.

    uv run python -m sim.sysid.replay score sim/logs/.../flight.03.flight.npz RUN_DIR

compares replays (RUN_DIR/<variant>_W<t0>.npz, written by the Eros runner) with the log.

Frames: the INS world (x west, y up, z north) is the simulator's up to a heading, which a
windless sim doesn't see; the sim body is (x port, y dorsal, z nose) = SIM_FROM_AERO (aero).
"""
import argparse
import glob
import os
import re

import numpy as np

from sim.sysid import fit as fitmod

AERO_FROM_SIM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)   # v_aero = A v_sim
HOLD = 1.0           # s of the sticks file before release (boot: arm, throttle up)
RELEASE = 6.5        # simitl-wing replay --hold: the sim's release time


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def wind_at(z, fitpath):
    """World wind at every sample: the fit's knots, or the INS's estimate."""
    if fitpath is None:
        return z["ins_wind"]
    f = np.load(fitpath)
    x, t0 = f["x"], float(f["t0"])
    nk = int(f["nk"]) if "nk" in f else (len(x) - len(fitmod.NAMES)) // 3
    wk = x[len(fitmod.NAMES):len(fitmod.NAMES) + 3 * nk].reshape(-1, 3)
    pos = np.clip((z["t"] - t0) / fitmod.WIND_KNOT_S, 0, len(wk) - 1.000001)
    k = np.floor(pos).astype(int)
    fr = (pos - k)[:, None]
    return wk[k] * (1 - fr) + wk[np.minimum(k + 1, len(wk) - 1)] * fr


def make(flight, out, fitpath=None, windows=(37, 106, 3), length=5.0, height=100.0, avg=0.02,
         alpha=None):
    """alpha (deg): start with the air velocity at this angle of attack and no sideslip (its
    magnitude still the fit's airspeed) -- the fitted wind's flow angles are unreliable"""
    z = dict(np.load(flight))
    wind = wind_at(z, fitpath)
    t = z["t"]
    os.makedirs(out, exist_ok=True)
    rows_info = []
    for t0 in np.arange(*windows):
        k = np.argmin(np.abs(t - t0))
        sl = slice(max(k - int(avg * 250), 0), k + int(avg * 250) + 1)
        Ra = quat_to_R(z["q"][k])
        Rsim = Ra @ AERO_FROM_SIM
        v = (z["vel"][sl] - wind[sl]).mean(0)
        if alpha is not None:
            a = np.radians(alpha)
            v = Ra @ (np.linalg.norm(v) * np.array([np.cos(a), 0.0, np.sin(a)]))
        om = Ra @ z["gyro"][sl].mean(0)
        start = list(Rsim.ravel()) + list(v) + list(om) + [height]
        name = f"W{int(round(t0))}"
        with open(os.path.join(out, f"start_{name}.txt"), "w") as fh:
            fh.write(",".join(f"{x:.6f}" for x in start))
        # sticks: arm and spin up in acro with the log's first throttle, modes from release
        m = (t >= t0) & (t <= t0 + length)
        rc = z["rc"][m]
        thr0 = rc[0, 3] / 500 - 1
        rows = [[0, 0, 0, -1, 0, 1, -1, -1, -1], [0.5, 0, 0, -1, 0, 1, -1, -1, -1],
                [0.51, 0, 0, thr0, 0, 1, -1, -1, -1], [HOLD - 0.01, 0, 0, thr0, 0, 1, -1, -1, -1]]
        for i in np.nonzero(m)[0][::2]:
            r = z["rc"][i]
            rows.append([HOLD + t[i] - t0, r[0] / 500, r[1] / 500, r[3] / 500 - 1, r[2] / 500,
                         1, -1, -1, 1 if z["indi"][i] > 0.5 else -1])
        with open(os.path.join(out, f"sticks_{name}.csv"), "w") as fh:
            fh.write("\n".join(",".join(f"{x:.4f}" for x in r) for r in rows) + "\n")
        va = Ra.T @ v
        rows_info.append((name, np.linalg.norm(v), np.degrees(np.arctan2(va[2], va[0])),
                          np.degrees(np.arcsin(va[1] / np.linalg.norm(v)))))
    for r in rows_info:
        print(f"{r[0]:5s} V {r[1]:5.1f}  alpha {r[2]:+5.1f}  beta {r[3]:+5.1f}")


def score(flight, rundir, length=4.5, pattern="*"):
    """Per variant: pitch-rate oscillation (1.5-4.5 Hz band rms, peak frequency), elevon trim,
    rate error over the first second, departures, against the log's same windows."""
    from scipy.signal import butter, sosfiltfilt, welch
    z = dict(np.load(flight))
    files = glob.glob(os.path.join(rundir, f"{pattern}_W*.npz"))
    pat = re.compile(r"(.*)_W(\d+)\.npz$")
    V = {}
    for f in files:
        n, w = pat.match(os.path.basename(f)).groups()
        V.setdefault(n, {})[int(w)] = f
    wins = sorted({w for v in V.values() for w in v})
    T = np.arange(0, length, 0.004)
    fs = 250.0
    sos = butter(2, [1.5, 4.5], btype="band", fs=fs, output="sos")
    deg = 180 / np.pi

    def feat(g, el):
        k = T >= 0.5
        f, P = welch(g[k, 1] - g[k, 1].mean(), fs, nperseg=512, nfft=2048)
        b = (f > 0.7) & (f < 12)
        return dict(pb=np.std(sosfiltfilt(sos, g[:, 1])[k]), pk=f[b][np.argmax(P[b])],
                    el=el[k].mean(), r=np.std(g[k, 0]))
    R = {}
    for w in wins:
        g = np.stack([np.interp(T + w, z["t"], z["gyro"][:, i]) for i in range(3)], 1) * deg
        g[:, 1:] *= -1                                   # aero -> Betaflight axes (sim gyro0-2)
        el = np.interp(T + w, z["t"], z["elev_cmd"].mean(1))
        R[w] = (g, feat(g, el))
    print(f"{len(wins)} windows; log: pitch band {np.mean([R[w][1]['pb'] for w in wins]):.1f} deg/s, "
          f"peak {np.median([R[w][1]['pk'] for w in wins]):.2f} Hz, elevon {np.mean([R[w][1]['el'] for w in wins]):.1f} deg")
    out = []
    for n, v in sorted(V.items()):
        if len(v) < len(wins):
            continue
        e, F, dep = [], [], 0
        for w in wins:
            s = np.load(v[w])
            ts = s["t"] - RELEASE
            g = np.stack([np.interp(T, ts, s[f"gyro{i}"]) for i in range(3)], 1)
            Vs = np.interp(T, ts, np.sqrt(s["vx"] ** 2 + s["vy"] ** 2 + s["vz"] ** 2))
            e.append((g - R[w][0])[T < 1])
            F.append(feat(g, np.interp(T, ts, (s["elevL"] + s["elevR"]) / 2)))
            dep += int(np.abs(g[:, 1]).max() > 500 or Vs[T > 0.1].min() < 5)
        med = np.median([np.sqrt((x ** 2).mean(0)) for x in e], 0)
        lb = np.mean([abs(np.log((x["pb"] + 1) / (R[w][1]["pb"] + 1))) for x, w in zip(F, wins)])
        cc = np.corrcoef([x["pb"] for x in F], [R[w][1]["pb"] for w in wins])[0, 1]
        out.append((lb, f"{n:28s} band {np.mean([x['pb'] for x in F]):5.1f} (log-err {lb:.2f}, corr {cc:+.2f}) "
                        f"peak {np.median([x['pk'] for x in F]):.2f} Hz  elevon {np.mean([x['el'] for x in F]):5.1f}  "
                        f"1 s rate err R{med[0]:4.0f} P{med[1]:4.0f} Y{med[2]:4.0f}  departures {dep}"))
    for _, line in sorted(out):
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("make")
    a1.add_argument("flight")
    a1.add_argument("out")
    a1.add_argument("--fit")
    a1.add_argument("--windows", default="43:106:3")
    a1.add_argument("--len", type=float, default=5.0)
    a1.add_argument("--alpha", type=float, help="start at this alpha (deg) and no sideslip")
    a2 = sub.add_parser("score")
    a2.add_argument("flight")
    a2.add_argument("rundir")
    a2.add_argument("--pattern", default="*")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.flight, a.out, a.fit, tuple(float(x) for x in a.windows.split(":")), a.len, alpha=a.alpha)
    else:
        score(a.flight, a.rundir, pattern=a.pattern)
