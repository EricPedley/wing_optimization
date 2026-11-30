"""Blackbox analysis for the pod_abs tailsitter (Betaflight 2025.12 wing build, INDI fork).

    uv run --with scipy python -m sim.bbl_analysis LOG.BBL [--log N] [--window 10]

prints, per flight in the log: duration and battery, when INDI was flying / tripped, a per-window
table (throttle, replayed airspeed estimate, INDI share, 1.3-3.5 Hz rate-error rms per axis, peak
|gyro|) and the control effectiveness G per axis fitted from the flight.

Library use (DataFrame from a decoded CSV; time column `t` in s):

    df = load(decode("LOG.BBL")[1])          # decoded flight 2
    indi_segments(df)                         # [(state, t0, t1)] 1 = INDI flying, 2 = tripped, 3 = waiting
    fit_effectiveness(df, "pitch")            # {"G": deg/s^2 per pidsum unit, "r2", "delay_ms", ...}
    band_rms(df, "pitch")                     # rms of (gyro - setpoint) in 1.3-3.5 Hz (the old 2 Hz mode)
    speed_estimate(df)                        # Betaflight's BASIC speed-TPA estimate, replayed offline
    indi_windup(df, "pitch", G=8)             # replay of the INDI law on logged gyro (held-wing check)

Conventions measured on this airframe (2026-11-28):
- elevons on servo[2]/servo[3]; pitch = (s3 - s2)/2, roll = 1500 - (s3 + s2)/2 in us, and one pidsum
  unit moves them 0.7 us (`SERVO_US_PER_UNIT`). Yaw is the motor difference (motor[1] - motor[0])/2,
  1.89 motor units per yaw pidsum unit (`MOTOR_PER_YAW_UNIT`).
- G fitted this way: pitch 6-9, roll 6-11 (roll ~17 above ~12 m/s), yaw ~11-17 (per pidsum unit).
- Fits on closed-loop data are biased by the feedback; the rate-damping regressor and high-pass help
  but a sustained limit cycle (e.g. INDI's 22.5 Hz) makes u->alpha fits meaningless.
"""
import argparse
import glob
import os
import subprocess

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, lfilter, welch

DECODER = os.environ.get("BLACKBOX_DECODE", os.path.expanduser("~/code/blackbox-tools/obj/blackbox_decode"))
G0 = 9.80665
AXES = {"roll": 0, "pitch": 1, "yaw": 2}
SERVO_US_PER_UNIT = 0.7
MOTOR_PER_YAW_UNIT = 1.89
DSHOT_MIN, DSHOT_MAX = 158, 2047          # logged motor[] range (bidir DShot)
ACC_1G = 2048                             # accSmooth counts per g
INDI_STATE = {0: "off", 1: "INDI", 2: "tripped", 3: "waiting"}


# --- loading -------------------------------------------------------------------------

def decode(bbl, outdir=None):
    """Decode every flight in a .BBL into CSVs next to a copy of it; return the CSV paths
    (index 0 = flight 1). Re-uses CSVs that already exist."""
    bbl = os.path.abspath(bbl)
    outdir = os.path.abspath(outdir or os.path.splitext(bbl)[0] + "_csv")
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, "log.BBL")
    if not os.path.exists(base):
        os.symlink(bbl, base)
    csvs = sorted(glob.glob(os.path.join(outdir, "log.*.csv")))
    if not csvs:
        subprocess.run([DECODER, base], cwd=outdir, capture_output=True, check=False)
        csvs = sorted(glob.glob(os.path.join(outdir, "log.[0-9][0-9].csv")))
    return [c for c in csvs if c.endswith(".csv") and ".gps." not in c]


def load(csv_path):
    df = pd.read_csv(csv_path, skipinitialspace=True, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={c: c.split(" (")[0] for c in df.columns if c.startswith("gyroADC")})
    df["t"] = (df["time (us)"] - df["time (us)"].iloc[0]) * 1e-6
    return df


def fs_of(df):
    return 1.0 / np.median(np.diff(df["t"].values))


def actuator(df, axis):
    """Actuator signal for an axis in pidsum units (from servo/motor outputs, not the PID sum)."""
    if axis == "yaw":
        return (df["motor[1]"].values - df["motor[0]"].values) / 2.0 / MOTOR_PER_YAW_UNIT
    s2, s3 = df["servo[2]"].values.astype(float), df["servo[3]"].values.astype(float)
    us = (s3 - s2) / 2.0 if axis == "pitch" else 1500.0 - (s3 + s2) / 2.0
    return us / SERVO_US_PER_UNIT


# --- INDI state ------------------------------------------------------------------------

def indi_state(df):
    """Per-row INDI state: 0 off, 1 flying, 2 tripped (watchdog), 3 waiting for the takeoff cue.
    Uses the `indiState` slow field when logged (firmware >= 9d83390); otherwise infers 'flying'
    from DEBUG_INDI output (debug[1]/[3]/[5] only update while INDI runs) and 'tripped' from
    debug[7], which is only meaningful with debug_mode = INDI."""
    if "indiState" in df:
        return df["indiState"].fillna(0).astype(int).values
    chg = (df[["debug[1]", "debug[3]", "debug[5]"]].diff().abs().sum(axis=1) > 0).values
    run = pd.Series(chg.astype(float)).rolling(int(0.05 * fs_of(df)) or 1, min_periods=1).max().values > 0
    return np.where(run, 1, 0)


def segments(t, state, min_s=0.1):
    """Run-length segments [(state, t0, t1)] of a per-row state array."""
    out, start = [], 0
    for i in range(1, len(state) + 1):
        if i == len(state) or state[i] != state[start]:
            if t[i - 1] - t[start] >= min_s:
                out.append((int(state[start]), float(t[start]), float(t[i - 1])))
            start = i
    return out


def indi_segments(df, min_s=0.1):
    return segments(df["t"].values, indi_state(df), min_s)


# --- control effectiveness ---------------------------------------------------------------

def fit_effectiveness(df, axis, mask=None, tau=0.01, max_delay=0.08, f_lpf=25.0, f_hp=1.0):
    """Least-squares fit alpha = G * act(t - L) + Mq * q on band-limited signals.

    alpha is the 25 Hz-lowpassed gyro derivative, act the actuator signal through a first-order lag
    tau and delay L (scanned, best R^2 kept); both high-passed at f_hp to drop trim and slow airframe
    moments. Returns {"G", "Mq", "r2", "delay_ms", "n_s"}. mask selects rows (e.g. a throttle band);
    filters run over the whole flight first so masking does not create edges."""
    ax = AXES[axis]
    fs = fs_of(df)
    dt = 1.0 / fs
    q = df[f"gyroADC[{ax}]"].values.astype(float)
    B, A = butter(2, f_lpf / (fs / 2))
    Bh, Ah = butter(2, f_hp / (fs / 2), "high")
    al = filtfilt(Bh, Ah, lfilter(B, A, np.gradient(q, dt)))
    qq = filtfilt(Bh, Ah, lfilter(B, A, q))
    k = 1 - np.exp(-dt / tau)
    xa = filtfilt(Bh, Ah, lfilter([k], [1, k - 1], lfilter(B, A, actuator(df, axis))))
    m = np.ones(len(df), bool) if mask is None else np.asarray(mask, bool)
    m &= (df["t"].values > 1.0) & (df["t"].values < df["t"].values[-1] - 1.0)
    best = None
    for L in range(0, int(max_delay * fs), 2):
        xs = np.r_[np.full(L, xa[0]), xa[:len(xa) - L]]
        X = np.c_[xs[m], qq[m]]
        c, *_ = np.linalg.lstsq(X, al[m], rcond=None)
        r2 = 1 - np.var(al[m] - X @ c) / np.var(al[m])
        if best is None or r2 > best["r2"]:
            best = {"G": float(c[0]), "Mq": float(c[1]), "r2": float(r2), "delay_ms": L * dt * 1e3}
    best["n_s"] = float(m.sum() / fs)
    return best


# --- oscillation metrics ----------------------------------------------------------------

def band_rms(df, axis, lo=1.3, hi=3.5, mask=None):
    """rms of the rate error (gyro - setpoint) band-passed to [lo, hi] Hz."""
    ax = AXES[axis]
    fs = fs_of(df)
    B, A = butter(2, [lo / (fs / 2), hi / (fs / 2)], "band")
    e = filtfilt(B, A, (df[f"gyroADC[{ax}]"] - df[f"setpoint[{ax}]"]).values.astype(float))
    m = slice(None) if mask is None else np.asarray(mask, bool)
    return float(np.sqrt(np.mean(e[m] ** 2)))


def peak_hz(x, fs, fmin=0.4, fmax=100.0, seconds=4.0):
    f, P = welch(np.asarray(x, float) - np.mean(x), fs, nperseg=min(len(x), int(fs * seconds)))
    m = (f >= fmin) & (f <= fmax)
    return float(f[m][np.argmax(P[m])])


def band_share(x, fs, lo, hi):
    """Fraction of the signal's (de-meaned) power between lo and hi Hz."""
    f, P = welch(np.asarray(x, float) - np.mean(x), fs, nperseg=min(len(x), 2048))
    return float(P[(f >= lo) & (f < hi)].sum() / max(P.sum(), 1e-12))


# --- airspeed estimate (Betaflight speed TPA, BASIC model) ------------------------------------

def tpa_speed_basic(gravity_pct=70, delay_ms=630):
    """pid_init.c::tpaSpeedBasicInit constants. Defaults are the pod_abs fit (twr 2.04, max 23.2 m/s);
    Betaflight's own defaults are gravity 50, delay 1000."""
    g = gravity_pct / 100.0
    twr = 1.0 / (g * g)
    mass_drag = (2.0 / np.log(3.0)) ** 2 * twr * G0 * (delay_ms / 1000.0) ** 2
    return {"twr": twr, "drag_mass": 1.0 / mass_drag, "max_speed": float(np.sqrt(mass_drag * twr * G0 + G0))}


def attitude_pitch_deg(df):
    """Nose-down-positive pitch (Betaflight attitude convention) from the logged quaternion, with the
    sign chosen so that the hover attitude (throttle > 1690) reads ~ -90 deg."""
    q = np.c_[[df[f"imuQuaternion[{i}]"].values / 0x7FFF for i in range(3)]].T
    x, y, z = q.T
    w = np.sqrt(np.clip(1 - x * x - y * y - z * z, 0, 1))
    pitch = np.degrees(np.arcsin(np.clip(-2 * (x * z - w * y), -1, 1)))
    hov = df["rcCommand[3]"].values > 1690
    return -pitch if hov.any() and np.median(pitch[hov]) > 0 else pitch


def speed_estimate(df, gravity_pct=70, delay_ms=630, max_voltage=3.90):
    """Replay calcWingTpaArgument's 1-D speed integrator on a log. max_voltage is
    tpa_speed_max_voltage / 100 (the pack voltage; the 25.2 V default pins the estimate at ~0).
    Returns (speed m/s per row, params)."""
    p = tpa_speed_basic(gravity_pct, delay_ms)
    m = np.clip((np.c_[df["motor[0]"], df["motor[1]"]].astype(float) - DSHOT_MIN) / (DSHOT_MAX - DSHOT_MIN), 0, 1)
    thr = np.sqrt((m ** 2).mean(1)) * df["vbatLatest (V)"].values / max_voltage
    pr = np.deg2rad(attitude_pitch_deg(df))
    dt = np.diff(df["t"].values, prepend=df["t"].values[0])
    v, s = np.empty(len(df)), 0.0
    for i in range(len(df)):
        s = max(0.0, s + (thr[i] ** 2 * p["twr"] * G0 - s * s * p["drag_mass"] + G0 * np.sin(pr[i])) * dt[i])
        v[i] = s
    return v, p


def tpa_low_latch_time(df, low_breakpoint=1050, **kw):
    """When the tpa_low attenuation would have latched off (estimate >= the low breakpoint),
    or None. The latch is static until reboot (pid.c isTpaLowFaded)."""
    v, p = speed_estimate(df, **kw)
    hit = np.flatnonzero(v / p["max_speed"] >= (low_breakpoint - 1000) / 1000.0)
    return float(df["t"].values[hit[0]]) if len(hit) else None


# --- INDI replay ------------------------------------------------------------------------

def indi_windup(df, axis, G, K=30.0, f_alpha=25.0, tau=0.06, limit=500.0, pid_hz=3200.0):
    """Replay the firmware INDI law u = act + (K (sp - q) - alpha) / G on the logged gyro/setpoint,
    assuming the actuator has no effect on the airframe (valid while the wing is held or on the
    ground). Returns u per row; |u| reaching `limit` means INDI would pin the surfaces."""
    ax = AXES[axis]
    fs = fs_of(df)
    dt = 1.0 / fs
    q = df[f"gyroADC[{ax}]"].values.astype(float)
    sp = df[f"setpoint[{ax}]"].values.astype(float)
    B, A = butter(2, f_alpha / (fs / 2))
    al = lfilter(B, A, np.gradient(q, dt))
    a = 1 - np.exp(-dt / tau)
    act, zi, out = 0.0, np.zeros(2), np.empty(len(q))
    for i in range(len(q)):
        u = float(np.clip(act + (K * (sp[i] - q[i]) - al[i]) / G, -limit, limit))
        uf, zi = lfilter(B, A, [u], zi=zi)
        act += a * (uf[0] - act)
        out[i] = u
    return out


# --- report -----------------------------------------------------------------------------

def summary(df, window=10.0):
    t = df["t"].values
    fs = fs_of(df)
    st = indi_state(df)
    v, _ = speed_estimate(df)
    lines = [f"duration {t[-1]:.1f} s, vbat {df['vbatLatest (V)'].iloc[:2000].median():.2f} -> "
             f"{df['vbatLatest (V)'].iloc[-2000:].median():.2f} V, log rate {fs:.0f} Hz"]
    segs = [s for s in segments(t, st) if s[0] != 0]
    lines.append("INDI: " + (", ".join(f"{INDI_STATE[s]} {a:.1f}-{b:.1f}s" for s, a, b in segs) or "never on"))
    B, A = butter(2, [1.3 / (fs / 2), 3.5 / (fs / 2)], "band")
    bp = {n: filtfilt(B, A, (df[f"gyroADC[{i}]"] - df[f"setpoint[{i}]"]).values.astype(float)) for n, i in AXES.items()}
    lines.append(" window   thr  v_est(max) INDI%  1.3-3.5Hz err p/r/y   max|gyro|")
    for a in np.arange(0, t[-1], window):
        m = (t >= a) & (t < a + window)
        if m.sum() < 10:
            continue
        g = df.loc[m, ["gyroADC[0]", "gyroADC[1]", "gyroADC[2]"]].abs().max().max()
        lines.append(f" {a:5.0f}s {df['rcCommand[3]'].values[m].mean():5.0f} {v[m].mean():5.1f}({v[m].max():4.1f}) "
                     f"{np.mean(st[m] == 1) * 100:4.0f}%  {np.sqrt(np.mean(bp['pitch'][m] ** 2)):5.1f} "
                     f"{np.sqrt(np.mean(bp['roll'][m] ** 2)):5.1f} {np.sqrt(np.mean(bp['yaw'][m] ** 2)):5.1f}   {g:6.0f}")
    thr = df["rcCommand[3]"].values
    for name, mask in (("forward (thr 1350-1560)", (thr > 1350) & (thr < 1560)), ("hover (thr > 1650)", thr > 1650)):
        if mask.sum() / fs < 5:
            continue
        fits = {a: fit_effectiveness(df, a, mask) for a in AXES}
        lines.append(f"G {name}: " + "  ".join(f"{a} {f['G']:.1f} (R2 {f['r2']:.2f}, L {f['delay_ms']:.0f} ms)"
                                              for a, f in fits.items()) + f"  [{mask.sum() / fs:.0f} s]")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bbl")
    ap.add_argument("--log", type=int, action="append", help="flight number(s) in the log (default: all > 5 s)")
    ap.add_argument("--window", type=float, default=10.0)
    a = ap.parse_args()
    csvs = decode(a.bbl)
    for i, c in enumerate(csvs, 1):
        if a.log and i not in a.log:
            continue
        df = load(c)
        if not a.log and df["t"].iloc[-1] < 5.0:
            continue
        print(f"\n=== flight {i} ({os.path.basename(c)})")
        print(summary(df, a.window))


if __name__ == "__main__":
    main()
