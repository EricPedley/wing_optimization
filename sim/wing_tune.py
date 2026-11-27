"""Betaflight rate-loop tune for a wing config, worked out in SimITL.

    uv run --with websocket-client python -m sim.wing_tune sim/wings/pod_straight.json

writes sim/wings/<name>.bin (the base eeprom, sim/wing.bin, with the new
gains) and sim/tunes/<name>_tune.json (the fitted loops, the design, and the
flown check); fly it with
    cd sim/frontend && ./build/wingsim --wing ../wings/<name>.json --eeprom ../wings/<name>.bin

The elevon axes are not the quad tuner's (multirotor/autotune.py) plant: the
actuator is a servo -- a first-order lag and a slew limit, updated at the
servo PWM rate -- and the airframe damps its own rate, so

    rate'  = b * act(pidsum(t - L)) - lam * rate  (+ ka * attitude, pitch)
    act    = pt1(tau) with a slew limit           (servo; the prop spool for yaw)

with b, lam, L and tau fitted per axis from doublets flown through Betaflight
(simitl-wing replay logs its own PID sum, so the fit is open-loop on the
plant), at two conditions: hover in the prop wash and fast forward flight.
The plant gain differs several-fold between them and Betaflight's gains are
fixed, so one set has to serve both: each axis gets the P/I/D on a grid that
keeps the loop's peak sensitivity Ms <= MS_MAX at *both* (>= 6 dB gain and
29 deg phase margin wherever it flies) and minimizes the stick-step and
input-disturbance error summed over both.  Feedforward cannot change Ms;
it is left as the base config has it (see main: replay's stick steps do not
exercise it).

Betaflight's own scalings (flight/pid.h): the PID sum gets
P * 0.032029 * error (deg/s), I accumulates I * 0.244381 * error, D is
D * 0.000529 * d(gyro)/dt on the measurement (through the D-term lowpasses,
attenuated by TPA in D mode), F is F * 0.00013754 * d(setpoint)/dt.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(os.environ.get("SIMITL_ROOT", os.path.join(ROOT, "SimITL")), "build", "linux", "tools", "simitl-wing", "simitl-wing")
BASE_EEPROM = os.path.join(ROOT, "sim", "wing.bin")

SP, SI, SD = 0.032029, 0.244381, 0.000529           # BF P/I/D scales (see docstring)
SF = 0.013754 * 0.01                                 # BF feedforward scale
GYRO_LPF = (250.0, 500.0)                            # Hz, the config's gyro lowpasses
DTERM_LPF = (75.0, 150.0)                            # Hz, its D-term lowpasses
DT = 1e-3                                            # SITL loop
MS_MAX = 2.0
AXES = ("roll", "pitch", "yaw")
P_GRID = np.arange(5, 201, 5)
I_GRID = np.arange(0, 201, 10)
D_GRID = np.arange(0, 121, 5)
F_GRID = (0, 40, 80, 120, 160, 200, 250)
HOVER_START = "1,0,0,0,0,1,0,-1,0,0,0,0,0,0,0,200"   # nose up, still (frontend hoverAttitude)
# ...held there (stick time, s) until it is armed with the motors spooled: let
# go at boot it drops unpowered and the elevons, saturated against the fall,
# leave it at whatever attitude the drop ends in -- acro holds that, not level
HOVER_HOLD = 1.0
BOOT_S = 5.5          # replay's stick time 0 is the end of Betaflight's boot
U_SAT = 450.0         # PID-sum magnitude past which the loop is not linear (limit 500)


# --- flying -------------------------------------------------------------------------


def replay(wing, eeprom, sticks, vel=None, start=None, hold=None):
    """Fly ``sticks`` (rows of t, roll, pitch, throttle, yaw in [-1, 1], from
    the end of Betaflight's boot) through simitl-wing replay; the 1 kHz log
    as {column: array}, from arming on."""
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "fly.bin")
        shutil.copy(eeprom, eep)                # Betaflight may write it
        sp = os.path.join(tmp, "sticks.csv")
        with open(sp, "w") as f:
            for r in sticks:
                f.write(",".join(f"{v:.4f}" for v in r) + "\n")
        cmd = [TOOL, "replay", "--wing", os.path.abspath(wing), "--eeprom", eep,
               "--sticks", sp, "--logms", "1"]
        if vel is not None:
            cmd += ["--vel", str(vel)]
        if start is not None:
            cmd += ["--start", start]
        if hold is not None:                   # pose frozen until stick time `hold`
            cmd += ["--hold", str(BOOT_S + hold)]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=600).stdout
    lines = out.splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("t,armed"))
    cols = lines[h].split(",")
    rows = [l.split(",") for l in lines[h + 1:]]
    a = np.array([[float(x) for x in r] for r in rows if len(r) == len(cols) and r[0][:1].isdigit()])
    d = {c: a[:, i] for i, c in enumerate(cols)}
    on = d["armed"] > 0.5
    out = {k: v[on] for k, v in d.items()}
    out["ts"] = out["t"] - BOOT_S                 # stick time
    return out


def doublets(axis, throttle, amps=(0.25, 0.5), hold=0.25, settle=0.6, lead=1.0):
    """Arm at throttle low, then hold ``throttle``; then for each amplitude a
    +a/-a doublet on the axis's stick, with ``settle`` s of centre after."""
    k = {"roll": 1, "pitch": 2, "yaw": 4}[axis]
    # replay interpolates between rows: centre the stick right up to the
    # first doublet, or it ramps there from arming (2 s of ramp at the
    # hover's lead, which read as an 800 ms rise)
    rows = [[0.0, 0, 0, -1, 0], [0.5, 0, 0, -1, 0], [0.51, 0, 0, throttle, 0],
            [lead - 0.001, 0, 0, throttle, 0]]
    t = lead
    for a in amps:
        for v, dur in ((a, hold), (-a, hold), (0.0, settle)):
            r1 = [t, 0, 0, throttle, 0]; r1[k] = v
            r2 = [t + dur - 0.001, 0, 0, throttle, 0]; r2[k] = v
            rows += [r1, r2]
            t += dur
    return rows


def hover_throttle(wing, eeprom, lo=-0.6, hi=0.95, iters=7):
    """Throttle stick that holds a hover: bisect on the vertical speed once
    the release transient (the drop until Betaflight arms and the motors
    spool) has settled, nose up."""
    for _ in range(iters):
        thr = 0.5 * (lo + hi)
        d = replay(wing, eeprom, [[0, 0, 0, -1, 0], [0.5, 0, 0, -1, 0], [0.51, 0, 0, thr, 0], [3.2, 0, 0, thr, 0]],
                   start=HOVER_START, hold=HOVER_HOLD)
        m = (d["ts"] > 2.4) & (d["ts"] < 3.0)
        climb = float(np.mean(d["vy"][m]))
        if climb > 0:
            hi = thr
        else:
            lo = thr
    return 0.5 * (lo + hi)


FAST_HOLD = 1.0       # s: fast flight's release is held, like the hover's, until the motors spool
FAST_AMPS = {"pitch": (0.1, 0.2)}   # fast-flight fit doublets: +-0.25/0.5 pitch swings alpha +-20 deg


def cruise_throttle(wing, eeprom, vel, lo=-0.5, hi=1.0, iters=7):
    """Throttle stick that holds ``vel``: released at vel after FAST_HOLD
    (armed and spooled by then), bisect on the airspeed's drift over the
    next 2 s."""
    for _ in range(iters):
        thr = 0.5 * (lo + hi)
        d = replay(wing, eeprom, [[0, 0, 0, -1, 0], [0.5, 0, 0, -1, 0], [0.51, 0, 0, thr, 0],
                                  [FAST_HOLD + 2.2, 0, 0, thr, 0]], vel=vel, hold=FAST_HOLD)
        V = np.sqrt(d["vx"] ** 2 + d["vy"] ** 2 + d["vz"] ** 2)
        m0 = (d["ts"] > FAST_HOLD + 0.2) & (d["ts"] < FAST_HOLD + 0.4)
        m1 = (d["ts"] > FAST_HOLD + 1.8) & (d["ts"] < FAST_HOLD + 2.0)
        if np.mean(V[m1]) > np.mean(V[m0]):
            hi = thr
        else:
            lo = thr
    return 0.5 * (lo + hi)


# --- the plant ----------------------------------------------------------------------


def actuator(u, L_ms, tau, slew):
    """Delay by L_ms, then pt1(tau) with a slew limit (units of u per s)."""
    ud = np.concatenate([np.full(L_ms, u[0]), u[:len(u) - L_ms]]) if L_ms else u
    x = np.empty_like(ud)
    s = ud[0]
    a = 1.0 - np.exp(-DT / tau)
    lim = slew * DT
    for i, v in enumerate(ud):
        s += np.clip(a * (v - s), -lim, lim)
        x[i] = s
    return x


def actuator_cmd(d, axis, deg_per_us, signs=(-1.0, 1.0)):
    """The actuator command each axis's PID sum produced, from the log:
    elevon degrees from the servo microseconds (left = signs[0], right =
    signs[1]; roll is (L - R)/2, pitch (L + R)/2), or for yaw the motors'
    differential output (m0 - m1)/2.  Also which samples have every servo
    off its end stops."""
    if axis == "yaw":
        return 0.5 * (d["m0"] - d["m1"]), np.ones(len(d["t"]), bool)
    L = signs[0] * (d["sv0"] - 1500.0) * deg_per_us
    R = signs[1] * (d["sv1"] - 1500.0) * deg_per_us
    free = (np.abs(d["sv0"] - 1500) < 495) & (np.abs(d["sv1"] - 1500) < 495)
    return (0.5 * (L - R) if axis == "roll" else 0.5 * (L + R)), free


def actuator_pos(d, axis):
    """Where the actuator is: the elevons' measured roll/pitch component, or
    for yaw None (the motors' thrust is not logged; its lag is fitted)."""
    if axis == "yaw":
        return None
    return 0.5 * (d["elevL"] - d["elevR"]) if axis == "roll" else 0.5 * (d["elevL"] + d["elevR"])


def fit_axis(runs, axis, deg_per_us, tau_servo, slew_dps, t_from=0.0,
             tau_grid=(0.01, 0.02, 0.03, 0.05, 0.07, 0.1), L_grid=range(0, 41)):
    """Fit one axis's loop at one condition in two stages.

    actuator  command(t) = c * pidsum(t - L): the PID sum to the actuator
              command (elevon degrees from the logged servo microseconds, or
              the motors' differential output), its gain and delay
    airframe  rate' = a * act - lam * rate + k (+ ka * attitude for pitch),
              against the measured elevon deflection (roll/pitch), or for yaw
              the command through a fitted spool lag

    Only samples with no servo on its end stop and the PID sum short of its
    limit.  The design model is then PID sum -> delay L -> gain c -> pt1(tau)
    with the slew limit -> a / (s + lam ...), i.e. b = a * c.  Returns the
    fit with the output-error R^2 of the airframe stage."""
    i = AXES.index(axis)
    U, CMD, POS, Y, YD, TH, KEEP = [], [], [], [], [], [], []
    for d in runs:
        m = d["ts"] >= t_from
        dd = {k: v[m] for k, v in d.items()}
        cmd, free = actuator_cmd(dd, axis, deg_per_us)
        y = dd[f"gyro{i}"]
        U.append(dd[f"pid{i}"]); CMD.append(cmd); Y.append(y)
        POS.append(actuator_pos(dd, axis))
        YD.append(np.convolve(y, np.array([-1, 8, 0, -8, 1]) / (12 * DT), mode="same"))
        # the other regressors, measured: the other two rates and the body-
        # frame air velocity (rows of the log's rotation are body -> world)
        R = np.stack([np.stack([dd[f"r{a}{b}"] for b in range(3)], -1) for a in range(3)], -2)
        vw = np.stack([dd["vx"], dd["vy"], dd["vz"]], -1)
        vb = np.einsum("nij,ni->nj", R, vw)
        TH.append(np.column_stack([dd[f"gyro{j}"] for j in range(3) if j != i] + [vb]))
        k = free & (np.abs(dd[f"pid{i}"]) < U_SAT); k[:10] = k[-10:] = False
        KEEP.append(k)
    # actuator stage: gain and delay of command on PID sum
    best = None
    for L in L_grid:
        x = np.concatenate([np.concatenate([np.full(L, u[0]), u[:len(u) - L]]) if L else u for u in U])
        yv, kp = np.concatenate(CMD), np.concatenate(KEEP)
        A = np.column_stack([x, np.ones_like(x)])[kp]
        c, *_ = np.linalg.lstsq(A, yv[kp], rcond=None)
        r = float(np.sum((A @ c - yv[kp]) ** 2))
        if best is None or r < best[0]:
            best = (r, L, float(c[0]))
    _, L, gain = best
    # airframe stage
    taus = [tau_servo] if axis != "yaw" else list(tau_grid)
    best = None
    for tau in taus:
        A, B = [], []
        for u, cmd, pos, y, yd, th, k in zip(U, CMD, POS, Y, YD, TH, KEEP):
            act = pos if pos is not None else actuator(cmd, 0, tau, 1e12)
            A.append(np.column_stack([act, -y, np.ones_like(y), th])[k]); B.append(yd[k])
        A, B = np.vstack(A), np.concatenate(B)
        c, *_ = np.linalg.lstsq(A, B, rcond=None)
        r = float(np.sum((A @ c - B) ** 2))
        if best is None or r < best[0]:
            best = (r, tau, c)
    _, tau, c = best
    # the loop is designed on the control gain and the own-rate damping; the
    # couplings (other rates, angle of attack and sideslip through the body
    # velocity) are disturbances it rejects -- kept for the prediction check
    fit = {"c": gain, "a": float(c[0]), "b": float(c[0] * gain), "lam": float(c[1]), "k": float(c[2]),
           "ka": 0.0, "couple": [float(v) for v in c[3:]], "tau": float(tau), "L_ms": int(L),
           # the slew limit in PID-sum units per s (elevons only)
           "slew": float(slew_dps / abs(gain)) if axis != "yaw" else 1e12}
    # prediction error of the airframe stage at the loop's own timescale:
    # from the measured rate (and attitude) every 50 ms, the rate predicted
    # 100 ms ahead from the measured actuator, over linear stretches only.
    # (A whole-run simulation drifts on what the model leaves out -- airspeed
    # decay, gravity as the attitude swings, trim -- none of which the loop
    # sees within its bandwidth.)
    num = den = 0.0
    H, step_ = 100, 50
    for u, cmd, pos, y, yd, th, k in zip(U, CMD, POS, Y, YD, TH, KEEP):
        act = pos if pos is not None else actuator(cmd, 0, tau, 1e12)
        for j0 in range(10, len(y) - H, step_):
            if not k[j0:j0 + H].all():
                continue
            w = y[j0]
            ext = th[j0:j0 + H] @ np.asarray(fit["couple"])
            ys = np.empty(H)
            for j in range(H):
                w += DT * (fit["a"] * act[j0 + j] - fit["lam"] * w + fit["k"] + ext[j])
                ys[j] = w
            seg = y[j0:j0 + H]
            num += np.sum((ys - seg) ** 2); den += np.sum((seg - seg[0]) ** 2)
    fit["r2"] = float(1.0 - num / max(den, 1e-9))
    fit["linear_fraction"] = float(np.mean(np.concatenate(KEEP)))
    return fit


# --- the loop -----------------------------------------------------------------------


def _pt1(s, hz):
    return 1.0 / (1.0 + s / (2 * np.pi * hz))


def peak_sensitivity(fit, P, I, D, tpa_d=1.0, n_w=600):
    """Ms = max |1 / (1 + C G)| over frequency, Betaflight's PID (D on the
    measurement, through the D-term lowpasses; everything through the gyro
    lowpasses) on the fitted plant (servo lag and delay; the slew limit is
    left out, it only bites on large steps).  P, I, D broadcast."""
    w = np.geomspace(0.3, 2 * np.pi * 200, n_w)
    s = 1j * w
    G = (fit["b"] * np.exp(-s * fit["L_ms"] * DT) / (fit["tau"] * s + 1.0)
         * s / (s * s + fit["lam"] * s - fit["ka"]))        # rate per PID-sum unit
    Fg = _pt1(s, GYRO_LPF[0]) * _pt1(s, GYRO_LPF[1])
    Fd = _pt1(s, DTERM_LPF[0]) * _pt1(s, DTERM_LPF[1])
    P, I, D = (np.asarray(v, float)[..., None] for v in (P, I, D))
    C = (P * SP + I * SI / s + D * tpa_d * SD * s * Fd) * Fg
    return np.max(np.abs(1.0 / (1.0 + C * G)), axis=-1)


def step(fit, P, I, D, tpa_d=1.0, amp=100.0, d_in=0.0, setpoint=True, T=0.4, f_rc=40.0):
    """Closed-loop response, time-domain at 1 kHz: a stick step of ``amp``
    deg/s (through a pt3 rc smoothing at f_rc) or, with setpoint=False, an
    input disturbance of d_in PID-sum units.  Gains broadcast; returns the
    rate in units of amp, shape (n, *grid)."""
    P, I, D = (np.asarray(v, float) for v in (P, I, D))
    shape = np.broadcast(P, I, D).shape
    n, L = int(T / DT), fit["L_ms"]
    k = lambda hz: 1 - np.exp(-DT * 2 * np.pi * hz)
    krc = k(f_rc * 1.9615)                                # pt3 per-stage cutoff
    kg1, kg2, kd1, kd2 = (k(h) for h in (*GYRO_LPF, *DTERM_LPF))
    ka = 1 - np.exp(-DT / fit["tau"])
    # each state its own array: the updates below are in place
    (r1, r2, r, g1, g2, d1, d2, dprev, integ, act, w, th) = (np.zeros(shape) for _ in range(12))
    hist = np.zeros((L + 1,) + shape)
    out = np.empty((n,) + shape)
    for i in range(n):
        raw = amp if setpoint else 0.0
        r1 += krc * (raw - r1); r2 += krc * (r1 - r2); r += krc * (r2 - r)
        g1 += kg1 * (w - g1); g2 += kg2 * (g1 - g2)
        d1 += kd1 * (g2 - d1); d2 += kd2 * (d1 - d2)
        e = r - g2
        integ += e * DT
        u = P * SP * e + I * SI * integ - D * tpa_d * SD * (d2 - dprev) / DT
        dprev[...] = d2
        hist = np.roll(hist, 1, axis=0); hist[0] = u
        act += ka * (hist[L] + d_in - act)
        w = w + DT * (fit["b"] * act - fit["lam"] * w + fit["ka"] * th)
        th = th + DT * w
        out[i] = w / (amp if setpoint else 1.0)
    return out


OV_MAX = 25.0         # % overshoot allowed (feedback alone) at every condition


# Worst-case plants the design must stay robust on, as (servo lag floor s,
# extra transport delay ms): the real servo is slower than the sim's and the
# wing has no airspeed sensor to schedule gains on, so one set has to hold
# from the hover to the fastest condition with the lag the flight logs show.
ROBUST = [(0.0, 0)]


def perturbed(f, tau, dL):
    ff = dict(f)
    ff["tau"] = max(f["tau"], tau)
    ff["L_ms"] = int(f["L_ms"] + dL)
    return ff


def design_axis(fits, tpa, amp=100.0, d_in=50.0, t_dist=1.0):
    """The grid P/I/D (Betaflight integers) with Ms <= MS_MAX at every
    condition that minimizes, summed over conditions, the stick step's IAE
    and an input disturbance's over t_dist (d_in PID-sum units, the size
    of a trim shift: holding the hover takes ~300 on pitch -- without I the
    loop would hold it with a standing rate error), among the gains that
    also overshoot no more than OV_MAX at every condition -- IAE alone
    happily takes 50% overshoot on a slow actuator (the yaw spool)."""
    PP, II, DD = np.meshgrid(P_GRID, I_GRID, D_GRID, indexing="ij")
    ok = np.ones(PP.shape, bool)
    ms, msw = {}, {}
    for c, f in fits.items():
        ms[c] = peak_sensitivity(f, PP, II, DD, tpa[c])
        msw[c] = np.max([peak_sensitivity(perturbed(f, tau, dL), PP, II, DD, tpa[c])
                         for tau, dL in ROBUST], axis=0)
        ok &= np.maximum(ms[c], msw[c]) <= MS_MAX
    idx = np.flatnonzero(ok.ravel())
    # Ms alone does not prove stability on an open-loop unstable plant (fast
    # pitch): the step at every worst-case corner has to settle too
    for c, f in fits.items():
        for tau, dL in ROBUST:
            if not len(idx):
                break
            g = [x.ravel()[idx] for x in (PP, II, DD)]
            y = step(perturbed(f, tau, dL), *g, tpa_d=tpa[c], amp=amp, T=1.5)
            good = np.isfinite(y).all(0) & (np.abs(y).max(0) < 5) & (np.ptp(y[-500:], axis=0) < 0.2)
            idx = idx[good]
    if not len(idx):
        raise RuntimeError("no gains on the grid keep Ms <= %.1f at every condition" % MS_MAX)
    g = [x.ravel()[idx] for x in (PP, II, DD)]
    cost = np.zeros(len(idx))
    pred = {}
    for c, f in fits.items():
        y = step(f, *g, tpa_d=tpa[c], amp=amp)
        yd = step(f, *g, tpa_d=tpa[c], d_in=d_in, setpoint=False, T=t_dist)
        bad = ~np.isfinite(y).all(0) | (np.abs(y[-50:]).max(0) > 3)
        # both in units of the step: the disturbance's rate error over amp
        iae = np.abs(1 - y).sum(0) * DT + np.abs(yd).sum(0) * DT / amp
        iae[(y.max(0) - 1.0) * 100 > OV_MAX] = np.inf
        iae[bad] = np.inf
        cost += iae
        pred[c] = y
    j = int(np.argmin(cost))
    out = {"P": int(g[0][j]), "I": int(g[1][j]), "D": int(g[2][j]),
           "Ms": {c: float(ms[c].ravel()[idx[j]]) for c in fits},
           "Ms_worst": {c: float(msw[c].ravel()[idx[j]]) for c in fits}, "cost": float(cost[j])}
    for c in fits:
        y = pred[c][:, j]
        out.setdefault("pred", {})[c] = {"rise_ms": float(np.argmax(y >= 0.9)),
                                          "overshoot_pct": float((y.max() - 1) * 100)}
    return out


# --- writing gains ------------------------------------------------------------------


def write_gains(eeprom, gains):
    """Set the gains (dict of CLI key -> value) in ``eeprom`` and prove they
    took, with sim.load_cli's load-then-verify on a fresh SITL."""
    from sim import load_cli
    lines = [f"set {k} = {v}" for k, v in gains.items()]
    skipped, unsupported, errors, sent = load_cli.load(os.path.abspath(eeprom), lines)
    if errors:
        raise RuntimeError(f"CLI errors: {errors}")
    problems, _ = load_cli.verify_file(os.path.abspath(eeprom), lines)
    if problems:
        raise RuntimeError(f"gains did not take: {problems}")


# --- measuring a flown step ---------------------------------------------------------


def actual_rate(stick, center=70.0, maxr=400.0, expo=0.0):
    """Betaflight ACTUAL rates: the setpoint (deg/s) for a stick in [-1, 1]."""
    x = np.asarray(stick, float)
    expof = np.abs(x) * (x ** 5 * expo + x * (1 - expo))
    return x * center + max(maxr - center, 0.0) * expof


def step_metrics(d, axis, amp, rates):
    """Rise (10-90 %, ms), overshoot (%) and settling (to 5 %, ms) of the
    first +amp stick step of the axis in a flown doublet log, against the
    setpoint the stick asks for (Betaflight's rcCommand columns are roll,
    pitch, yaw in +-500 per full stick)."""
    i = AXES.index(axis)
    on = np.flatnonzero(d[f"rcCmd{i}"] > 0.5 * amp * 500)
    if not len(on):
        return None
    j0 = on[0]
    n = int(np.argmax(d[f"rcCmd{i}"][j0:] < 0.5 * amp * 500)) or 250
    sp = actual_rate(amp, *rates[axis])
    yn = d[f"gyro{i}"][j0:j0 + n] / sp
    rise = int(np.argmax(yn >= 0.9) - np.argmax(yn >= 0.1)) if (yn >= 0.9).any() else n
    outside = np.flatnonzero(np.abs(yn - 1) > 0.05)
    return {"rise_ms": float(rise), "overshoot_pct": max(float(yn.max() - 1) * 100, 0.0),
            "settle_ms": float(outside[-1] + 1) if len(outside) else 0.0}


def ff_cost(m):
    """The quad tuner's step score: rise + 0.1 settle + 2 x overshoot past 10 %."""
    return m["rise_ms"] + 0.1 * m["settle_ms"] + 2.0 * max(0.0, m["overshoot_pct"] - 10.0)


# --- the run --------------------------------------------------------------------------


def tpa_d(throttle_stick, rate=65, breakpoint=1350):
    """Betaflight's TPA (D mode) factor at a throttle stick in [-1, 1]."""
    thr = 1000 + 500 * (throttle_stick + 1)
    return 1.0 - rate / 100.0 * max(0.0, thr - breakpoint) / (2000 - breakpoint)


def gain_keys(axis, P, I, D):
    if axis == "yaw":
        return {"p_yaw": P, "i_yaw": I, "d_yaw": D}
    return {f"p_{axis}": P, f"i_{axis}": I, f"d_{axis}": D, f"d_max_{axis}": D}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wing")
    ap.add_argument("--base", default=BASE_EEPROM)
    ap.add_argument("--fast", type=float, default=18.0, help="fast-flight airspeed, m/s")
    ap.add_argument("--fast-throttle", type=float, default=None,
                    help="throttle stick in fast flight; default: trimmed to hold --fast, released "
                         "after the motors spool.  A value flies the old unheld glide at that stick "
                         "(-0.5: idle, the logged departures; airspeed decays 18 -> 9 m/s)")
    ap.add_argument("--caps", default="roll=25,pitch=50,yaw=base",
                    help="per axis: the feedback overshoot cap (%%) to design at, or 'base' to "
                         "keep the base config's gains.  Each axis's frontier over caps is "
                         "printed and saved either way.")
    ap.add_argument("--ms-max", type=float, default=2.0,
                    help="peak sensitivity cap, at every condition")
    ap.add_argument("--servo-tau-max", type=float, default=0.06,
                    help="worst-case servo lag (s) the gains must stay robust with (Ms cap holds)")
    ap.add_argument("--delay-max-ms", type=int, default=10,
                    help="worst-case extra transport delay (ms: servo PWM frame, linkage)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output names, e.g. ms15 -> <name>_ms15.bin")
    args = ap.parse_args()
    global MS_MAX, ROBUST
    MS_MAX = args.ms_max
    ROBUST = [(t, dl) for t in (0.0, args.servo_tau_max) for dl in (0, args.delay_max_ms)]
    name = os.path.splitext(os.path.basename(args.wing))[0] + (f"_{args.tag}" if args.tag else "")
    out_bin = os.path.join(os.path.dirname(os.path.abspath(args.wing)), f"{name}.bin")
    out_json = os.path.join(ROOT, "sim", "tunes", f"{name}_tune.json")  # not in wings/: the game loads every json there
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(args.wing) as f:
        doc = json.load(f)
    rates = {a: (70.0, 400.0, 0.0) for a in AXES}        # the config's ACTUAL rates

    hov = hover_throttle(args.wing, args.base)
    cond = {"hover": dict(start=HOVER_START, hold=HOVER_HOLD, throttle=hov, lead=2.5),
            "fast": (dict(vel=args.fast, throttle=args.fast_throttle, lead=0.6)
                     if args.fast_throttle is not None else
                     dict(vel=args.fast, hold=FAST_HOLD, lead=FAST_HOLD + 0.4,
                          throttle=cruise_throttle(args.wing, args.base, args.fast)))}
    tpa = {c: tpa_d(v["throttle"]) for c, v in cond.items()}
    print(f"{name}: robust to servo lag {args.servo_tau_max*1e3:.0f} ms, +{args.delay_max_ms} ms delay; "
          f"hover throttle stick {hov:+.2f}; fast {cond['fast']['throttle']:+.2f}; "
          f"TPA D factor {tpa}", flush=True)

    def fly(axis, c, eeprom, amps=None):
        v = cond[c]
        if amps is None:
            amps = FAST_AMPS.get(axis, (0.25, 0.5)) if c == "fast" else (0.25, 0.5)
        return replay(args.wing, eeprom, doublets(axis, v["throttle"], amps, lead=v["lead"]),
                      vel=v.get("vel"), start=v.get("start"), hold=v.get("hold"))

    report = {"wing": args.wing, "conditions": cond, "tpa_d": tpa, "axes": {}}
    gains = {"simplified_pids_mode": "OFF"}
    caps = dict(kv.split("=") for kv in args.caps.split(","))
    for axis in AXES:
        fits = {c: fit_axis([fly(axis, c, args.base)], axis, doc["servo"]["degPerUs"],
                            doc["servo"]["tauSec"], doc["servo"]["rateDps"],
                            t_from=cond[c]["lead"] - 0.3) for c in cond}
        for c, f in fits.items():
            print(f"  {axis:5s} {c:5s} fit: c {f['c']:.4f}/unit  L {f['L_ms']:2d} ms  a {f['a']:8.1f}  "
                  f"lam {f['lam']:6.2f}  ka {f['ka']:7.2f}  tau {f['tau']*1e3:3.0f} ms  "
                  f"R^2 {f['r2']:.3f} over {f['linear_fraction']*100:.0f}% of samples", flush=True)
        # the frontier: the best robust gains at each overshoot cap
        global OV_MAX
        frontier = {}
        for cap in (25, 35, 50, 75):
            OV_MAX = float(cap)
            try:
                frontier[cap] = design_axis(fits, tpa)
            except RuntimeError:
                continue
            d = frontier[cap]
            print(f"  {axis:5s} cap {cap:2d}%: P {d['P']:3d} I {d['I']:3d} D {d['D']:3d}  Ms "
                  + ", ".join(f"{c} {m:.2f}" for c, m in d["Ms"].items())
                  + "  worst " + ", ".join(f"{c} {m:.2f}" for c, m in d["Ms_worst"].items())
                  + "  predicted " + ", ".join(f"{c} rise {p['rise_ms']:.0f} ms ov {p['overshoot_pct']:.0f}%"
                                               for c, p in d["pred"].items()), flush=True)
        report["axes"][axis] = {"fit": fits, "frontier": frontier}
        pick = caps.get(axis, "base")
        if pick != "base":
            des = frontier[min(frontier, key=lambda k: abs(k - float(pick)))]
            report["axes"][axis]["design"] = des
            gains.update(gain_keys(axis, des["P"], des["I"], des["D"]))

    # Feedforward stays as the base config has it.  A flown search (as the
    # quad tuner does) found it inert here: replay steps the stick inside one
    # 1 kHz frame, and Betaflight's feedforward -- the setpoint derivative per
    # RC packet, smoothed, clipped at the PID-sum limit -- made no measurable
    # difference from F 0 to 250.  It wants real stick motion at a real RX
    # rate to tune.
    shutil.copy(args.base, out_bin)
    final = dict(gains)
    write_gains(out_bin, final)

    # the check: the base tune and the new one, flown on the same doublets
    check = {}
    for label, eep in (("base", args.base), ("tuned", out_bin)):
        for axis in AXES:
            for c in cond:
                check.setdefault(label, {}).setdefault(axis, {})[c] = step_metrics(
                    fly(axis, c, eep, amps=(0.5,)), axis, 0.5, rates)
    report.update(gains=final, check=check, eeprom=out_bin)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1)
    for axis in AXES:
        for c in cond:
            b, t = check["base"][axis][c], check["tuned"][axis][c]
            fmt = lambda m: (f"rise {m['rise_ms']:4.0f} ms ov {m['overshoot_pct']:3.0f}% settle {m['settle_ms']:4.0f} ms"
                             if m else "no step")
            print(f"  {axis:5s} {c:5s}  base: {fmt(b)}   tuned: {fmt(t)}")
    print(f"wrote {out_bin} and {out_json}")


if __name__ == "__main__":
    main()
