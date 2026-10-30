"""Run the rate_plant pole-placement tuner on pr0p's preset quads.

The presets ship Betaflight-default tunes (roll P45/I80/D30, skydart350
P40/I72/D30, feedforward 0) that fly well in-game, so they are a fair
baseline: if model-placed gains can't beat stock here, the method is the
problem, not the custom airframe.

Pipeline per preset:
  1. simitl_plant(): linearize SimITL's own physics.cpp motor/prop model
     at hover from the pr0p config jsons (quad + motor + propeller +
     battery) -> P(s) = K / (s (tau s + 1)), K in rad/s^2 per unit
     per-motor throttle.
  2. rate_plant.place_poles() on that plant at several target bandwidths,
     converted to BF P/I/D with bf_pid_experiment's regressed scales.
  3. For stock + each placed tune: idle sim -> MSP_SET_PID (roll only,
     other axes preserved) -> eeprom write; then a ghost hover + ~100 dps
     roll step; metrics from quadstate.csv's true body rate (presets don't
     log blackbox).

Run:  uv run --with websocket-client python -m multirotor.preset_pid_eval
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from multirotor import bf_pid_experiment as bfx
from multirotor import delay_pid as dp
from multirotor import rate_plant as rp
from multirotor.simitl_step_response import write_ghost

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# SIMITL_PLAYBACK overrides the binary, e.g. a build pinned to a SimITL
# commit whose Betaflight config layout matches the eeproms under test
# (a USE_WING build changes the PG layout and resets every older eeprom).
PB = os.environ.get("SIMITL_PLAYBACK",
                    os.path.join(REPO, "SimITL/build/linux/install/bin/simitl-playback"))
CFG_ROOT = os.path.expanduser("~/.config/unity3d/sigsegowl/pr0p/config")
OUT_DIR = os.path.join(REPO, "quad_design_outputs/preset_tuning")
PRESETS = ("vtx-slayer-one-3", "vtx-slayer-one-4", "270Supra",
           "propeater-5", "skydart350")

G = 9.81
RPM2RADS = 2.0 * np.pi / 60.0
V_CELL_HOVER = 3.9     # loaded cell voltage assumed at hover (full ~4.2 minus sag)
SIM_DT = 1e-3          # quadstate.csv frame period
STEP_DPS = 100.0       # target small-signal roll step
RAMP_MS = 10.0         # stick edge slew, same as the *_small_10ms runs


# --------------------------------------------------------------------------
# config + plant
# --------------------------------------------------------------------------

def _find_by_name(kind, name):
    d = os.path.join(CFG_ROOT, kind)
    for f in os.listdir(d):
        if f.endswith(".json"):
            with open(os.path.join(d, f)) as fh:
                cfg = json.load(fh)
            if cfg.get("name") == name:
                return cfg
    raise KeyError(f"{kind} '{name}' not found in {d}")


def load_quad(preset):
    with open(os.path.join(CFG_ROOT, "quad", preset + ".json")) as f:
        quad = json.load(f)
    return dict(quad=quad,
                motor=_find_by_name("motor", quad["motor"]),
                prop=_find_by_name("propeller", quad["propeller"]),
                bat=_find_by_name("battery", quad["battery"]))


def simitl_plant(q, axis="roll"):
    """Hover linearization of SimITL physics.cpp (motorTorque/propThrust).

    volts = pwm * vbat (no duty curve), torque const 8.3/kV N.m/A,
    T(rpm) = b rpm + a rpm^2 with b = (Tz - a max^2)/max at zero airspeed,
    prop drag torque = propTorqueFactor * T, J dw/dt = Tm - Q.
    Roll/pitch: all four motors move +/-du (quad-X mixer), so
    torque = 4 * lever * dT/du.
    """
    quad, mot, prop, bat = q["quad"], q["motor"], q["prop"], q["bat"]
    mass = (quad["mass"] + 4 * mot["mass"] + 4 * prop["mass"] + bat["mass"])
    vbat = bat["batCellCount"] * V_CELL_HOVER
    kv, R, i0 = mot["motorKV"], mot["motorR"], mot["motorI0"]
    nm_per_a = 8.3 / kv
    a = prop["propAFactor"]
    maxrpm = prop["propMaxRpm"]
    tz = prop["propThrustFactor"]["z"]
    tqf = prop["propTorqueFactor"]
    J = prop["propInertia"]
    b = (tz - a * maxrpm ** 2) / maxrpm

    need = mass * G / 4.0
    rpm = (-b + np.sqrt(b * b + 4 * a * need)) / (2 * a)
    Q = tqf * need
    volts = rpm / kv + R * (Q / nm_per_a + i0)
    u_hover = volts / vbat

    dT_dw = (b + 2 * a * rpm) / RPM2RADS          # N per rad/s
    dQ_dw = tqf * dT_dw
    dTm_dw = -nm_per_a / (kv * R) / RPM2RADS
    damp = dQ_dw - dTm_dw
    tau = J / damp
    dw_du = nm_per_a / R * vbat / damp
    dT_du = dT_dw * dw_du

    inv_i = quad["invInertia"]
    pos = [quad[f"motor{i}Pos"] for i in range(1, 5)]
    if axis == "roll":       # about z (forward); lever = |x|
        lever = np.mean([abs(p["x"]) for p in pos])
        K = 4 * lever * dT_du * inv_i["z"]
    elif axis == "pitch":    # about x; lever = |z|
        lever = np.mean([abs(p["z"]) for p in pos])
        K = 4 * lever * dT_du * inv_i["x"]
    else:
        raise ValueError(axis)
    return dict(K=K, tau=tau, mass=mass, rpm=rpm, u_hover=u_hover,
                dT_du=dT_du, vbat=vbat, lever=lever)


def bf_to_pid(P, I, D):
    """Inverse of bf_pid_experiment.pid_to_bf (throttle units, rad/s)."""
    k = bfx.SU * bfx.RAD2DEG
    return P * k * bfx.SP, I * k * bfx.SI, D * k * bfx.SD


def predict_step(K, tau, kp, ki, kd, delay=0.003, T=0.25, dt=1e-5):
    """Linear small-step response of the plant the tuner believes in:
    pure delay + K/(s(tau s+1)), PID with D on measurement. Returns
    (rise_ms, overshoot_pct)."""
    n = int(T / dt)
    nd = max(1, int(delay / dt))
    buf = np.zeros(nd)
    w = acc = integ = 0.0
    prev = 0.0
    out = np.empty(n)
    for i in range(n):
        e = 1.0 - w
        integ += e * dt
        u = kp * e + ki * integ - kd * (w - prev) / dt
        prev = w
        ud = buf[i % nd]
        buf[i % nd] = u
        acc += (K * ud - acc) / tau * dt
        w += acc * dt
        out[i] = w
    t = np.arange(n) * dt
    rise = t[np.argmax(out >= 0.9)] if (out >= 0.9).any() else np.nan
    return rise * 1e3, (out.max() - 1.0) * 100


# --------------------------------------------------------------------------
# sim runs
# --------------------------------------------------------------------------

def _idle(wd, preset):
    return subprocess.Popen(
        [PB, "i", "-no", "--config", os.path.join(CFG_ROOT, "quad", preset + ".json")],
        cwd=wd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _msp_payload(ws, cmd, payload=b""):
    return bfx.msp(ws, cmd, payload)[5:-1]


def read_settings(wd, preset):
    import websocket
    proc = _idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        pid = list(_msp_payload(ws, 112))
        rc = list(_msp_payload(ws, 111))
        adv = list(_msp_payload(ws, 90))
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    return dict(pid=pid, roll_rate=rc[2], rc_rate=rc[0],
                idle=(adv[6] | adv[7] << 8) / 1e4)


def zero_roll_ff(wd, preset):
    """Set roll feedforward to 0 via read-modify-write of MSP_PID_ADVANCED
    (u16 F roll lives at bytes 32-33; read and write layouts match)."""
    import websocket
    proc = _idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        adv = bytearray(_msp_payload(ws, 94))
        old = adv[32] | adv[33] << 8
        adv[32] = adv[33] = 0
        bfx.msp(ws, 95, bytes(adv))
        bfx.msp(ws, 250)
        check = _msp_payload(ws, 94)
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    assert check[32] == 0 and check[33] == 0, "FF write failed"
    return old


# MSP_PID_ADVANCED payload read from every pr0p preset eeprom (BF defaults:
# F=0, iterm_relax RP/setpoint, abs_control 0, throttle_boost 5, ...).
BF_DEFAULT_ADV = bytes([0] * 17 + [
    60, 0, 0, 0, 80, 0, 0, 0, 0, 0, 1, 1, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0,
    40, 46, 0, 37, 20, 0, 200, 15, 100, 0, 0, 1, 65, 15, 90, 7, 100, 0,
    1, 65, 70, 5])


def write_default_adv(wd, preset):
    """Overwrite MSP_PID_ADVANCED with the presets' BF-default block."""
    import websocket
    proc = _idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        bfx.msp(ws, 95, BF_DEFAULT_ADV)
        bfx.msp(ws, 250)
        check = bytes(_msp_payload(ws, 94))
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    # byte 55 (vbat_sag_compensation) reads back 0 on the 1S HQ build
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(BF_DEFAULT_ADV, check))
            if a != b and i != 55]
    assert not diff, f"PID_ADVANCED write mismatch (idx, want, got): {diff}"


def write_roll_ff(wd, preset, F, boost, smooth):
    """Read-modify-write MSP_PID_ADVANCED: roll F (u16 at 32), ff_smooth (51),
    ff_boost (52)."""
    import websocket
    proc = _idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        adv = bytearray(_msp_payload(ws, 94))
        adv[32], adv[33], adv[51], adv[52] = F & 0xFF, F >> 8, smooth, boost
        bfx.msp(ws, 95, bytes(adv))
        bfx.msp(ws, 250)
        check = _msp_payload(ws, 94)
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    assert (check[32] | check[33] << 8, check[51], check[52]) == (F, smooth, boost), \
        "FF write failed"


def write_roll_pid(wd, preset, base_pid, P, I, D):
    import websocket
    proc = _idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        payload = bytes([P, I, D] + base_pid[3:])
        bfx.msp(ws, 202, payload)
        bfx.msp(ws, 250)
        check = list(_msp_payload(ws, 112))[:3]
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    assert check == [P, I, D], f"PID write failed: {check}"


def fly(wd, preset, ghost):
    subprocess.run([PB, "g", ghost, "--config",
                    os.path.join(CFG_ROOT, "quad", preset + ".json"), "-ff", "-no"],
                   cwd=wd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   timeout=120)
    return np.genfromtxt(os.path.join(wd, "quadstate.csv"), delimiter=",",
                         names=True)


def step_metrics(df):
    roll = -df["angvel_z"] * 180 / np.pi
    rc0 = df["rc0"]
    i0 = int(np.argmax(np.abs(rc0) > 1e-6))
    win = roll[i0:i0 + 400]
    t = np.arange(len(win)) * SIM_DT
    ss = np.median(win[250:400])
    rise = t[np.argmax(win >= 0.9 * ss)]
    ov = (win[:250].max() - ss) / ss * 100
    # settling: last time outside +/-5% band in the first 250 ms
    out = np.nonzero(np.abs(win[:250] - ss) > 0.05 * abs(ss))[0]
    settle = (out[-1] + 1) * SIM_DT if len(out) else 0.0
    return dict(rise_ms=rise * 1e3, overshoot_pct=ov, settle_ms=settle * 1e3,
                steady_dps=ss, min_alt=float(df["pos_y"].min()),
                hover_vy=float(df["vel_y"][max(0, i0 - 200):i0].mean()),
                trace=win[:250].tolist())


def rc_for_dps(dps, rc_rate, rate):
    """BF ACTUAL rates: sp = rc*center + (max-center)*rc|rc|."""
    center, mx = rc_rate * 10.0, rate * 10.0
    a, b = mx - center, center
    return (-b + np.sqrt(b * b + 4 * a * dps)) / (2 * a)


def setup(preset, eeprom=None, zero_ff=False, default_adv=False):
    """Temp workdir with the eeprom, BF settings, and a trimmed step ghost."""
    pl = simitl_plant(load_quad(preset))
    wd = tempfile.mkdtemp(prefix=f"pr0p_{preset}_")
    shutil.copy(eeprom or os.path.join(CFG_ROOT, "quad", preset + ".bin"),
                os.path.join(wd, "test.bin"))
    if default_adv:
        write_default_adv(wd, preset)
        print("  PID_ADVANCED reset to BF defaults")
    if zero_ff:
        print(f"  roll feedforward F={zero_roll_ff(wd, preset)} -> 0")
    st = read_settings(wd, preset)

    # hover throttle: motor = idle + thr*(1-idle), rc2 = 2*thr - 1
    thr = (pl["u_hover"] - st["idle"]) / (1 - st["idle"])
    hover_rc = 2 * thr - 1
    step_rc = rc_for_dps(STEP_DPS, st["rc_rate"], st["roll_rate"])
    ghost = os.path.join(wd, "ghost.json")

    def ghost_at(hrc):
        write_ghost(ghost, hover_rc=hrc, axis=0, step_value=step_rc,
                    hover_sec=1.0, step_sec=0.5, settle_sec=0.3, ramp_ms=RAMP_MS)
    ghost_at(hover_rc)
    # one hover-trim pass from the stock run's sink rate
    vy = step_metrics(fly(wd, preset, ghost))["hover_vy"]
    if abs(vy) > 0.3:
        ghost_at(hover_rc - np.clip(vy * 0.05, -0.2, 0.2))
    return pl, st, wd, ghost


def fly_tune(preset, wd, ghost, base_pid, tag, P, I, D, extra=None):
    P, I, D = (int(round(np.clip(x, 0, 255))) for x in (P, I, D))
    write_roll_pid(wd, preset, base_pid, P, I, D)
    m = step_metrics(fly(wd, preset, ghost))
    row = dict(preset=preset, tune=tag, P=P, I=I, D=D, **(extra or {}), **m)
    print(f"  {tag:10s} P{P:3d} I{I:3d} D{D:3d}  "
          f"meas rise {m['rise_ms']:5.1f} ms ov {m['overshoot_pct']:5.1f}% "
          f"settle {m['settle_ms']:5.0f} ms"
          + "".join(f" | {k} {v:.3g}" for k, v in (extra or {}).items()
                    if isinstance(v, float))
          + f" | hover vy {m['hover_vy']:+.2f} m/s")
    return row


def evaluate(preset, bandwidths_hz=(8, 12, 16, 20), zeta=0.7, delay=0.003,
             **setup_kw):
    """Original method: delay-free pole placement on the hover plant."""
    pl, st, wd, ghost = setup(preset, **setup_kw)
    P0, I0, D0 = st["pid"][:3]
    rows = [fly_tune(preset, wd, ghost, st["pid"], "stock", P0, I0, D0)]
    for f in bandwidths_hz:
        r = rp.place_poles("roll", 2 * np.pi * f, zeta=zeta, delay_s=delay, p=pl)
        P, I, D = bfx.pid_to_bf(r["kp"], r["ki"], r["kd"])
        kp, ki, kd = bf_to_pid(*(np.clip(np.round([P, I, D]), 0, 255)))
        pr, po = predict_step(pl["K"], pl["tau"], kp, ki, kd, delay=delay)
        rows.append(fly_tune(preset, wd, ghost, st["pid"], f"{f}Hz", P, I, D,
                             dict(model_pm_deg=float(r["phase_margin_deg"]),
                                  pred_rise_ms=float(pr), pred_overshoot_pct=float(po))))
    shutil.rmtree(wd, ignore_errors=True)
    return rows


def evaluate_delay(preset, ms_list=(1.8, 2.2), ident_scales=(1.0, 1.5, 2.0),
                   feedforward=True, **setup_kw):
    """Identify-then-design: fly stock and stiffer P/D copies of it, fit
    (L, setpoint smoothing, K scale) to those steps, then fly the
    delay-aware dominant-pole designs at each Ms limit. With feedforward,
    also design roll F / ff_boost (delay_pid.design_ff) for stock and each
    design and fly those last (the eeprom keeps F from then on)."""
    pl, st, wd, ghost = setup(preset, **setup_kw)
    P0, I0, D0 = st["pid"][:3]
    rows, ident = [], []
    for k in ident_scales:
        tag = "stock" if k == 1.0 else f"stock_x{k:g}"
        r = fly_tune(preset, wd, ghost, st["pid"], tag, P0 * k, I0, D0 * k)
        rows.append(r)
        ident.append((bf_to_pid(r["P"], r["I"], r["D"]), np.array(r["trace"]) / STEP_DPS))
    fit = dp.fit_delay(pl["K"], pl["tau"], ident, amp_dps=STEP_DPS)
    K = pl["K"] * fit["kscale"]
    print(f"  fit: L {fit['L']*1e3:.1f} ms, K x{fit['kscale']:.2f}, "
          f"setpoint lpf {fit['f_sp']:.0f} Hz, rms {fit['rms']:.3f}")
    for g in ident[:1]:
        print(f"  stock Ms {dp.peak_sensitivity(K, pl['tau'], fit['L'], *g[0]):.2f}")
    designs = [("stock", (P0, I0, D0), ident[0][0])]
    for ms in ms_list:
        d = dp.auto_design(K, pl["tau"], fit["L"], fit["f_sp"], ms_max=ms,
                           max_overshoot=0.25, amp_dps=STEP_DPS)
        if d is None:
            print(f"  Ms<={ms}: no feasible design")
            continue
        print(f"  Ms<={ms}: {d['f_hz']:.1f} Hz zeta {d['zeta']} alpha {d['alpha']}")
        row = fly_tune(preset, wd, ghost, st["pid"], f"delay_Ms{ms:g}", *d["bf"],
                       dict(Ms=d["Ms"], f_hz=float(d["f_hz"]),
                            pred_rise_ms=d["pred_rise_ms"],
                            pred_overshoot_pct=float(d["pred_overshoot_pct"]),
                            fit_L_ms=fit["L"] * 1e3, fit_kscale=fit["kscale"]))
        rows.append(row)
        designs.append((row["tune"], (row["P"], row["I"], row["D"]),
                        bf_to_pid(row["P"], row["I"], row["D"])))
    if feedforward:
        # FF identification: two smooth=0 steps on stock gains around the
        # plant-inverting F, with and without boost
        Fm, bm = dp.matched_ff(K, pl["tau"])
        ff_runs = []
        for F, boost in ((0.7 * Fm, 0.0), (0.7 * Fm, bm)):
            F, boost = int(round(F)), int(round(min(boost, 255)))
            write_roll_ff(wd, preset, F, boost, 0)
            r = fly_tune(preset, wd, ghost, st["pid"], f"ffid_F{F}_b{boost}", P0, I0, D0,
                         dict(F=float(F), boost=float(boost), smooth=0.0))
            rows.append(r)
            ff_runs.append((ident[0][0], F, boost, 0, np.array(r["trace"]) / STEP_DPS))
        ffit = dp.fit_ff(K, pl["tau"], fit["L"], fit["f_sp"], ff_runs, amp_dps=STEP_DPS)
        print(f"  ff fit: scale {ffit['ff_scale']:.2f}, extra delay "
              f"{ffit['L_ff']*1e3:.0f} ms, rms {ffit['rms']:.3f}")
        for tag, pid, g in designs:
            ff = dp.design_ff(K, pl["tau"], fit["L"], fit["f_sp"], g, amp_dps=STEP_DPS,
                              ff_scale=ffit["ff_scale"], L_ff=ffit["L_ff"])
            if ff is None:
                print(f"  {tag}+FF: no FF meets the overshoot cap")
                continue
            write_roll_ff(wd, preset, ff["F"], ff["boost"], ff["smooth"])
            rows.append(fly_tune(preset, wd, ghost, st["pid"], f"{tag}+FF", *pid,
                                 dict(F=float(ff["F"]), boost=float(ff["boost"]),
                                      smooth=float(ff["smooth"]),
                                      Ms=dp.peak_sensitivity(K, pl["tau"], fit["L"], *g),
                                      pred_rise_ms=ff["pred_rise_ms"],
                                      pred_overshoot_pct=ff["pred_overshoot_pct"])))
    shutil.rmtree(wd, ignore_errors=True)
    return rows


def main():
    global CFG_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--cfg-root", default=CFG_ROOT,
                    help="config dir holding quad/ motor/ propeller/ battery/")
    ap.add_argument("--eeprom", help="eeprom .bin (default <cfg-root>/quad/<preset>.bin)")
    ap.add_argument("--zero-ff", action="store_true", help="set roll feedforward to 0")
    ap.add_argument("--default-adv", action="store_true",
                    help="reset PID_ADVANCED to the presets' BF defaults first")
    ap.add_argument("--design", choices=["pole", "delay"], default="pole",
                    help="pole: original delay-free placement; delay: identify "
                         "L then dominant-pole design (delay_pid)")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    CFG_ROOT = os.path.abspath(a.cfg_root)
    os.makedirs(OUT_DIR, exist_ok=True)
    allrows = []
    for preset in a.presets:
        q = load_quad(preset)
        pl = simitl_plant(q)
        print(f"{preset}: mass {pl['mass']*1e3:.0f} g, hover u {pl['u_hover']:.2f}, "
              f"K {pl['K']:.0f} rad/s^2/u, tau {pl['tau']*1e3:.1f} ms")
        kw = dict(eeprom=a.eeprom, zero_ff=a.zero_ff, default_adv=a.default_adv)
        rows = (evaluate_delay if a.design == "delay" else evaluate)(preset, **kw)
        allrows += rows
    with open(os.path.join(OUT_DIR, a.out), "w") as f:
        json.dump(allrows, f)
    print(f"wrote {OUT_DIR}/{a.out}")


if __name__ == "__main__":
    main()
