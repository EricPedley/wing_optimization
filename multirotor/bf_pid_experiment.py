"""Apply pole-placed PID gains to SimITL's Betaflight via MSP and measure.

Pipeline per target (wn rad/s, zeta):
  1. place_poles -> kp/ki/kd in throttle-fraction units (rad/s domain)
  2. convert to BF P/I/D using scales regressed from a blackbox log
  3. idle sim -> MSP_SET_PID (roll only) + MSP_EEPROM_WRITE -> kill
  4. ghost full-stick roll step -> decode blackbox.bbl -> metrics

Scales (regressed in run 22:20, defaults P=45 I=80 D=30):
  axisP = P * 0.0320 * e_dps            pidSum units
  axisD = D * 2.05e-4 * (-dgyro_dps/dt) pidSum units
  axisI rate = I * 3.62e-3 * e_dps      pidSum/s
  motor_us = pidSum * 0.667             (us)
"""

import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

PB = os.path.expanduser("~/code/SimITL/build/linux/install/bin/simitl-playback")
PB_DIR = os.path.expanduser("~/code/SimITL/tools/simitl-playback")
DECODE = os.path.expanduser("~/code/blackbox-tools/obj/blackbox_decode")

# P/I/D scales are Betaflight's own (flight/pid.h PTERM/ITERM/DTERM_SCALE;
# I accumulates Ki*dT*error, D is Kd*d(gyro)/dt before d_max/TPA). The
# blackbox regression in the module docstring matched P but under-read I
# (~67x, iterm_relax freezes I during the step) and D (~2.6x, D-term
# lowpass lag), which made every pole-placed tune ask for far too much
# I and D. SU (pidSum -> motor fraction) is 1/1000 (PID_MIXER_SCALING
# over the 1000-wide motor range): the regressed 6.67e-4 left a constant
# 1.5x plant-gain error in delay_pid.fit_delay on all five pr0p presets.
SP = 0.032029   # axisP per (P * deg/s)
SD = 0.000529   # axisD per (D * deg/s^2)
SI = 0.244381   # axisI rate per (I * deg/s)
SU = 1.0e-3     # throttle fraction per pidSum unit

RAD2DEG = 180.0 / np.pi


def pid_to_bf(kp, ki, kd):
    """kp/kd: throttle-units per rad/s (per rad/s^2 for kd).
    ki: throttle-units per rad (i.e. per rad/s of error integrated over s).
    Returns BF P,I,D u8 values."""
    P = kp / (SU * SP * RAD2DEG)
    D = kd / (SU * SD * RAD2DEG)
    I = ki / (SU * SI * RAD2DEG)
    return P, I, D


def msp(ws, cmd, payload=b""):
    f = b"$M<" + bytes([len(payload), cmd]) + payload
    c = 0
    for b in f[3:]:
        c ^= b
    ws.send(f + bytes([c]))
    time.sleep(0.4)
    return ws.recv()


def set_roll_pid(P, I, D):
    """Start idle sim, set roll PID via MSP_SET_PID (items order
    roll,pitch,yaw,level,mag as triplets), save eeprom, kill sim."""
    import websocket
    proc = subprocess.Popen([PB, "i", "-no", "-ns"], cwd=PB_DIR,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        # current: roll 45/80/30, pitch 47/84/34, yaw 45/80/0, 50/75/75, 40/0/0
        payload = bytes([P, I, D, 47, 84, 34, 45, 80, 0, 50, 75, 75, 40, 0, 0])
        print("  set_pid:", msp(ws, 202, payload).hex())
        print("  eep:", msp(ws, 250).hex())
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)


def set_roll_ff(F_roll, pid=(45, 80, 30), smooth=None, boost=None):
    """Start idle sim, restore roll PID, set roll feedforward via
    MSP_SET_PID_ADVANCED, save eeprom, kill sim.

    SET_PID_ADVANCED layout (bytes consumed before each field):
      u16 u16 u16 (pid limits) | u8 | u8 (vbatPidComp)
      | u8 ff_transition | u8 | u8 u8 u8 | u16 rateAccel | u16 yawRateAccel
      | u8 angle_limit u8 | u16 u16 anti_gravity | u16
      | u8 iterm_rot u8 u8 iterm_relax u8 | u8 abs u8 throttle_boost
        u8 acro | u16 F_roll u16 F_pitch u16 F_yaw | u8
    """
    import websocket
    proc = subprocess.Popen([PB, "i", "-no", "-ns"], cwd=PB_DIR,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        # restore P/I/D (roll default 45/80/30 etc.)
        pid_payload = bytes([*pid, 47, 84, 34, 45, 80, 0, 50, 75, 75,
                             40, 0, 0])
        print("  set_pid:", msp(ws, 202, pid_payload).hex())
        adv = struct.pack(
            "<3HBB"      # pid limits + reserved + vbatPidComp
            "B"          # feedforward_transition
            "BBBB"       # dtermSetpointWeight + 3 reserved
            "HH"         # rateAccelLimit, yawRateAccelLimit
            "BB"         # angle_limit, reserved
            "HH"         # reserved, anti_gravity_gain
            "H"          # reserved (dtermSetpointWeight)
            "B"          # iterm_rotation
            "B"          # was smart_feedforward
            "BB"         # iterm_relax, iterm_relax_type
            "B"          # abs_control_gain
            "B"          # throttle_boost
            "B"          # acro_trainer_angle_limit
            "HHH"        # F roll, F pitch, F yaw
            "B",         # was antiGravityMode
            0, 0, 0, 0, 0,
            0,           # ff transition
            0, 0, 0, 0,
            0, 0,        # accel limits
            55, 0,       # angle_limit
            0, 80,       # anti_gravity_gain=80
            0,           # dtermSetpointWeight
            1,           # iterm_rotation on
            0,           # smart ff
            3, 0,        # iterm_relax RP(3), type setpoint(0)
            10,          # abs_control_gain
            0,           # throttle_boost
            27,          # acro angle limit
            F_roll, 125, 0,  # F: roll target, pitch default, yaw 0
            0)           # antiGravityMode
        # API1.41+ tail: d_max r/p/y, d_max_gain, d_max_advance,
        # integrated_yaw, yaw_relax | iterm_relax_cutoff |
        # motor_output_limit, auto_profile_cell_count, dyn_idle_min_rpm |
        # ff_averaging, ff_smooth, ff_boost, ff_max_rate_limit,
        # ff_jitter, vbat_sag, thrust_linear  (values read from MSP 94)
        adv += bytes([0, 46, 0, 37, 20, 0, 200,   # 1.41 block (copied)
                      15,                          # iterm_relax_cutoff
                      100, 0, 0,                   # 1.43 block
                      1,                           # ff_averaging
                      25 if smooth is None else smooth,
                      15 if boost is None else boost,
                      90,                          # ff_max_rate_limit
                      7,                           # ff_jitter_factor
                      0, 0])                       # vbat_sag, thrust_linear
        print("  set_adv:", msp(ws, 95, adv).hex())
        print("  eep:", msp(ws, 250).hex())
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)


GHOST = os.environ.get("GHOST", "/tmp/ghost_full.json")


def run_step(tag):
    for f in ("blackbox.bbl", "blackbox.01.csv"):
        p = os.path.join(PB_DIR, f)
        if os.path.exists(p):
            os.remove(p)
    subprocess.run([PB, "g", GHOST,
                    "--config", "config/quad/hq-51mm-micro.json",
                    "-ff", "-no"],
                   cwd=PB_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([DECODE, "blackbox.bbl"], cwd=PB_DIR,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    src = os.path.join(PB_DIR, "blackbox.01.csv")
    dst = os.path.expanduser(
        f"~/code/wing_optimization/quad_design_outputs/step_response/{tag}.csv")
    subprocess.run(["cp", src, dst])
    return dst


def metrics(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    t = (df["time (us)"] - df["time (us)"].iloc[0]) / 1e6
    sp = df["setpoint[0]"].to_numpy()
    g = df["gyroADC[0]"].to_numpy()
    i = np.argmax(np.abs(sp) > 50)
    t0 = t.iloc[i]
    win = (t.to_numpy() > t0) & (t.to_numpy() < t0 + 0.7)
    spv = np.median(sp[(t.to_numpy() > t0 + 0.3) & (t.to_numpy() < t0 + 0.6)])
    w = g[win]
    tw = t.to_numpy()[win] - t0
    rise = tw[np.argmax(w >= 0.9 * spv)]
    peak = w.max()
    ss = np.median(w[tw > 0.3])
    ov = (peak - spv) / spv * 100
    return dict(rise_ms=rise * 1e3, overshoot_pct=ov, steady=ss,
                setpoint=spv)


def main():
    import os as _os
    tag_extra = _os.path.basename(GHOST).replace("ghost_", "").replace(".json", "")
    if _os.environ.get("GRID"):
        grid(tag_extra)
        return
    for F, smooth, boost in ((128, 0, 19), (128, 0, 0), (0, 25, 15)):
        print(f"F={F} smooth={smooth} boost={boost} (default P45/I80/D30)")
        set_roll_ff(F, smooth=smooth, boost=boost)
        csv = run_step(f"step_F{F}_s{smooth}_b{boost}_{tag_extra}")


def grid(tag_extra):
    """Sweep (wc rad/s, PM deg) margin-designed gains on roll, FF off."""
    sys.path.insert(0, os.path.expanduser("~/code/wing_optimization"))
    from multirotor.rate_plant import design_margins

    SU, SP, SD, SI = 6.67e-4, 0.0320, 2.05e-4, 3.62e-3
    rows = []
    for wc, pm in ((40, 70), (60, 70)):
        r = design_margins("roll", wc, pm, ki=80*SU*SI*57.3,
                           delay_s=3e-3)
        P, I, D = pid_to_bf(r["kp"], r["ki"], r["kd"])
        for Dmod in (D, D // 2):
            P = int(round(np.clip(P, 0, 255)))
            Dm = int(round(np.clip(Dmod, 0, 255)))
            I = 80
            print(f"wc={wc} PM={pm} Dmod={Dm}: kp={r['kp']:.3f} "
                  f"kd={r['kd']:.5f} -> P={P} I={I} D={Dm}")
            set_roll_ff(0, pid=(P, I, Dm))
            csv = run_step(f"margin_wc{wc}_pm{pm}_d{Dm}_{tag_extra}")
            m = metrics(csv)
            m.update(wc=wc, pm=pm, P=P, D=Dm)
            rows.append(m)
        print(f"  -> rise={m['rise_ms']:.0f}ms "
              f"overshoot={m['overshoot_pct']:.0f}% "
              f"steady={m['steady']:.0f}dps")
    print("\n=== grid summary ===")
    for m in rows:
        print(f"wc={m['wc']} PM={m['pm']} P={m['P']} D={m['D']}: "
              f"rise={m['rise_ms']:.0f}ms ov={m['overshoot_pct']:.0f}%")


if __name__ == "__main__":
    main()
