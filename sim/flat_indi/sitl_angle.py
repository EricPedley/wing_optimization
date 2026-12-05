"""INDI under the angle modes in the real SITL: the hover angle (TAILSITTER
ANGLE) and the forward-flight angle (ANGLE), PID vs INDI as the inner loop,
with the mode switches of sim/fc/indi_angle_switches.txt and a 45 deg tilt
limit.

    PYTHONPATH=. uv run --with websocket-client python -m sim.flat_indi.sitl_angle [--build-only]

The sim eeprom (sim/wings/pod_abs_trim_indi_model.bin) mirrors the real FC:
its latest backup (sim/fc/backups/fc_diff_all_wing_gps_20261203.txt) with
aux 0-2 reassigned (arm on AUX2), plus sim/fc/indi_model_lines.txt and
indi_angle_switches.txt, plus only restore_lines.SIM_ONLY -- not load_cli's
sim switch layout, so the SITL flies the FC's own profile and switches.

replay has no ch7/ch8, so each test copy makes its mode always on.  The
target is Betaflight's own: angle_limit * rate(stick) / max rate (pidLevel),
in the hover frame for TAILSITTER ANGLE (pitch stick -> belly/back tilt, yaw
stick -> sideways tilt with the sign flip pidLevel is given) and in the
plain frame for ANGLE; the attitude is Betaflight's (imu.c) from the logged
rotation.
"""

import argparse
import os
import shutil
import tempfile

import numpy as np

from sim import load_cli
from sim import wing_tune as wt
from sim.fc import restore_lines as RL
from sim.mpc.plant import SIM_TO_AERO

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WING = os.path.join(ROOT, "sim", "wings", "pod_abs_trim.json")
EEPROM = os.path.join(ROOT, "sim", "wings", "pod_abs_trim_indi_model.bin")
BACKUP = os.path.join(ROOT, "sim", "fc", "backups", "fc_diff_all_wing_gps_20261203.txt")
EXTRA = [os.path.join(ROOT, "sim", "fc", f) for f in ("indi_model_lines.txt", "indi_angle_switches.txt")]
LIMIT, MAXR = 45.0, 400.0
HOLD = 3.0
SIM_EXTRA = ["set indi_watchdog = OFF"]


def fc_lines():
    extra = []
    for f in EXTRA:
        extra += open(f).read().splitlines()
    # pid_process_denom: the SITL target keeps its own (it reads back 16); the real FC's 2 is its 4 kHz loop
    # the watchdog off in the sim only (the FC keeps indi_model_lines.txt's ON): a trip hands
    # control to the PID for the rest of the flight, which hid INDI in hand-flown tests
    return (RL.lines(BACKUP, extra, drop=("aux 0 ", "aux 1 ", "aux 2 ", "set pid_process_denom"))
            + RL.SIM_ONLY + SIM_EXTRA)


def build(dst=EEPROM):
    lines = fc_lines()
    _, _, errors, _ = load_cli.load(dst, lines)
    problems, _ = load_cli.verify_file(dst, lines)
    if errors or problems:
        raise RuntimeError(f"eeprom not verified: {errors[:3]} {problems[:3]}")
    return dst


def variant(dst, mode, indi, att=True, extra=()):
    """Always-on copy: mode 'hover' | 'forward', INDI on or off; att: INDI's native
    attitude law (else INDI under Betaflight's level loop)."""
    shutil.copy(EEPROM, dst)
    lines = []
    if mode == "hover":
        lines.append("aux 1 100 2 900 2100 0 0")
    else:
        lines.append("aux 2 1 2 900 2100 0 0")
    lines.append("aux 3 101 3 900 2100 0 0" if indi else "aux 3 101 3 1700 2100 0 0")
    lines.append("set indi_engage_stick = 0")
    lines.append("aux 0 0 0 1700 2100 0 0")     # replay arms on ch5; the config arms on AUX2 (ch6)
    lines.append(f"set indi_att = {'ON' if att else 'OFF'}")
    lines += list(extra)
    _, _, errors, _ = load_cli.load(dst, lines)
    problems, _ = load_cli.verify_file(dst, lines)
    if errors or problems:
        raise RuntimeError(f"variant not verified: {errors[:3]} {problems[:3]}")
    return dst


def bf_up(d):
    """Earth-up in Betaflight body axes (x nose, y left, z top), per log row."""
    n = len(d["t"])
    R = np.stack([np.stack([d[f"r{a}{b}"] for b in range(3)], -1) for a in range(3)], 1)   # (n, 3, 3) sim body->world
    Ra = R @ SIM_TO_AERO.T                                                                # aero body -> world
    up = np.einsum("nij,i->nj", Ra, np.array([0.0, 1.0, 0.0]))                          # up in aero axes
    return np.stack([up[:, 0], -up[:, 1], -up[:, 2]], 1)


def angles(d, mode):
    """Betaflight's (roll, pitch) in degrees: imu.c's, or the hover frame's (pid.c)."""
    u = bf_up(d)
    if mode == "forward":
        roll = np.degrees(np.arctan2(u[:, 1], u[:, 2]))
        pitch = np.degrees(0.5 * np.pi - np.arccos(np.clip(-u[:, 0], -1, 1)))
    else:
        ux, uy, uz = -u[:, 2], u[:, 1], u[:, 0]
        roll = np.degrees(np.arctan2(uy, uz))
        pitch = np.degrees(0.5 * np.pi - np.arccos(np.clip(-ux, -1, 1)))
    return roll, pitch


def steps(throttle, lead, axis_stick, amp=0.5, dur=1.2):
    """Hold, then +amp, centre, -amp, centre on one stick (index into t,R,P,T,Y)."""
    rows = [[0.0, 0, 0, -1, 0], [0.5, 0, 0, -1, 0], [0.51, 0, 0, throttle, 0], [lead - 0.001, 0, 0, throttle, 0]]
    t = lead
    for v in (amp, 0.0, -amp, 0.0):
        r1 = [t, 0, 0, throttle, 0]; r1[axis_stick] = v
        r2 = [t + dur - 0.001, 0, 0, throttle, 0]; r2[axis_stick] = v
        rows += [r1, r2]
        t += dur
    return rows


def fly(eeprom, mode, axis, throttle, vel=None, amp=0.5):
    """axis: 'roll' or 'pitch' of the frame being levelled."""
    lead = HOLD + 0.4
    stick = {"forward": {"roll": 1, "pitch": 2}, "hover": {"roll": 4, "pitch": 2}}[mode][axis]
    kw = dict(start=wt.HOVER_START) if mode == "hover" else dict(vel=vel)
    d = wt.replay(WING, eeprom, steps(throttle, lead, stick, amp=amp), hold=HOLD, **kw)
    m = d["ts"] > lead
    roll, pitch = angles(d, mode)
    ang = (roll if axis == "roll" else pitch)[m]
    col = {1: "rcCmd0", 2: "rcCmd1", 4: "rcCmd2"}[stick]
    s = d[col][m] / 500.0
    rate = np.sign(s) * wt.actual_rate(np.abs(s))
    target = LIMIT * rate / MAXR
    if mode == "hover" and axis == "roll":
        target = -target                       # pidLevel gets -yaw setpoint as the hover roll command
    ok = len(ang) > 100 and np.all(np.isfinite(ang))
    e = ang - target
    settled = np.abs(target) > 1
    return dict(ok=bool(ok), rms=float(np.sqrt(np.mean(e ** 2))), peak_target=float(np.abs(target).max()),
                peak=float(np.abs(ang).max()),
                reached=float(np.median(np.abs(ang[settled]))) if settled.any() else float("nan"),
                speed_end=float(np.sqrt(d["vx"][-1] ** 2 + d["vy"][-1] ** 2 + d["vz"][-1] ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    build()
    print("wrote", EEPROM)
    if a.build_only:
        return
    with tempfile.TemporaryDirectory() as tmp:
        print("angle error vs Betaflight's target (deg rms; steps to 13 deg), median |angle| while commanded")
        for mode, vel in (("hover", None), ("forward", 15.0)):
            base = variant(os.path.join(tmp, f"{mode}_trim.bin"), mode, False)
            thr = wt.hover_throttle(WING, base) if mode == "hover" else wt.cruise_throttle(WING, base, vel)
            for axis in ("pitch", "roll"):
                row = f"{mode:7s} {axis:5s}:"
                for name, indi, att in (("PID", False, True), ("INDI+level", True, False), ("INDI att", True, True)):
                    eep = variant(os.path.join(tmp, f"{mode}_{name.replace(' ', '_')}.bin"), mode, indi, att)
                    r = fly(eep, mode, axis, thr, vel)
                    row += f"   {name}: " + ("X" if not r["ok"] else f"{r['rms']:5.1f} (held {r['reached']:4.1f})")
                print(row, flush=True)


if __name__ == "__main__":
    main()
