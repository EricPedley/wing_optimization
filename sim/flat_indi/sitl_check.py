"""INDI_G_MODEL in the real SITL (SimITL + the Betaflight build), headless:
roll and pitch doublets in level flight at 10-18 m/s, through simitl-wing
replay, with the INDI eeprom (sim/wings/pod_abs_trim_indi_model.bin) as the
pilot would have it -- INDI on the AUX3 switch, off here, so the flown PID
profile flies -- and a copy with INDI always on (replay has no aux channels).

    PYTHONPATH=. uv run --with websocket-client python -m sim.flat_indi.sitl_check [--speeds 10 15 18]

Error: rms of Betaflight's gyro against the stick's rate (Betaflight ACTUAL
rates, center 70 / max 400, without its rc smoothing -- the same for both).
"""

import argparse
import os
import shutil
import tempfile

import numpy as np

from sim import load_cli
from sim import wing_tune as wt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WING = os.path.join(ROOT, "sim", "wings", "pod_abs_trim.json")
EEPROM = os.path.join(ROOT, "sim", "wings", "pod_abs_trim_indi_model.bin")
AMPS = {"roll": (0.25, 0.5), "pitch": (0.1, 0.2)}
# the pose is frozen until release; Betaflight's speed estimate starts at 0 at
# boot and settles with a ~0.6 s lag (tpa_speed_basic_delay 630), so release
# after it has (with a 1 s hold INDI saw ~half the speed, a too-small G, and
# saturated on the release transient until its watchdog handed back to PID)
HOLD = 3.0


ARM_CH5 = "aux 0 0 0 1700 2100 0 0"      # replay arms on ch5; the config arms on AUX2 (ch6)


def pid_copy(src, dst):
    """The eeprom as the pilot flies it with INDI off, arming on ch5 for replay."""
    shutil.copy(src, dst)
    _, _, errors, _ = load_cli.load(dst, [ARM_CH5])
    problems, _ = load_cli.verify_file(dst, [ARM_CH5])
    if errors or problems:
        raise RuntimeError(f"could not make the PID eeprom: {errors} {problems}")
    return dst


def always_on(src, dst, extra=()):
    shutil.copy(src, dst)
    # INDI on whatever AUX3 reads, engaged at arming (the pitch doublets never reach
    # the 30% takeoff latch; with zero setpoint and gyro during the hold it has
    # nothing to wind up)
    lines = ["aux 3 101 3 900 2100 0 0", "set indi_engage_stick = 0", ARM_CH5, *extra]
    _, _, errors, _ = load_cli.load(dst, lines)
    problems, _ = load_cli.verify_file(dst, lines)
    if errors or problems:
        raise RuntimeError(f"could not make the always-on eeprom: {errors} {problems}")
    return dst


def fly(eeprom, axis, vel, throttle):
    """vel 0: hover (nose up, from wing_tune's hover start)."""
    lead = HOLD + 0.4
    if vel > 0:
        d = wt.replay(WING, eeprom, wt.doublets(axis, throttle, AMPS[axis], lead=lead), vel=vel, hold=HOLD)
    else:
        d = wt.replay(WING, eeprom, wt.doublets(axis, throttle, (0.25, 0.5), lead=lead), start=wt.HOVER_START, hold=HOLD)
    k = {"roll": 0, "pitch": 1}[axis]
    m = d["ts"] > lead
    stick = d[f"rcCmd{k}"][m] / 500.0                   # rcCommand: +-500 full stick
    sp = np.sign(stick) * wt.actual_rate(np.abs(stick))
    g = d[f"gyro{k}"][m]
    ok = np.all(np.isfinite(g)) and np.abs(g).max() < 1500 and len(g) > 100
    return dict(ok=bool(ok), rms=float(np.sqrt(np.mean((g - sp) ** 2))), peak=float(np.abs(g).max()),
                pid=float(np.abs(d[f"pid{k}"][m]).max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speeds", nargs="*", type=float, default=[0.0, 10.0, 15.0, 18.0])   # 0 = hover
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        on = always_on(EEPROM, os.path.join(tmp, "indi_on.bin"))
        pid = pid_copy(EEPROM, os.path.join(tmp, "pid.bin"))
        print("rms rate error vs stick (deg/s), peak |gyro|, peak |PID sum|; X = diverged")
        for V in a.speeds:
            thr = wt.cruise_throttle(WING, pid, V) if V > 0 else wt.hover_throttle(WING, pid)
            for axis in ("roll", "pitch"):
                row = f"{V:4.0f} m/s {axis:5s} (throttle {thr:+.2f}):"
                for name, eep in (("PID (flown profile)", pid), ("INDI_G_MODEL", on)):
                    r = fly(eep, axis, V, thr)
                    row += f"   {name}: " + ("X" if not r["ok"] else
                                             f"{r['rms']:5.1f}  peak {r['peak']:4.0f}  sum {r['pid']:3.0f}")
                print(row, flush=True)


if __name__ == "__main__":
    main()
