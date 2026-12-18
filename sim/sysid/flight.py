"""A flight log and its INS replay as one 250 Hz table for the model fit.

    uv run python -m sim.sysid.flight sim/logs/20261216_170709/flight.BBL --index 3

Writes <log>.<index>.flight.npz next to the log (needs <log>.<index>.ins.npz from
sim.sysid.ins_replay).  Everything is on the INS step grid (4 ms), aero body axes (x nose,
y right wing, z belly), SI units:

  t           s from the log's first frame
  gyro        body rate, the FC's filtered gyro less the INS's gyro bias (rad/s)
  gyro_raw    the unfiltered gyro, likewise (rad/s)
  acc         specific force, the FC's accSmooth less the INS's accel bias (m/s^2)
  q           attitude, aero body -> world (w x y z), world x west, y up, z north
  vel         ground velocity, world (m/s)
  ins_wind    the INS's wind (world, m/s; from its own force model -- not used by the fit)
  elev_cmd    commanded elevon deflection {left, right}, deg, trailing edge down positive
              (servo[2] left: -(us - 1500) * 0.09; servo[3] right: (us - 1550) * 0.09)
  rpm         prop speed {right, left} (eRPM, 12-pole)
  vbat        V;  indi: the INDI box on;  phase: the INS phase (3 running);  setpoint: the
              FC's rate setpoint (deg/s, Betaflight axes);  rc: rcCommand
"""
import argparse
import os
import tempfile

import numpy as np

from sim.sysid import ins_replay

SERVO_DEG_PER_US = 0.09
SERVO_MID = {"L": 1500.0, "R": 1550.0}


def flu_to_aero(x):
    """Betaflight body axes (x nose, y left, z up) -> aero (x nose, y right, z belly)."""
    x = np.asarray(x, float).copy()
    x[..., 1] *= -1
    x[..., 2] *= -1
    return x


def build(bbl, index):
    base = os.path.splitext(bbl)[0] + f".{index:02d}"
    ins = dict(np.load(base + ".ins.npz"))
    with tempfile.TemporaryDirectory() as work:
        main, _ = ins_replay.decode(bbl, index, work)
    T = ins["t"]
    tm = main["t"].values

    def at(col):
        return np.interp(T, tm, main[col].values.astype(float))

    def last(col):                                   # zero-order hold (pulses, switches)
        i = np.clip(np.searchsorted(tm, T, side="right") - 1, 0, len(tm) - 1)
        return main[col].values[i].astype(float)

    deg = np.pi / 180
    gyro = flu_to_aero(np.stack([at(f"gyroADC[{a}]") for a in range(3)], 1)) * deg - ins["gyro_bias"]
    gyro_raw = flu_to_aero(np.stack([at(f"gyroUnfilt[{a}]") for a in range(3)], 1)) * deg - ins["gyro_bias"]
    acc = flu_to_aero(np.stack([at(f"accSmooth[{a}]") for a in range(3)], 1)) / 2048 * 9.81 - ins["acc_bias"]
    elev = np.stack([-(last("servo[2]") - SERVO_MID["L"]) * SERVO_DEG_PER_US,
                     (last("servo[3]") - SERVO_MID["R"]) * SERVO_DEG_PER_US], 1)
    rpm = np.stack([last("eRPM[0]"), last("eRPM[1]")], 1) * 100 / 6
    out = dict(t=T, gyro=gyro, gyro_raw=gyro_raw, acc=acc, q=ins["q"], vel=ins["vel"],
               ins_wind=ins["wind"], elev_cmd=elev, rpm=rpm, vbat=at("vbatLatest") / 100,
               indi=last("indiState") if "indiState" in main else np.zeros_like(T),
               phase=ins["phase"],
               setpoint=np.stack([at(f"setpoint[{a}]") for a in range(3)], 1),
               rc=np.stack([at(f"rcCommand[{a}]") for a in range(4)], 1))
    np.savez_compressed(base + ".flight.npz", **out)
    return base + ".flight.npz", out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bbl")
    ap.add_argument("--index", type=int, default=1)
    a = ap.parse_args()
    path, o = build(a.bbl, a.index)
    print(path, {k: v.shape for k, v in o.items()})
