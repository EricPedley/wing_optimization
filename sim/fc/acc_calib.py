"""Six-position accelerometer offset calibration for Betaflight, from the host.

    uv run --with pyserial python -m sim.fc.acc_calib [--port /dev/ttyACM0] [--save]

Betaflight's own calibration takes offsets with the board assumed level, so on an airframe
whose belly-down rest is tilted (pod_abs: ~17 deg nose-down) gravity's share on X goes into
the X offset (2026-12-05: X read 0.30 g high nose up and nose down).  Here each axis is read
pointing up and pointing down: the offset is the mean of the two, independent of how
exactly the pose is held; the scale (half the difference) is reported as a check -- Betaflight
has no gain setting, so a scale far from 1 means a bad sensor, not something to calibrate.

Readings are MSP_RAW_IMU, i.e. after the board alignment and the current acc_calibration
(sensors/acceleration.c applies the trims in body axes after aligning), so set
align_board_* first; the new trims are the current ones plus the measured offsets.
"""
import argparse
import struct
import time

import numpy as np
import serial

from sim.fc.fc_cli import CLI

ACC_1G = 2048
# two opposite poses per axis; which one reads +1 g does not matter (Betaflight's +Y is the right
# wing on this board, for one): the offset is the mean of the pair, the scale half its spread
POSES = [("nose up", 0, 0), ("nose down", 0, 1),
         ("left wing up", 1, 0), ("right wing up", 1, 1),
         ("belly down (top up)", 2, 0), ("upside down (belly up)", 2, 1)]


def msp_raw_imu(s):
    s.write(b"$M<\x00\x66\x66")
    buf, t = b"", time.time()
    while time.time() - t < 0.5:
        buf += s.read(64)
        i = buf.find(b"$M>")
        if i >= 0 and len(buf) >= i + 6 + buf[i + 3]:
            return struct.unpack("<9h", buf[i + 5:i + 5 + 18])
    return None


def average(s, seconds=2.0):
    rows = []
    t = time.time()
    while time.time() - t < seconds:
        r = msp_raw_imu(s)
        if r:
            rows.append(r[:3])
        time.sleep(0.02)
    a = np.array(rows, float)
    return a.mean(0), a.std(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--save", action="store_true", help="write acc_calibration and save (reboots)")
    a = ap.parse_args()

    c = CLI(a.port)
    cur = c.cmd("get acc_calibration")
    trims = [int(v) for v in cur.split("acc_calibration = ")[1].split()[0].split(",")[:3]]
    align = [l.strip() for l in c.cmd("get align_board").splitlines() if "=" in l]
    c.close("exit")
    time.sleep(2.0)
    print("current acc_calibration:", trims, "|", "; ".join(align))

    s = serial.Serial(a.port, 115200, timeout=0.2)
    time.sleep(0.5)
    s.reset_input_buffer()
    read = {}
    for name, axis, sign in POSES:
        input(f"\nHold it still with {name} (that axis as close to vertical as you can), then press Enter ")
        m, sd = average(s)
        if sd.max() > 40:
            print(f"  moving (std {sd.round(0)} counts) -- hold still; repeating")
            m, sd = average(s)
        read[(axis, sign)] = m
        print(f"  acc g: {np.round(m / ACC_1G, 3)}")
    s.close()

    off, scale = np.zeros(3), np.zeros(3)
    for ax in range(3):
        a0, a1 = read[(ax, 0)][ax], read[(ax, 1)][ax]
        off[ax] = 0.5 * (a0 + a1)
        scale[ax] = 0.5 * abs(a0 - a1) / ACC_1G
    new = [int(round(t + o)) for t, o in zip(trims, off)]
    print("\naxis  offset (g)  scale")
    for ax, n in enumerate("XYZ"):
        print(f"  {n}   {off[ax] / ACC_1G:+.3f}     {scale[ax]:.3f}")
    if np.any(np.abs(scale - 1) > 0.05):
        print("WARNING: a scale is more than 5% from 1 -- the sensor itself is off; offsets alone will not fix it")
    line = f"set acc_calibration = {new[0]},{new[1]},{new[2]},1"
    print("\n" + line)
    if a.save:
        c = CLI(a.port)
        print(c.cmd(line).strip().splitlines()[-1])
        c.close("save")
        print("saved (FC reboots)")
    else:
        print("(dry run: --save to write it)")


if __name__ == "__main__":
    main()
