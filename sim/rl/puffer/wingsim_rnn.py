"""The joint RNN firmware (acro + waypoints) for flying by hand in wingsim.

Writes the Betaflight config wingsim boots (sim/frontend/rnn/joint.bin) and the course wingsim draws
(sim/frontend/rnn/lap_course.json): the FC backup (sitl_rnn.EEPROM) with the real FC's switches, the
RNN ACRO box, the SITL's sensor settings, and the oblong lap as the mission, placed over the default
terrain in front of the pilot.

    uv run python -m sim.rl.puffer.wingsim_rnn            # (needs the SimITL build: SIMITL_ROOT)
    wingsim --wing pod_abs_trim --eeprom sim/frontend/rnn/joint.bin --course sim/frontend/rnn/lap_course.json --rnn

Switches (the real FC's, sim/fc/backups/fc_diff_all_20261210_slices_noosd.txt):
    ch5 (AUX1) high       ARM
    ch6 (AUX2) high       RNN: the waypoint lap (INS aligned and settled, within 8 m of the start)
    ch6 (AUX2) mid        RNN ACRO: the learned acro (no GPS needed)
    ch7 (AUX3) low / high TAILSITTER ANGLE (hover) / ANGLE (forward); mid = Betaflight acro
    ch8 (AUX4) high       INDI; with --rth M (firmware that has it, fm4b on): RNN RTH, M metres above home

    SIMITL_ROOT=<its SITL> uv run python -m sim.rl.puffer.wingsim_rnn --rth 20 --out DIR   # sim/frontend/fly_rth.sh does it
"""

import argparse
import json
import os
import shutil
import struct

import numpy as np

from sim import load_cli
from sim.rl.puffer import sitl_flight as F
from sim.rl.puffer import sitl_rnn as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "sim", "frontend", "rnn")
TERRAIN = os.path.join(ROOT, "sim", "assets", "terrain", "local.bin")

# the real FC's switches, and the RNN ACRO box on AUX2's middle (the joint firmware's 3-position switch)
REAL_AUX = ["aux 0 0 0 1700 2100 0 0", "aux 1 100 2 900 1300 0 0", "aux 2 1 2 1700 2100 0 0",
            "aux 3 101 3 1700 2100 0 0", "aux 4 102 1 1700 2100 0 0", "aux 5 103 1 1300 1700 0 0"]
# what the SITL needs beyond the FC's config (sitl_rnn.SWITCHES without its aux lines): the ideal
# accelerometer, the GPS solution over MSP, the FC's DShot and 4 kHz loop, the RNN debug channels
SITL_LINES = [l for l in S.SWITCHES if not l.startswith("aux ")]


def terrain_height(x, z, path=TERRAIN):
    """wingsim's Terrain::heightAt (bilinear on sim/terrain.py's grid; 0 off the grid)."""
    d = open(path, "rb").read()
    nx, nz = struct.unpack("<2i", d[:8])
    x0, z0, step = struct.unpack("<3f", d[8:20])
    h = np.frombuffer(d[20:20 + 4 * nx * nz], "<f4").reshape(nz, nx)
    fx, fz = (x - x0) / step, (z - z0) / step
    if fx < 0 or fz < 0 or fx >= nx - 1 or fz >= nz - 1:
        return 0.0
    ix, iz = int(fx), int(fz)
    tx, tz = fx - ix, fz - iz
    return float((h[iz, ix] * (1 - tx) + h[iz, ix + 1] * tx) * (1 - tz)
                 + (h[iz + 1, ix] * (1 - tx) + h[iz + 1, ix + 1] * tx) * tz)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--course", default="lap")
    ap.add_argument("--start", default="10,-6", help="the course's start, world x,z (m; the pilot stands at 0,0)")
    ap.add_argument("--height", type=float, default=15.0, help="the start's height above the ground there (m)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--rth", type=int, default=0, metavar="M", help="RNN RTH on ch8, hovering M metres above home")
    a = ap.parse_args()
    aux = REAL_AUX
    if a.rth:                                  # as on the FC since 12-27; home is taken at every arming
        aux = [l.replace("aux 3 101 ", "aux 3 104 ") for l in aux] + [f"set rnn_rth_alt = {a.rth}",
                                                                     "set gps_set_home_point_once = OFF"]

    if a.rth and a.course == "lap":            # the committed copy: the training data is not on every machine
        with open(os.path.join(OUT, "lap_course.json")) as f:
            c = json.load(f)
        Wl, T = np.array(c["waypoints"]), c["lapSeconds"]
    else:
        Wl, _, T = F.course(a.course)
    sx, sz = (float(v) for v in a.start.split(","))
    ground = max(terrain_height(x, z) for x, z in (Wl - Wl[0])[:, [0, 2]] + [sx, sz])
    W = Wl - Wl[0] + np.array([sx, ground + a.height, sz])

    os.makedirs(a.out, exist_ok=True)
    eep = os.path.join(a.out, "joint.bin")
    shutil.copy(os.path.join(ROOT, S.EEPROM), eep)
    lines = aux + SITL_LINES + F.waypoint_lines(W)
    if a.rth:                                  # a config from before rnn_rth_alt loses its value in the first save
        load_cli.load(eep, ["set gps_set_home_point_once = OFF"])
    _, _, errors, _ = load_cli.load(eep, lines)
    problems, _ = load_cli.verify_file(eep, [l for l in lines if not l.startswith("waypoint")])
    if errors or problems:
        raise SystemExit(f"eeprom not verified: {errors[:3]} {problems[:3]}")
    course = {"_note": f"sim.rl.puffer.wingsim_rnn --course {a.course}: the mission in joint.bin, sim world "
                       "(x, y up, z), m; the firmware engages within engageRadius of waypoint 0",
              "course": a.course, "lapSeconds": round(T, 2), "engageRadius": 500.0 if a.rth else 8.0,
              "waypoints": [[round(float(v), 3) for v in p] for p in W]}
    with open(os.path.join(a.out, "lap_course.json"), "w") as f:
        json.dump(course, f, indent=1)
    print(f"{eep}: {len(lines)} lines; course {a.course}: {len(W)} waypoints from {W[0].round(1)} "
          f"(ground {ground:.1f} m), lap {T:.1f} s")


if __name__ == "__main__":
    main()
