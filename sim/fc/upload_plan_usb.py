"""Upload a QGroundControl .plan to the FC over USB (the CLI's `waypoint` commands), then read it back.

    uv run --offline --with pyserial python -m sim.fc.upload_plan_usb [x.plan] [--save]
        [--ground-alt M] [--port /dev/ttyACMn]

Without a plan: the most recently saved one in QGC's Missions folder.  Without --save nothing is
written: it reads the GPS, prints the mission it would store and leaves the CLI (the FC reboots).

The FC stores absolute GPS altitudes, so heights relative to home need the ground's altitude at the
launch point.  Default: the median of the plane's own GPS over a few seconds, so have it on the
ground at the launch point with a good fix.  --ground-alt gives it in m instead, on the GPS's
altitude scale (what the CLI's `status` prints), which can be metres off a map's elevation.

With --save the list is read back before saving (a mismatch is not saved) and again after the
reboot.  Close QGC's serial link and the Configurator first.
"""

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
import time

import serial

from sim.fc.fc_cli import CLI

MISSIONS = os.path.expanduser("~/Documents/QGroundControl/Missions")
MIN_WP, MAX_WP = 3, 30      # rnn_policy.c's least, flight_plan.h MAX_WAYPOINTS
MIN_SATS = 8
GPS_SAMPLES = 10
MAX_SPREAD_M = 3.0          # GPS altitude moving more than this while sampled: not settled
MAX_DIST_M = 500.0          # the plane further than this from the mission: wrong ground or wrong plan
MIN_HEIGHT_M = 10.0         # sim/fc/README.md: every gate at least this far above home
WAYPOINT = 16               # MAV_CMD_NAV_WAYPOINT
ABSOLUTE, RELATIVE = (0, 5), (3, 6)     # MAV_FRAME_GLOBAL[_INT], ..._RELATIVE_ALT[_INT]


def load(path):
    """[(lat 1e-7 deg, lon 1e-7 deg, alt m, relative to home?, hold in 0.1 s)]"""
    with open(path) as f:
        items = json.load(f)["mission"]["items"]
    out = []
    for i, it in enumerate(items):
        if it.get("type") != "SimpleItem" or it["command"] != WAYPOINT:
            sys.exit(f"item {i + 1} is not a plain waypoint: not supported")
        if it["frame"] not in ABSOLUTE + RELATIVE:
            sys.exit(f"item {i + 1}: altitude frame {it['frame']} is not supported")
        hold, lat, lon, alt = it["params"][0] or 0, *it["params"][4:7]
        if any(v is None or not math.isfinite(v) for v in (lat, lon, alt)):
            sys.exit(f"item {i + 1} has no position or altitude")
        out.append((round(lat * 1e7), round(lon * 1e7), alt, it["frame"] in RELATIVE,
                    min(max(int(hold * 10), 0), 65535)))
    if not MIN_WP <= len(out) <= MAX_WP:
        sys.exit(f"{len(out)} waypoints: the firmware takes {MIN_WP} to {MAX_WP}")
    return out


def coord(v):
    return f"{'-' if v < 0 else ''}{abs(v) // 10**7}.{abs(v) % 10**7:07d}"


def dist_m(a, b):
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * math.cos(math.radians(a[0] / 1e7))) * 0.0111319


def read_gps(c):
    """(sats, lat 1e-7, lon 1e-7, alt m), or None without a fix."""
    r = c.cmd("status")
    m = re.search(r"sats: (\d+).*pos: (-?)(\d+)\.(\d{7}) (-?)(\d+)\.(\d{7}), alt: (-?[\d.]+)m", r)
    if not m:
        return None
    lat, lon = int(m[3] + m[4]), int(m[6] + m[7])
    return int(m[1]), -lat if m[2] else lat, -lon if m[5] else lon, float(m[8])


def gps_ground(c, wps):
    fixes = []
    for _ in range(GPS_SAMPLES):
        g = read_gps(c)
        if g is None:
            raise RuntimeError("no GPS fix: wait for one, or give --ground-alt")
        fixes.append(g)
        time.sleep(0.5)
    sats = min(g[0] for g in fixes)
    alts = [g[3] for g in fixes]
    spread = max(alts) - min(alts)
    away = min(dist_m(fixes[-1][1:3], w[:2]) for w in wps)
    print(f"GPS: {sats} sats, altitude {statistics.median(alts):.2f} m (moved {spread:.2f} m), "
          f"{away:.0f} m from the nearest waypoint")
    if sats < MIN_SATS:
        raise RuntimeError(f"only {sats} satellites (need {MIN_SATS})")
    if spread > MAX_SPREAD_M:
        raise RuntimeError("the GPS altitude has not settled")
    if away > MAX_DIST_M:
        raise RuntimeError("the plane is not at this mission's field")
    return statistics.median(alts)


def stored(c):
    """[(lat, lon, alt cm, speed, type, duration, pattern)] as `waypoint list` prints them."""
    return re.findall(r"^waypoint insert \d+ (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)",
                      c.cmd("waypoint list"), re.M)


def find_port():
    """The FC by its USB id: its ttyACM number can change when it reboots."""
    found = glob.glob("/dev/serial/by-id/usb-Betaflight_*")
    if len(found) > 1:
        sys.exit(f"several FCs, choose one with --port: {found}")
    return found[0] if found else None      # None: CLI's default, $FC_PORT or /dev/ttyACM0


def connect(port, timeout=0.0):
    """The CLI, checked to answer; retried for `timeout` s (after a reboot)."""
    end = time.time() + timeout
    while True:
        c = None
        try:
            c = CLI(port or find_port())
            if "Betaflight" in c.cmd("version"):
                return c
            error = "no answer from the CLI (is the plane armed?)"
        except (OSError, serial.SerialException) as e:
            error = str(e)
        if c is not None:
            c.s.close()
        if time.time() >= end:
            sys.exit(f"cannot open the FC's CLI: {error}")
        time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?", help="default: the latest in QGC's Missions folder")
    ap.add_argument("--save", action="store_true", help="store it on the FC (otherwise only show it)")
    ap.add_argument("--ground-alt", type=float, help="GPS altitude of the launch point, m (default: read the GPS)")
    ap.add_argument("--port", help="default: the Betaflight board on USB")
    a = ap.parse_args()
    plan = a.plan or max(glob.glob(os.path.join(MISSIONS, "*.plan")), key=os.path.getmtime, default=None)
    if plan is None:
        sys.exit(f"no .plan in {MISSIONS}")
    wps = load(os.path.expanduser(plan))
    print(f"{plan}: {len(wps)} waypoints")

    c = connect(a.port)
    try:
        ground = a.ground_alt if a.ground_alt is not None else gps_ground(c, wps)
        want = []
        for i, (lat, lon, alt, relative, hold) in enumerate(wps):
            absolute = alt + ground if relative else alt
            height = absolute - ground
            want.append((coord(lat), coord(lon), str(round(absolute * 100)), "0", "FLYBY", str(hold), "NONE"))
            print(f"  {i}: {coord(lat)} {coord(lon)}  {height:6.2f} m above ground ({absolute:.2f} m GPS)"
                  f"{'  LOW' if height < MIN_HEIGHT_M else ''}")
            if height <= 0:
                raise RuntimeError(f"waypoint {i} is not above the ground")
        if any(float(w[2]) / 100 - ground < MIN_HEIGHT_M for w in want):
            print(f"WARNING: waypoints under {MIN_HEIGHT_M:g} m; the RNN flies up to ~3.5 m low (sim/fc/README.md)")
        if not a.save:
            print("nothing written (add --save to store it)")
            return
        for line in ["waypoint clear"] + [f"waypoint insert {i} {' '.join(w)}" for i, w in enumerate(want)]:
            r = c.cmd(line)
            if "###ERROR" in r.upper().replace(" ", ""):
                raise RuntimeError(f"{line}: {r.strip()}")
        if stored(c) != want:
            raise RuntimeError("the FC's list differs from what was sent")
        c.close("save")
        c = None
    except RuntimeError as e:
        sys.exit(f"NOT saved: {e}")
    finally:
        if c is not None:
            c.close("exit")         # reboots: whatever was not saved is gone

    print("saved; the FC reboots, reading back ...")
    time.sleep(3.0)
    c = connect(a.port, timeout=30.0)
    ok = stored(c) == want
    c.close("exit")
    print("readback matches" if ok else "READBACK DIFFERS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
