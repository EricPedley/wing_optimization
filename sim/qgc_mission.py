"""The latest QGroundControl mission on a wingsim site, as the RNN firmware's config and course.

    uv run --with websocket-client python -m sim.qgc_mission --site cherry_chase [--plan x.plan]

Takes the most recently saved .plan in QGC's Missions folder that lies on the site, turns its
waypoints from lat/lon into sim coordinates, and writes into --out:
  mission.bin          sim/frontend/rnn/joint.bin with the mission in it (wingsim --eeprom)
  mission_course.json  the same waypoints to draw (wingsim --course)
The saved config is booted afresh and its waypoints read back.  Nothing is redone while the plan,
the site, joint.bin and the firmware are unchanged.

Altitudes relative to home are taken above the site's ground at the plan's home position.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import re
import shutil
import socket
import struct
import sys

from sim import load_cli

ROOT = load_cli.ROOT
MISSIONS = os.path.expanduser("~/Documents/QGroundControl/Missions")
OUT = os.path.expanduser("~/.cache/wingsim")
JOINT = os.path.join(ROOT, "sim", "frontend", "rnn", "joint.bin")
FIRMWARE = os.path.join(os.path.dirname(load_cli.TOOL), "..", "..", "src", "libSimITL.so")
LAT0, LON0 = 484208769, 107112636      # SimITL's GpsData default: the sim world's origin
M_PER_E7 = 0.01113195                  # bf.cpp's geodetic map (sim z north, x west, y up)
MIN_WP, MAX_WP = 3, 32                 # rnn_policy.c rnnPolicySetCourse


class Unusable(Exception):
    pass


class Site:
    def __init__(self, name):
        self.dir = os.path.join(ROOT, "sim", "assets", "sites", name)
        with open(os.path.join(self.dir, "site.json")) as f:
            self.info = json.load(f)
        with open(os.path.join(self.dir, "local.bin"), "rb") as f:
            d = f.read()
        self.nx, self.nz, self.x0, self.z0, self.step = struct.unpack("<2i3f", d[:20])
        self.h = struct.unpack(f"<{self.nx * self.nz}f", d[20:20 + 4 * self.nx * self.nz])

    def xz(self, lat, lon):
        """As sim/site_build.py's en() and sim/terrain.py's en_to_sim()."""
        e = (lon - self.info["lon"]) * 111320.0 * math.cos(math.radians(self.info["lat"]))
        n = (lat - self.info["lat"]) * 111320.0
        a = math.radians(self.info["launchHeadingDeg"])
        return e * math.sin(a) + n * math.cos(a), e * math.cos(a) - n * math.sin(a)

    def ground(self, x, z):
        """The ground height there (bilinear), None off the map."""
        fx, fz = (x - self.x0) / self.step, (z - self.z0) / self.step
        if not (0 <= fx < self.nx - 1 and 0 <= fz < self.nz - 1):
            return None
        i, k = int(fx), int(fz)
        u, v = fx - i, fz - k
        h = lambda a, b: self.h[b * self.nx + a]
        return ((h(i, k) * (1 - u) + h(i + 1, k) * u) * (1 - v)
                + (h(i, k + 1) * (1 - u) + h(i + 1, k + 1) * u) * v)


def waypoints(path, site):
    """The plan's waypoints in sim coordinates."""
    with open(path) as f:
        mission = json.load(f)["mission"]
    home = mission.get("plannedHomePosition")
    h0 = site.ground(*site.xz(home[0], home[1])) if home else None
    if h0 is None:
        raise Unusable("its home is not on this site")
    W = []
    for i, it in enumerate(mission["items"]):
        if it.get("type") != "SimpleItem" or it["command"] != 16:
            raise Unusable(f"item {i + 1} is not a plain waypoint")
        lat, lon, alt = it["params"][4:7]
        x, z = site.xz(lat, lon)
        if site.ground(x, z) is None:
            raise Unusable(f"waypoint {i + 1} is not on this site")
        if it["frame"] in (3, 6):                      # relative to home
            y = h0 + alt
        elif it["frame"] in (0, 5):                    # above sea level
            y = alt - site.info["groundElevation"]
        else:
            raise Unusable(f"waypoint {i + 1}: altitude frame {it['frame']} is not supported")
        W.append((x, y, z))
    if not MIN_WP <= len(W) <= MAX_WP:
        raise Unusable(f"{len(W)} waypoints (the firmware takes {MIN_WP} to {MAX_WP})")
    return W


def cli_lines(W):
    c = math.cos(math.radians(LAT0 * 1e-7))
    return ["waypoint clear"] + [
        f"waypoint insert {i} {(LAT0 + round(z / M_PER_E7)) / 1e7:.7f} "
        f"{(LON0 + round(-x / (M_PER_E7 * c))) / 1e7:.7f} {round(100 * y)} 0 FLYBY 0 NONE"
        for i, (x, y, z) in enumerate(W)]


def stored(eeprom):
    """(lat, lon, alt cm) of the waypoints a fresh boot finds in the config."""
    proc = load_cli.start_sitl(eeprom)
    try:
        cli = load_cli.Cli()
        text = cli.cmd("waypoint list", timeout=6)
        cli.close()
    finally:
        proc.kill()
        proc.wait()
    return [m.groups() for m in re.finditer(r"^waypoint insert \d+ (\S+) (\S+) (-?\d+)", text, re.M)]


def digest(*paths, extra=""):
    h = hashlib.sha256(extra.encode())
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--site", default="cherry_chase")
    ap.add_argument("--plan", help="this plan, not the latest")
    ap.add_argument("--missions", default=MISSIONS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--joint", default=JOINT, help="the config the mission goes into")
    ap.add_argument("--engage-radius", type=float, default=8.0, help="how far from waypoint 0 the firmware engages (m)")
    a = ap.parse_args()

    site = Site(a.site)
    plans = [a.plan] if a.plan else sorted(glob.glob(os.path.join(a.missions, "*.plan")),
                                           key=os.path.getmtime, reverse=True)
    for plan in plans:
        try:
            W = waypoints(plan, site)
            break
        except (Unusable, KeyError, ValueError, TypeError) as e:
            print(f"mission: skipping {os.path.basename(plan)}: {e}", file=sys.stderr)
    else:
        sys.exit(f"mission: no usable plan for {a.site} in {a.plan or a.missions}")
    name = os.path.basename(plan)

    os.makedirs(a.out, exist_ok=True)
    eep, course = os.path.join(a.out, "mission.bin"), os.path.join(a.out, "mission_course.json")
    key = digest(plan, a.joint, FIRMWARE, __file__, os.path.join(site.dir, "site.json"),
                 os.path.join(site.dir, "local.bin"), extra=f"{a.site} {a.engage_radius}")
    try:
        with open(course) as f:
            if json.load(f)["key"] == key and os.path.isfile(eep):
                print(f"mission: {name} ({len(W)} waypoints)")
                return
    except (OSError, ValueError, KeyError):
        pass

    # a simulator already on the port would get the mission instead of ours
    with socket.socket() as s:
        if s.connect_ex(("localhost", load_cli.WS_PORT)) == 0:
            sys.exit(f"mission: port {load_cli.WS_PORT} is in use (another simulator running?); "
                     f"close it to load {name}")
    tmp = os.path.join(a.out, "mission_new.bin")
    shutil.copy(a.joint, tmp)
    lines = cli_lines(W)
    errors = load_cli.load(tmp, lines)[2]
    want = [tuple(ln.split()[3:6]) for ln in lines[1:]]
    got = stored(tmp)
    if errors or got != want:
        sys.exit(f"mission: {name} did not load: {errors[:3]} {len(got)} of {len(want)} waypoints read back")

    # a mission that does not end on its start is flown as a closed loop (rnnPolicySetCourse)
    drawn = W if math.dist(W[0], W[-1]) <= 1.0 else W + [W[0]]
    if os.path.exists(course):
        os.remove(course)                              # never a new config beside an old course
    os.replace(tmp, eep)
    with open(course, "w") as f:
        json.dump({"_note": f"sim.qgc_mission: {plan} on {a.site}, sim world (x, y up, z), m", "key": key,
                   "course": name, "engageRadius": a.engage_radius,
                   "waypoints": [[round(v, 3) for v in p] for p in drawn]}, f, indent=1)
    print(f"mission: {name} ({len(W)} waypoints) loaded and read back")


if __name__ == "__main__":
    main()
