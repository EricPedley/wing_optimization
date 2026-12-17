"""Upload a QGroundControl .plan to the FC over the ELRS backpack, patiently, then read it back.

QGC's mission transfer gives up ~1.5 s after each message, but the ELRS MAVLink uplink takes
0.3-2 s to deliver a MISSION_ITEM_INT (measured 2026-12-10), so QGC abandons the transfer
before the FC's next MISSION_REQUEST_INT arrives; its retries then send duplicates the FC aborts
on (MAV_MISSION_INVALID_SEQUENCE).  This answers each request whenever it arrives and never
answers the same request twice within DUP_WINDOW_S, so a reply crossing a re-request in flight
does not duplicate the item.  Disconnect QGC's comm link first: the backpack replies to the last
ground station that sent to it.

    uv run --with pymavlink python -m sim.fc.upload_plan ~/Documents/QGroundControl/Missions/x.plan
    ... --host 10.0.0.1 (field AP, the default) | elrs_txbp.local (home WiFi)   --dry-run
    ... --readback [x.plan]     only read the FC's stored mission (and compare it with x.plan)

Relative-altitude items need home (GPS_FIX_HOME): arm once with >= gps_rescue_min_sats, and set
gps_set_home_point_once = ON or Betaflight drops home again as soon as it is disarmed.
"""

import argparse
import json
import os
import socket
import sys
import time

os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")
from pymavlink import mavutil  # noqa: E402

mavlink = mavutil.mavlink

DUP_WINDOW_S = 4.0      # ignore a repeat request for the item we just sent, for this long
COUNT_RESEND_S = 8.0    # no request after MISSION_COUNT: send it again
STALL_S = 15.0          # nothing from the FC's mission side for this long: this attempt failed

RESULTS = {v.name: k for k, v in mavlink.enums["MAV_MISSION_RESULT"].items()}
RESULT_NAME = {k: v.name for k, v in mavlink.enums["MAV_MISSION_RESULT"].items()}


def load_plan(path):
    """[(command, frame, p1, p2, p3, p4, lat, lon, alt)] from a QGC .plan's SimpleItems."""
    with open(os.path.expanduser(path)) as f:
        plan = json.load(f)
    items = []
    for i, it in enumerate(plan["mission"]["items"]):
        if it.get("type") != "SimpleItem":
            sys.exit(f"item {i}: {it.get('type')} (a pattern / complex item) is not supported: use plain waypoints")
        p = [float("nan") if v is None else float(v) for v in it["params"]]
        items.append((it["command"], it["frame"], *p))
    return items


def describe(items):
    for s, (cmd, frame, p1, p2, p3, p4, lat, lon, alt) in enumerate(items):
        print(f"  {s}: cmd {cmd} frame {frame} lat {lat:.7f} lon {lon:.7f} alt {alt:.2f} m")


class Gcs:
    """The backpack sends to the registered GCS's port 14550 (its /mavlink page: ports.send) and
    listens on 14555: listen where QGC would (so QGC must be closed), send to the backpack."""

    def __init__(self, host, port, listen=14550):
        self.c = mavutil.mavlink_connection(f"udpin:0.0.0.0:{listen}", source_system=255,
                                            source_component=mavlink.MAV_COMP_ID_MISSIONPLANNER)
        addr = (socket.gethostbyname(host), port)
        # always to the backpack's listen port (mavutil's udpin would reply to the last source)
        self.c.write = lambda buf: self.c.port.sendto(bytes(buf), addr)
        self.last_hb = 0.0

    def tick(self):
        if time.time() - self.last_hb >= 1.0:
            self.c.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self.last_hb = time.time()

    def recv(self, types, timeout=0.2):
        self.tick()
        m = self.c.recv_match(type=types, blocking=True, timeout=timeout)
        if m is not None and m.get_type() == "STATUSTEXT":
            print(f"  FC: {m.text}")
            return None
        if m is not None and m.get_srcSystem() != 1:
            return None
        return m

    def wait_fc(self, timeout=20.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            m = self.recv(["HEARTBEAT", "STATUSTEXT"], 0.5)
            if m is not None:
                return m
        return None


def upload(g, items):
    """One attempt: the FC's MISSION_ACK result (None if it stalled)."""
    n = len(items)
    g.c.mav.mission_count_send(1, 1, n, mavlink.MAV_MISSION_TYPE_MISSION)
    t_count = t_last = time.time()
    sent = {}                                   # seq -> time last sent
    got_request = False
    while time.time() - t_last < STALL_S:
        if not got_request and time.time() - t_count > COUNT_RESEND_S:
            print("  no request yet: MISSION_COUNT again")
            g.c.mav.mission_count_send(1, 1, n, mavlink.MAV_MISSION_TYPE_MISSION)
            t_count = time.time()
        m = g.recv(["MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK", "STATUSTEXT"])
        if m is None:
            continue
        t_last = time.time()
        if m.get_type() == "MISSION_ACK":
            return m.type
        got_request = True
        s = m.seq
        if s >= n:
            print(f"  FC asked for item {s} of {n}")
            continue
        if s in sent and time.time() - sent[s] < DUP_WINDOW_S:
            continue                            # our reply is probably still in flight
        cmd, frame, p1, p2, p3, p4, lat, lon, alt = items[s]
        g.c.mav.mission_item_int_send(1, 1, s, frame, cmd, 1 if s == 0 else 0, 1, p1, p2, p3, p4,
                                      int(round(lat * 1e7)), int(round(lon * 1e7)), alt,
                                      mavlink.MAV_MISSION_TYPE_MISSION)
        print(f"  item {s} sent{' (again)' if s in sent else ''}")
        sent[s] = time.time()
    return None


def readback(g, n_expected):
    """[(lat, lon, alt, frame, command)] or None."""
    t0 = time.time()
    c = None
    while c is None and time.time() - t0 < 3 * COUNT_RESEND_S:
        g.c.mav.mission_request_list_send(1, 1, mavlink.MAV_MISSION_TYPE_MISSION)
        t1 = time.time()
        while c is None and time.time() - t1 < COUNT_RESEND_S:
            c = g.recv(["MISSION_COUNT", "STATUSTEXT"])
    if c is None:
        return None
    out = []
    for s in range(c.count):
        it = None
        for _ in range(4):
            g.c.mav.mission_request_int_send(1, 1, s, mavlink.MAV_MISSION_TYPE_MISSION)
            t1 = time.time()
            while time.time() - t1 < COUNT_RESEND_S:
                m = g.recv(["MISSION_ITEM_INT", "STATUSTEXT"])
                if m is not None and m.seq == s:
                    it = m
                    break
            if it is not None:
                break
        if it is None:
            return None
        out.append((it.x * 1e-7, it.y * 1e-7, it.z, it.frame, it.command))
    g.c.mav.mission_ack_send(1, 1, mavlink.MAV_MISSION_ACCEPTED, mavlink.MAV_MISSION_TYPE_MISSION)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?", help="the .plan to upload (omit with --readback)")
    ap.add_argument("--host", default="10.0.0.1", help="the TX backpack (10.0.0.1 = its field access point)")
    ap.add_argument("--port", type=int, default=14555)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="parse and print the plan only")
    ap.add_argument("--readback", action="store_true", help="only read the FC's stored mission (compared with plan if given)")
    a = ap.parse_args()

    if a.readback:
        items = load_plan(a.plan) if a.plan else None
        g = Gcs(a.host, a.port)
        if g.wait_fc() is None:
            sys.exit("no heartbeat from the FC: is QGC closed and the laptop on the backpack's network?")
        back = readback(g, 0)
        if back is None:
            sys.exit("readback failed")
        print(f"{len(back)} items on the FC")
        for s, (lat, lon, alt, frame, cmd) in enumerate(back):
            print(f"  {s}: cmd {cmd} frame {frame} lat {lat:.7f} lon {lon:.7f} alt {alt:.2f}")
        if items is not None:
            ok = len(back) == len(items) and all(
                abs(b[0] - i[6]) < 2e-7 and abs(b[1] - i[7]) < 2e-7 for b, i in zip(back, items))
            print("matches the plan" if ok else "DIFFERS from the plan")
            sys.exit(0 if ok else 1)
        return
    if not a.plan:
        ap.error("a .plan is required unless --readback")

    items = load_plan(a.plan)
    print(f"{len(items)} items from {a.plan}")
    describe(items)
    if a.dry_run:
        return

    g = Gcs(a.host, a.port)
    print(f"waiting for the FC via {a.host}:{a.port} ...")
    if g.wait_fc() is None:
        sys.exit("no heartbeat from the FC: is QGC's link disconnected and the laptop on the backpack's network?")

    for k in range(1, a.attempts + 1):
        print(f"upload, attempt {k}")
        r = upload(g, items)
        if r == mavlink.MAV_MISSION_ACCEPTED:
            print("accepted")
            break
        name = RESULT_NAME.get(r, "no reply (stalled)")
        print(f"  refused: {name}")
        if r == mavlink.MAV_MISSION_INVALID and items[0][1] in (mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT,
                                                                 mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT):
            print("  (relative-altitude items with no home: arm once with enough satellites; "
                  "gps_set_home_point_once = ON keeps it after disarming)")
        time.sleep(3.0)                         # let the FC's side time out before trying again
    else:
        sys.exit("upload failed")

    print("reading back ...")
    back = readback(g, len(items))
    if back is None:
        sys.exit("readback failed (the upload itself was accepted)")
    ok = len(back) == len(items) and all(
        abs(b[0] - i[6]) < 2e-7 and abs(b[1] - i[7]) < 2e-7 for b, i in zip(back, items))
    for s, (lat, lon, alt, frame, cmd) in enumerate(back):
        print(f"  {s}: cmd {cmd} frame {frame} lat {lat:.7f} lon {lon:.7f} alt {alt:.2f}")
    print("readback matches" if ok else "READBACK DIFFERS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
