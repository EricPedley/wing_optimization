"""MAVLink against the SITL as against the real link: the radio side of ELRS MAVLink mode
(the RX hands the FC RC_CHANNELS_OVERRIDE and passes the ground station's traffic both
ways) without the ELRS framing, on a SITL UART's websocket (port 5760 + UART index + 1).

    # the link test: RC over MAVLink, mission upload / readback, the RNN switch's replies
    SIMITL_ROOT=<wt> PYTHONPATH=. uv run --with websocket-client --with pymavlink python -m sim.fc.mavlink_sitl linktest

    # QGroundControl on the SITL: a TCP server QGC connects to (Comm Links: TCP, localhost:5770)
    ... python -m sim.fc.mavlink_sitl bridge [--ws-port 5762] [--tcp-port 5770]

The FC side is Betaflight's own code (rx/mavlink.c, telemetry/mavlink.c, mavlink_mission.c):
the same lines configure the real FC (rx_uart = UART3 there; MAVLINK_RX_LINES).
"""

import argparse
import os
import socket
import subprocess
import tempfile
import threading
import time

os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")
from pymavlink import mavutil  # noqa: E402

mavlink = mavutil.mavlink

# Betaflight's MAVLink RX (ELRS MAVLink mode), telemetry on the same port; the real FC's RX is UART3
# (the SITL's eeprom has RX_MSP on, which wins over a serial RX: off here; the FC has none)
MAVLINK_RX_LINES = ["feature -RX_MSP", "feature RX_SERIAL", "set serialrx_provider = MAVLINK", "set rx_uart = UART2",
                    "feature TELEMETRY"]
# MAVLink telemetry only (the sim's own RC), for a flight whose pilot is the simulator's
MAVLINK_TLM_LINES = ["feature TELEMETRY", "set telemetry_1_protocol = MAVLINK", "set telemetry_1_uart = UART2"]
UART2_WS = 5762


class Link:
    """A MAVLink endpoint on a SITL UART's websocket: our side is the ground station (sysid 255)
    and, with rc=True, also the ELRS RX (RC_CHANNELS_OVERRIDE at 50 Hz)."""

    def __init__(self, port=UART2_WS, rc=False, timeout=30.0):
        import websocket
        t0 = time.time()
        while True:
            try:
                self.ws = websocket.create_connection(f"ws://localhost:{port}", timeout=5)
                break
            except (OSError, websocket.WebSocketException):
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.2)
        self.mav = mavlink.MAVLink(self, srcSystem=255, srcComponent=mavlink.MAV_COMP_ID_MISSIONPLANNER)
        self.lock = threading.Lock()
        self.msgs = []                      # everything received, in order
        self.text = []                      # STATUSTEXTs
        self.hb = None                      # the FC's last HEARTBEAT
        self.rc = [1500] * 8                # PWM us, AETR + AUX1..4
        self.rc[2] = 1000
        self.running = True
        self.raw = []                       # raw bytes from the FC (the QGC bridge forwards them)
        threading.Thread(target=self._rx, daemon=True).start()
        threading.Thread(target=self._hb, daemon=True).start()
        if rc:
            threading.Thread(target=self._rc, daemon=True).start()

    # pymavlink writes encoded frames here
    def write(self, b):
        with self.lock:
            self.ws.send_binary(bytes(b))

    def send_raw(self, b):
        with self.lock:
            self.ws.send_binary(bytes(b))

    def _rx(self):
        self.ws.settimeout(0.2)
        while self.running:
            try:
                op, data = self.ws.recv_data()
            except Exception:
                continue
            if not data:
                continue
            self.raw.append(bytes(data))
            try:
                ms = self.mav.parse_buffer(bytes(data)) or []
            except mavlink.MAVError:
                continue
            for m in ms:
                self.msgs.append(m)
                t = m.get_type()
                if t == "HEARTBEAT" and m.get_srcSystem() == 1:
                    self.hb = m
                elif t == "STATUSTEXT":
                    self.text.append((time.time(), m.text))
                    print(f"  FC: {m.text}", flush=True)

    def _hb(self):
        while self.running:
            self.mav.heartbeat_send(mavlink.MAV_TYPE_GCS, mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            time.sleep(1.0)

    def _rc(self):
        while self.running:
            self.mav.rc_channels_override_send(1, 1, *self.rc)
            time.sleep(0.02)

    def close(self):
        self.running = False
        time.sleep(0.3)
        self.ws.close()

    def wait(self, typ, timeout=5.0, cond=lambda m: True, since=0):
        """The first message of type typ (after index since) meeting cond."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            for m in self.msgs[since:]:
                if m.get_type() == typ and cond(m):
                    return m
            time.sleep(0.05)
        return None

    def armed(self):
        return bool(self.hb and self.hb.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)

    # --- the mission protocol, as a ground station runs it ---------------------------------

    def upload(self, wps, frame=mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, timeout=3.0):
        """wps: [(lat deg, lon deg, alt m)]: MISSION_COUNT, then each MISSION_ITEM_INT the FC
        requests; the FC's MISSION_ACK type (MAV_MISSION_ACCEPTED = 0)."""
        n0 = len(self.msgs)
        self.mav.mission_count_send(1, 1, len(wps), mavlink.MAV_MISSION_TYPE_MISSION)
        sent = set()
        t0 = time.time()
        i = n0
        while time.time() - t0 < timeout * (len(wps) + 1):
            while i < len(self.msgs):
                m = self.msgs[i]
                i += 1
                t = m.get_type()
                if t in ("MISSION_REQUEST_INT", "MISSION_REQUEST"):
                    s = m.seq
                    lat, lon, alt = wps[s]
                    self.mav.mission_item_int_send(1, 1, s, frame, mavlink.MAV_CMD_NAV_WAYPOINT, 0, 1,
                                                   0, 0, 0, float("nan"), int(round(lat * 1e7)),
                                                   int(round(lon * 1e7)), alt, mavlink.MAV_MISSION_TYPE_MISSION)
                    sent.add(s)
                elif t == "MISSION_ACK":
                    return m.type, sorted(sent)
            time.sleep(0.01)
        return None, sorted(sent)

    def download(self, timeout=3.0):
        """MISSION_REQUEST_LIST, then each item: [(lat, lon, alt m, frame, command)]."""
        n0 = len(self.msgs)
        self.mav.mission_request_list_send(1, 1, mavlink.MAV_MISSION_TYPE_MISSION)
        c = self.wait("MISSION_COUNT", timeout, since=n0)
        if c is None:
            return None
        out = []
        for s in range(c.count):
            n1 = len(self.msgs)
            self.mav.mission_request_int_send(1, 1, s, mavlink.MAV_MISSION_TYPE_MISSION)
            it = self.wait("MISSION_ITEM_INT", timeout, cond=lambda m, s=s: m.seq == s, since=n1)
            if it is None:
                return out
            out.append((it.x * 1e-7, it.y * 1e-7, it.z, it.frame, it.command))
        self.mav.mission_ack_send(1, 1, mavlink.MAV_MISSION_ACCEPTED, mavlink.MAV_MISSION_TYPE_MISSION)
        return out


def sitl_eeprom(dst, extra):
    """The RNN test eeprom (sitl_rnn.SWITCHES) plus these lines."""
    from sim import load_cli
    from sim.rl.puffer import sitl_rnn as S
    S.variant(dst)
    _, _, errors, _ = load_cli.load(dst, extra)
    if errors:
        raise RuntimeError(f"eeprom lines not loaded: {errors[:3]}")
    return dst


def start_flight(tmp, eeprom, plan, rc_mavlink, extra_args=(), logms=50):
    """simitl-wing flight, paced to the wall clock, its log to tmp/flight.csv."""
    from sim import wing_tune as wt
    from sim.rl.puffer import sitl_rnn as S
    pp = os.path.join(tmp, "plan.csv")
    with open(pp, "w") as f:
        f.writelines(",".join(f"{v:.3f}" for v in r) + "\n" for r in plan)
    env = dict(os.environ, RNN_POLICY="1", RNN_TEST_START="0")
    if rc_mavlink:
        env["RC_SOURCE"] = "mavlink"
    log = open(os.path.join(tmp, "flight.csv"), "w")
    cmd = [wt.TOOL, "flight", "--wing", os.path.abspath(S.WING), "--eeprom", eeprom, "--plan", pp,
           "--realtime", "--logms", str(logms), *extra_args]
    return subprocess.Popen(cmd, cwd=tmp, stdout=log, stderr=subprocess.DEVNULL, env=env)


def course_geo(height=12.0, start=(10.0, -6.0), course="lap"):
    """The test course's waypoints as (lat, lon, relative alt), from the sim world (x west, z north)."""
    import numpy as np
    from sim.rl.puffer.sitl_flight import LAT0, LON0, M_PER_E7, course as load_course
    Wl, _, _ = load_course(course)
    W = Wl - Wl[0] + np.array([start[0], height, start[1]])
    cos0 = np.cos(np.radians(LAT0 * 1e-7))
    geo = [((LAT0 + z / M_PER_E7) * 1e-7, (LON0 - x / (M_PER_E7 * cos0)) * 1e-7, float(y)) for x, y, z in W]
    return W, geo


def linktest(a):
    """RC over MAVLink, the mission protocol, the RNN switch's replies -- on the ground."""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        eep = sitl_eeprom(os.path.join(tmp, "fly.bin"), MAVLINK_RX_LINES + ["waypoint clear"])
        proc = start_flight(tmp, eep, [(0, 0, 0, 0, 0), (a.dur, 0, 0, 0, 0)], rc_mavlink=True)
        try:
            L = Link(UART2_WS, rc=True)
            hb = L.wait("HEARTBEAT", 20, cond=lambda m: m.get_srcSystem() == 1)
            check("heartbeat from the FC", hb is not None, f"(type {hb.type if hb else None}, autopilot {hb.autopilot if hb else None})")
            _, geo = course_geo()
            # QGC's default frame needs home, set at arming (or the gyro-calibration sticks)
            r, _ = L.upload(geo)
            check("relative-alt mission refused before home", r not in (None, mavlink.MAV_MISSION_ACCEPTED), f"(ack {r})")
            time.sleep(6.0)                      # the boot grace, the GPS fix
            L.rc[4] = 2000                       # arm (AUX1), throttle low
            t0 = time.time()
            while not L.armed() and time.time() - t0 < 10:
                time.sleep(0.1)
            check("armed over MAVLink RC", L.armed())
            r, sent = L.upload(geo)
            check("mission upload accepted", r == mavlink.MAV_MISSION_ACCEPTED, f"(ack {r}, {len(sent)}/{len(geo)} items requested)")
            back = L.download()
            same = back is not None and len(back) == len(geo) and all(
                abs(b[0] - g[0]) < 2e-7 and abs(b[1] - g[1]) < 2e-7 for b, g in zip(back, geo))
            check("readback matches", same, f"({0 if back is None else len(back)} items)")
            n0 = len(L.text)
            L.rc[6] = 2000                       # the RNN switch (AUX3)
            time.sleep(1.5)
            replies = [t for _, t in L.text[n0:]]
            check("RNN switch refused on the ground", any("RNN refused" in t for t in replies), f"({replies})")
            L.rc[6] = 1000
            L.rc[4] = 1000
            time.sleep(1.0)
            check("disarmed", not L.armed())
            L.close()
        finally:
            proc.terminate()
            proc.wait()
    print("link test", "PASSED" if ok else "FAILED")
    return ok


def bridge(a):
    """QGC <-> the SITL UART: a TCP server on tcp_port forwarding both ways."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.tcp_port))
    srv.listen(1)
    print(f"waiting for QGC on tcp://127.0.0.1:{a.tcp_port} (SITL ws {a.ws_port})", flush=True)
    import websocket
    while True:
        c, _ = srv.accept()
        ws = websocket.create_connection(f"ws://localhost:{a.ws_port}")
        print("QGC connected", flush=True)
        stop = threading.Event()

        def up():
            while not stop.is_set():
                d = c.recv(4096)
                if not d:
                    stop.set()
                    break
                ws.send_binary(d)

        threading.Thread(target=up, daemon=True).start()
        ws.settimeout(0.2)
        while not stop.is_set():
            try:
                _, d = ws.recv_data()
                if d:
                    c.sendall(d)
            except websocket.WebSocketTimeoutException:
                continue
            except OSError:
                break
        c.close()
        ws.close()
        print("QGC disconnected", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lt = sub.add_parser("linktest")
    lt.add_argument("--dur", type=float, default=40.0)
    br = sub.add_parser("bridge")
    br.add_argument("--ws-port", type=int, default=UART2_WS)
    br.add_argument("--tcp-port", type=int, default=5770)
    a = ap.parse_args()
    if a.cmd == "linktest":
        raise SystemExit(0 if linktest(a) else 1)
    bridge(a)


if __name__ == "__main__":
    main()
