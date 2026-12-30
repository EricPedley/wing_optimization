"""A whole flight in SITL, as the real one will go: the course as a mission
(flightPlanConfig waypoints, geodetic; --mavlink: uploaded over MAVLink after
arming, as from QGC), power-up on the ground, a hand launch at an arbitrary
angle (--ground: a takeoff), the pilot model flies some manoeuvres in
TAILSITTER ANGLE while the firmware's estimator finds its heading and settles, flies to the course's
start and flips the RNN switch; the policy flies the lap and the pilot turns
it off (simitl-wing flight; flight/rnn_policy.c).

    SIMITL_ROOT=<wt> PYTHONPATH=. uv run --with websocket-client python -m sim.rl.puffer.sitl_flight \
        [--course lap|test40:3] [--w20 4 --seed 1] [--yaw-off 0] [--height 12]

The firmware sees no truth: the INS runs on the SITL's IMU and its emulated M10
(gpsSol via the MSP provider), the elevons through its servo model, the rpm from
DShot telemetry.  Reported: when the INS levelled, found its heading, settled;
whether the policy engaged and handed back; the gates crossed (true position,
ts_wp.h's crossing) and their miss distances.
"""

import argparse
import os
import struct
import subprocess
import tempfile
import time

import numpy as np

from sim import load_cli
from sim import wing_tune as wt
from sim.mpc.plant import qrot
from sim.rl.puffer import bench as B
from sim.rl.puffer import sitl_rnn as S

COURSES = os.path.join(B.PUFFER5, "ocean/tailsitter/courses")
LAT0, LON0, ALT0 = 484208769, 107112636, 0     # SimITL's GpsData default: the sim world's origin
M_PER_E7 = 0.01113195


def records(path):
    d = open(path, "rb").read()
    out, o = {}, 0
    while o < len(d):
        n = struct.unpack("<i", d[o:o + 4])[0]
        nm = d[o + 4:o + 4 + n].decode()
        c = struct.unpack("<i", d[o + 4 + n:o + 8 + n])[0]
        out[nm] = np.frombuffer(d[o + 8 + n:o + 8 + n + 8 * c], "<f8")
        o += 8 + n + 8 * c
    return out


def course(spec):
    """(waypoints (n, 3) lap frame, start state, the lap's duration): 'lap' (tailsitter.dat) or 'test40:i'."""
    if spec == "lap":
        r, pre = records(B.DATA), ""
    else:
        name, i = spec.split(":")
        r, pre = records(os.path.join(COURSES, name + ".dat")), f"c{int(i)}_"
    n = int(r[pre + "n_wp"][0])
    return r[pre + "wp"].reshape(n, 3), r[pre + "start_x"], float(r[pre + "wp_t"][-1])


def normals(P):
    """ts_wp.h's gate normals: the chord of the neighbours, wrapping the finish onto gate 1."""
    n, N = len(P), np.zeros_like(P)
    for i in range(n):
        ip, inn = (n - 2 if i == 0 else i - 1), (1 if i == n - 1 else i + 1)
        v = P[inn] - P[ip]
        if np.linalg.norm(v) < 1e-6:
            v = P[i] - P[ip]
        N[i] = v / (np.linalg.norm(v) + 1e-12)
    return N


def waypoint_lines(W):
    """CLI waypoint lines for sim-world positions W (x west, y up, z north: bf.cpp's geodetic map)."""
    cos0 = np.cos(np.radians(LAT0 * 1e-7))
    out = ["waypoint clear"]
    for i, (x, y, z) in enumerate(W):
        lat = LAT0 + int(round(z / M_PER_E7))
        lon = LON0 + int(round(-x / (M_PER_E7 * cos0)))
        out.append(f"waypoint insert {i} {lat / 1e7:.7f} {lon / 1e7:.7f} {int(round(ALT0 + 100 * y))} 0 FLYBY 0 NONE")
    return out


def parse_log(text):
    L = text.splitlines()
    h = next(i for i, l in enumerate(L) if l.startswith("t,armed"))
    cols = L[h].split(",")
    a = np.array([[float(v) for v in r.split(",")] for r in L[h + 1:]
                  if r[:1].isdigit() and r.count(",") == len(cols) - 1])
    d = {c: a[:, i] for i, c in enumerate(cols)}
    d["ts"] = d["t"] - 5.5
    return d


def fly(W, yaw0, plan, w20=0.0, wind_dir=0.0, seed=1, logms=20, hand=None, mavlink=False, extra_lines=()):
    """hand: (tilt deg, launch s) -- hand-held, thrown; mavlink: the course uploaded over MAVLink
    after arming (in real time, as from QGC) instead of written into the eeprom."""
    args = ["--yaw0", f"{yaw0:.2f}", "--w20", str(w20), "--wind-dir", str(wind_dir), "--seed", str(seed)]
    if hand is not None:
        args += ["--hand", f"{hand[0]:.1f},{hand[1]:.2f}"]
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "fly.bin")
        if mavlink:
            from sim.fc import mavlink_sitl as M
            M.sitl_eeprom(eep, M.MAVLINK_TLM_LINES + ["waypoint clear"])
            proc = M.start_flight(tmp, eep, plan, rc_mavlink=False, extra_args=args, logms=logms)
            try:
                L = M.Link(M.UART2_WS)
                t0 = time.time()
                while not L.armed() and time.time() - t0 < 30:
                    time.sleep(0.1)
                time.sleep(0.5)
                cos0 = np.cos(np.radians(LAT0 * 1e-7))
                geo = [((LAT0 + z / M_PER_E7) * 1e-7, (LON0 - x / (M_PER_E7 * cos0)) * 1e-7, float(y)) for x, y, z in W]
                r, _ = L.upload(geo)
                print(f"mission upload over MAVLink: ack {r} ({'accepted' if r == 0 else 'NOT accepted'})", flush=True)
                proc.wait()
                L.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            return parse_log(open(os.path.join(tmp, "flight.csv")).read())
        S.variant(eep)
        _, _, errors, _ = load_cli.load(eep, waypoint_lines(W) + list(extra_lines))
        if errors:
            raise RuntimeError(f"waypoints not loaded: {errors[:3]}")
        pp = os.path.join(tmp, "plan.csv")
        with open(pp, "w") as f:
            f.writelines(",".join(f"{v:.3f}" for v in r) + "\n" for r in plan)
        cmd = [wt.TOOL, "flight", "--wing", os.path.abspath(S.WING), "--eeprom", eep, "--plan", pp,
               "--logms", str(logms), *args]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=1800,
                             env=dict(os.environ, RNN_POLICY="1", RNN_TEST_START="0")).stdout
    return parse_log(out)


def gates(W, P):
    """The gates crossed along path P (n, 3), in course order from gate 1, as the firmware
    advances them: [(index, miss m)]."""
    N, n = normals(W), len(W)
    g, out = 1, []
    # past any gate whose plane the start is already beyond (ts_wp.h wp_gate_at)
    for _ in range(3):
        if (P[0] - W[g]) @ N[g] < 0:
            break
        g = g + 1 if g + 1 < n else 1
    for k in range(1, len(P)):
        s0, s1 = (P[k - 1] - W[g]) @ N[g], (P[k] - W[g]) @ N[g]
        if s0 < 0 <= s1:
            f = -s0 / (s1 - s0)
            out.append((g, float(np.linalg.norm(P[k - 1] + f * (P[k] - P[k - 1]) - W[g]))))
            # the next, past any close one already behind (ts_wp.h wp_advance)
            g = g + 1 if g + 1 < n else 1
            for _ in range(2):
                if (P[k] - W[g]) @ N[g] < 0 or np.sum((P[k] - W[g]) ** 2) > 16.0:
                    break
                g = g + 1 if g + 1 < n else 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--course", default="lap")
    ap.add_argument("--height", type=float, default=12.0, help="the start's height above the takeoff spot (m)")
    ap.add_argument("--start", default="10,-6", help="the start's offset from the takeoff spot, world x,z (m)")
    ap.add_argument("--yaw-off", type=float, default=0.0, help="the pilot's heading off the course's start heading (deg)")
    ap.add_argument("--w20", type=float, default=0.0)
    ap.add_argument("--wind-dir", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--engage", type=float, default=40.0, help="when the pilot flips the RNN switch (s from arming)")
    ap.add_argument("--stay", type=float, default=3.0, help="s in RNN mode after the lap's nominal time (a slower policy's hover)")
    ap.add_argument("--hand-tilt", type=float, default=60.0, help="hand launch: held up to this far from nose-up (deg)")
    ap.add_argument("--ground", action="store_true", help="take off from the ground (nose up) instead of a hand launch")
    ap.add_argument("--then-acro", type=float, default=0.0, help="(joint firmware) after the lap, s of RNN ACRO "
                    "(the switch from high straight to mid) on an acro pilot's sticks")
    ap.add_argument("--then-bf", action="store_true", help="--then-acro with Betaflight's acro instead (the comparison)")
    ap.add_argument("--mavlink", action="store_true", help="upload the course over MAVLink after arming (real time)")
    a = ap.parse_args()

    Wl, xs, T = course(a.course)
    sx, sz = (float(v) for v in a.start.split(","))
    W = Wl - Wl[0] + np.array([sx, a.height, sz])
    # the course's start heading: the hover's belly (aero z) in the world
    bel = np.asarray(qrot(xs[6:10]))[:, 2]
    yaw0 = np.degrees(np.arctan2(bel[0], bel[2])) + a.yaw_off
    st = W[0]
    # the pilot: take off, a few manoeuvres (the estimator's heading), to the start, the switch
    te = a.engage
    plan = [(0, 0, 0, 0, 0), (1, 0, 4, 0, 0), (7, 3, 5, 3, 0), (12, -3, 6, 0, 0), (17, 0, 6, -3, 0),
            (20, st[0], st[1], st[2], 0), (te, st[0], st[1], st[2], 1),
            (te + T + a.stay, st[0], st[1], st[2], 0), (te + T + a.stay + 6, st[0], st[1], st[2], 0)]
    extra = []
    if a.then_acro > 0:
        # the switch straight from the waypoints (high) to RNN ACRO (mid; the joint firmware), an acro
        # pilot's sticks (simitl-wing plan rnn 2), then off; the pilot model holds the start after
        from sim.rl.puffer.sitl_acro import ACRO_SWITCH
        extra = ACRO_SWITCH
        plan = plan[:-2] + [(te + T, st[0], st[1], st[2], 3 if a.then_bf else 2, a.seed), (te + T + a.then_acro, st[0], st[1], st[2], 0),
                            (te + T + a.then_acro + 9, st[0], st[1], st[2], 0)]
    d = fly(W, yaw0, plan, a.w20, a.wind_dir, a.seed, hand=None if a.ground else (a.hand_tilt, 1.0),
            mavlink=a.mavlink, logms=50 if a.mavlink else 20, extra_lines=extra)
    ts, f = d["ts"], d["dbg4"].astype(int)
    phase, settled, active = f // 100, (f // 10) % 10, f % 10
    when = lambda m: f"{ts[np.argmax(m)]:.1f} s" if m.any() else "never"
    print(f"course {a.course} ({len(W)} waypoints, lap {T:.1f} s), start {st.round(1)}, yaw off {a.yaw_off:+.0f} deg, "
          f"W20 {a.w20} m/s seed {a.seed}")
    print(f"INS: AHRS {when(phase >= 2)}, heading found {when(phase >= 3)}, settled {when(settled == 1)}; "
          f"policy engaged {when(active == 1)}, active for {active.sum() * (ts[1] - ts[0]):.1f} s")
    P = np.c_[d["posx"], d["posy"], d["posz"]]
    on = (active == 1) & ((f // 1000) % 10 == 0)      # (the waypoint task: the joint firmware's acro is task 1)
    if on.any():
        i0 = np.argmax(on)
        i1 = i0 + np.argmin(on[i0:]) if not on[i0:].all() else len(on)
        g = gates(W, P[i0:i1])
        e = (np.c_[d["dbg0"], d["dbg1"], d["dbg2"]] / 100)[i0:i1]
        print(f"lap: {len(g)} gates (of {len(W) - 1}), miss median {np.median([m for _, m in g]) if g else np.nan:.2f} "
              f"max {max([m for _, m in g]) if g else np.nan:.2f} m; lowest {P[i0:i1, 1].min():.1f} m; "
              f"INS error rms {np.sqrt((e ** 2).mean(0)).round(2)} m, heading {np.sqrt(((d['dbg3'][i0:i1] / 10) ** 2).mean()):.1f} deg")
        if i1 < len(on):
            print(f"handed back at {ts[i1]:.1f} s; the pilot holds the start: final pos {P[-1].round(1)}")
    if a.then_acro > 0:
        task = (f // 1000) % 10
        ac = (task == 1) & (active == 1)
        if a.then_bf:
            print(f"Betaflight acro from {te + T:.1f} s: lowest {P[(ts >= te + T) & (ts < te + T + a.then_acro), 1].min():.1f} m; "
                  f"on the ground after: {bool((d['ground'][ts > te + T] > 0).any())}")
        else:
            print(f"RNN ACRO: engaged {when(ac)} for {ac.sum() * (ts[1] - ts[0]):.1f} s (switched at {te + T:.1f} s); "
                  f"lowest {P[ac, 1].min() if ac.any() else np.nan:.1f} m; on the ground after: {bool((d['ground'][ts > te + T] > 0).any())}")
    print(f"lowest point after takeoff {P[ts > 2, 1].min():.1f} m")
    out = os.environ.get("SITL_FLIGHT_NPZ")
    if out:
        np.savez(out, W=W, **d)


if __name__ == "__main__":
    main()
