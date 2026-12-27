"""The RNN + INS self-test: a SITL flight's step inputs through the flight code on the flight
controller itself (CLI `rnn_selftest`, flight/rnn_policy.c rnnPolicySelftest) -- the code that
flies, on the chip that flies it, props off.  It catches what SITL cannot: the FC's 2 KB stack
(the 2026-12-09 in-flight reset), its CPU time per PID loop, its float maths, a fault (the FC stops
answering).

    # once (or after a policy / INS change): a hand-launched SITL flight, recorded by the firmware
    SIMITL_ROOT=<wt> PYTHONPATH=. uv run --with websocket-client python -m sim.fc.rnn_selftest record

    # the harness against SITL (should match its own recording exactly)
    ... python -m sim.fc.rnn_selftest run --sitl
    # the FC on USB (disarmed; close Configurator)
    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run [--port /dev/ttyACM0]

Exit status 0 if it passes: every step answered, the stack under 75 % of its size, each PID
loop's slice of the step well inside the loop and a step's slices within its loops, the outputs as SITL's (state changes within 0.2 s, position within
1 m, the plant input close).  The FC's RNN is reset afterwards (it starts over as at power-up).
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "selftest", "flight_hand_lap.bin")
COURSE = os.path.join(HERE, "selftest", "flight_hand_lap_course.json")

IN_FMTS = ("<fI3f3f2f2f3i3h6B3f3ff3i",   # rnnStepIn_t (naturally aligned, 112 B: + the RNN RTH switch, home)
           "<fI3f3f2f2f3i3h4B2x3f3ff")   # (100 B: firmware up to fm3; its recordings have no "in_sz" in their json)
IN_FMT = IN_FMTS[0]
OUT_FMT = "<2h3f4f3f4f"               # rnnStepOut_t (60 B)
IN_SZ, OUT_SZ = struct.calcsize(IN_FMT), struct.calcsize(OUT_FMT)
SLICE_US_MAX = 150                    # p99 of a slice: with the PID loop's own (~80-120 us) inside its 312 us
                                      # (the firmware aims at 120); a rare one may take up to 2.5x
LOOPS_PER_STEP = 12.8                 # PID loops (a slice each) per 4 ms step: the BMI270's 3.2 kHz
DEFER_LOOPS = 3                       # rnnPolicyUpdate's RNN_DEFER_LOOPS (the FC's hello says; firmware before
                                      # 2026-12-24 does not: 3): a step starts up to this late, else
                                      # the last one's rest runs at once (a burst: that loop overruns)


def loop_grid(ns, per=LOOPS_PER_STEP, defer=DEFER_LOOPS):
    """The steps' slices (n per step) on the PID loop's grid, a slice a loop, as rnnPolicyUpdate runs them:
    (how many loops each step started late, the bursts)."""
    late, bursts, loop, due = [], 0, 0, 0.0
    for n in ns:
        start = max(loop, int(np.ceil(due)))
        late.append(start - int(np.ceil(due)))
        due += per
        loop = start + int(n)
        if loop > int(np.ceil(due)) + defer:
            bursts += 1
            loop = int(np.ceil(due)) + defer
    return np.array(late), bursts


def unit_name(k, n):
    """flight/rnn_policy.c runUnit's numbering (2 layers, 12 row blocks)."""
    head = ["predict", "cov0", "cov1", "hfit", "rest", "obs", "enc0", "enc1", "enc2", "enc3"]
    tail = ["gps-p0", "gps-p1", "gps-p2", "gps-v0", "gps-v1", "gps-v2", "hdg",
            "aero0", "jac0", "jac1", "jac2", "aero-x", "aero-z", "aero-y", "aero-inj"]
    if k < len(head):
        return head[k]
    if k >= n - len(tail):
        return tail[k - (n - len(tail))]
    if k == n - len(tail) - 1:
        return "dec"
    l, b = divmod(k - len(head), 13)
    return f"L{l}{'fin' if b == 12 else f'b{b}'}"


def load_record(path=None):
    global IN_FMT, IN_SZ
    IN_SZ = json.load(open(COURSE)).get("in_sz", 100)
    IN_FMT = next(f for f in IN_FMTS if struct.calcsize(f) == IN_SZ)
    raw = open(path or REC, "rb").read()
    n = len(raw) // (IN_SZ + OUT_SZ)
    ins, outs = [], []
    for k in range(n):
        o = k * (IN_SZ + OUT_SZ)
        ins.append(raw[o:o + IN_SZ])
        outs.append(struct.unpack(OUT_FMT, raw[o + IN_SZ:o + IN_SZ + OUT_SZ]))
    return ins, np.array(outs, float)


def record(a):
    """A hand-launched flight on the built-in lap (sitl_flight), the firmware writing its step
    inputs and outputs (RNN_RECORD)."""
    from sim.rl.puffer import sitl_flight as F
    os.makedirs(os.path.dirname(REC), exist_ok=True)
    Wl, xs, T = F.course("lap")
    W = Wl - Wl[0] + np.array([10.0, 12.0, -6.0])
    bel = np.asarray(F.qrot(xs[6:10]))[:, 2]
    yaw0 = np.degrees(np.arctan2(bel[0], bel[2]))
    st = W[0]
    te = 40.0
    plan = [(0, 0, 0, 0, 0), (1, 0, 4, 0, 0), (7, 3, 5, 3, 0), (12, -3, 6, 0, 0), (17, 0, 6, -3, 0),
            (20, st[0], st[1], st[2], 0), (te, st[0], st[1], st[2], 1),
            (te + T + 3, st[0], st[1], st[2], 0), (te + T + 6, st[0], st[1], st[2], 0)]
    extra = []
    if a.then_acro > 0:
        # (the joint firmware) after the lap the switch straight to RNN ACRO on an acro pilot's sticks
        from sim.rl.puffer.sitl_acro import ACRO_SWITCH
        extra = ACRO_SWITCH
        plan = plan[:-2] + [(te + T, st[0], st[1], st[2], 2, a.seed), (te + T + a.then_acro, st[0], st[1], st[2], 0),
                            (te + T + a.then_acro + 3, st[0], st[1], st[2], 0)]
    if a.then_rth > 0:
        # last, RNN RTH (AUX4, over the others), 30 m off home
        extra = list(extra) + ["aux 3 104 3 1700 2100 0 0"]
        t1 = plan[-1][0]
        plan = plan[:-1] + [(t1, 25, 15, 20, 0), (t1 + 15, 25, 15, 20, 4), (t1 + 15 + a.then_rth, st[0], st[1], st[2], 0),
                            (t1 + 18 + a.then_rth, st[0], st[1], st[2], 0)]
    if os.path.exists(REC):
        os.remove(REC)
    os.environ["RNN_RECORD"] = REC
    try:
        F.fly(W, yaw0, plan, hand=(70.0, 1.0), seed=a.seed, extra_lines=extra)
    finally:
        os.environ.pop("RNN_RECORD", None)
    cos0 = np.cos(np.radians(F.LAT0 * 1e-7))
    geo = [[int(F.LAT0 + round(z / F.M_PER_E7)), int(F.LON0 + round(-x / (F.M_PER_E7 * cos0))),
            int(round(F.ALT0 + 100 * y))] for x, y, z in W]
    json.dump({"course_lat_lon_altcm": geo, "servo_mid": [1500.0, 1500.0], "in_sz": struct.calcsize(IN_FMTS[0])}, open(COURSE, "w"))
    ins, outs = load_record()
    st_ = outs[:, 0].astype(int)
    print(f"recorded {len(ins)} steps ({len(ins) * 0.004:.0f} s) to {REC}; states {sorted(set(st_.tolist()))}")


# --- the link -------------------------------------------------------------------------------

class SerialLink:
    def __init__(self, port):
        import serial
        self.s = serial.Serial(port, 115200, timeout=0.05)
        self.s.write(b"#\r\n")
        time.sleep(0.3)
        self.s.reset_input_buffer()

    def write(self, b):
        self.s.write(b)

    def read(self):
        return self.s.read(4096)

    def close(self):
        self.s.write(b"exit\r\n")          # (reboots the FC: the CLI's exit)
        self.s.close()


class WsLink:
    """The SITL's CLI (UART1's websocket), as load_cli uses it."""
    def __init__(self):
        from sim import load_cli
        self.cli = load_cli.Cli()
        self.ws = self.cli.ws
        self.ws.settimeout(0.05)

    def write(self, b):
        self.ws.send_binary(b)

    def read(self):
        import websocket
        try:
            _, d = self.ws.recv_data()
            return d or b""
        except websocket.WebSocketTimeoutException:
            return b""

    def close(self):
        self.cli.close()


class Frames:
    def __init__(self, link):
        self.link, self.buf = link, b""

    def send(self, typ, payload):
        x = 0
        for c in payload:
            x ^= c
        self.link.write(bytes([0xA5, ord(typ), len(payload)]) + payload + bytes([x]))

    def recv(self, timeout=2.0):
        """The next frame (type, payload), or None on a timeout."""
        t0 = time.time()
        while True:
            i = self.buf.find(b"\x5a")
            while i >= 0 and len(self.buf) >= i + 3:
                L = self.buf[i + 2]
                if len(self.buf) < i + 4 + L:
                    break
                p = self.buf[i + 3:i + 3 + L]
                x = 0
                for c in p:
                    x ^= c
                if x == self.buf[i + 3 + L]:
                    typ = chr(self.buf[i + 1])
                    self.buf = self.buf[i + 4 + L:]
                    return typ, p
                self.buf = self.buf[i + 1:]
                i = self.buf.find(b"\x5a")
            if time.time() - t0 > timeout:
                return None
            self.buf += self.link.read()


def run(a):
    ins, ref = load_record()
    course = json.load(open(COURSE))["course_lat_lon_altcm"]
    proc = None
    if a.sitl:
        from sim import load_cli
        from sim.rl.puffer import sitl_rnn as S
        import tempfile
        tmp = tempfile.mkdtemp()
        eep = os.path.join(tmp, "st.bin")
        S.variant(eep)
        proc = load_cli.start_sitl(eep)
        link = WsLink()
    else:
        link = SerialLink(a.port)
    try:
        F = Frames(link)
        link.write(b"rnn_selftest\r\n" if not a.sitl else b"rnn_selftest\r")
        h = F.recv(5.0)
        if h is None or h[0] != "H":
            print("FAIL: no reply to rnn_selftest" + (f" ({h[0]}: {h[1]!r})" if h else ""))
            return False
        slots, in_sz, out_sz, dt_us = struct.unpack("<4H", h[1][:8])
        defer = struct.unpack("<H", h[1][8:10])[0] if len(h[1]) >= 10 else DEFER_LOOPS
        if (in_sz, out_sz) != (IN_SZ, OUT_SZ):
            print(f"FAIL: frame sizes differ (FC in {in_sz} out {out_sz}, here {IN_SZ} {OUT_SZ}): firmware / script mismatch")
            return False
        F.send("C", b"".join(struct.pack("<3i", *w) for w in course))
        # the recording's servo middles (the SITL eeprom's), not the FC's trims: the elevon model's
        # neutral, so the INS's force model sees the same deflections
        F.send("M", struct.pack("<2f", *json.load(open(COURSE)).get("servo_mid", [1500.0, 1500.0])))
        outs, step_us, texts, slice_t, n_slices = [], [], [], [], []
        t0 = time.time()
        # pipelined: up to WINDOW steps in flight (the FC's USB and SITL's websocket buffer 2048 / 1400 B)
        WINDOW = 12
        sent = 0
        while len(outs) < len(ins):
            while sent < len(ins) and sent - len(outs) < WINDOW:
                F.send("S", ins[sent])
                sent += 1
            r = F.recv(2.0)
            k = len(outs)
            if r is None:
                print(f"FAIL: the FC stopped answering at step {k} ({k * 0.004:.2f} s, state "
                      f"{int(ref[k - 1, 0]) if k else '-'}): a reset or a hang")
                return False
            if r[0] == "T":
                texts.append((k * 0.004, r[1].decode(errors="replace")))
            elif r[0] == "O":
                pad = (-(OUT_SZ + 6 + 2 * slots)) % 4       # (the C struct's tail padding)
                o = struct.unpack(OUT_FMT + "IH" + f"{slots}H" + "x" * pad, r[1])
                outs.append(o[:-2 - slots])
                step_us.append(o[-2 - slots])
                n_slices.append(o[-1 - slots])
                slice_t.append(o[-slots:])
                if a.progress and len(outs) % 2500 == 0:
                    print(f"  step {len(outs)}/{len(ins)} ({time.time() - t0:.0f} s)", flush=True)
            elif r[0] == "X":
                print("FAIL:", r[1].decode(errors="replace"))
                return False
        F.send("E", b"")
        r = F.recv(5.0)
        unit_us = {}
        while r is not None and r[0] != "R":
            if r[0] == "U":
                u = struct.unpack(f"<{len(r[1]) // 2}H", r[1])
                for i in range((len(u) - 1) // 2):
                    unit_us[u[0] + i] = (u[1 + 2 * i], u[2 + 2 * i])
            r = F.recv(5.0)
        if r is None:
            print("FAIL: no report")
            return False
        rep = struct.unpack(f"<4I{slots}I", r[1])         # (the slot count from the FC's hello)
        steps, stack, stack_size, worst_step = rep[:4]
        slice_us = rep[4:]
    finally:
        link.close()
        if proc is not None:
            proc.kill()
            proc.wait()

    outs = np.array(outs, float)
    n = len(outs)
    if a.save:
        np.savez(a.save, outs=outs, ref=ref[:n], step_us=np.array(step_us), slice_us=np.array(slice_us),
                 slice_t=np.array(slice_t), n_slices=np.array(n_slices))
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    print(f"{n} steps ({n * 0.004:.0f} s of flight) in {time.time() - t0:.0f} s")
    if unit_us:
        print("units (worst / mean us over the runs that did work):")
        print("  " + "  ".join(f"{unit_name(k, len(unit_us))} {w}/{m}" for k, (w, m) in sorted(unit_us.items())))
    for t, m in texts:
        print(f"  {t:6.2f} s  {m}")
    check("every step answered", n == len(ins) == steps, f"{n} of {len(ins)}")
    if stack_size:
        check("stack", stack < 0.75 * stack_size, f"peak {stack} of {stack_size} B")
    else:
        print(f"[ -- ] stack: not measured (SITL)")
    st, ns = np.array(slice_t, float), np.array(n_slices)
    used = np.arange(slots)[None, :] < np.minimum(ns, slots)[:, None]
    p99 = np.percentile(st[used], 99) if used.any() else 0.0
    lim = SLICE_US_MAX if not a.sitl else 1e9
    check("slice time", p99 < lim and max(slice_us) < 2.5 * lim,
          f"p99 {p99:.0f} us, median {np.median(st[used]):.0f}; worst per slice " + " ".join(str(c) for c in slice_us)
          + f" us (limits: p99 {lim}, worst {2.5 * lim:.0f}); worst step {worst_step} us")
    # the output comes before the GPS fix and the force model (their steps may finish in the next
    # loops): on the loop's grid, no step's rest at once, and the steps' late starts bounded
    late, bursts = loop_grid(ns, defer=defer)
    check("loop grid", a.sitl or (bursts == 0 and late.max() <= defer),
          f"slices per step median {np.median(ns):.0f} max {ns.max()}; steps started late {100 * np.mean(late > 0):.1f}% "
          f"(by <= {late.max()} loops, p99 {np.percentile(late, 99):.0f}); bursts {bursts} (limits: 0, late <= {defer})")

    def changes(s):
        return [(i, int(s[i])) for i in range(1, len(s)) if s[i] != s[i - 1]]
    cr, cf = changes(ref[:n, 0]), changes(outs[:, 0])
    same = len(cr) == len(cf) and all(a_[1] == b_[1] and abs(a_[0] - b_[0]) <= 50 for a_, b_ in zip(cr, cf))
    check("state changes", same, "SITL " + ", ".join(f"{int(v)}@{i * 0.004:.1f}s" for i, v in cr)
          + " | here " + ", ".join(f"{int(v)}@{i * 0.004:.1f}s" for i, v in cf))
    run_ = (ref[:n, 0] // 100 == 3) & (outs[:, 0] // 100 == 3)
    dx = np.abs(outs[run_, 2:5] - ref[:n][run_, 2:5]).max() if run_.any() else 0.0
    check("INS position", dx < 1.0, f"max |difference| {dx:.3g} m over {run_.sum()} running steps")
    both = (ref[:n, 1] >= 0) & (outs[:, 1] >= 0)
    # a held finish (the last gate, hovering) is compared for information only: open loop (the recorded
    # airframe never answers the policy) a hover policy can settle on another solution from a rounding
    # difference -- gate_SW21: SITL itself with one gyro input changed by 1e-6 goes to the same other
    # outputs as the FC, 2 s into the hold (elevons 13-34 deg apart); closed loop it holds
    # (each engagement's own last gate: the lap's, the way home's; RNN ACRO's gate never changes)
    gt = ref[:n, 1].astype(int)
    hold = np.zeros(n, bool)
    cut = np.r_[0, np.flatnonzero(np.diff(gt >= 0)) + 1, n]
    for i0, i1 in zip(cut[:-1], cut[1:]):
        if gt[i0] >= 0 and gt[i0:i1].max() > gt[i0:i1].min():
            hold[i0:i1] = gt[i0:i1] == gt[i0:i1].max()
    hold &= both
    if hold.any():
        dh = np.abs(outs[hold, 12:14] - ref[:n][hold, 12:14])
        print(f"[ -- ] held finish (open loop, not checked): elevon rms {np.sqrt((dh ** 2).mean()):.3g} deg over {hold.sum()} steps")
        both &= ~hold
    if both.any():
        du = np.abs(outs[both, 12:16] - ref[:n][both, 12:16])
        el, pw = du[:, :2].max(), du[:, 2:].max()
        check("plant input", np.sqrt((du[:, :2] ** 2).mean()) < 2.0 and np.sqrt((du[:, 2:] ** 2).mean()) < 0.03,
              f"elevon rms {np.sqrt((du[:, :2] ** 2).mean()):.3g} max {el:.3g} deg, PWM rms "
              f"{np.sqrt((du[:, 2:] ** 2).mean()):.3g} max {pw:.3g} over {both.sum()} engaged steps")
    else:
        check("plant input", False, "the policy never engaged")
    print("self-test", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seed", type=int, default=3)
    r.add_argument("--then-acro", type=float, default=0.0, help="(joint firmware) s of RNN ACRO after the lap")
    r.add_argument("--then-rth", type=float, default=0.0, help="(firmware with it) then s of RNN RTH")
    u = sub.add_parser("run")
    u.add_argument("--sitl", action="store_true", help="against SITL (its CLI websocket) instead of the FC")
    u.add_argument("--port", default=os.environ.get("FC_PORT", "/dev/ttyACM0"))
    u.add_argument("--progress", action="store_true")
    u.add_argument("--save", help="the outputs, SITL's and the step times to this .npz")
    for q in (r, u):
        q.add_argument("--rec", help="the recording (default selftest/flight_hand_lap.bin; its course beside it)")
    a = ap.parse_args()
    global REC, COURSE
    if a.rec:
        REC = os.path.abspath(a.rec)
        COURSE = os.path.splitext(REC)[0] + "_course.json"
    if a.cmd == "record":
        record(a)
    else:
        sys.exit(0 if run(a) else 1)


if __name__ == "__main__":
    main()
