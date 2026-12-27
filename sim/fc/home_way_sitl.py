"""RNN RTH and the waypoint lap started from anywhere, in SITL on the real firmware code: the pilot model flies
to a point, the switch goes over there, and the policy flies home (hovers 20 m above it, or as high as it was)
or to the first waypoint and around the course.

    SIMITL_ROOT=<wt> PYTHONPATH=. uv run --with websocket-client python -m sim.fc.home_way_sitl rth --at 60,12,-40
    ... home_way_sitl lap --at 60,25,-40 --height 12        (the course's start 12 m up at world 10,-6)

--moving: engaged at speed, flying away from the target.  --acro S: S seconds of RNN ACRO before it.
--over-lap: RTH over the waypoint switch, S s into the lap.  --alt M: `set rnn_rth_alt = M` (else the firmware's 20).
"""
import argparse
import os

import numpy as np

from sim.rl.puffer import sitl_flight as F

RTH_ALT = 20.0                                 # rnn_rth_alt's default
LINES = ["aux 3 104 3 1700 2100 0 0"]          # RNN RTH on AUX4, where INDI was


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["rth", "lap"])
    ap.add_argument("--at", default="60,12,-40", help="where the switch goes over (world x, y up, z; the takeoff at 0)")
    ap.add_argument("--height", type=float, default=12.0)
    ap.add_argument("--moving", action="store_true")
    ap.add_argument("--acro", type=float, default=0.0)
    ap.add_argument("--over-lap", type=float, default=0.0)
    ap.add_argument("--w20", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dur", type=float, default=0.0)
    ap.add_argument("--alt", type=int, default=0)
    a = ap.parse_args()
    rth_alt = a.alt or RTH_ALT
    lines = LINES + ([f"set rnn_rth_alt = {a.alt}"] if a.alt else [])
    from sim.rl.puffer.sitl_acro import ACRO_SWITCH
    q = np.array([float(v) for v in a.at.split(",")])
    Wl, xs, T = F.course("lap")
    W = Wl - Wl[0] + np.array([10.0, a.height, -6.0])
    bel = np.asarray(F.qrot(xs[6:10]))[:, 2]
    yaw0 = np.degrees(np.arctan2(bel[0], bel[2]))
    tgt = np.array([0.0, max(rth_alt, q[1]), 0.0]) if a.kind == "rth" else W[0]
    dist = np.linalg.norm(tgt - q)
    te = 40.0 + max(0.0, np.linalg.norm(q) - 40.0) / 3.0
    dur = a.dur or 22.0 + dist / 5.0 + (18.0 if a.kind == "lap" else 0.0)
    plan = [(0, 0, 0, 0, 0), (1, 0, 4, 0, 0), (7, 3, 5, 3, 0), (12, -3, 6, 0, 0), (17, 0, 6, -3, 0), (20, *q, 0)]
    if a.moving:                                # away from the target, 5 s before the switch
        u = (q - tgt) * [1, 0, 1]
        plan.append((te - 4, *(q + 40 * u / max(np.linalg.norm(u), 1e-6)), 0))
    sw = 4 if a.kind == "rth" else 1
    if a.acro:
        plan.append((te - a.acro, *q, 2, a.seed))
    if a.over_lap:
        plan += [(te, *q, 1), (te + a.over_lap, *q, 5), (te + a.over_lap + dur, *q, 0)]
    else:
        plan += [(te, *q, sw), (te + dur, *q, 0)]
    plan.append((plan[-1][0] + 3, *q, 0))
    d = F.fly(W, yaw0, plan, a.w20, (77 * a.seed) % 360, a.seed, hand=(60.0, 1.0), extra_lines=lines + ACRO_SWITCH)
    f = d["dbg4"].astype(int)
    on = (f % 10 == 1) & ((f // 1000) % 10 == (2 if a.kind == "rth" else 0))
    name = os.environ.get("SITL_FLIGHT_NPZ")
    if name:
        np.savez(name, W=W, tgt=tgt, on=on, **d)
    head = f"{a.kind} at {a.at}{f' alt {a.alt}' if a.alt else ''}{' moving' if a.moving else ''}{' acro' if a.acro else ''}{' over-lap' if a.over_lap else ''} s{a.seed}"
    if not on.any():
        settled = (f // 10) % 10
        print(f"{head}: NOT ENGAGED (settled at the switch: {bool(settled[np.argmin(abs(d['ts'] - te))])})")
        return
    i0, i1 = np.argmax(on), len(on) - np.argmax(on[::-1])
    gap = not on[i0:i1].all()
    P = np.c_[d["posx"], d["posy"], d["posz"]][i0:i1]
    V = np.c_[d["vx"], d["vy"], d["vz"]][i0:i1]
    t = d["ts"][i0:i1]
    if a.kind == "rth":
        tgt[1] = max(rth_alt, P[0, 1])           # (as high as it was at the switch, if higher)
    want = te + (a.over_lap or 0.0) + dur
    early = want - t[-1] > 0.5
    r = np.linalg.norm(P - tgt, axis=1)
    # the arrival: the closest within 2 s of first coming inside 6 m (a course's finish is its start again)
    near = np.argmax(r < 6) if (r < 6).any() else r.argmin()
    ka = near + r[near:near + 100].argmin()
    out = (f"{head}: engaged {np.linalg.norm(P[0] - tgt):.0f} m off at {np.linalg.norm(V[0]):.1f} m/s, h {P[0, 1]:.1f} (climbing {V[0, 1]:+.0f}); lost {P[0, 1] - P[:, 1].min():.0f} m of height; "
           f"closest to the {'hover point' if a.kind == 'rth' else 'first waypoint'} {r[ka]:.1f} m at {t[ka] - t[0]:.0f} s, lowest {P[:, 1].min():.1f} m, half way up {P[np.argmax(r < 0.5 * r[0]), 1]:.0f} m, "
           f"farthest off the line {off(P[: max(ka, 1)], tgt):.1f} m, fastest on the way {np.linalg.norm(V[:ka + 1], axis=1).max():.0f} m/s")
    if a.kind == "rth":
        h = t > t[-1] - 8
        out += f" | last 8 s: {r[h].mean():.1f} m off (max {r[h].max():.1f}), height {(P[h, 1] - tgt[1]).mean():+.1f}, {np.linalg.norm(V[h], axis=1).mean():.1f} m/s"
    else:
        g = F.gates(W, P[ka:])
        m = [v for _, v in g]
        r1 = np.linalg.norm(P[-250:] - W[-1], axis=1)
        out += f" | then {len({i for i, _ in g})} of {len(W) - 1} gates, miss median {np.median(m) if m else np.nan:.2f} max {max(m, default=np.nan):.1f}; end {r1.mean():.1f} m from the finish"
    if early or gap:
        out += "  ** HANDED BACK EARLY **"
    if (d["ground"][i0:i1] > 0).any():
        out += "  ** HIT THE GROUND **"
    print(out)


def off(P, tgt):
    u = tgt - P[0]
    n2 = u @ u
    s = np.clip((P - P[0]) @ u / n2, 0, 1) if n2 > 1e-6 else np.zeros(len(P))
    return float(np.linalg.norm(P - P[0] - s[:, None] * u, axis=1).max())


if __name__ == "__main__":
    main()
