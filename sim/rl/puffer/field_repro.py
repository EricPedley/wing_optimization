"""Reproduce a field flight of the RNN waypoint policy in SITL and compare (docs/controllers.md 5l).

    # 1. the course and the engagement from the blackbox (blackbox_decode --merge-gps LOG.BBL first)
    PYTHONPATH=. uv run python -m sim.rl.puffer.field_repro course LOG.01.csv MISSION.plan real.npz

    # 2. the same course and switch timing in SITL (hand launch, the pilot model flies to waypoint 0)
    SIMITL_ROOT=<wt> PYTHONPATH=. uv run --with websocket-client python -m sim.rl.puffer.field_repro \\
        sitl real.npz sitl.npz [--w20 3 --wind-dir 90] [--dy 7]

    # 3. real vs SITL: gate times, speed, nose pitch, the 4-9 Hz motor oscillation
    PYTHONPATH=. uv run python -m sim.rl.puffer.field_repro compare LOG.01.csv real.npz sitl.npz ...

    # (the mission as a planned training-style course file, for the C / GPU envs)
    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.field_repro plan real.npz course.dat [--laps 2]

Frames: the sim world is x west, y up, z north, metres from the first GPS fix (home); mission
heights are above home.  --dy raises the course (the field mission flew 3-9 m above a home set
~3 m low; the policy, trained with the ground >= 10 m below, needs gates >= 10 m up at speed).
The blackbox's servo[] fields were Betaflight's ANGLE mix, not the policy's pulses, before
betaflight a6e358fa1; motor[] and debug[7] (the right motor's duty x 1000) always were the policy's.
"""

import argparse
import json
import os

import numpy as np

M_PER_E7 = 0.01113195


def read_bbl(csv):
    import pandas as pd
    d = pd.read_csv(csv, skipinitialspace=True, low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    return d


def engaged(d):
    """[(start, end)] row ranges where the policy was active (debug[4] % 10 == 1)."""
    on = d["debug[4]"].values.astype(int) % 10 == 1
    e = np.diff(np.r_[0, on.astype(int), 0])
    return list(zip(np.where(e == 1)[0], np.where(e == -1)[0]))


def course(csv, plan, out):
    from sim.rl.puffer.sitl_flight import gates
    d = read_bbl(csv)
    t = d["time (us)"].values / 1e6
    lat, lon, alt = d["GPS_coord[0]"].values, d["GPS_coord[1]"].values, d["GPS_altitude"].values / 10
    i0 = np.argmax(d["GPS_numSat"].values > 0)
    home = (lat[i0], lon[i0], alt[i0])
    c = np.cos(np.radians(home[0]))
    world = lambda la, lo, al: np.c_[-(lo - home[1]) * 1e7 * M_PER_E7 * c, al - home[2], (la - home[0]) * 1e7 * M_PER_E7]
    items = json.load(open(plan))["mission"]["items"]
    W = np.array([world(it["params"][4], it["params"][5], home[2])[0] + [0, it["params"][6], 0] for it in items])
    seg = engaged(d)
    e0, e1 = seg[0]
    P = world(lat, lon, alt)
    gi = np.where(np.r_[True, np.diff(lat) != 0] & (np.arange(len(t)) >= e0) & (np.arange(len(t)) < e1))[0]
    print(f"home (first fix) {home}; waypoints (x west, y up, z north):\n{W.round(1)}")
    print(f"engaged {t[e0]:.1f}-{t[e1 - 1]:.1f} s ({t[e1 - 1] - t[e0]:.1f} s) at {P[e0].round(1)}, {t[e0] - t[0]:.1f} s after the log start; "
          f"segments {len(seg)}")
    print("gates (GPS):", [(k, round(x, 2)) for k, x in gates(W, P[gi])])
    np.savez(out, W=W, home=np.array(home), engage=P[e0], te=t[e0] - t[0], dur=t[e1 - 1] - t[e0], Pg=P[gi], tg=t[gi])


def sitl(real, out, w20=0.0, wind_dir=0.0, seed=1, yaw0=90.0, dy=0.0):
    from sim.rl.puffer import sitl_flight as F
    r = np.load(real)
    W = r["W"] + [0, dy, 0]
    te, dur = float(r["te"]), float(r["dur"])
    st = W[0]
    plan = [(0, 0, 0, 0, 0), (1, 0, 4, 0, 0), (7, 3, 5, 3, 0), (12, -3, 6, 0, 0), (17, 0, 6, -3, 0),
            (20, st[0], st[1], st[2], 0), (te, st[0], st[1], st[2], 1),
            (te + dur, st[0], st[1], st[2], 0), (te + dur + 6, st[0], st[1], st[2], 0)]
    d = F.fly(W, yaw0, plan, w20, wind_dir, seed, hand=(60.0, 1.0), logms=2)
    np.savez(out, W=W, **d)
    on = d["dbg4"].astype(int) % 10 == 1
    print(f"engaged {on.sum() * (d['ts'][1] - d['ts'][0]):.1f} s; wrote {out}")


def _band(u, dt, lo=4, hi=9):
    u = u - u.mean()
    F = np.fft.rfft(u)
    f = np.fft.rfftfreq(len(u), dt)
    F[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, len(u)).std(), f[1:][np.argmax(np.abs(np.fft.rfft(u))[1:] * ((f[1:] > lo) & (f[1:] < hi)))]


def _gate_times(W, P, t):
    from sim.rl.puffer.sitl_flight import normals
    N, g, out = normals(W), 1, []
    for k in range(1, len(P)):
        s0, s1 = (P[k - 1] - W[g]) @ N[g], (P[k] - W[g]) @ N[g]
        if s0 < 0 <= s1:
            f = -s0 / (s1 - s0)
            out.append((g, round(float(t[k] - t[0]), 1), round(float(np.linalg.norm(P[k - 1] + f * (P[k] - P[k - 1]) - W[g])), 1)))
            g = g + 1 if g + 1 < len(W) else 1
    return out


def compare(csv, real, sitls):
    r = np.load(real)
    W = r["W"]
    d = read_bbl(csv)
    t = d["time (us)"].values / 1e6
    e0, e1 = engaged(d)[0]
    tt = np.arange(t[e0], t[e1 - 1], 0.002)
    u = np.interp(tt, t, d["debug[7]"].values) / 1000
    sp = np.hypot(d["GPS_velned[0]"].values, d["GPS_velned[1]"].values)[e0:e1] / 100
    b, f = _band(u, 0.002)
    print(f"REAL: speed med {np.median(sp):.2f} m/s; motor duty med {np.median(u):.2f}, 4-9 Hz rms {b:.3f} (peak {f:.2f} Hz); "
          f"gates (idx, t, miss) {_gate_times(W, r['Pg'], r['tg'])}")
    for s in sitls:
        x = dict(np.load(s))
        Ws = x["W"]
        on = x["dbg4"].astype(int) % 10 == 1
        ts = x["ts"][on]
        P = np.c_[x["posx"], x["posy"], x["posz"]][on]
        v = np.hypot(x["vx"], x["vz"])[on]
        pitch = np.degrees(np.arcsin(np.clip(x["r12"][on], -1, 1)))     # SimITL's body: nose = body z
        b, f = _band(x["dbg7"][on] / 1000, np.median(np.diff(ts)))
        print(f"{os.path.basename(s)}: speed med {np.median(v):.2f} m/s; nose pitch med {np.median(pitch):.0f} deg, wing-borne (< 35) "
              f"{np.mean(pitch < 35) * 100:.0f}%; lowest {P[:, 1].min():.1f} m; motor duty med {np.median(x['dbg7'][on]) / 1000:.2f}, "
              f"4-9 Hz rms {b:.3f} (peak {f:.2f} Hz); gates {_gate_times(Ws, P, ts)}")


def plan_course(real, out, laps=2, vmax=9.0, alat=5.5):
    from sim.mpc import fig8 as F
    from sim.mpc import linearize as L
    from sim.mpc.plant import Plant
    from sim.rl.puffer import courses as C
    from sim.rl.puffer.export import write
    Wm = np.load(real)["W"].astype(float)
    W = np.vstack([Wm[0]] + [np.vstack([Wm[1:], Wm[0]]) for _ in range(laps)])     # hover at wp0, the loop, back to wp0
    sp = []
    for i in range(1, len(W)):
        p0, p1 = W[i - 1], W[i]
        p2 = W[i + 1] if i + 1 < len(W) else W[i]
        u1, u2 = p1 - p0, p2 - p1
        n1, n2 = np.linalg.norm(u1), np.linalg.norm(u2)
        if n2 < 1e-6:
            sp.append(1.0)
            continue
        ang = np.arccos(np.clip(u1 @ u2 / (n1 * n2), -1, 1))
        sp.append(float(np.clip(np.sqrt(alat * 0.5 * (n1 + n2) / max(2 * np.sin(ang / 2), 1e-3)), 2.0, vmax)))
    sp = np.array(sp)
    sp[-1] = 1.0
    P = Plant(F.WING)
    xs0, us = (np.asarray(v) for v in L.hover_trim(P)[:2])
    ref = C.reference(P, xs0, us, W, sp, None)
    print(f"planned: period {ref['lap_period']:.1f} s, gate times {np.round(ref['wp_t'], 1)}, speeds {np.round(ref['wp_v'], 2)}")
    write(out, {"n_courses": 1, **{f"c0_{k}": v for k, v in ref.items()}})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("course"); p.add_argument("csv"); p.add_argument("plan"); p.add_argument("out")
    p = sub.add_parser("sitl"); p.add_argument("real"); p.add_argument("out")
    p.add_argument("--w20", type=float, default=0.0); p.add_argument("--wind-dir", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--yaw0", type=float, default=90.0)
    p.add_argument("--dy", type=float, default=0.0, help="raise the course (m)")
    p = sub.add_parser("compare"); p.add_argument("csv"); p.add_argument("real"); p.add_argument("sitl", nargs="+")
    p = sub.add_parser("plan"); p.add_argument("real"); p.add_argument("out"); p.add_argument("--laps", type=int, default=2)
    a = ap.parse_args()
    if a.what == "course":
        course(a.csv, a.plan, a.out)
    elif a.what == "sitl":
        sitl(a.real, a.out, a.w20, a.wind_dir, a.seed, a.yaw0, a.dy)
    elif a.what == "compare":
        compare(a.csv, a.real, a.sitl)
    else:
        plan_course(a.real, a.out, a.laps)


if __name__ == "__main__":
    main()
