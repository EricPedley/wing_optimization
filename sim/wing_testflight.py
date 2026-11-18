"""A scripted test flight through Betaflight in simitl-wing: hover, over into
forward flight, rolls and a loop, back to hover.  Per phase: height change,
speed, peak rate and, with the sticks centred, how fast it still turns (a
loop that holds attitude settles near zero).

    uv run --with websocket-client python -m sim.wing_testflight pod_abs pod_direct

Each flies with its own tune (sim/wings/<name>.bin).  The pitch-over stick
sense is whichever gets the more horizontal speed.  The throttle is not
trimmed for level flight, so the wing glides down through the manoeuvres:
this says whether it flies the script and comes back to a steady hover, not
how well it cruises.
"""
import sys
import numpy as np
from sim import wing_tune as wt

def script(sign, hov):
    rows, t = [], 0.0
    def seg(dur, roll=0.0, pitch=0.0, thr=hov, yaw=0.0, name=None):
        nonlocal t
        t0 = t
        for tt in np.arange(t, t + dur, 0.01):
            rows.append([tt, roll, pitch, thr, yaw])
        t += dur
        return (name, t0, t) if name else None
    ph = [seg(3.0, name="hover"),
          seg(0.45, pitch=sign * 0.5, thr=0.6, name="pitch over"),
          seg(2.5, thr=0.0, name="cruise"),
          seg(0.9, roll=1.0, thr=0.0, name="roll right"),
          seg(1.5, thr=0.0, name="settle"),
          seg(0.9, roll=-1.0, thr=0.0, name="roll left"),
          seg(1.5, thr=0.0, name="settle "),
          seg(1.0, pitch=-sign * 1.0, thr=0.4, name="loop"),
          seg(1.5, thr=0.0, name="settle  "),
          seg(0.45, pitch=-sign * 0.5, thr=hov, name="pitch up"),
          seg(3.0, thr=hov, name="hover again")]
    return rows, [p for p in ph if p]


def fly(name, sign):
    wing, eep = f"sim/wings/{name}.json", f"sim/wings/{name}.bin"
    rows, phases = script(sign, wt.hover_throttle(wing, eep))
    return wt.replay(wing, eep, rows, start=wt.HOVER_START, hold=wt.HOVER_HOLD), phases


def report(name):
    # which pitch stick sense tips the nose-up hover over into forward flight
    best = None
    for sign in (1.0, -1.0):
        d, ph = fly(name, sign)
        _, a, b = next(p for p in ph if p[0] == "cruise")
        m = (d["ts"] >= a) & (d["ts"] < b)
        spd = np.hypot(d["vx"][m], d["vz"][m]).mean() if m.any() else 0.0   # y is up
        if best is None or spd > best[0]:
            best = (spd, sign, d, ph)
    _, sign, d, ph = best
    z = d["posy"]                                  # height, m (y up)
    print(f"\n== {name}  (pitch-over stick {sign:+.0f})   flown {d['ts'][-1]:.1f} s of {ph[-1][2]:.1f}")
    print(f"{'phase':12s} {'dh m':>7} {'horiz m/s':>10} {'climb m/s':>10} {'peak rate dps':>14} {'end rate dps':>13}")
    for nm, a, b in ph:
        m = (d["ts"] >= a) & (d["ts"] < b)
        if not m.any():
            print(f"{nm:12s}  (not reached)")
            continue
        w = np.degrees(np.vstack([d["wx"][m], d["wy"][m], d["wz"][m]]))
        sp = np.hypot(d["vx"][m], d["vz"][m])
        tail = m & (d["ts"] > b - 0.25)
        we = np.degrees(np.sqrt(d["wx"][tail] ** 2 + d["wy"][tail] ** 2 + d["wz"][tail] ** 2)).mean()
        print(f"{nm:12s} {z[m][-1] - z[m][0]:7.2f} {sp.mean():10.1f} {d["vy"][m].mean():10.1f} {np.abs(w).max():14.0f} {we:13.1f}")
    print(f"height over the flight: {z.min() - z[0]:+.1f} to {z.max() - z[0]:+.1f} m")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        report(n)
