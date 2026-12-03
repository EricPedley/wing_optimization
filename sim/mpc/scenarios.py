"""Hover attitude scenarios: the plant (sim/mpc/plant.py, stepped at the C++
rate with the ESC delay) under a controller, from a disturbed start.

    PYTHONPATH=. uv run --with tinympc python -m sim.mpc.scenarios
"""

import argparse
import functools
import os
import time

import numpy as np

from sim.mpc import linearize as L
from sim.mpc.controller import LQR, TinyMPC
from sim.mpc.plant import IP, IQ, IW, Plant, Sim, qmul

# the as-built wing calibrated to the flight logs (65 mm 2-blade props);
# TSMPC_WING picks another (sim/wings/pod_abs.json: the design's 51 mm triblades)
WING = os.environ.get("TSMPC_WING", "sim/wings/pod_abs_65.json")


def rotated(x, axis, deg):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    a = np.radians(deg) / 2
    x = x.copy()
    x[IQ] = np.asarray(qmul(x[IQ], np.r_[np.cos(a), np.sin(a) * axis]))
    return x


def att_err_deg(q_ref, X):
    qi = q_ref * np.array([1, -1, -1, -1])
    out = []
    for x in X:
        dq = np.asarray(qmul(qi, x[IQ]))
        out.append(np.degrees(2 * np.arctan2(np.linalg.norm(dq[1:]), abs(dq[0]))))
    return np.array(out)


SCENARIOS = {
    "roll90":  dict(axis=(1, 0, 0), deg=90),     # about the thrust axis (hover yaw)
    "pitch90": dict(axis=(0, 1, 0), deg=90),     # belly/back
    "yaw90":   dict(axis=(0, 0, 1), deg=90),     # toward a wingtip (differential thrust)
    "mixed120": dict(axis=(1, 1, 1), deg=120),
    "yaw60_lowbat": dict(axis=(0, 0, 1), deg=60, vbat=3.55),
    "mixed90_lowbat": dict(axis=(1, 1, 1), deg=90, vbat=3.55),
}


def tilt_err_deg(xs, X):
    """Angle between the nose (body x) and the trim's nose: the tilt error,
    blind to rotation about the thrust axis (what an angle mode levels)."""
    from sim.mpc.plant import qrot
    n0 = np.asarray(qrot(xs[IQ]))[:, 0]
    return np.array([np.degrees(np.arccos(np.clip(np.asarray(qrot(x[IQ]))[:, 0] @ n0, -1, 1))) for x in X])


def run(P, xs, us, ctrl, sc, T=2.5, dt=0.004, vbat_model=4.05, hold=0.0):
    P.vfull = sc.get("vbat", vbat_model)
    sim = Sim(P)
    x0 = rotated(xs, sc["axis"], sc["deg"])
    t0 = time.time()
    Ts, X, U = sim.run(x0, ctrl, T, dt, hold=hold)
    P.vfull = vbat_model
    e = att_err_deg(xs[IQ], X)
    done = len(Ts) == int(round(T / dt)) and np.all(np.isfinite(X))
    lo, hi = ctrl.us + ctrl.u_lo, ctrl.us + ctrl.u_hi
    sat = np.mean(np.any((U <= lo + 1e-6) | (U >= hi - 1e-6), axis=1))
    k = e < 5
    settle = Ts[np.argmax(k)] if k.any() and k[np.argmax(k):].all() else np.nan
    tilt = tilt_err_deg(xs, X)
    return dict(tilt=tilt, final=e[-1] if done else np.inf, settle=settle, peak_rate=np.abs(X[:, IW]).max(),
                drop=X[0, IP][1] - X[:, IP][:, 1].min(), sat=sat,
                iters=(np.mean(ctrl.iters), np.max(ctrl.iters)) if getattr(ctrl, "iters", None) else (0, 0),
                wall=time.time() - t0, T=Ts, X=X, U=U, e=e)


def controllers(rhos=(0.1, 0.3, 1.0), iters=(10, 20, 50)):
    out = [("LQR (clipped)", LQR)]
    for r in rhos:
        for i in iters:
            out.append((f"TinyMPC rho={r} it<={i}", functools.partial(TinyMPC, rho=r, max_iter=i)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--rho", nargs="*", type=float, default=[0.1, 0.3, 1.0])
    ap.add_argument("--iters", nargs="*", type=int, default=[10, 20, 50])
    ap.add_argument("--N", type=int, default=15)
    a = ap.parse_args()
    P = Plant(WING)
    P.vfull = 4.05
    xs, us, z, _ = L.hover_trim(P)
    print("hover trim: tilt %.2f deg, elevons %.2f deg, pwm %.3f, rpm %.0f" % (np.degrees(z[0]), z[1], z[2], z[3]))
    for name in a.scen:
        sc = SCENARIOS[name]
        print(f"\n== {name}: {sc}")
        for label, C in controllers(a.rho, a.iters):
            kw = dict(N=a.N) if "Tiny" in label else {}
            c = C(P, xs, us, dt=0.004, mode="att", **kw)
            r = run(P, xs, us, c, sc)
            print(f"  {label:24s} final {r['final']:6.2f} deg  settle<5deg {r['settle']:5.2f} s  "
                  f"height lost {r['drop']:5.2f} m  peak rate {r['peak_rate']:5.1f}  "
                  f"saturated {100 * r['sat']:3.0f}%  iters {r['iters'][0]:4.1f}/{r['iters'][1]}", flush=True)



# --- the Betaflight baseline (SITL, TAILSITTER ANGLE on AUX2) ------------------------

def tilt_deg(X):
    """Angle of the nose (body x) from straight up, per state."""
    from sim.mpc.plant import qrot
    return np.array([np.degrees(np.arccos(np.clip(np.asarray(qrot(x[IQ]))[1, 0], -1, 1))) for x in X])


def betaflight(P, xs, sc, throttle, T=2.5, eeprom="sim/wings/pod_abs.bin", hold=1.0):
    """The same start flown by Betaflight in SimITL: held at the tilted pose
    through boot and `hold` s more (armed, motors spooled), then released at
    rest.  States in the plant's layout, from release."""
    from sim import wing_tune as wt
    from sim.mpc.plant import SIM_TO_AERO, qrot
    if "vbat" in sc:
        raise ValueError("the SITL battery is not settable here")
    x0 = rotated(xs, sc["axis"], sc["deg"])
    Rsim = np.asarray(qrot(x0[IQ])) @ SIM_TO_AERO
    start = ",".join(f"{v:.6f}" for v in list(Rsim.ravel()) + [0, 0, 0, 0, 0, 0, 200])
    row = lambda t, thr: [t, 0, 0, thr, 0, 0, 1.0, 0, 0]     # rc5 = AUX2 high
    sticks = [row(0, -1), row(0.5, -1), row(0.51, throttle), row(hold + T, throttle)]
    d = wt.replay(WING, eeprom, sticks, start=start, hold=hold)
    on = d["ts"] >= hold
    X = np.array([P.state_from_log(d, i) for i in np.flatnonzero(on)])
    return d["ts"][on] - hold, X


if __name__ == "__main__":
    main()


def sitl(P, xs, sc, throttle=0.4232, extra=(), T=2.5, eeprom="sim/wings/pod_abs.bin", hold=1.0, logms=4, kick=None):
    """A start flown in SimITL (simitl-wing replay; $SIMITL_ROOT picks the
    build): held at the tilted pose through boot and `hold` s more, armed,
    AUX2 high (TAILSITTER ANGLE), then released at rest.  `extra` passes
    simitl-wing flags (--mpc: the firmware MPC flies it).  The log as
    {column: array} and the plant states, from release."""
    import shutil
    import subprocess
    import tempfile
    from sim import wing_tune as wt
    from sim.mpc.plant import SIM_TO_AERO, qrot
    x0 = rotated(xs, sc["axis"], sc["deg"])
    Rsim = np.asarray(qrot(x0[IQ])) @ SIM_TO_AERO
    # kick: body (aero) rate at release, rad/s -> the sim's world frame
    w0 = [0.0, 0.0, 0.0] if kick is None else list(np.asarray(qrot(x0[IQ])) @ np.asarray(kick, float))
    start = ",".join(f"{v:.6f}" for v in list(Rsim.ravel()) + [0, 0, 0] + w0 + [200])
    row = lambda t, thr: [t, 0, 0, thr, 0, 0, 1.0, 0, 0]
    sticks = [row(0, -1), row(0.5, -1), row(0.51, throttle), row(hold + T, throttle)]
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "fly.bin")
        shutil.copy(eeprom, eep)
        sp = os.path.join(tmp, "sticks.csv")
        with open(sp, "w") as f:
            f.writelines(",".join(f"{v:.4f}" for v in r) + "\n" for r in sticks)
        cmd = [wt.TOOL, "replay", "--wing", os.path.abspath(WING), "--eeprom", eep, "--sticks", sp,
               "--logms", str(logms), "--start", start, "--hold", str(wt.BOOT_S + hold), *extra]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=600).stdout
    lines = out.splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("t,armed"))
    cols = lines[h].split(",")
    a = np.array([[float(v) for v in r.split(",")] for r in lines[h + 1:] if r[:1].isdigit() and r.count(",") == len(cols) - 1])
    d = {c: a[:, i] for i, c in enumerate(cols)}
    d["ts"] = d["t"] - wt.BOOT_S
    on = d["ts"] >= hold
    X = np.array([P.state_from_log(d, i) for i in np.flatnonzero(on)])
    return {k: v[on] for k, v in d.items()}, d["ts"][on] - hold, X
