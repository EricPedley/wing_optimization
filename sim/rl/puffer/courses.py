"""Random closed courses for the tailsitter, planned like the oblong lap
(sim/flat_indi/plan.py: min-snap through waypoints, time-scaled to what the
airframe can fly), for training policies that generalize across courses.

A course: hover at a start point, approach a closed loop of K points on a
jittered, rotated ellipse, fly it once (clockwise or not), come back and
hover at the start.  Nominal speeds follow the local curvature (a lateral
acceleration budget, capped), slow near the hover ends.  The planner fits
the time scale; courses it cannot make feasible are dropped.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.courses --n 200 --out courses.dat [--workers 6]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HOVER_TAIL = 1.5


def legs(rng):
    """(waypoints (n, 3), speeds (n - 1), dirs (n) or None): one random course."""
    a, b = rng.uniform(15, 35), rng.uniform(6, 15)
    K = int(rng.integers(6, 11))
    th0, rot = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    sgn = 1 if rng.random() < 0.5 else -1
    ths = th0 + sgn * np.linspace(0, 2 * np.pi, K, endpoint=False) + rng.uniform(-0.2, 0.2, K) * 2 * np.pi / K
    r = 1 + rng.uniform(-0.15, 0.15, K)
    loop = np.c_[a * r * np.cos(ths), rng.uniform(-2, 2, K), b * r * np.sin(ths)]
    c, s = np.cos(rot), np.sin(rot)
    loop[:, [0, 2]] = loop[:, [0, 2]] @ np.array([[c, s], [-s, c]])
    # the hover point: outward from the loop's first point, 4-6 m off
    out = loop[0, [0, 2]] / (np.linalg.norm(loop[0, [0, 2]]) + 1e-9)
    d = rng.uniform(4, 6)
    home = np.array([loop[0, 0] + d * out[0], loop[0, 1], loop[0, 2] + d * out[1]])
    mid = 0.5 * (home + loop[0])
    W = np.vstack([home, mid, loop, loop[0], mid, home])
    # speeds into each waypoint: lateral-acceleration budget on the local turn radius
    vmax, alat = rng.uniform(7, 11), rng.uniform(4, 7)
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
        R = 0.5 * (n1 + n2) / max(2 * np.sin(ang / 2), 1e-3)
        sp.append(float(np.clip(np.sqrt(alat * R), 2.0, vmax)))
    sp = np.array(sp)
    sp[0], sp[-1] = 1.0, 1.0                 # off and onto the hover point
    sp[1], sp[-2] = min(sp[1], 2.5), min(sp[-2], 2.5)
    return W, sp, None


def reference(P, xs0, us, W, speeds, dirs, ctrl_dt=0.004):
    """The planned course at the control rate + a hover tail: pva, attitude,
    feedforward, start states (from the plan: rpm / servo / PWM at the
    feedforward), the planner's per-waypoint time and speed.  Raises
    ValueError if infeasible."""
    from sim.flat_indi.controller import GVEC, FlatINDI
    from sim.flat_indi.oblong import with_heading
    from sim.flat_indi.phi_model import fit_flight
    from sim.flat_indi.plan import flatness_profile, make_feasible, thrust_max_table
    from sim.minsnap import MinSnap
    from sim.mpc.plant import IQ, IS
    from sim.rl.puffer.export import pwm_for_thrust
    from sim.mpc.plant import rot2q
    model = _cache("model", lambda: fit_flight(P))
    tmax = _cache("tmax", lambda: thrust_max_table(P))
    traj = MinSnap(W, speeds, dirs=dirs)
    xs = with_heading(xs0, traj.psi(0.0))
    planner = FlatINDI(P, xs, us, traj, model=model, heading="ref")
    traj.fit_time(make_feasible(planner, tmax))
    xs = with_heading(xs0, traj.psi(0.0))
    planner = FlatINDI(P, xs, us, traj, model=model, heading="ref")
    T = traj.period + HOVER_TAIL
    n = int(round(T / ctrl_dt))
    ts = np.arange(n) * ctrl_dt
    pva = np.array([np.concatenate(traj(t)) for t in ts])
    Rs, by, nose = [], planner.by_hint, planner.nose_now
    for t in ts:
        p, v, a = traj(t)
        R, _ = planner.attitude_thrust(planner.mass * (a - GVEC), v, planner.xs[IS].sum(), by,
                                       traj.psi(min(t, traj.period)), nose_hint=nose)
        Rs.append(R); by, nose = R[:, 1], R[:, 0]
    Rs = np.array(Rs)
    prof = flatness_profile(planner, traj, dt=ctrl_dt)
    uff = np.tile(np.asarray(us, float), (n, 1))
    rpm = np.tile(np.asarray(xs0)[15:17], (n, 1))
    for i, row in enumerate(prof[:n]):
        _, _, Tr, Tl, dl, dr, vax, _ = row
        pw, rp = pwm_for_thrust(P, np.array([Tr, Tl]), vax)
        uff[i] = [dl, dr, pw[0], pw[1]]
        rpm[i] = rp
    # start states: the plan's pose and motion with the actuators at the feedforward
    X = np.tile(np.asarray(xs0, float), (n, 1))
    X[:, 0:6] = pva[:, 0:6]
    X[:, 6:10] = [rot2q(R) for R in Rs]
    dt = ctrl_dt
    Om = [np.zeros(3)] * n
    for k in range(n - 1):
        dR = Rs[k].T @ Rs[k + 1]
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        Om[k] = w * (ang / (2 * np.sin(ang)) if ang > 1e-6 else 0.5) / dt
    X[:, 10:13] = np.array(Om)
    X[:, 13:15] = uff[:, 0:2]
    X[:, 15:17] = rpm
    X[:, 17:19] = uff[:, 2:4]
    return dict(n_ref=n, lap_period=traj.period, ref_pva=pva, ref_R=Rs, ref_X=X, ref_u=uff,
                start_x=xs, n_wp=len(W), wp=np.asarray(W, float),
                wp_dir=np.zeros((len(W), 3)), wp_t=traj.t0, wp_v=np.r_[0.0, speeds] / traj.c)


_C = {}


def _cache(k, f):
    if k not in _C:
        _C[k] = f()
    return _C[k]


def _plan(seed):
    from sim.mpc import fig8 as F
    from sim.mpc import linearize as L
    from sim.mpc.plant import Plant
    P = _cache("P", lambda: Plant(F.WING))
    xs0, us = _cache("trim", lambda: tuple(np.asarray(v) for v in L.hover_trim(P)[:2]))
    rng = np.random.default_rng(seed)
    W, sp, dirs = legs(rng)
    try:
        r = reference(P, xs0, us, W, sp, dirs)
    except (ValueError, np.linalg.LinAlgError) as e:
        return seed, None, str(e)
    return seed, r, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sim.rl.puffer.export import write
    import time
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_plan, range(a.seed0, a.seed0 + a.n)))
    ok = [r for _, r, e in res if r is not None]
    for s, _, e in res:
        if e:
            print(f"course {s}: dropped ({e})")
    print(f"{len(ok)}/{a.n} courses in {time.time() - t0:.0f} s; laps "
          f"{np.percentile([r['lap_period'] for r in ok], [0, 50, 100]).round(1)} s")
    recs = {"n_courses": len(ok)}
    for i, r in enumerate(ok):
        for k, v in r.items():
            recs[f"c{i}_{k}"] = v
    write(a.out, recs)


if __name__ == "__main__":
    main()
