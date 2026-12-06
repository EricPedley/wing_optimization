"""The oblong figure-eight as the paper would fly it: waypoints with the
direction of travel pinned at some, a minimum-snap trajectory through them with
minimum-acceleration yaw (sim/minsnap.py), time-scaled to the fastest the
flatness transform says the airframe can fly (their feasible set: thrusts
within what the props make at that inflow, elevons within range), then
tracked by FlatINDI with the trajectory's yaw.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.plan [--sim-dt 0.0005] [--only NAME]
"""

import argparse

import numpy as np

from sim.flat_indi.controller import GVEC, FlatINDI, logm_so3
from sim.flat_indi.oblong import fly, report, with_heading
from sim.flat_indi.phi_model import fit, fit_flight
from sim.minsnap import MinSnap
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IS, Plant
from sim.mpc.ref_mpc import RefTinyMPC

# world (x along the long lobe, y up, z), with the direction of travel (deg,
# from +x toward +z) where it is pinned -- the crossing at 45 deg, the long
# lobe's legs, its far apex; None leaves it to the planner.  Hover at the
# short lobe's tip at both ends.
LEGS = [((-3.0, 0.0), None, None), ((-1.6, -1.1), None, 1.0), ((0.0, 0.0), 45.0, 1.5),
        ((4.0, 3.6), None, 3.0), ((9.0, 6.8), 25.0, 5.0), ((16.0, 8.6), 6.0, 8.0), ((24.0, 9.0), 0.0, 10.0),
        ((32.0, 9.0), 0.0, 11.0), ((41.0, 8.0), None, 11.0), ((50.0, 0.0), -90.0, 10.0),
        ((41.0, -8.0), None, 10.0), ((32.0, -9.0), 180.0, 11.0), ((24.0, -9.0), 180.0, 11.0),
        ((16.0, -8.6), 174.0, 10.0), ((9.0, -6.8), 155.0, 8.0), ((4.0, -3.6), None, 5.0), ((0.0, 0.0), 135.0, 3.0),
        ((-1.6, 1.1), None, 1.5), ((-3.0, 0.0), None, 1.0)]
WAYPOINTS = [(x, 0.0, z) for (x, z), _, _ in LEGS]
SPEEDS = [v for _, _, v in LEGS[1:]]                       # nominal, per segment (into each waypoint)
DIRS = [None if d is None else (np.cos(np.radians(d)), 0.0, np.sin(np.radians(d))) for _, d, _ in LEGS]


def make_traj():
    return MinSnap(WAYPOINTS, SPEEDS, dirs=DIRS)


def thrust_max_table(P, vax=np.linspace(0.0, 16.0, 33)):
    """Per-side thrust at full PWM, steady rpm, against axial inflow."""
    out = []
    for va in vax:
        lo, hi = 0.0, 60000.0
        for _ in range(50):
            r = 0.5 * (lo + hi)
            V = float(P.vbat(np.array([1.0, 1.0]), np.array([r, r])))
            lo, hi = (r, hi) if float(P.motor_torque(V, r)) > float(P.prop(r, va)[1]) else (lo, r)
        out.append(float(P.prop(lo, va)[0]))
    return vax, np.array(out)


def flatness_profile(ctrl, traj, dt=0.02, wind=None):
    """Attitude, thrust and the actuators the trajectory asks for, sample by sample.
    wind(t) -> world wind (m/s): the aero sees the air velocity v - wind(t)."""
    air = (lambda t, v: v) if wind is None else (lambda t, v: v - wind(t))
    m = ctrl.m
    ts = np.arange(0.0, traj.period, dt)
    Rs, Ts, by, nose = [], [], ctrl.by_hint, ctrl.nose_now
    for t in ts:
        p, v, a = traj(t)
        R, T = ctrl.attitude_thrust(ctrl.mass * (a - GVEC), air(t, v), ctrl.xs[IS].sum(), by, traj.psi(t), nose_hint=nose)
        Rs.append(R); Ts.append(T); by, nose = R[:, 1], R[:, 0]
    Om = np.array([logm_so3(Rs[k].T @ Rs[k + 1]) / dt for k in range(len(ts) - 1)] + [np.zeros(3)])
    Omd = np.gradient(Om, dt, axis=0)
    J = ctrl.J
    rows = []
    for k, t in enumerate(ts):
        v = air(t, traj(t)[1])
        vb = Rs[k].T @ v
        mom = J @ Omd[k] + np.cross(Om[k], J @ Om[k])
        W = m.W
        dT, d, s = np.linalg.solve(W[:, [0, 2, 3]], mom - W[:, 1] * Ts[k] - m.moment_aero(vb, Om[k]))
        Tr, Tl = 0.5 * (Ts[k] + dT), 0.5 * (Ts[k] - dT)
        g = m.gains([Tr, Tl], vb)
        g = np.where(np.abs(g) < 1e-4, 1e-4, g)
        dr, dl = 0.5 * (s + d) / g[0], 0.5 * (s - d) / g[1]
        rows.append((t, np.linalg.norm(v), Tr, Tl, dl, dr, vb[0], np.linalg.norm(Om[k])))
    return np.array(rows)


def make_feasible(ctrl, tmax, elevon_frac=0.8, thrust_frac=0.9, om_max=10.0, wind=None):
    vax_t, T_t = tmax

    def feasible(traj):
        r = flatness_profile(ctrl, traj, wind=wind)
        Tm = thrust_frac * np.interp(np.maximum(r[:, 6], 0.0), vax_t, T_t)
        ok_T = np.all((r[:, 2] >= 0) & (r[:, 3] >= 0) & (r[:, 2] <= Tm) & (r[:, 3] <= Tm))
        ok_d = np.all(np.abs(r[:, 4:6]) <= elevon_frac * ctrl.emax)
        return bool(ok_T and ok_d and np.all(r[:, 7] <= om_max))

    return feasible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dt", type=float, default=1.0 / 8000)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    model = fit_flight(P)
    traj = make_traj()
    xs = with_heading(xs0, traj.psi(0.0))
    planner = FlatINDI(P, xs, us, traj, model=model, heading="ref")
    tmax = thrust_max_table(P)
    traj.fit_time(make_feasible(planner, tmax))
    r = flatness_profile(planner, traj)
    acc = np.array([np.linalg.norm(traj(t)[2]) for t in r[:, 0]])
    print(f"min-snap through {len(WAYPOINTS)} waypoints, time scale c = {traj.c:.3f}: lap {traj.period:.1f} s, "
          f"speed max {r[:, 1].max():.1f} m/s, accel max {acc.max():.1f} m/s^2, rate max {r[:, 7].max():.1f} rad/s, "
          f"elevon max {np.abs(r[:, 4:6]).max():.0f} deg, thrust/side max {r[:, 2:4].max():.2f} N")
    xs = with_heading(xs0, traj.psi(0.0))
    ctrls = {
        # 40 Hz filters, servo lead 0.5, attitude gains scheduled to 150 / 25 at
        # speed: the settings that fly the lap (grid in docs/controllers.md)
        "FlatINDI (traj yaw)": lambda: FlatINDI(P, xs, us, traj, model=model, heading="ref", f_lpf=40.0,
                                                servo_lead=0.5, k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3),
        "TinyMPC+ref": lambda: RefTinyMPC(P, xs, us, traj),
    }
    T = traj.period + 1.0
    for name, make in ctrls.items():
        if a.only and a.only != name:
            continue
        report(name, fly(P, xs, make(), traj, T, sim_dt=a.sim_dt), T)


if __name__ == "__main__":
    main()
