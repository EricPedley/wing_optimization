"""The oblong figure-eight as the paper would fly it: a few waypoints (none in
the middle of a turn), a minimum-snap trajectory through them with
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
from sim.flat_indi.phi_model import fit
from sim.minsnap import MinSnap
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IS, Plant
from sim.mpc.ref_mpc import RefTinyMPC

# world (x along the long lobe, y up, z): hover at the short lobe's tip, the
# crossing, out along the long lobe, around its end (the turn itself left to
# the planner), back, the short lobe, hover where it started
WAYPOINTS = [(-3, 0, 0), (-1.5, 0, -1.0), (0, 0, 0), (12, 0, 4), (30, 0, 9), (44, 0, 9), (44, 0, -9),
             (30, 0, -9), (12, 0, -4), (0, 0, 0), (-1.5, 0, 1.0), (-3, 0, 0)]
SPEEDS = [1.0, 1.5, 4.0, 9.0, 11.0, 9.0, 11.0, 9.0, 4.0, 1.5, 1.0]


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


def flatness_profile(ctrl, traj, dt=0.02):
    """Attitude, thrust and the actuators the trajectory asks for, sample by sample."""
    m = ctrl.m
    ts = np.arange(0.0, traj.period, dt)
    Rs, Ts, by = [], [], ctrl.by_hint
    for t in ts:
        p, v, a = traj(t)
        R, T = ctrl.attitude_thrust(ctrl.mass * (a - GVEC), v, ctrl.xs[IS].sum(), by, traj.psi(t))
        Rs.append(R); Ts.append(T); by = R[:, 1]
    Om = np.array([logm_so3(Rs[k].T @ Rs[k + 1]) / dt for k in range(len(ts) - 1)] + [np.zeros(3)])
    Omd = np.gradient(Om, dt, axis=0)
    J = ctrl.J
    rows = []
    for k, t in enumerate(ts):
        v = traj(t)[1]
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


def make_feasible(ctrl, tmax, elevon_frac=0.8, thrust_frac=0.9, om_max=10.0):
    vax_t, T_t = tmax

    def feasible(traj):
        r = flatness_profile(ctrl, traj)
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
    model = fit(P, speed=(0.0, 12.0), alpha_deg=(-10.0, 100.0), envelope=(2.0, 6.0, 8.0), aero_moment=True)
    traj = MinSnap(WAYPOINTS, SPEEDS)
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
