"""Export the tailsitter plant, its aero lattice and the oblong figure-eight
reference for the PufferLib C environment (ocean/tailsitter).

Everything the C side needs that is constant per wing is evaluated here with
the same JAX expressions the plant uses (sim/mpc/plant.py, sim/wing_jax.py),
so the C port only has to repeat the per-state arithmetic.  The reference is
the planned lap of sim/flat_indi/plan.py, sampled at the control rate, with
FlatINDI's nominal flight of it as a library of consistent start states
(rpm, PWM filter, servos) for episodes that begin mid-lap.

File: a sequence of records [int32 name length][name][int32 count][count x
float64], read by name in tailsitter.h.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.export [--out PATH]
"""

import argparse
import os
import struct

import numpy as np

from sim import wing_jax as wj
from sim.flat_indi.controller import FlatINDI
from sim.flat_indi.oblong import fly, with_heading
from sim.flat_indi.phi_model import fit_flight
from sim.flat_indi.plan import DIRS, SPEEDS, WAYPOINTS, flatness_profile, make_feasible, make_traj, thrust_max_table
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import ESC_DELAY, IQ, IS, Plant, qrot

CTRL_DT = F.DT                  # 250 Hz
HOVER_TAIL = 1.5                # s of hover appended to the lap before it repeats
DEFAULT_OUT = os.path.expanduser("~/code/PufferLib-tailsitter/ocean/tailsitter/tailsitter.dat")


def strip_constants(w, s):
    """Per-strip and per-panel constants of wing_jax.flow / _forces."""
    a = lambda k: np.asarray(s[k], float)
    n = len(a("y"))
    chord, y, tw = a("chord"), a("y"), a("twist")
    c_flat, z_down = a("c_flat"), a("z_down")
    ct, st = np.cos(tw)[:, None], np.sin(tw)[:, None]
    half_wash = 0.5 * w["slipstream_width"] * w["prop_diameter"]
    in_wash = np.where(a("wing") > 0, np.asarray(wj.span_cover(np.abs(y), np.maximum(a("dy"), 1e-9),
                                                                 w["motor_y"] - half_wash,
                                                                 w["motor_y"] + half_wash)), 0.0)
    th = np.arccos(np.clip(1.0 - 2.0 * a("xh"), -1.0 + 1e-9, 1.0 - 1e-9))
    th_r = np.arccos(np.clip(1.0 - 2.0 * (1.0 - a("xh")), -1.0 + 1e-9, 1.0 - 1e-9))
    arm = lambda xa: np.stack([w["cgX"] - (a("leX") + xa * chord), y, w["cgZ"] - a("zUp")], 1)
    clmax_c = (w["cl_max_base"] + w["cl_max_camber_gain"] * a("camber_max")
               + w["cl_max_tc_gain"] * (a("tc") - w["cl_max_tc_ref"]) - w["cl_max_re_gain"] * np.log(w["cl_max_re_ref"]))
    strip = dict(
        chord=chord, right=a("right"), lift=a("lift"), flap=a("flap"), k_len=a("k_len"),
        dA=chord * a("ds"), in_wash=in_wash, clmax_c=clmax_c, cd0=np.asarray(wj.cd0_for(w, a("tc"))),
        lift_fwd0=2.0 * (np.pi - th + np.sin(th)), mom_fwd0=0.25 * (np.sin(2.0 * th) - 2.0 * np.sin(th)),
        lift_rev0=-2.0 * (th_r - np.sin(th_r)), scale=np.cos(a("lam_h")) / np.cos(a("lam")),
        alpha_l0=-0.5 * a("a1") + a("a2") / 3.0, flap_cd0=a("flap") * w["flap_drag_k"] * (1.0 - a("xh")),
        cm0=0.25 * np.pi * (a("a2") - a("a1")),
        c_hat=c_flat * ct - z_down * st, n_hat=c_flat * st + z_down * ct, s_hat=a("s_hat"),
        c_flat=c_flat, z_down=z_down, r_c4=arm(0.25), rf25=arm(0.25), rf75=arm(0.75),
        xl=w["cgX"] - a("xLift"), w2d=a("vlm_w2d"))
    panel = dict(theta0=np.repeat(tw, wj.N_CHORD) - a("vlm_slope"), flap_panel=a("vlm_flap"),
                 P=a("vlm_P"), la=a("vlm_la"), ma=a("vlm_ma"), lb=a("vlm_lb"), mb=a("vlm_mb"))
    mats = dict(inv=a("vlm_inv"), H=a("vlm_H"), G=a("vlm_G"))
    assert w.get("fins") is None, "fins not ported"
    return n, strip, panel, mats


def pwm_for_thrust(P, T, vax, iters=30):
    """Steady PWM (R, L) making per-side thrust T at axial inflow vax: the
    rpm from the prop's thrust quadratic, its torque, the motor equation for
    the volts, and the resistive pack's sag by fixed point."""
    T = np.maximum(np.asarray(T, float), 0.0)
    D, rho = P.D, wj.RHO
    k = rho * D ** 4 * P.thrust_scale
    vd = vax / D
    a, b, c = P.ct[0] * k, P.ct[1] * k * vd, P.ct[2] * k * vd * vd - T
    n = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0.0))) / (2 * a)
    rpm = np.maximum(n * 60.0, 0.0)
    Q = np.array([float(P.prop(r, vax)[1]) for r in rpm])
    nm = 8.3 / P.kv
    volts = (Q / nm + P.I0 * np.tanh(rpm / 50.0)) * P.R + rpm / P.kv
    pwm = np.clip(volts / P.vfull, 0.0, 1.0)
    for _ in range(iters):
        pwm = np.clip(volts / float(P.vbat(pwm, rpm)), 0.0, 1.0)
    return pwm, rpm


def reference(P, xs0, us):
    """The planned lap at the control rate, then a hover tail, with the
    flatness attitude and FlatINDI's nominal flight."""
    model = fit_flight(P)
    traj = make_traj()
    xs = with_heading(xs0, traj.psi(0.0))
    planner = FlatINDI(P, xs, us, traj, model=model, heading="ref")
    traj.fit_time(make_feasible(planner, thrust_max_table(P)))
    xs = with_heading(xs0, traj.psi(0.0))
    T = traj.period + HOVER_TAIL
    n = int(round(T / CTRL_DT))
    ts = np.arange(n) * CTRL_DT
    pva = np.array([np.concatenate(traj(t)) for t in ts])
    from sim.flat_indi.controller import GVEC
    Rs, by, nose = [], planner.by_hint, planner.nose_now
    for t in ts:
        p, v, a = traj(t)
        R, _ = planner.attitude_thrust(planner.mass * (a - GVEC), v, planner.xs[IS].sum(), by,
                                       traj.psi(min(t, traj.period)), nose_hint=nose)
        Rs.append(R); by, nose = R[:, 1], R[:, 0]
    Rs = np.array(Rs)
    # the planner's feedforward (the flatness inversion through its model):
    # elevons L, R (deg) and per-side thrust -> PWM R, L; trim on the hover tail
    prof = flatness_profile(planner, traj, dt=CTRL_DT)
    uff = np.tile(np.asarray(us, float), (n, 1))
    for i, row in enumerate(prof[:n]):
        _, _, Tr, Tl, dl, dr, vax, _ = row
        pw, _ = pwm_for_thrust(P, np.array([Tr, Tl]), vax)
        uff[i] = [dl, dr, pw[0], pw[1]]
    ctrl = FlatINDI(P, xs, us, traj, model=model, heading="ref", f_lpf=40.0, servo_lead=0.5,
                    k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3)
    r = fly(P, xs, ctrl, traj, T)
    assert not r["crashed"], "FlatINDI crashed on the nominal lap"
    X = r["X"][:n]
    U = r["U"][:n]
    e = r["e"][: int(round(traj.period / CTRL_DT))]
    print(f"lap {traj.period:.2f} s (+{HOVER_TAIL} s hover), {n} samples; FlatINDI nominal rms "
          f"{np.sqrt(np.mean(e ** 2)):.3f} m max {e.max():.3f} m")
    # the frame the C side uses for the flatness attitude is the plant's
    # (aero body -> sim world); attitude_thrust's R is the same map (MW
    # converts only vectors it is handed), checked against the flown attitude
    Rx = np.array([np.asarray(qrot(x[IQ])) for x in X])
    ang = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Rs[:len(Rx)], Rx) - 1) / 2, -1, 1)))
    print(f"flatness vs flown attitude: median {np.median(ang):.1f} deg, 95% {np.percentile(ang, 95):.1f} deg")
    du = np.abs(uff - np.c_[X[:, 13:15], X[:, 17:19]])
    print(f"feedforward vs FlatINDI's flown actuators: elevon median {np.median(du[:, :2]):.1f} deg "
          f"(95% {np.percentile(du[:, :2], 95):.1f}), PWM median {np.median(du[:, 2:]):.3f} (95% {np.percentile(du[:, 2:], 95):.3f})")
    return traj, ts, pva, Rs, X, xs, uff, U


def write(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for name, arr in recs.items():
            a = np.ascontiguousarray(np.asarray(arr, np.float64).reshape(-1))
            b = name.encode()
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<i", a.size) + a.tobytes())
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB, {len(recs)} records)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args()
    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    w, s = P.model.w, P.model.s
    n, strip, panel, mats = strip_constants(w, s)
    traj, ts, pva, Rs, X, xs, uff, U = reference(P, np.asarray(xs0), np.asarray(us))
    sc = dict(
        n_strip=n, n_chord=wj.N_CHORD, rho=wj.RHO, mu=wj.MU,
        cgX=w["cgX"], cgZ=w["cgZ"], motor_y=w["motor_y"], motor_x_aft=w["motor_x_aft"], motor_z=w["motor_z"],
        prop_diameter=w["prop_diameter"], slipstream_dev=w["slipstream_dev"],
        cl_max_re_gain=w["cl_max_re_gain"], cl_max_ceiling=w["cl_max_ceiling"],
        flap_effectiveness=w["flap_effectiveness"], flap_stall_deg=w["flap_stall_deg"],
        flap_sat_deg=w["flap_sat_deg"], flap_clmax_keep=w["flap_clmax_keep"],
        flap_post_fade_deg=w["flap_post_fade_deg"], cd0_w=w["cd0"], cdmax=w["cdmax"],
        parasite_cda=w["parasite_cda"], body_side_cda=w["body_side_cda"], body_side_x=w["body_side_x"],
        body_side_z=w["body_side_z"],
        mass=P.mass, inertia=np.asarray(P.I), arm=np.asarray(P.arm), spin=np.asarray(P.spin),
        yaw_scale=P.yaw_scale, thrust_scale=P.thrust_scale, servo_tau=P.servo_tau, servo_rate=P.servo_rate,
        emax=P.emax, kv=P.kv, motor_r=P.R, motor_i0=P.I0, Jp=P.Jp, D=P.D, ct=np.asarray(P.ct),
        cp=np.asarray(P.cp), Rb=P.Rb, I_av=P.I_av, vfull=P.vfull, esc_delay=ESC_DELAY,
        trim_x=xs0, trim_u=us, start_x=xs,
        ctrl_dt=CTRL_DT, lap_period=traj.period, n_ref=len(ts),
        ref_pva=pva, ref_R=Rs, ref_X=X, ref_u=uff, indi_U=U,
        # the planner's waypoints (world, y up), the direction of travel pinned
        # at some (zero where free), and when the planned lap passes each
        n_wp=len(WAYPOINTS), wp=np.array(WAYPOINTS, float),
        wp_dir=np.array([np.zeros(3) if d is None else d for d in DIRS], float), wp_t=traj.t0,
        # the planner's nominal speed into each waypoint (its input, before time scaling)
        wp_v=np.r_[0.0, SPEEDS] / traj.c,
    )
    assert P.Rb > 0.0, "the C plant ports the resistive pack only"
    recs = dict(sc)
    recs.update({"s_" + k: v for k, v in strip.items()})
    recs.update({"p_" + k: v for k, v in panel.items()})
    recs.update({"m_" + k: v for k, v in mats.items()})
    write(a.out, recs)


if __name__ == "__main__":
    main()
