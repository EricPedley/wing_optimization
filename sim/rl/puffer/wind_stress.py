"""Wind stress test on the oblong lap: how much gust and steady wind each
controller survives, on the JAX plant at 8 kHz, true state, everything else
nominal (or with --model, the plant parameters randomized as bench.py x1).

Controllers:
  indi     plan.py's min-snap lap flown by FlatINDI
  indi_wa  ... with the current wind known: its aero model on the air velocity
  indi_wf  ... and the wind forecast (the episode's whole wind series, smoothed
           zero-phase): the reference attitude / rates from the air velocity,
           the attitude command solved for the wind a servo lag (60 ms) ahead
  indi_wft ... and the lap's time-scaling refit with the forecast airspeeds
  track    the same lap flown by the tracking RNN (§5c `final600`: reference + feedforward)
  student  the DAgger-distilled waypoint RNN (§5d-2: the next 3 gates only, no planner)
More policies by --pol NAME=PATH: a NAME starting "track" flies the planned lap
through the tracking env's interface, "student" the waypoint one (2 x 256 MinGRU);
"trackw" the tracking interface with the oracle wind observation (TS_WIND_OBS:
the true wind now and 0.25 / 0.5 / 1 s ahead); "trackf" / "trackwf" the same
with path following (the reference re-phased to the airframe's progress, as
the env's ref_sync).

Wind: a steady wind of fixed speed from a random horizontal direction (world
x-z; y is up) plus a 3-axis OU gust of the given std and time constant.  Or
(--grid dryden / dryden_hi, --physical) MIL-F-8785C low-altitude Dryden
turbulence as the env's wind_model 1 (wind.h): W20 and the lap height set the
log-profile mean wind, sigma_w = 0.1 W20, sigma_u = sigma_v larger near the
ground, length scales growing with height; the intensities and mean wind follow
the airframe's height each step, and the ground is the lap height below.

Per episode: one lap from the podium to the finish gate (or 40 s).  Failure
= non-finite, or > 5 m from the planned *path* (the nearest point of it, so
the time-free student and the time-indexed controllers are scored alike).
With --physical, drift is not a failure: a crash is hitting the ground (the
lap flown GROUND m up), a sustained spin (|body rate| > 25 rad/s for 0.25 s)
or a non-finite state; the episode runs the full 40 s (or to the finish) and
the drift is reported (max distance to the path, laps finished).
Tracking = distance to the planned path: mean, max, time within 0.5 m.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.wind_stress [--episodes 16] [--grid gust|steady|sharp|all]
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from sim.rl.puffer import bench as B
from sim.rl.puffer import bench_wp as BW

P = B.PUFFER
POL = {
    "student": dict(path=f"{P}/ts_distill/student3.bin", hidden=256, layers=2, act_el=45.0, act_pwm=0.64),
    "track": dict(path=f"{P}/ts_bench/final600.bin", hidden=256, layers=2, act_el=29.334247056394815,
                  act_pwm=0.4286837081424892),
}
FAIL_DIST = 5.0
GRIDS = {
    # (steady wind m/s, gust std m/s, gust tau s)
    "gust": [(0.0, s, 0.5) for s in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)],
    "steady": [(w, 0.0, 0.5) for w in (2.0, 4.0, 6.0, 8.0)],
    "sharp": [(0.0, s, 0.1) for s in (1.0, 2.0, 3.0)],
}
GRIDS["all"] = GRIDS["gust"] + GRIDS["steady"] + GRIDS["sharp"]
# past the limit: is it drift or loss of control?
GRIDS["wall"] = [(0.0, 2.0, 0.5), (0.0, 3.0, 0.5), (0.0, 2.0, 0.1)]
# the failures to climb on (wind-aware INDI, §5e-4)
GRIDS["climb"] = [(0.0, 2.0, 0.5), (0.0, 3.0, 0.5), (0.0, 2.0, 0.1), (8.0, 0.0, 0.5), (4.0, 1.5, 0.3)]
GRIDS["hard"] = [(0.0, s, 0.5) for s in (1.5, 2.0, 3.0, 4.0)] + [(0.0, s, 0.1) for s in (2.0, 3.0)] + \
    [(w, 0.0, 0.5) for w in (6.0, 8.0)] + [(4.0, 1.5, 0.3)]
# steady + gust together (the wide training model draws both)
GRIDS["mixed"] = [(w, s, 0.3) for w, s in ((2.0, 1.0), (4.0, 1.0), (4.0, 1.5), (5.0, 1.5))]
GRIDS["gust4"] = [(0.0, 4.0, 0.5)]               # the gust wall alone
# Dryden low-altitude turbulence (--physical): (W20 m/s, lap height m); the ground
# is the lap height below the lap.  W20 15 kt (7.7 m/s) is the spec's "light"
GRIDS["dryden"] = [(w, h) for w in (2.0, 4.0, 6.0, 8.0) for h in (10.0, 30.0, 50.0)]
GRIDS["dryden_hi"] = [(w, h) for w in (8.0, 10.0, 12.0) for h in (10.0, 30.0, 50.0)]

FT, Z0 = 0.3048, 0.15 * 0.3048


def dryden_at(w20, h):
    """MIL-F-8785C low altitude at height h (m): mean wind, sigma_u (= sigma_v), sigma_w."""
    h = max(h, 3.0)
    hf = h / FT
    sw = 0.1 * w20
    return w20 * np.log(h / Z0) / np.log(20 * FT / Z0), sw / (0.177 + 0.000823 * hf) ** 0.4, sw


def dryden_unit(rng, n, w20, h0, vref=6.0, dt=None):
    """The unit-variance Dryden gust (u, v, w), n + 1 control steps, as the env
    (wind.h): u first order T_u = L_u / V, v and w (1 + sqrt3 T s) / (1 + T s)^2,
    T from the lap height h0 and V = max(W(h0), vref)."""
    dt = B.CTRL_DT if dt is None else dt
    h = max(h0, 3.0)
    W, _, _ = dryden_at(w20, h)
    V = max(W, vref)
    Lu = h / (0.177 + 0.000823 * h / FT) ** 1.2
    T = (Lu / V, Lu / V, h / V)
    g = np.zeros((n + 1, 3))
    y = np.zeros((2, 2))
    for c in range(2):
        y[c, 0] = rng.normal()
        y[c, 1] = 0.5 * y[c, 0] + 0.5 * rng.normal()
    au = np.exp(-dt / T[0])
    a = [np.exp(-dt / T[1]), np.exp(-dt / T[2])]
    g[0, 0] = rng.normal()
    s3 = np.sqrt(3.0)
    for k in range(n + 1):
        if k:
            g[k, 0] = au * g[k - 1, 0] + np.sqrt(1 - au * au) * rng.normal()
        for c in range(2):
            y[c, 1] += (1 - a[c]) * (y[c, 0] - y[c, 1])
            y[c, 0] = a[c] * y[c, 0] + np.sqrt(1 - a[c] ** 2) * rng.normal()
            g[k, 1 + c] = (s3 * y[c, 0] + (1 - s3) * y[c, 1]) / np.sqrt(2.0)
    return g


def dryden_world(ep, g, y):
    """World wind from unit gust sample(s) g with the airframe at world height y (lap at 0)."""
    W, su, sw = dryden_at(ep["w20"], ep["h0"] + y)
    c, s = ep["wdir"]
    u, v = W + su * g[..., 0], su * g[..., 1]
    return np.stack([c * u - s * v, sw * g[..., 2], s * u + c * v], -1)

_W = {}


def _setup():
    W = B._setup()
    if "tree" not in _W:
        tr = W["traj"]
        pts = np.array([tr(t)[0] for t in np.arange(0.0, tr.period, 0.002)])
        _W["tree"] = cKDTree(pts)
        _W["wp"] = BW.WPLib(45.0, 0.64, 1.0)        # gates for the finish (and the student's obs)
    return W


GROUND = 10.0
SPIN_RATE, SPIN_TIME = 25.0, 0.25


FORECAST_HZ = 3.0          # the forecast's zero-phase low-pass (the flatness map differentiates it)
FORECAST_LEAD = 0.06       # s: the attitude command's wind, a servo lag ahead


INDI_VARIANTS = {}         # name -> options (--indi NAME=JSON); kinds starting "indi_v"


def indi_controller(W, traj, opts=None):
    """bench.py's FlatINDI (the settings that fly the lap) on a given lap; opts
    override its constructor arguments, or set its attributes (T_floor,
    air_max, wind_lead), "forecast_hz" the forecast's low-pass."""
    kw = dict(heading="ref", f_lpf=40.0, servo_lead=0.5, k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3)
    attrs = {}
    for k, v in (opts or {}).items():
        if k in ("forecast", "forecast_hz"):
            continue
        if k in ("T_floor", "air_max", "wind_lead", "alt_priority"):
            attrs[k] = v
        else:
            kw[k] = tuple(v) if isinstance(v, list) else v
    c = W["FlatINDI"](W["P"], W["xs"], W["us"], traj, model=W["model"], **kw)
    c._opts_attrs = attrs
    return c


def replan(W, forecast):
    """plan.py's lap, its time scale refit with the forecast airspeeds (the same
    path: a uniform time scale keeps a min-snap path's shape).  If no scale in
    plan.py's range is feasible in this wind, the still-air lap."""
    from sim.flat_indi.plan import make_feasible, make_traj, thrust_max_table
    if "tmax" not in _W:
        _W["tmax"] = thrust_max_table(W["P"])
    traj = make_traj()
    planner = W["FlatINDI"](W["P"], W["xs"], W["us"], traj, model=W["model"], heading="ref")
    planner.wind_at = forecast
    try:
        traj.fit_time(make_feasible(planner, _W["tmax"], wind=forecast))
    except ValueError:
        return W["traj"]
    return traj


NO_ORACLE = False   # trackw*: zeros for the oracle wind (what the policy has in flight)
EST = None      # the GPS-aided INS (ts_ins.h): None = true state, else {} or its params (list of 12)


def _ins():
    """The estimator's ctypes handle (bench_lib.c's tsb_ins_*), per process."""
    if "ins" not in _W:
        L = B.EnvLib(POL["track"]["act_el"], POL["track"]["act_pwm"], cflags=("-DTS_INS_LIB",)).lib
        dp = B.ctypes.POINTER(B.ctypes.c_double)
        L.tsb_ins_reset.argtypes = [dp, B.ctypes.c_uint, dp, B.ctypes.c_double, B.ctypes.c_double, B.ctypes.c_double]
        L.tsb_ins_step.argtypes = [dp, dp, B.ctypes.c_double, dp]
        L.tsb_ins_aero.argtypes = [B.ctypes.c_int]
        L.tsb_ins_wind.argtypes = [dp]
        _W["ins"] = L
    return _W["ins"]


def run(kind, ep, model, physical=False, record=False):
    W = _setup()
    import jax.numpy as jnp
    lib, tree = _W["wp"], _W["tree"]
    lib.reset()
    traj = W["traj"]
    rng = np.random.default_rng(20_000 + ep["seed"])
    nK = int(BW.T_MAX / B.CTRL_DT)
    # the whole wind series up front (the same draws as stepping it): gust gs[k]
    # is the one acting up to t_k, gs[k + 1] through the step from t_k
    dry = ep.get("w20") is not None
    ground = ep["h0"] if dry else GROUND
    if dry:
        # Dryden: the unit gust, scaled at the airframe's height each step; `wind`
        # (the forecast's series, the crash airspeed) at the lap height
        gu = dryden_unit(rng, nK, ep["w20"], ep["h0"])
        wind = dryden_world(ep, gu, 0.0)
        gs = wind - wind.mean(0)
    else:
        ag = np.exp(-B.CTRL_DT / ep["gust_tau"])
        gs = np.zeros((nK + 1, 3))
        gs[0] = ep["gust_std"] * rng.normal(size=3)
        for k in range(nK):
            gs[k + 1] = ag * gs[k] + ep["gust_std"] * np.sqrt(1 - ag * ag) * rng.normal(size=3)
        wind = ep["wind_mean"] + gs
    wat = (lambda k, y: dryden_world(ep, gu[k], y)) if dry else (lambda k, y: wind[k])
    c_fit = None
    opts = INDI_VARIANTS.get(kind)
    if kind == "indi" or kind.startswith("indi_"):
        fc = kind.startswith("indi_wf") or (opts is not None and opts.get("forecast", True))
        if fc:
            from scipy.signal import butter, filtfilt
            hz = (opts or {}).get("forecast_hz", FORECAST_HZ)
            b, a_ = butter(2, hz, fs=1.0 / B.CTRL_DT)
            ws = filtfilt(b, a_, wind, axis=0)
            tk = np.arange(nK + 1) * B.CTRL_DT
            forecast = lambda t: np.array([np.interp(t, tk, ws[:, i]) for i in range(3)])
        if kind == "indi_wft":
            traj = replan(W, forecast)
            c_fit = getattr(traj, "c", None)
        ctrl = indi_controller(W, traj, opts)
        if fc:
            ctrl.wind_at, ctrl.wind_lead = forecast, FORECAST_LEAD
        for k_, v_ in ctrl._opts_attrs.items():
            setattr(ctrl, k_, v_)
    elif kind.startswith("trackw"):
        if "libw" not in _W:
            pw = POL[kind]
            _W["libw"] = B.EnvLib(pw["act_el"], pw["act_pwm"], cflags=("-DTS_WIND_OBS",))
            _W["libw"].lib.tsb_set_wind.argtypes = [B.ctypes.POINTER(B.ctypes.c_double)]
        libw = _W["libw"]
        pw = POL[kind]
        f_ = kind.startswith("trackwf")
        ctrl = B.RNNController(B.MinGRUPolicy(pw["path"], libw.n_obs, 4, pw["hidden"], pw["layers"]), libw,
                               follow=f_, sync=f_)
    elif kind.startswith("trackf"):
        if "lib" not in W:
            W["lib"] = B.EnvLib(POL[kind]["act_el"], POL[kind]["act_pwm"])
        pw = POL[kind]
        ctrl = B.RNNController(B.MinGRUPolicy(pw["path"], W["lib"].n_obs, 4, pw["hidden"], pw["layers"]), W["lib"],
                               follow=True, sync=True)
    elif kind.startswith("track"):
        ctrl = B.make_controller("rnn", W, POL[kind])
    else:
        pol = POL[kind]
        pi = B.MinGRUPolicy(pol["path"], lib.n_obs + pol.get("extra_obs", 0), 4, pol["hidden"], pol["layers"])
        a_prev = np.zeros(4)
    x = W["xs"].copy()
    p0, v0, _ = traj(0.0)
    x[0:3], x[3:6] = p0, v0
    buf = jnp.tile(jnp.asarray(x[17:19])[None, :], (B.ND_MAX, 1))
    prm = {k: jnp.asarray(v) for k, v in ep["prm"].items()}
    f_ext, m_ext = jnp.asarray(ep["f_ext"]), jnp.asarray(ep["m_ext"])
    finish = lib.n_wp - 1
    dev, failed, lap, cause, spin, where = [], False, None, None, 0.0, None
    trace = []
    xj = jnp.asarray(x)
    xn = np.asarray(xj)
    xe = xn.copy()                          # what the controller sees
    est_err, wind_err = [], []
    if EST is not None:
        ins = _ins()
        dp = lambda a: np.ascontiguousarray(a, np.float64).ctypes.data_as(B.ctypes.POINTER(B.ctypes.c_double))
        prm_ins = EST.get("params") if isinstance(EST, dict) else None
        x0c = np.ascontiguousarray(xn, np.float64)
        est_wind = isinstance(EST, dict) and EST.get("wind", False)
        ins.tsb_ins_aero(1 if est_wind else 0)
        w_est = np.zeros(3)
        ins.tsb_ins_reset(dp(x0c), 50_000 + ep["seed"], dp(prm_ins) if prm_ins is not None else None,
                          0.05, np.radians(1.0), np.radians(3.0))
        xe_buf = np.zeros(19)
    for k in range(nK):
        t = k * B.CTRL_DT
        gust = gs[k + 1]
        if kind.startswith("indi_w") or opts is not None:
            ctrl.wind_now = wat(k, xn[1])
        if kind.startswith("trackw"):
            wv = np.ascontiguousarray(np.concatenate([wat(min(k + d, nK), xn[1]) for d in (0, 62, 125, 250)]),
                                      np.float64)
            if EST is not None or NO_ORACLE:
                wv[:] = 0.0                 # flying on its sensors: no oracle wind
            if EST is not None and est_wind:
                wv[:] = np.tile(w_est, 4)   # ... but the filter's own wind estimate, held
            libw.lib.tsb_set_wind(wv.ctypes.data_as(B.ctypes.POINTER(B.ctypes.c_double)))                # what an airspeed sensor / estimator sees now
        if kind.startswith("student"):
            ob = lib.obs(xe, a_prev)           # (gates advance on the true crossings: lib.gate below)
            if pi.We.shape[1] == len(ob) + 3:  # a wind-aware student: + the INS's wind estimate (body, /5)
                w_ = w_est if (EST is not None and est_wind) else np.zeros(3)
                q0, q1, q2, q3 = xe[6:10]
                Rq = np.array([[1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
                               [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
                               [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 * q1 + q2 * q2)]])
                ob = np.r_[ob, Rq.T @ w_ / 5.0]
            a, _ = pi(ob)
            a_prev = a
            u = lib.command(a)
        else:
            u = np.asarray(ctrl(t, xe), float)
        w1 = wat(k + 1, xn[1])
        xj, buf = W["hold"](xj, buf, jnp.asarray(u), prm, jnp.asarray(w1), f_ext, m_ext, ep["nd"])
        x1 = np.asarray(xj)
        if record:
            trace.append(np.r_[t, x1, u, w1])
        if not np.all(np.isfinite(x1)):
            failed, cause = True, "nan"
            break
        d, i_near = tree.query(x1[0:3])
        dev.append(d)
        st, _, g, _ = lib.gate(xn[0:3], x1[0:3])
        if EST is not None:
            ins.tsb_ins_step(dp(np.ascontiguousarray(xn, np.float64)), dp(np.ascontiguousarray(x1, np.float64)),
                             B.CTRL_DT, xe_buf.ctypes.data_as(B.ctypes.POINTER(B.ctypes.c_double)))
            xe = xe_buf.copy()
            if est_wind:
                ins.tsb_ins_wind(w_est.ctypes.data_as(B.ctypes.POINTER(B.ctypes.c_double)))
                wt = w1
                wind_err.append(np.linalg.norm((w_est - wt)[[0, 2]]))
            qd = abs(float(np.dot(xe[6:10], x1[6:10])))
            est_err.append((np.linalg.norm(xe[0:3] - x1[0:3]), abs(xe[1] - x1[1]), np.linalg.norm(xe[3:6] - x1[3:6]),
                            np.degrees(2 * np.arccos(min(qd, 1.0)))))
        else:
            xe = x1
        xn = x1
        if physical:
            spin = spin + B.CTRL_DT if np.linalg.norm(x1[10:13]) > SPIN_RATE else 0.0
            if x1[1] < -ground:
                failed, cause = True, "ground"
            elif spin >= SPIN_TIME:
                failed, cause = True, "spin"
            if failed:
                # where on the lap (planned time of the nearest path point) and how
                # fast through the air, at the crash
                where = dict(t_plan=float(i_near * 0.002), t=float(t), airspeed=float(np.linalg.norm(
                    x1[3:6] - w1)), ground_speed=float(np.linalg.norm(x1[3:6])))
                break
        elif d > FAIL_DIST:
            failed, cause = True, "drift"
            break
        if st != 0 and g == finish:
            lap = t + B.CTRL_DT
            break
    dv = np.array(dev) if dev else np.array([np.nan])
    if lap is None and not failed and not physical:
        failed, cause = True, "timeout"     # never finished in 40 s
    return dict(kind=kind, seed=ep["seed"], wind=ep["wind_speed"], gust=ep["gust_std"], tau=ep["gust_tau"],
                w20=ep.get("w20"), h0=ep.get("h0"),
                model=model, failed=bool(failed), cause=cause, where=where, c_fit=c_fit, lap=lap,
                **(dict(trace=np.array(trace)) if record else {}), dev_mean=float(np.nanmean(dv)),
                dev_max=float(np.nanmax(dv)), within=float(np.mean(dv <= 0.5)),
                **(dict(est_p=float(np.sqrt(np.mean(np.square([e[0] for e in est_err])))),
                        est_h=float(np.sqrt(np.mean(np.square([e[1] for e in est_err])))),
                        est_v=float(np.sqrt(np.mean(np.square([e[2] for e in est_err])))),
                        est_att=float(np.sqrt(np.mean(np.square([e[3] for e in est_err])))),
                        est_p_max=float(np.max([e[0] for e in est_err])))
                   if est_err else {}),
                **(dict(est_wind=float(np.sqrt(np.mean(np.square(wind_err))))) if wind_err else {}))


def _job(args):
    POL.update(args[3])                     # extra policies, in the worker process
    INDI_VARIANTS.update(args[6])
    global GROUND
    GROUND = args[5]
    global EST, NO_ORACLE
    EST = args[7] if len(args) > 7 else None
    NO_ORACLE = args[8] if len(args) > 8 else False
    return run(*args[:3], physical=args[4])


def episode(seed, wind, gust, tau=None, model=False):
    """One episode's plant and wind: (steady, gust std, tau) OU, or with tau None
    Dryden (wind = W20, gust = the lap height)."""
    from sim.mpc.plant import ESC_DELAY
    nominal = dict(vfull=4.251, esc_delay=ESC_DELAY)
    ep = B.sample_episode(seed, 1.0 if model else 0.0, nominal, ("model",) if model else ())
    r = np.random.default_rng(30_000 + seed)
    th = r.uniform(0, 2 * np.pi)
    if tau is None:
        ep.update(w20=wind, h0=gust, wdir=(np.cos(th), np.sin(th)), wind_mean=np.zeros(3), wind_speed=wind,
                  gust_std=gust, gust_tau=0.0)
        return ep
    ep.update(wind_mean=wind * np.array([np.cos(th), 0.0, np.sin(th)]), wind_speed=wind, gust_std=gust,
              gust_tau=tau)
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--grid", default="all", choices=list(GRIDS))
    ap.add_argument("--kinds", default="indi,track,student")
    ap.add_argument("--model", action="store_true", help="plant parameters randomized (bench.py x1) too")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--seed0", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pol", action="append", default=[], help="NAME=PATH[@HIDDENxLAYERS] (NAME track* or student*)")
    ap.add_argument("--est", action="store_true", help="controllers fly on the GPS-aided INS estimate "
                    "(ts_ins.h: 10 Hz M10 GPS, IMU, no baro / mag), not the true state; no oracle wind")
    ap.add_argument("--est-wind", action="store_true", help="with --est: the filter estimates the wind (force-model "
                    "fusion, ts_ins_aero) and trackw* policies see its estimate in the wind slots")
    ap.add_argument("--no-oracle", action="store_true", help="trackw*: zeros for the oracle wind, true state")
    ap.add_argument("--physical", action="store_true", help="crash = ground / spin / non-finite; drift allowed")
    ap.add_argument("--ground", type=float, default=GROUND, help="m below the lap (--physical)")
    ap.add_argument("--indi", action="append", default=[], help='NAME=JSON: a FlatINDI variant (NAME indi_v*), '
                    'e.g. indi_v1={"T_floor": 0.6, "pwm_min": 0.3}')
    a = ap.parse_args()
    kinds = a.kinds.split(",")
    extra = {}
    for spec in a.pol:
        name, path = spec.split("=", 1)
        base = "track" if name.startswith("track") else "student"   # trackw*: the tracking interface too
        size = {}
        if "@" in path:                     # PATH@HIDDENxLAYERS[w], e.g. student.bin@64x2 (w: + the wind estimate)
            path, hl = path.rsplit("@", 1)
            wind_in = hl.endswith("w")
            h, l = hl.rstrip("w").split("x")
            size = dict(hidden=int(h), layers=int(l), extra_obs=3 if wind_in else 0)
        extra[name] = dict(POL[base], path=os.path.abspath(os.path.expanduser(path)), **size)
    POL.update(extra)
    variants = {}
    for spec in a.indi:
        name, js = spec.split("=", 1)
        assert name.startswith("indi_v"), name
        variants[name] = json.loads(js)
    INDI_VARIANTS.update(variants)
    for k in kinds:
        assert k in ("indi", "indi_wa", "indi_wf", "indi_wft") or k in POL or k in INDI_VARIANTS, \
            f"unknown controller {k} (add it with --pol {k}=PATH)"
    grid = [c if len(c) == 3 else (c[0], c[1], None) for c in GRIDS[a.grid]]
    dry = grid[0][2] is None
    assert not dry or a.physical, "the Dryden grids are --physical (the ground is the lap height)"
    est = ({"wind": a.est_wind} if a.est else None)
    jobs = [(k, episode(a.seed0 + i, w, s, tau, a.model), a.model, extra, a.physical, a.ground, variants, est, a.no_oracle)
            for (w, s, tau) in grid for i in range(a.episodes) for k in kinds]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    print(f"{len(rows)} episodes in {time.time() - t0:.0f} s, model {'randomized' if a.model else 'nominal'}"
          + (", Dryden, the ground the lap height below" if dry else
             f", ground {a.ground:g} m below" if a.physical else ""))
    print(("| W20 | lap height | " if dry else "| steady wind | gust std (tau) | ") + " | ".join(kinds) + " |")
    print("|---|---|" + "---|" * len(kinds))
    for (w, s, tau) in grid:
        cells = []
        for k in kinds:
            r = [x for x in rows if x["kind"] == k and x["wind"] == w and x["gust"] == s
                 and (tau is None or x["tau"] == tau)]
            ok = [x for x in r if not x["failed"]]
            f = sum(x["failed"] for x in r)
            if a.physical:
                causes = {c: sum(x["cause"] == c for x in r) for c in ("ground", "spin", "nan")}
                cs = ", ".join(f"{v} {c}" for c, v in causes.items() if v)
                fin = sum(x["lap"] is not None for x in r)
                drift = np.median([x["dev_max"] for x in r])
                est = ""
                if r and "est_p" in r[0]:
                    est = (f"; est rms pos {np.mean([x['est_p'] for x in r]):.2f} m (height "
                           f"{np.mean([x['est_h'] for x in r]):.2f}), vel {np.mean([x['est_v'] for x in r]):.2f} m/s, "
                           f"att {np.mean([x['est_att'] for x in r]):.1f} deg")
                    if "est_wind" in r[0]:
                        est += f", wind (horizontal) {np.mean([x['est_wind'] for x in r]):.2f} m/s"
                cells.append(f"{f}/{len(r)} crashed{' (' + cs + ')' if cs else ''}; {fin} finished; "
                             f"max drift median {drift:.1f} m; mean {np.mean([x['dev_mean'] for x in r]):.2f} m{est}")
            elif ok:
                cells.append(f"{f}/{len(r)} failed; {np.mean([x['dev_mean'] for x in ok]):.2f} mean, "
                             f"{np.mean([x['dev_max'] for x in ok]):.2f} max, {100 * np.mean([x['within'] for x in ok]):.0f}% <0.5 m")
            else:
                cells.append(f"{f}/{len(r)} failed")
        head = f"| {w:g} m/s | {s:g} m | " if dry else f"| {w:g} m/s | {s:g} m/s ({tau:g} s) | "
        print(head + " | ".join(cells) + " |", flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(rows=rows, args=vars(a)), fh, indent=1)


if __name__ == "__main__":
    main()
