"""Band-limited stability and control derivatives, flight against model, by the same regression.

The angular acceleration in the rate loop's band (band-passed BAND Hz) is regressed on the
elevons' deflection (symmetric and differential), the body rates, alpha and beta, and the props'
thrust (mean and difference).  The measured one uses deflections through a servo of scanned lag
and delay (the best fit wins); the model's (sim.sysid.fit.Model at its prior parameters, driven
by the same flight's states and inputs) uses the model's own servo.  The ratio of each
derivative, flight over model, is what the model needs; the closed-loop rate dynamics hang on
the control power, the damping and the actuator's lag, which this measures directly, without
the full fit's trade-offs between parameters.

    uv run python -m sim.sysid.derivs FLIGHT.npz [--fit FIT.npz] [--t0 42 --t1 143]

--fit supplies the wind (and heading) knots for the flow angles (alpha and beta only enter
as regressors; in band they are mostly the attitude's motion).
"""
import argparse

import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, sosfiltfilt

from sim.sysid import fit as F

BAND = (1.0, 8.0)
DEG = np.pi / 180


def bp(x, fs=F.FS):
    return sosfiltfilt(butter(2, BAND, btype="band", fs=fs, output="sos"), np.asarray(x, float), axis=0)


def regress(y, X, names, edge=250):
    y, X = y[edge:-edge], X[edge:-edge]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ c
    r2 = 1 - r.var() / y.var()
    # parameter standard errors, inflated for the band-limited (correlated) residual
    s2 = r.var() * (F.FS / (2 * (BAND[1] - BAND[0])))
    cov = s2 * np.linalg.inv(X.T @ X)
    return dict(zip(names, c)), dict(zip(names, np.sqrt(np.diag(cov)))), r2


def regress_iv(y, X, Z, names, edge=250):
    """Two-stage least squares: X projected on the instruments Z (exogenous to the feedback
    loop: the pilot's setpoints), then y on the projection.  Standard errors by the residual."""
    y, X, Z = y[edge:-edge], X[edge:-edge], Z[edge:-edge]
    G, *_ = np.linalg.lstsq(Z, X, rcond=None)
    Xh = Z @ G
    c, *_ = np.linalg.lstsq(Xh, y, rcond=None)
    r = y - X @ c
    s2 = r.var() * (F.FS / (2 * (BAND[1] - BAND[0])))
    cov = s2 * np.linalg.inv(Xh.T @ Xh)
    # first-stage strength: the share of each regressor the instruments explain
    fs = 1 - ((X - Xh) ** 2).sum(0) / (X ** 2).sum(0)
    return dict(zip(names, c)), dict(zip(names, np.sqrt(np.diag(cov)))), 1 - r.var() / y.var(), dict(zip(names, fs))


def instruments(sp, thr, lags_ms=(0, 30, 60, 100, 150, 220)):
    """The pilot's rate setpoints (deg/s) and throttle, band-passed, at several lags."""
    cols = []
    for lag in lags_ms:
        k = int(round(lag * 1e-3 * F.FS))
        for x in (sp[:, 0], sp[:, 1], sp[:, 2], thr):
            cols.append(np.concatenate([np.full(k, x[0]), x[:len(x) - k]]))
    return bp(np.stack(cols, 1))


def regressors(el, gyro, al, be, T):
    sym = 0.5 * (el[:, 0] + el[:, 1])
    dif = 0.5 * (el[:, 0] - el[:, 1])
    cols = dict(d_sym=sym, d_dif=dif, p=gyro[:, 0], q=gyro[:, 1], r=gyro[:, 2],
                alpha=al / DEG, beta=be / DEG, T_mean=T.mean(1), T_dif=0.5 * (T[:, 0] - T[:, 1]))
    return {k: bp(v) for k, v in cols.items()}


AXES = {"roll": (0, ["d_dif", "d_sym", "p", "r", "beta", "T_dif"]),
        "pitch": (1, ["d_sym", "d_dif", "q", "alpha", "T_mean"]),
        "yaw": (2, ["d_dif", "d_sym", "r", "p", "beta", "T_dif"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight")
    ap.add_argument("--fit")
    ap.add_argument("--t0", type=float, default=42.0)
    ap.add_argument("--t1", type=float, default=143.0)
    ap.add_argument("--indi", choices=("all", "on", "off"), default="all")
    ap.add_argument("--iv", action="store_true",
                    help="instrumental variables (the setpoints) for the flight's regression")
    ap.add_argument("--selftest", action="store_true",
                    help="regress the model's angular acceleration as if it were the flight's (the "
                         "scan should find the model's servo and derivatives)")
    a = ap.parse_args()
    d = F.prepare(a.flight, a.t0, a.t1)
    m = F.Model()
    th0, _ = F.Model.prior()
    nk = d["nk"]
    wind = np.zeros(nk * 3, np.float32)
    head = None
    if a.fit:
        fz = np.load(a.fit)
        x = fz["x"]
        n = len(fz["names"])
        wind = x[n:n + nk * 3]
        if len(x) >= n + nk * 4:
            head = x[n + nk * 3:n + nk * 4]
    f, wd, aux = m.predict(jnp.asarray(th0), jnp.asarray(wind), d, None if head is None else jnp.asarray(head))
    gyro = np.asarray(d["gyro"], float)
    al, be = np.asarray(aux["alpha"], float), np.asarray(aux["beta"], float)
    T = np.asarray(aux["T"], float)
    wd_meas = bp(np.asarray(d["wdot"], float))
    wd_mod = bp(np.asarray(wd, float))
    if a.selftest:
        wd_meas = wd_mod
    sel = np.ones(len(gyro), bool)
    if a.indi != "all":
        on = np.asarray(d["indi"]) > 0.5
        sel = on if a.indi == "on" else ~on

    zf = np.load(a.flight)
    kk = (zf["t"] >= a.t0) & (zf["t"] < a.t1)
    Z = instruments(zf["setpoint"][kk].astype(float), zf["rc"][kk, 3].astype(float))
    P0 = F.Model.unpack(jnp.asarray(th0))
    Rm = regressors(np.asarray(aux["el"], float), gyro, al, be, T)
    cmd = jnp.asarray(d["elev_cmd"])
    off = np.array([float(P0["elev_sym0"] + P0["elev_diff0"]), float(P0["elev_sym0"] - P0["elev_diff0"])])

    print(f"band {BAND[0]}-{BAND[1]} Hz, t {a.t0}-{a.t1} s, INDI {a.indi}; units: deg, deg/s, rad/s^2, N")
    print(f"model servo: tau {float(P0['servo_tau'])*1e3:.0f} ms, delay {float(P0['servo_delay'])*1e3:.0f} ms")
    for ax, (i, names) in AXES.items():
        # the flight's servo: scan lag and delay for this axis
        best = None
        for tau in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06):
            for dl in (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04):
                el = np.asarray(m.servo(cmd, tau, dl), float) + off
                R = regressors(el, gyro, al, be, T)
                X = np.stack([R[k] for k in names], 1)
                c, s, r2 = regress(wd_meas[sel, i], X[sel], names)
                if best is None or r2 > best[0]:
                    best = (r2, tau, dl, c, s, X)
        r2, tau, dl, c, s, X = best
        if a.iv:
            c, s, r2, fs = regress_iv(wd_meas[sel, i], X[sel], Z[sel], names)
            print(f"\n{ax}: IV first-stage share " + " ".join(f"{k} {v:.2f}" for k, v in fs.items()))
        Xm = np.stack([Rm[k] for k in names], 1)
        cm, sm, r2m = regress(wd_mod[sel, i], Xm[sel], names)
        print(f"\n{ax}: flight R2 {r2:.2f} (servo tau {tau*1e3:.0f} ms, delay {dl*1e3:.0f} ms), model R2 {r2m:.2f}")
        print(f"  {'':8s} {'flight':>16s} {'model':>9s} {'ratio':>7s}")
        for k in names:
            ratio = c[k] / cm[k] if abs(cm[k]) > 1e-9 else np.nan
            print(f"  {k:8s} {c[k]:+9.3f} ±{s[k]:5.3f} {cm[k]:+9.3f} {ratio:7.2f}")


if __name__ == "__main__":
    main()
