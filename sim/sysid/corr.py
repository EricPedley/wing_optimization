"""The aero model's coefficient corrections from flight, by linear least squares in the rate
loop's band, with the vehicle's design parameters held.

The design model (sim.sysid.fit.Model at its prior: the CAD's mass, inertia, CG and IMU
position, wing_jax's aero, the props) is driven by the flight's states and elevon commands,
through a servo whose lag and delay are scanned; the moment it is short of the measured
angular acceleration, I (wdot_flight - wdot_model), band-passed BAND Hz, is regressed on the
corrections' regressors in coefficient form (each times its sample's dynamic pressure).  Ridge
toward zero with the fit's prior widths.  Then, on the slow part (below BAND[0]), the pitch and
roll trims: dCm0, and a differential elevon offset for the roll one.

    uv run python -m sim.sysid.corr FLIGHT.npz OUT.npz --wind FIT.npz [--t0 42 --t1 143]

OUT is in sim.sysid.fit's layout (x, names) so sim.sysid.export makes a wing of it.  --wind: a
full fit whose wind and heading knots give the flow angles.
"""
import argparse

import jax.numpy as jnp
import numpy as np
from scipy.signal import butter, sosfiltfilt

from sim.sysid import fit as F

BAND = (1.0, 8.0)
DEG = np.pi / 180
TERMS = {0: ["dCl_b", "dCl_p", "dCl_r", "dCl_da"],
         1: ["dCm_a", "dCm_q", "dCm_de"],
         2: ["dCn_b", "dCn_p", "dCn_r", "dCn_da"]}


def filt(x, kind):
    if kind == "band":
        sos = butter(2, BAND, btype="band", fs=F.FS, output="sos")
    else:
        sos = butter(2, BAND[0], btype="low", fs=F.FS, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float), axis=0)


def knots(path, nk):
    fz = np.load(path)
    n = len(fz["names"])
    x = fz["x"]
    head = x[n + nk * 3:n + nk * 4] if len(x) >= n + nk * 4 else None
    return x[n:n + nk * 3], head


def setup(d, wind, head, tau, delay):
    m = F.Model()
    th, _ = F.Model.prior()
    th[F.NAMES.index("servo_tau")] = np.log(tau)
    th[F.NAMES.index("servo_delay")] = np.log(max(delay, 1e-4))
    _, wd, aux = m.predict(jnp.asarray(th), jnp.asarray(wind), d, None if head is None else jnp.asarray(head))
    V = np.asarray(aux["V"], float)
    qS = 0.5 * 1.225 * V ** 2 * m.S
    al, be = np.asarray(aux["alpha"], float), np.asarray(aux["beta"], float)
    om = np.asarray(d["gyro"], float)
    el = np.asarray(aux["el"], float)
    reg = {"dCl_b": qS * m.b * be, "dCl_p": qS * m.b * om[:, 0] * m.b / (2 * V),
           "dCl_r": qS * m.b * om[:, 2] * m.b / (2 * V), "dCl_da": qS * m.b * 0.5 * (el[:, 0] - el[:, 1]) * DEG,
           "dCm_a": qS * m.cbar * al, "dCm_q": qS * m.cbar * om[:, 1] * m.cbar / (2 * V),
           "dCm_de": qS * m.cbar * 0.5 * (el[:, 0] + el[:, 1]) * DEG, "dCm0": qS * m.cbar}
    reg["dCn_b"], reg["dCn_p"], reg["dCn_r"], reg["dCn_da"] = (
        reg["dCl_b"], reg["dCl_p"], reg["dCl_r"], reg["dCl_da"])
    I = np.asarray(m.I, float)
    dM = (np.asarray(d["wdot"], float) - np.asarray(wd, float)) @ I.T
    return m, th, reg, dM, qS


def solve(reg, dM, i, names, sel, edge=250):
    sig = np.array([F.PARAMS[n][1] for n in names])
    y = filt(dM[:, i], "band")[sel][edge:-edge]
    X = np.stack([filt(reg[n], "band") for n in names], 1)[sel][edge:-edge]
    s_r = np.std(y)                          # residual scale for the ridge's weight: the signal's
    nd = len(y) * 2 * (BAND[1] - BAND[0]) / F.FS   # independent samples in the band
    w = np.sqrt(nd / len(y)) / s_r
    A = np.vstack([X * w, np.diag(1 / sig)])
    b = np.concatenate([y * w, np.zeros(len(names))])
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = y - X @ c
    return c, 1 - r.var() / y.var(), r.var()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight")
    ap.add_argument("out")
    ap.add_argument("--wind", required=True)
    ap.add_argument("--t0", type=float, default=42.0)
    ap.add_argument("--t1", type=float, default=143.0)
    a = ap.parse_args()
    d = F.prepare(a.flight, a.t0, a.t1)
    wind, head = knots(a.wind, d["nk"])
    sel = np.ones(len(d["t"]), bool)

    best = None
    for tau in (0.005, 0.01, 0.02, 0.03, 0.04, 0.06):
        for delay in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03):
            m, th, reg, dM, qS = setup(d, wind, head, tau, delay)
            # the criterion: what is left unexplained of the flight's moment (the shortfall's own
            # size changes with the servo), per axis relative to the flight's in-band moment
            I = np.asarray(m.I, float)
            Mf = filt(np.asarray(d["wdot"], float) @ I.T, "band")
            u = [solve(reg, dM, i, TERMS[i], sel)[2] / Mf[sel, i].var() for i in (0, 1)]
            print(f"servo tau {tau*1e3:3.0f} ms delay {delay*1e3:3.0f} ms: unexplained in-band moment "
                  f"roll {u[0]:.3f} pitch {u[1]:.3f}", flush=True)
            if best is None or sum(u) < best[0]:
                best = (sum(u), tau, delay)
    _, tau, delay = best
    m, th, reg, dM, qS = setup(d, wind, head, tau, delay)
    print(f"\nservo: tau {tau*1e3:.0f} ms, delay {delay*1e3:.0f} ms")
    th = th.copy()
    th[F.NAMES.index("servo_tau")] = np.log(tau)
    th[F.NAMES.index("servo_delay")] = np.log(max(delay, 1e-4))
    for i, ax in enumerate(("roll", "pitch", "yaw")):
        c, r2, _ = solve(reg, dM, i, TERMS[i], sel)
        print(f"{ax}: in-band R2 {r2:.2f}  " + "  ".join(f"{n} {v:+.4f}" for n, v in zip(TERMS[i], c)))
        for n, v in zip(TERMS[i], c):
            th[F.NAMES.index(n)] = v
    # the slow part: what the in-band corrections leave of the moment, on the trims
    rest = dM.copy()
    for i in range(3):
        for n in TERMS[i]:
            rest[:, i] -= th[F.NAMES.index(n)] * reg[n]
    lo = filt(rest, "low")
    dCm0 = float(np.sum(lo[:, 1] * reg["dCm0"]) / np.sum(reg["dCm0"] ** 2))
    th[F.NAMES.index("dCm0")] = dCm0
    # roll trim as a differential elevon offset: the model's roll power per degree plus the fitted
    _, wd1, aux1 = m.predict(jnp.asarray(th), jnp.asarray(wind), d, None if head is None else jnp.asarray(head))
    P = F.Model.unpack(jnp.asarray(th))
    th_p = th.copy()
    th_p[F.NAMES.index("elev_diff0")] = float(P["elev_diff0"]) + 1.0
    _, wd2, _ = m.predict(jnp.asarray(th_p), jnp.asarray(wind), d, None if head is None else jnp.asarray(head))
    gain = float(np.mean(np.asarray(wd2 - wd1)[:, 0]))         # rad/s^2 per degree
    short = float(np.mean(np.asarray(d["wdot"])[:, 0] - np.asarray(wd1)[:, 0]))
    th[F.NAMES.index("elev_diff0")] = float(P["elev_diff0"]) + short / gain
    print(f"trims: dCm0 {dCm0:+.4f}; elev_diff0 {float(P['elev_diff0']) + short / gain:+.2f} deg "
          f"(roll {gain:.2f} rad/s^2 per deg)")
    np.savez(a.out, x=th, names=np.array(F.NAMES), sd=np.zeros_like(th), t0=a.t0, t1=a.t1, nk=0)
    print("saved", a.out)


if __name__ == "__main__":
    main()
