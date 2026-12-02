"""SITL: the firmware MPC (--mpc) against TAILSITTER ANGLE on the scenario
wing (scenarios.WING): held-tilt recoveries, a 15 s hands-off hover and
4 rad/s rate kicks, at hover throttle THR.  From the repo root:

    SIMITL_ROOT=<MPC SimITL build> PYTHONPATH=. uv run python -m sim.mpc.sitl_compare
"""
import numpy as np
from sim.mpc import linearize as L, scenarios as S
from sim.mpc.plant import Plant, IP, IV, IW
P = Plant(S.WING); P.vfull = 4.05
xs, us, _, _ = L.hover_trim(P)
THR = 0.38
def last5(T, X):
    tilt = S.tilt_err_deg(xs, X); k = np.flatnonzero(tilt > 5)
    return tilt, (T[k[-1]] if len(k) else 0.0)
for lab, extra in [("BF angle", ()), ("MPC", ("--mpc",))]:
    out = []
    for s in ("pitch90", "yaw90", "mixed120"):
        d, T, X = S.sitl(P, xs, S.SCENARIOS[s], throttle=THR, extra=extra)
        tilt, t5 = last5(T, X)
        out.append(f"{s} {t5:.2f}s/{X[0, IP][1] - X[:, IP][:, 1].min():.1f}m/final {tilt[-1]:.1f}deg")
    print(f"{lab:8s} recoveries: " + "   ".join(out), flush=True)
    up = dict(axis=(1, 0, 0), deg=0.0)
    d, T, X = S.sitl(P, xs, up, throttle=THR, extra=extra, T=15.0, logms=10)
    tilt = S.tilt_err_deg(xs, X); late = T > 5
    print(f"{lab:8s} hands-off 15 s: tilt mean {tilt[late].mean():.1f} deg, horiz speed end {np.hypot(X[-1, IV][0], X[-1, IV][2]):.2f} m/s, height {X[-1, IP][1] - X[0, IP][1]:+.1f} m", flush=True)
    for ax, nm in enumerate(("roll", "pitch", "yaw")):
        k = [0, 0, 0]; k[ax] = 4.0
        d, T, X = S.sitl(P, xs, up, throttle=THR, extra=extra, T=2.0, kick=k)
        tilt, t5 = last5(T, X)
        print(f"{lab:8s}   4 rad/s {nm:5s} kick: peak tilt {tilt.max():5.1f} deg, back under 5 deg by {t5:.2f} s", flush=True)
