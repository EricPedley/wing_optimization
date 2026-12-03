"""Time-capped TinyMPC: how the warm start and the early exit matter, and the
servo estimate's sensitivity to a wrong servo model.

    PYTHONPATH=. uv run --with tinympc python -m sim.mpc.warmstart_sweep
"""

import itertools

import numpy as np

from sim.mpc import linearize as L, scenarios as S
from sim.mpc.controller import LQR, TinyADMM
from sim.mpc.plant import Plant
from sim.mpc.reduce_sweep import SCEN, W, metrics

DROP = ("pwmf",)


def fmt(rows):
    out = ""
    for r in rows:
        if not r.get("ok"):
            out += "  FAIL           " if "settle" not in r else f"  ({r['final']:5.1f}deg)      "
        else:
            out += f"{r['settle']:5.2f}s {r['drop']:4.1f}m "
    return out


def fly(P, xs, us, mk):
    rows, its = [], []
    for sc, hold in SCEN:
        c = mk()
        r = S.run(P, xs, us, c, S.SCENARIOS[sc], hold=hold)
        rows.append(metrics(r))
        its.append(np.mean(c.iters) if getattr(c, "iters", None) else 0)
    return rows, np.mean(its)


def main():
    P = Plant(S.WING)
    P.vfull = 4.05
    xs, us, _, _ = L.hover_trim(P)
    est = (P.servo_tau, P.servo_rate)
    print("columns: last>5deg / height lost for pitch90, yaw90, mixed120 (held), mixed90_lowbat")
    rows, _ = fly(P, xs, us, lambda: LQR(P, xs, us, weights=W, drop=DROP, servo_est=est))
    print(f"{'LQR clipped, servo estimated':44s}" + fmt(rows))
    print("-- warm start x early-exit output x budget (N=10, n=13, servo estimated)")
    for budget, shift, out in itertools.product((2000, 1500, 1000, 700), (False, True), ("z", "u", "lqr")):
        mk = lambda: TinyADMM(P, xs, us, N=10, rho=1.0, w_max=8.0, weights=W, drop=DROP, servo_est=est,
                              budget_us=budget, shift=shift, out=out)
        cap = mk().max_iter
        rows, it = fly(P, xs, us, mk)
        lab = f"{budget / 1000:.1f} ms (<= {cap} it) {'shifted' if shift else 'as is  '} out={out}"
        print(f"{lab:44s}" + fmt(rows) + f" it {it:3.1f}", flush=True)


def servo_mismatch(budget=1500, shift=True, out="lqr"):
    P = Plant(S.WING)
    P.vfull = 4.05
    xs, us, _, _ = L.hover_trim(P)
    print(f"-- servo model error ({budget / 1000:.1f} ms, shifted={shift}, out={out}); the plant's servo is tau "
          f"{P.servo_tau * 1e3:.0f} ms, {P.servo_rate:.0f} deg/s")
    for tau, slew in ((0.02, 600), (0.01, 600), (0.04, 600), (0.02, 300), (0.02, 1e9)):
        mk = lambda: TinyADMM(P, xs, us, N=10, rho=1.0, w_max=8.0, weights=W, drop=DROP, servo_est=(tau, slew),
                              budget_us=budget, shift=shift, out=out)
        rows, it = fly(P, xs, us, mk)
        print(f"   estimator tau {tau * 1e3:4.0f} ms slew {slew:6.0f}       " + fmt(rows) + f" it {it:3.1f}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "servo":
        servo_mismatch(*[float(a) if i == 0 else (a == "1" if i == 1 else a) for i, a in enumerate(sys.argv[2:])])
    else:
        main()
