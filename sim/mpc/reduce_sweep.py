"""Which states the hover attitude MPC needs, and what a time cap costs.

    PYTHONPATH=. uv run --with tinympc python -m sim.mpc.reduce_sweep

For each state set (actuator states residualized out: see controller.py),
horizon and per-solve budget (an iteration cap from the flight controller's
measured cost, sim/mpc/controller.py mcu_iter_us), fly the held tilt
recoveries and a low-battery recovery and report the recovery and the work.
"""

import json
import sys

import numpy as np

from sim.mpc import linearize as L, scenarios as S
from sim.mpc.controller import LQR, TinyMPC
from sim.mpc.plant import IP, Plant

VARIANTS = {
    "all":                 (),
    "-pwmf":               ("pwmf",),
    "observable (-servo)": ("pwmf", "servo"),
    "-rpm (keep servo)":   ("pwmf", "rpm"),
    "att+rate only":       ("pwmf", "servo", "rpm"),
}
SCEN = [("pitch90", 1.0), ("yaw90", 1.0), ("mixed120", 1.0), ("mixed90_lowbat", 0.0)]
W = dict(q_om=(16, 16, 16))


def metrics(r):
    if not np.isfinite(r["final"]):
        return dict(ok=False)
    t, tilt, X = r["T"], r["tilt"], r["X"]
    k5 = np.flatnonzero(tilt > 5)
    return dict(ok=bool(tilt[-1] < 5), settle=float(t[k5[-1]]) if len(k5) else 0.0,
                drop=float(X[0, IP][1] - X[:, IP][:, 1].min()), final=float(tilt[-1]),
                it_mean=float(r["iters"][0]), it_max=int(r["iters"][1]))


def main():
    P = Plant(S.WING)
    P.vfull = 4.05
    xs, us, _, _ = L.hover_trim(P)
    out = {}
    for vname, drop in VARIANTS.items():
        cfgs = [("LQR clipped", lambda: LQR(P, xs, us, weights=W, drop=drop), None)]
        for N in (15, 10):
            for budget in (None, 2000, 1000):
                lab = f"MPC N={N} " + ("<=10 it" if budget is None else f"{budget / 1000:.0f} ms")
                cfgs.append((lab, (lambda N=N, b=budget: TinyMPC(P, xs, us, N=N, rho=1.0, max_iter=10, w_max=8.0,
                                                               weights=W, drop=drop, budget_us=b)), N))
        for lab, mk, N in cfgs:
            rows = []
            c = mk()
            n, cap = c.n, getattr(c, "max_iter", None)
            for sc, hold in SCEN:
                c = mk()
                rows.append(metrics(S.run(P, xs, us, c, S.SCENARIOS[sc], hold=hold)))
            key = f"{vname} | {lab}"
            out[key] = dict(n=n, cap=cap, iter_us=getattr(c, "iter_us", None), rows=rows)
            def f(r):
                if not r.get("ok"):
                    return "  FAIL           " if "settle" not in r else f"  ({r['final']:4.1f}deg)       "
                return f"{r['settle']:5.2f}s {r['drop']:4.1f}m "
            its = "" if N is None else f" it {np.mean([r.get('it_mean', 0) for r in rows]):3.1f}/{cap:2d} ({out[key]['iter_us']:.0f}us/it, worst {cap * out[key]['iter_us'] / 1000:.1f}ms)"
            print(f"{vname:20s} n={n:2d} {lab:16s}" + "".join(f(r) for r in rows) + its, flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", "w"), indent=1)


if __name__ == "__main__":
    main()
