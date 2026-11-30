"""Serial perturbation sweep for the INDI vs PID comparison.

Adapted from _shared/sweep.py but runs replays one at a time and keeps all
outputs inside this worktree (sim/indi/flight/).  Flies the same doublet
metric on perturbed pod_abs wing models.

Usage:
    SIMITL_ROOT=.../SimITL-indi uv run python sim/indi/sweep_indi.py \
        C=sim/wings/pod_abs_c.bin ONLINE=sim/wings/pod_abs_indi_online.bin \
        [PERT=tau40,tau80,...]
"""
import json
import os
import sys
import copy
import itertools

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sim import wing_tune as wt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRATCH = os.path.join(ROOT, "sim", "indi", "flight")
os.makedirs(SCRATCH, exist_ok=True)

base = json.load(open(os.path.join(ROOT, "sim", "wings", "pod_abs.json")))


def pert(name, **kw):
    d = copy.deepcopy(base)
    for k, v in kw.items():
        if k == "tau":
            d["servo"]["tauSec"] = v
        elif k == "slew":
            d["servo"]["rateDps"] = v
        elif k == "flap":
            d["aero"]["flapEffectiveness"] = base["aero"]["flapEffectiveness"] * v
        elif k == "yawauth":
            d["yawAuthorityScale"] = v
        elif k == "inertia":
            for a in ("xx", "yy", "zz"):
                d["inertia"][a] = base["inertia"][a] * v
    p = os.path.join(SCRATCH, name + ".json")
    json.dump(d, open(p, "w"))
    return p


PERTS_ALL = {"nominal": {}, "tau40": dict(tau=0.04), "tau60": dict(tau=0.06),
             "tau80": dict(tau=0.08), "tau120": dict(tau=0.12),
             "slew300": dict(slew=300), "slew150": dict(slew=150),
             "flapx0.6": dict(flap=0.6), "flapx1.5": dict(flap=1.5), "flapx2": dict(flap=2.0),
             "inertiax0.5": dict(inertia=0.5), "yawauthx0.6": dict(yawauth=0.6),
             "yawauthx1.5": dict(yawauth=1.5), "inertiax0.33": dict(inertia=0.33),
             "tau60+flapx1.5": dict(tau=0.06, flap=1.5),
             "tau80+inertiax0.5": dict(tau=0.08, inertia=0.5)}
PERTS = {k: v for k, v in PERTS_ALL.items()
         if k in os.environ.get("PERT", ",".join(PERTS_ALL)).split(",")}
paths = {k: pert(k, **v) for k, v in PERTS.items()}

TUNES = dict(a.split("=") for a in sys.argv[1:])
COND = {"hover": dict(start=wt.HOVER_START, hold=wt.HOVER_HOLD, throttle=0.4232, lead=2.5),
        "fast": dict(vel=18.0, hold=wt.FAST_HOLD, throttle=0.6, lead=wt.FAST_HOLD + 0.4)}
AXES_RUN = tuple(os.environ.get("AXES", "roll,pitch").split(","))
AMP = float(os.environ.get("AMP", "0.25"))


def metrics(d, ax):
    i = wt.AXES.index(ax)
    sp = wt.actual_rate(AMP, 70.0, 400.0, 0.0)
    rc = d[f"rcCmd{i}"]
    on = np.flatnonzero(rc > 0.5 * AMP * 500)
    y = d[f"gyro{i}"]
    if not len(on):
        return None
    j0 = on[0]
    yn = y[j0:j0 + 250] / sp
    ov = max((yn.max() - 1) * 100, 0)
    c0 = j0 + 500
    tail = y[c0 + 150:c0 + 600]
    ring = float(np.sqrt(np.mean((tail - tail.mean()) ** 2)))
    zc = np.flatnonzero(np.diff(np.sign(tail - tail.mean())) != 0)
    f = len(zc) / 2 / 0.45
    hold = y[j0 + 100:j0 + 250]
    hr = float(np.sqrt(np.mean((hold - hold.mean()) ** 2)))
    peak = float(np.abs(y[j0:]).max())
    end = float(y[-1])
    return dict(ov=ov, ring=ring, f=f, hold=hr, peak=peak, end=end)

jobs = list(itertools.product(TUNES, PERTS, AXES_RUN, COND))
res = {}
for n, j in enumerate(jobs):
    t, p, ax, c = j
    v = COND[c]
    try:
        d = wt.replay(paths[p], TUNES[t], wt.doublets(ax, v["throttle"], (AMP,), lead=v["lead"]),
                      vel=v.get("vel"), start=v.get("start"), hold=v.get("hold"))
        m = metrics(d, ax)
    except Exception as e:
        m = {"err": str(e)[:120]}
    res["|".join(j)] = m
    tag = "ERR" if (m is None or "err" in m) else f"ov={m['ov']:5.0f}% ring={m['ring']:5.1f} end={m['end']:6.1f}"
    print(f"[{n + 1}/{len(jobs)}] {t:6s} {p:16s} {ax:5s} {c:5s} {tag}", flush=True)

out = os.path.join(ROOT, "sim", "indi", "results_flight.json")
json.dump(res, open(out, "w"), indent=0)
print(f"\nwrote {out}")
