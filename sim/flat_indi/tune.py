"""Grid search of the FlatINDI gains on the figure-eight objective the MPC
and the cascaded PID were tuned on (sim/mpc/fig8.py): summed rms position
error over 2 laps at 5 s and 3 s (a crash scores 9 m).

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.tune
"""

import itertools
import json
import sys

import numpy as np

from sim.flat_indi.compare import fig8_ref
from sim.flat_indi.controller import FlatINDI
from sim.flat_indi.phi_model import fit
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IP, Plant

GRID = dict(kx=[4.0, 9.0, 16.0], kv=[4.0, 6.0, 8.0], k_att=[25.0, 40.0, 60.0], k_rate=[8.0, 12.0, 16.0])


def score(P, xs, us, model, kw, periods=(5.0, 3.0)):
    s = 0.0
    for period in periods:
        c = FlatINDI(P, xs, us, fig8_ref(period), model=model, **kw)
        r = F.fly(P, xs, c, period, 2)
        e = np.linalg.norm(r["X"][:, IP] - r["ref"], axis=1)
        s += 9.0 if r["crashed"] else float(np.sqrt(np.mean(e ** 2)))
    return s


def main():
    P = Plant(F.WING)
    xs, us, _, _ = L.hover_trim(P)
    model = fit(P, speed=(0.0, 4.0))
    out = []
    for vals in itertools.product(*GRID.values()):
        g = dict(zip(GRID, vals))
        kw = {k: (v, v, v) for k, v in g.items()}
        sc = score(P, xs, us, model, kw)
        out.append((sc, g))
        print(f"{sc:6.3f} {g}", flush=True)
    out.sort(key=lambda o: o[0])
    print("best", out[:5])
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "sim/flat_indi/tune.json", "w"), indent=1)


if __name__ == "__main__":
    main()
