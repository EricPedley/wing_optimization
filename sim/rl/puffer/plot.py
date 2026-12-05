"""Top-down paths and position error of FlatINDI and the RNN on the oblong
figure-eight, one nominal episode and one randomized (bench.py's episodes).

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.plot --policy PATH [--hidden 256 --layers 3]
        [--scale 0.5 --seed 0 --factors model,delay,wind,force,noise] --out fig.png
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.rl.puffer import bench as B


def _run(args):
    kind, ep, pol = args
    return B.run_episode(kind, ep, pol, record=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--act-el", type=float, default=25.0)
    ap.add_argument("--act-pwm", type=float, default=0.4)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--factors", default=",".join(B.FACTORS))
    ap.add_argument("--out", default="rnn_vs_indi.png")
    a = ap.parse_args()
    pol = dict(path=a.policy, hidden=a.hidden, layers=a.layers, act_el=a.act_el, act_pwm=a.act_pwm)
    from sim.mpc.plant import ESC_DELAY
    nominal = dict(vfull=4.251, esc_delay=ESC_DELAY)
    eps = [B.sample_episode(0, 0.0, nominal),
           B.sample_episode(a.seed, a.scale, nominal, tuple(a.factors.split(",")))]
    jobs = [(k, ep, pol) for ep in eps for k in ("indi", "rnn")]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_run, jobs))
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    col = dict(indi="#c0392b", rnn="#2471a3")
    for j, ep in enumerate(eps):
        title = "nominal, true state" if j == 0 else f"randomized x{a.scale:g} ({a.factors}), seed {a.seed}"
        pair = res[2 * j:2 * j + 2]
        longest = max(pair, key=lambda r: len(r["path"]))["path"]
        ax[0, j].plot(longest[:, 4], longest[:, 6], color="0.6", lw=3, label="reference")
        for r in pair:
            p = r["path"]
            lab = (f"{r['kind'].upper()}: " + (f"crashed at {p[-1, 0]:.1f} s" if r["crashed"] else
                                              f"rms {r['rms']:.2f} m, max {r['max']:.2f} m"))
            ax[0, j].plot(p[:, 1], p[:, 3], color=col[r["kind"]], lw=1.2, label=lab)
            if r["crashed"]:
                ax[0, j].plot(p[-1, 1], p[-1, 3], "x", color=col[r["kind"]], ms=10, mew=2)
            ax[1, j].plot(p[:, 0], np.linalg.norm(p[:, 1:4] - p[:, 4:7], axis=1), color=col[r["kind"]],
                          label=r["kind"].upper())
        ax[0, j].set_title(title)
        ax[0, j].set_aspect("equal")
        ax[0, j].set_xlabel("x (m)")
        ax[0, j].set_ylabel("z (m)")
        ax[0, j].legend(fontsize=8, loc="upper right")
        ax[1, j].set_xlabel("t (s)")
        ax[1, j].set_ylabel("position error (m)")
        ax[1, j].legend(fontsize=8)
        ax[1, j].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
