"""Animated wind episodes (wind_stress --physical, recorded): the controllers
flying the same lap in the same wind, top down and altitude vs time.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.rl.puffer.wind_gif \
        --cond dryden:6:10 --seed 2015 --kinds indi_vl3,trackwf_dry \
        --indi 'indi_vl3={"wind_lead":0.03}' --pol trackwf_dry=PATH --out docs/wind_dryden6.gif

--cond dryden:W20:LAP_HEIGHT (Dryden, the ground the lap height below) or
ou:STEADY:GUST_STD:TAU (the OU model, --ground m below).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from sim.rl.puffer import bench as B
from sim.rl.puffer import wind_stress as WS

COLORS = {"indi": "tab:orange", "track": "tab:blue", "student": "tab:green"}
LABELS = {"indi_vl3": "FlatINDI (wind-aware)", "indi_wf": "FlatINDI (wind-aware)"}


def _job(args):
    kind, ep, pols, variants, ground = args
    WS.POL.update(pols)
    WS.INDI_VARIANTS.update(variants)
    WS.GROUND = ground
    r = WS.run(kind, ep, False, physical=True, record=True)
    return r


def _nose(q):
    w, x, y, z = q
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True)
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--kinds", default="indi_vl3,trackwf_dry")
    ap.add_argument("--pol", action="append", default=[])
    ap.add_argument("--indi", action="append", default=[])
    ap.add_argument("--ground", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=2.0, help="playback x real time")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--title", default=None)
    ap.add_argument("--label", action="append", default=[], help="KIND=legend label")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pols = {}
    for spec in a.pol:
        name, path = spec.split("=", 1)
        pols[name] = dict(WS.POL["track"], path=os.path.abspath(os.path.expanduser(path)))
    variants = {n: json.loads(j) for n, j in (s.split("=", 1) for s in a.indi)}
    labels = dict(LABELS, **dict(s.split("=", 1) for s in a.label))
    c = a.cond.split(":")
    if c[0] == "dryden":
        ep = WS.episode(a.seed, float(c[1]), float(c[2]))
        ground = float(c[2])
        cond = f"Dryden turbulence, W20 {float(c[1]):g} m/s, lap {ground:g} m up"
    else:
        ep = WS.episode(a.seed, float(c[1]), float(c[2]), float(c[3]), False)
        ground = a.ground
        cond = f"steady {float(c[1]):g} m/s + gust std {float(c[2]):g} m/s (tau {float(c[3]):g} s), lap {ground:g} m up"
    kinds = a.kinds.split(",")
    with ProcessPoolExecutor(len(kinds)) as ex:
        runs = list(ex.map(_job, [(k, ep, pols, variants, ground) for k in kinds]))

    W = B._setup()
    tr = W["traj"]
    path = np.array([tr(t)[0] for t in np.arange(0.0, tr.period, 0.02)])
    n_max = max(len(r["trace"]) for r in runs)
    stride = max(1, int(round(a.speed / a.fps / B.CTRL_DT)))
    frames = list(range(0, n_max, stride)) + [n_max - 1] * a.fps * 2      # hold the end 2 s

    fig, (ax, axh) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw=dict(width_ratios=[1.15, 1]))
    fig.suptitle(a.title or cond, fontsize=11)
    allp = np.concatenate([r["trace"][:, 1:4] for r in runs] + [path])
    lo, hi = allp[:, [0, 2]].min(0) - 3, allp[:, [0, 2]].max(0) + 3
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)"); ax.set_title("top down")
    ax.plot(path[:, 0], path[:, 2], color="0.75", lw=1.5, ls="--", label="planned lap")
    t_end = n_max * B.CTRL_DT
    axh.set_xlim(0, t_end); axh.set_xlabel("t (s)"); axh.set_ylabel("height above ground (m)")
    ymax = max(ground + max(r["trace"][:, 2].max() for r in runs) + 3, ground * 1.3)
    axh.set_ylim(0, ymax); axh.set_title("altitude")
    axh.axhline(ground, color="0.75", ls="--", lw=1.2); axh.axhspan(0, ymax * 0.015, color="saddlebrown", alpha=0.6)
    arts = []
    for k, r in zip(kinds, runs):
        col = next(v for p, v in COLORS.items() if k.startswith(p))
        name = labels.get(k, "RNN policy" if k.startswith("track") else k)
        outcome = "crashed" if r["failed"] else ("finished the lap" if r["lap"] else "survived")
        trail, = ax.plot([], [], color=col, lw=1.6, label=f"{name}: {outcome}")
        dot, = ax.plot([], [], "o", color=col, ms=6)
        nose, = ax.plot([], [], color="k", lw=2)
        alt, = axh.plot([], [], color=col, lw=1.6)
        x_mark, = ax.plot([], [], "X", color="red", ms=14, mec="k")
        x_mark2, = axh.plot([], [], "X", color="red", ms=14, mec="k")
        arts.append((r["trace"], trail, dot, nose, alt, x_mark, x_mark2, r["failed"]))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False)
    wa = fig.add_axes([0.005, 0.80, 0.12, 0.17]); wa.set_xlim(-1.1, 1.1); wa.set_ylim(-1.1, 1.1)
    wa.set_xticks([]); wa.set_yticks([]); wa.set_aspect("equal"); wa.set_title("wind (top down)", fontsize=8, pad=2)
    wa.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="0.8"))
    warrow = wa.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="tab:red", width=0.05)
    wtxt = fig.text(0.065, 0.765, "", ha="center", fontsize=8)
    ttxt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=9)
    wscale = max(np.linalg.norm(r["trace"][:, -3:][:, [0, 2]], axis=1).max() for r in runs) / 0.8
    ref = runs[int(np.argmax([len(r["trace"]) for r in runs]))]["trace"]

    def draw(i):
        for trc, trail, dot, nose, alt, xm, xm2, failed in arts:
            j = min(i, len(trc) - 1)
            p = trc[: j + 1, 1:4]
            trail.set_data(p[:, 0], p[:, 2])
            dot.set_data([p[-1, 0]], [p[-1, 2]])
            nv = _nose(trc[j, 7:11])
            nose.set_data([p[-1, 0], p[-1, 0] + 1.5 * nv[0]], [p[-1, 2], p[-1, 2] + 1.5 * nv[2]])
            alt.set_data(trc[: j + 1, 0], ground + p[:, 1])
            if failed and i >= len(trc) - 1:
                xm.set_data([p[-1, 0]], [p[-1, 2]])
                xm2.set_data([trc[-1, 0]], [max(ground + p[-1, 1], 0.5)])
        w = ref[min(i, len(ref) - 1), -3:]
        wh = np.array([w[0], w[2]]) / max(wscale, 1e-6)
        warrow.set_UVC([wh[0]], [wh[1]])
        wtxt.set_text(f"{np.hypot(w[0], w[2]):.1f} m/s  vert {w[1]:+.1f}")
        ttxt.set_text(f"t = {min(i, len(ref) - 1) * B.CTRL_DT:4.1f} s   ({a.speed:g}x)")
        return []

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(a.out, writer=PillowWriter(fps=a.fps), dpi=80)
    for k, r in zip(kinds, runs):
        print(k, "crashed" if r["failed"] else "ok", "lap", r["lap"], "max drift", round(r["dev_max"], 1))


if __name__ == "__main__":
    main()
