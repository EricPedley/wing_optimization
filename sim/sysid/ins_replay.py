"""The flashed INS (Betaflight rnn-policy, ts_ins.h) replayed over a blackbox log.

    uv run python -m sim.sysid.ins_replay LOG.BBL --index 3 [--no-aero] [--out OUT.npz]

Decodes the log (blackbox_decode with GPS frames kept when the log has no GPS home: the
EricPedley/blackbox-tools fork, box-mode-names), feeds the filter the log's gyro, accelerometer,
motor rpm, servo pulses and GPS fixes at the policy's 250 Hz step (the latest sample at or before
each step; a fix on the step after it was logged) and saves its state every step:

  t (s from the log's first frame), phase (0 wait, 2 heading search, 3 running), settled, gps_new,
  pos, vel (world: x west, y up, z north, from the first fix), q (aero body -> world, w x y z),
  gyro_bias (rad/s), acc_bias (m/s^2), wind (world, m/s), omega (bias-corrected body rate, rad/s),
  res_pos, res_vel (|INS - GPS| before a fix's update, nan otherwise).

Aero body: x nose, y right wing, z belly.  --no-aero runs the filter without the force model
(wind then stays at its prior); the firmware fuses it, correcting the wind only.
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "ins_replay")
DT = 0.004
COLS = ["t", "phase", "settled", "gps_new", "pos", "vel", "q", "gyro_bias", "acc_bias", "wind",
        "omega", "res_pos", "res_vel"]
WIDTH = {"pos": 3, "vel": 3, "q": 4, "gyro_bias": 3, "acc_bias": 3, "wind": 3, "omega": 3}


def build(out_dir=None):
    """Compile the replay (cached by source mtime) and return its path."""
    out_dir = out_dir or os.path.join(SRC, "build")
    os.makedirs(out_dir, exist_ok=True)
    exe = os.path.join(out_dir, "replay")
    srcs = [os.path.join(SRC, f) for f in ("main.c", "fmodel.c", "ins_part.inc", "ts_ins.h",
                                           "rnn_policy_data.h")]
    if not os.path.exists(exe) or os.path.getmtime(exe) < max(map(os.path.getmtime, srcs)):
        subprocess.run(["cc", "-O2", "-o", exe, srcs[0], srcs[1], "-I" + SRC, "-lm"], check=True)
    return exe


def decode(bbl, index, work):
    """Main and GPS frames of log `index` (1-based) as DataFrames, time in s from the first frame."""
    exe = shutil.which("blackbox_decode")
    if not exe:
        raise SystemExit("blackbox_decode not on PATH (the EricPedley/blackbox-tools fork)")
    dst = os.path.join(work, "log.BBL")
    shutil.copy(bbl, dst)
    subprocess.run([exe, "--index", str(index), dst], cwd=work, capture_output=True, check=True)
    base = os.path.join(work, f"log.{index:02d}")
    main = pd.read_csv(base + ".csv", skipinitialspace=True)
    main.columns = [c.split(" (")[0] for c in main.columns]
    if not os.path.exists(base + ".gps.csv"):
        raise SystemExit("no GPS frames decoded (a stock blackbox_decode drops them with no GPS home)")
    gps = pd.read_csv(base + ".gps.csv", skipinitialspace=True)
    gps.columns = [c.split(" (")[0] for c in gps.columns]
    t0 = main["time"].iloc[0]
    main["t"] = (main["time"] - t0) * 1e-6
    gps["t"] = (gps["time"] - t0) * 1e-6
    return main, gps


def inputs(main, gps, min_sats=6, start=0.0):
    """The replay's input rows (see main.c)."""
    g = gps[gps["GPS_numSat"] >= min_sats].reset_index(drop=True)
    T = np.arange(max(start, DT), main["t"].iloc[-1], DT)
    i = np.searchsorted(main["t"].values, T, side="right") - 1
    k = np.searchsorted(g["t"].values, T, side="right") - 1
    new = np.r_[k[0] >= 0, np.diff(k) > 0].astype(int)
    m = main.iloc[i]
    q = g.iloc[np.maximum(k, 0)]
    cols = [T]
    cols += [m[f"gyroADC[{a}]"].values for a in range(3)]
    cols += [m[f"accSmooth[{a}]"].values for a in range(3)]
    cols += [m["eRPM[0]"].values * 100 / 6, m["eRPM[1]"].values * 100 / 6]   # eRPM/100 -> rpm (12 poles)
    cols += [m["servo[2]"].values, m["servo[3]"].values]
    cols += [new]
    cols += [np.round(q["GPS_coord[0]"].values * 1e7), np.round(q["GPS_coord[1]"].values * 1e7)]
    cols += [q["GPS_altitude"].values * 10]                                   # 0.1 m -> cm
    cols += [q[f"GPS_velned[{a}]"].values for a in range(3)]
    return np.stack(cols, 1)


def run(rows, aero_on=True):
    exe = build()
    txt = "\n".join(" ".join(f"{v:.6g}" if j not in (12, 13) else f"{int(v)}" for j, v in enumerate(r))
                    for r in rows)
    p = subprocess.run([exe, "1" if aero_on else "0"], input=txt, capture_output=True, text=True,
                       check=True)
    a = np.loadtxt(p.stdout.splitlines())
    out, j = {}, 0
    for c in COLS:
        w = WIDTH.get(c, 1)
        out[c] = a[:, j] if w == 1 else a[:, j:j + w]
        j += w
    out["status"] = np.array(p.stderr.splitlines())
    return out


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bbl")
    ap.add_argument("--index", type=int, default=1, help="log in the file (1-based)")
    ap.add_argument("--no-aero", action="store_true", help="don't fuse the force model")
    ap.add_argument("--min-sats", type=int, default=6)
    ap.add_argument("--out", help="npz (default: next to the log, <name>.<index>.ins[_noaero].npz)")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as work:
        main, gps = decode(a.bbl, a.index, work)
    o = run(inputs(main, gps, a.min_sats), aero_on=not a.no_aero)
    out = a.out or os.path.splitext(a.bbl)[0] + f".{a.index:02d}.ins{'_noaero' if a.no_aero else ''}.npz"
    np.savez_compressed(out, **o)
    r = o["phase"] == 3
    print(f"{out}: {len(o['t'])} steps, running {o['t'][r][0]:.1f}-{o['t'][r][-1]:.1f} s; "
          f"before-update residual vs GPS: position median {np.nanmedian(o['res_pos']):.2f} m, "
          f"velocity median {np.nanmedian(o['res_vel']):.2f} m/s (p95 {np.nanpercentile(o['res_vel'], 95):.2f})")
    for s in o["status"]:
        print("  ", s)


if __name__ == "__main__":
    main_cli()
