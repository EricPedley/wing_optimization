"""The joint policy's acro in SITL (flight/rnn_policy.c, RNN_JOINT data) against
Betaflight's own acro (its rate PID) on the same sticks: the pilot model takes
off and climbs in TAILSITTER ANGLE; each test is an acro pilot's stick sequence
(simitl-wing flight plan rows rnn 2 = RNN ACRO, 3 = Betaflight acro, the same
seed the same sticks) flown once by each, with TAILSITTER ANGLE recoveries
between.  Reported per controller: the body-rate error against the sticks'
setpoints (ACTUAL rates 70/400, the training env's), per axis, deg/s, and
whether it held the air.

    SIMITL_ROOT=<wt> PYTHONPATH=. uv run python -m sim.rl.puffer.sitl_acro [--tests 4] [--seg 6] [--stick 0.6]
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sim import load_cli
from sim import wing_tune as wt
from sim.mpc.plant import SIM_TO_AERO
from sim.rl.puffer import sitl_flight as F
from sim.rl.puffer import sitl_rnn as S

# the 3-position switch on AUX3: RNN high (sitl_rnn.SWITCHES), RNN ACRO mid
ACRO_SWITCH = ["aux 5 103 2 1300 1700 0 0"]


def man_rate(s):
    """Betaflight ACTUAL rates, centre 70, max 400 deg/s (ts_manual.cuh man_rate)."""
    a = np.abs(s)
    return np.sign(s) * (a * 70.0 + 330.0 * a * a)


def body_rates(d):
    """Aero body rates (rad/s) from consecutive attitudes (r{i}{j}: body -> world, sim body x port, y dorsal, z nose)."""
    R = np.stack([np.stack([d[f"r{i}{j}"] for j in range(3)], -1) for i in range(3)], 1)   # (n, 3, 3)
    t = d["t"]
    w = np.zeros((len(t), 3))
    for k in range(1, len(t) - 1):
        dR = R[k - 1].T @ R[k + 1]
        A = 0.5 * (dR - dR.T)
        ws = np.array([A[2, 1], A[0, 2], A[1, 0]]) / (t[k + 1] - t[k - 1])
        w[k] = SIM_TO_AERO @ ws
    return w


def schedule(a, tests):
    """One flight's plan rows and its acro segments (controller, test, t0, t1) for these tests."""
    H = a.height
    k = max(1.0, H / 60.0)       # (the climb no steeper than to 60 m in 12 s)
    plan = [(0, 0, 0, 0, 0, 0), (1, 0, 8, 0, 0, 0), (6 * k, 0, H / 2, 0, 0, 0), (12 * k, 0, H, 0, 0, 0)]
    t = 12.0 * k + 13.0
    segs = []
    for i in tests:
        for sw in ((2, 3) if i % 2 == 0 else (3, 2)):     # (alternating who flies first)
            plan.append((t, 0, H, 0, sw, a.seed * 100 + i))
            segs.append((sw, i, t, t + a.seg))
            plan.append((t + a.seg, 0, H, 0, 0, 0))
            t += a.seg + a.recover
    return plan, segs


def flights(a):
    """The tests in short flights: SimITL's battery sags over a long one (full-throttle rpm 30.6k at 20 s,
    13.5k at 210 s), which the later tests would fly on."""
    n = a.per_flight
    return [list(range(i, min(i + n, a.tests))) for i in range(0, a.tests, n)]


def eeprom(path):
    """The flights' eeprom: sitl_rnn's variant plus the RNN ACRO switch (one at a time: not thread-safe)."""
    S.variant(path)
    _, _, errors, _ = load_cli.load(path, ACRO_SWITCH)
    if errors:
        raise RuntimeError(errors[:3])


def fly(a, tests, eep0, save=None):
    plan, segs = schedule(a, tests)
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "acro.bin")
        shutil.copy(eep0, eep)
        pp = os.path.join(tmp, "plan.csv")
        with open(pp, "w") as f:
            f.writelines(",".join(f"{v:.3f}" for v in r) + "\n" for r in plan)
        cmd = [wt.TOOL, "flight", "--wing", os.path.abspath(S.WING), "--eeprom", eep, "--plan", pp,
               "--logms", str(a.logms), "--acro-stick", str(a.stick), "--seed", str(a.seed)]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=3600,
                             env=dict(os.environ, RNN_POLICY="1", RNN_TEST_START="0"))
    if save:
        open(save, "w").write(out.stdout)
        open(save + ".err", "w").write(out.stderr)
    return F.parse_log(out.stdout), segs


def report(d, segs, skip=0.3):
    w = body_rates(d)
    wl = (SIM_TO_AERO @ np.vstack([d["wx"], d["wy"], d["wz"]])).T
    ok = np.isfinite(w).all(1) & (np.abs(w).sum(1) > 0)
    c = [np.corrcoef(w[ok, i], wl[ok, i])[0, 1] for i in range(3)]
    print(f"(the log's rates vs the attitudes': correlation {c[0]:.3f} {c[1]:.3f} {c[2]:.3f} -- body frame if ~1)")
    D2R = np.pi / 180.0
    # the setpoints in the aero axes, (sp_roll, -sp_pitch, -sp_yaw) (ts_manual.cuh man_command); Betaflight's yaw
    # setpoint is the stick negated (rc.c), so +stick (these rates match the firmware's gyro, RNN_RECORD)
    om = np.vstack([man_rate(d["rc0"]), -man_rate(d["rc1"]), man_rate(d["rc3"])]).T * D2R
    ts = d["ts"]
    res = {2: [], 3: []}
    down = np.where((d["ground"] > 0) & (ts > segs[0][2]))[0]    # (after the climb)
    t_down = ts[down[0]] if len(down) else np.inf     # (on the ground for good: what follows is void)
    for sw, i, t0, t1 in segs:
        if t0 >= t_down:
            print(f"test {i} {'RNN ACRO' if sw == 2 else 'BF acro '}: void (on the ground since {t_down:.1f} s)")
            continue
        m = (ts >= t0 + skip) & (ts < t1)
        e = np.degrees(np.abs(w[m] - om[m])).mean(0)
        st = d["dbg4"][m]
        eng = np.mean((st % 10 == 1) & (st // 1000 == 1)) if sw == 2 else float("nan")
        low = d["posy"][m].min()
        gnd = d["ground"][m].max()
        rate = np.degrees(np.abs(w[m])).max()
        name = "RNN ACRO" if sw == 2 else "BF acro "
        print(f"test {i} {name}: err roll {e[0]:6.1f} pitch {e[1]:6.1f} yaw {e[2]:6.1f} deg/s  "
              f"(|rate| max {rate:5.0f}, lowest {low:5.1f} m{', GROUND' if gnd > 0 else ''}"
              f"{f', engaged {eng:.0%}' if sw == 2 else ''})")
        res[sw].append(np.r_[e, low, gnd > 0])
    return res


def summary(res):
    for sw in (2, 3):
        r = np.array(res[sw])
        if not len(r):
            continue
        name = "RNN ACRO" if sw == 2 else "BF acro "
        print(f"mean   {name}: roll {r[:, 0].mean():6.1f} pitch {r[:, 1].mean():6.1f} yaw {r[:, 2].mean():6.1f} deg/s"
              f"  ({len(r)} tests, {int((r[:, 4] > 0).sum())} on the ground)")
        print(f"median {name}: roll {np.median(r[:, 0]):6.1f} pitch {np.median(r[:, 1]):6.1f} yaw {np.median(r[:, 2]):6.1f} deg/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, default=4)
    ap.add_argument("--seg", type=float, default=6.0, help="s of acro per controller per test")
    ap.add_argument("--recover", type=float, default=20.0, help="s of TAILSITTER ANGLE between")
    ap.add_argument("--stick", type=float, default=0.6, help="the acro pilot's largest stick deflection")
    ap.add_argument("--height", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--logms", type=int, default=4)
    ap.add_argument("--per-flight", type=int, default=2, help="tests per flight (a fresh battery each)")
    ap.add_argument("--jobs", type=int, default=3, help="flights at once")
    ap.add_argument("--save", help="the flight logs (csv) here: PREFIX.f<n>.csv")
    ap.add_argument("--load", help="analyse saved logs (PREFIX, and the same arguments) instead of flying")
    a = ap.parse_args()
    groups = flights(a)
    if a.load:
        runs = [(F.parse_log(open(f"{a.load}.f{n}.csv").read()), schedule(a, g)[1]) for n, g in enumerate(groups)]
    else:
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.jobs) as ex:
            eep = os.path.join(tmp, "acro.bin")
            eeprom(eep)
            runs = list(ex.map(lambda ng: fly(a, ng[1], eep, a.save and f"{a.save}.f{ng[0]}.csv"), enumerate(groups)))
    res = {2: [], 3: []}
    for d, segs in runs:
        r = report(d, segs)
        for sw in res:
            res[sw] += r[sw]
    summary(res)

if __name__ == "__main__":
    main()
