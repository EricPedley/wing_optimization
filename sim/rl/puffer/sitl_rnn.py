"""The recurrent policy flying the oblong lap inside Betaflight (SITL): the
firmware port (flight/rnn_policy.c, exported by export_bf.py) in simitl-wing
replay, against the same policy on the JAX plant (wind_stress, no wind).

The airframe starts in the hover trim at the lap's heading, held through
Betaflight's boot and `--hold` s more while the motors spool (armed, throttle
at the stick's hover value, AUX2 low); at release AUX2 goes high (TAILSITTER
ANGLE), the policy engages and anchors the lap's start where the airframe is.

    SIMITL_ROOT=~/code/flap_simulation-wt/_simitl_rnn PYTHONPATH=. JAX_PLATFORMS=cpu \
        uv run python -m sim.rl.puffer.sitl_rnn POLICY.bin [--kind trackwf] [--out fig.png]
"""

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from sim.rl.puffer import bench as B
from sim.rl.puffer import wind_stress as WS

WING = "sim/wings/pod_abs_trim.json"
EEPROM = "sim/wings/pod_abs_trim_indi_model_bf2026.bin"   # the FC backup on Betaflight 2026.12.1 (rnn-policy); the older eeproms reset on it


# the test copy's settings: arm on AUX1 (replay's ch5), TAILSITTER ANGLE on AUX2 high, the
# RNN switch (BOXRNN) on AUX3, INDI never (its box on AUX4, which replay leaves low); the
# GPS solution from the SITL (bf.cpp's emulated M10) through the MSP provider
SWITCHES = ["aux 0 0 0 1700 2100 0 0", "aux 1 100 1 1700 2100 0 0", "aux 2 1 4 1700 2100 0 0",
            "aux 3 101 3 1700 2100 0 0", "aux 4 102 2 1700 2100 0 0", "set indi_engage_stick = 0",
            "set acc_calibration = 0,0,0,1",   # the real FC's offsets would bias SITL's ideal accelerometer
            "feature GPS", "set gps_provider = MSP",
            # the FC's DShot300 and 4 kHz loop (the policy's step is spread over 16 PID loops;
            # SimITL emulates DShot and its telemetry; PWM would cap the loop at 500 Hz)
            "set motor_pwm_protocol = DSHOT300", "set pid_process_denom = 2",
            "set debug_mode = RNN"]          # (the log's dbg columns: rnn_policy.c's DEBUG_RNN)


def variant(dst, src=EEPROM):
    """The eeprom with SWITCHES applied, verified by reading back."""
    from sim import load_cli
    shutil.copy(src, dst)
    _, _, errors, _ = load_cli.load(dst, SWITCHES)
    problems, _ = load_cli.verify_file(dst, SWITCHES)
    if errors or problems:
        raise RuntimeError(f"eeprom variant not verified: {errors[:3]} {problems[:3]}")
    return dst


def sitl(xs, T=26.0, hold=2.0, height=50.0, throttle=0.4232, eeprom=None, logms=4, full=False, test_start=True):
    """simitl-wing replay with RNN_POLICY=1: the log {column: array}, times from release.
    Held at the start pose until release, then TAILSITTER ANGLE and the RNN switch go high;
    test_start: the policy engages from the true state (the training env's converged INS)."""
    from sim import wing_tune as wt
    from sim.mpc.plant import IQ, SIM_TO_AERO, qrot
    Rsim = np.asarray(qrot(xs[IQ])) @ SIM_TO_AERO
    start = ",".join(f"{v:.6f}" for v in list(Rsim.ravel()) + [0, 0, 0, 0, 0, 0, height])
    row = lambda t, thr, aux: [t, 0, 0, thr, 0, 0, aux, aux, 0]
    sticks = [row(0, -1, -1), row(0.5, -1, -1), row(0.51, throttle, -1), row(hold - 0.01, throttle, -1),
              row(hold, throttle, 1), row(hold + T, throttle, 1)]
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "fly.bin")
        if eeprom is None:
            variant(eep)
        else:
            shutil.copy(eeprom, eep)
        sp = os.path.join(tmp, "sticks.csv")
        with open(sp, "w") as f:
            f.writelines(",".join(f"{v:.4f}" for v in r) + "\n" for r in sticks)
        cmd = [wt.TOOL, "replay", "--wing", os.path.abspath(WING), "--eeprom", eep, "--sticks", sp,
               "--logms", str(logms), "--start", start, "--hold", str(wt.BOOT_S + hold)]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=900,
                             env=dict(os.environ, RNN_POLICY="1", RNN_TEST_START="1" if test_start else "0")).stdout
    lines = out.splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("t,armed"))
    cols = lines[h].split(",")
    a = np.array([[float(v) for v in r.split(",")] for r in lines[h + 1:]
                  if r[:1].isdigit() and r.count(",") == len(cols) - 1])
    d = {c: a[:, i] for i, c in enumerate(cols)}
    d["ts"] = d["t"] - wt.BOOT_S - hold
    return d if full else {k: v[d["ts"] >= 0] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--kind", default="trackwf")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--T", type=float, default=26.0)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--out", default=None, help="top-down / altitude comparison figure")
    a = ap.parse_args()
    W = WS._setup()
    traj, tree = W["traj"], WS._W["tree"]
    p0 = np.asarray(traj(0.0)[0])

    # the same policy on the JAX plant, no wind
    name = a.kind + "_jax"
    base = "student" if a.kind.startswith("student") else "track"     # student*: the waypoint policy
    WS.POL[name] = dict(WS.POL[base], path=os.path.abspath(a.policy), hidden=a.hidden, layers=a.layers)
    r = WS.run(name, WS.episode(0, 0.0, 0.0, 0.5, False), False, physical=True, record=True)
    Pj = r["trace"][:, 1:4]
    print(f"JAX plant:  lap {r['lap']} s, path distance mean {r['dev_mean']:.3f} m, max {r['dev_max']:.3f} m")

    d = sitl(W["xs"], T=a.T, hold=a.hold)
    P = np.c_[d["posx"], d["posy"], d["posz"]]
    Pl = P - P[0] + p0                        # the lap anchored where the policy engaged
    dev, _ = tree.query(Pl)
    # the lap's end: the finish gate (the waypoint course's last gate), as the bench
    lib = WS._W["wp"]
    finish, lap = lib.n_wp - 1, None
    for i in range(1, len(Pl)):
        st, _, g, _ = lib.gate(Pl[i - 1], Pl[i])
        if st != 0 and g == finish:
            lap = d["ts"][i]
            break
    n = len(Pl) if lap is None else int(np.searchsorted(d["ts"], lap)) + 1
    ground = float(P[:, 1].min() - P[0, 1])
    print(f"SITL (Betaflight): lap {lap} s, path distance mean {dev[:n].mean():.3f} m, max {dev[:n].max():.3f} m, "
          f"lowest {ground:+.2f} m, armed throughout {bool(d['armed'].all())}")
    if a.out:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        path = np.array([traj(t)[0] for t in np.arange(0, traj.period, 0.02)])
        fig, (ax, axh) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw=dict(width_ratios=[1.4, 1]))
        ax.plot(path[:, 0], path[:, 2], "--", color="0.7", label="planned lap")
        ax.plot(Pj[:, 0], Pj[:, 2], color="tab:blue", lw=1.3, label="RNN, JAX plant")
        ax.plot(Pl[:n, 0], Pl[:n, 2], color="tab:red", lw=1.3, label="RNN in Betaflight (SITL)")
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)"); ax.legend(fontsize=8)
        ax.set_title("top down")
        tj = np.arange(len(Pj)) * B.CTRL_DT
        axh.plot(tj, Pj[:, 1] - p0[1], color="tab:blue")
        axh.plot(d["ts"][:n], Pl[:n, 1] - p0[1], color="tab:red")
        axh.set_xlabel("t (s)"); axh.set_ylabel("height vs lap start (m)"); axh.set_title("altitude")
        fig.tight_layout()
        fig.savefig(a.out, dpi=110)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
