"""SITL: stick steps (+0.5 pitch, yaw, then roll) under TAILSITTER ANGLE and
the firmware MPC (half its authority): hover angle and spin-rate responses.
From the repo root:

    SIMITL_ROOT=<MPC SimITL build> PYTHONPATH=. uv run python -m sim.mpc.sitl_sticks
"""
import os, shutil, subprocess, tempfile, numpy as np
from sim import wing_tune as wt
from sim.mpc import linearize as L, scenarios as S
from sim.mpc.plant import Plant, IQ, SIM_TO_AERO, qrot
P = Plant(S.WING); P.vfull = 4.05
xs, us, _, _ = L.hover_trim(P)
THR, HOLD = 0.38, 1.0
# (start, end, channel index in the row, value): row = t, ch0 roll, ch1 pitch, ch2 thr, ch3 yaw, aux...
STEPS = [(1, 3, 2, 0.5), (4, 6, 4, 0.5), (7, 8, 1, 0.5)]
T = 9.0

def stick_rows():
    ts = sorted({0, 0.5, 0.51, HOLD + T} | {HOLD + a + d for a, b, *_ in STEPS for d in (0, 0.02)} | {HOLD + b + d for a, b, *_ in STEPS for d in (0, 0.02)})
    rows = []
    for t in ts:
        r = [t, 0, 0, -1 if t < 0.51 else THR, 0, 0, 1.0, 0, 0]
        for a, b, ch, v in STEPS:
            if HOLD + a + 0.02 <= t <= HOLD + b: r[ch] = v
        rows.append(r)
    return rows

def fly(extra):
    Rsim = np.asarray(qrot(xs[IQ])) @ SIM_TO_AERO
    start = ",".join(f"{v:.6f}" for v in list(Rsim.ravel()) + [0] * 6 + [200])
    with tempfile.TemporaryDirectory() as tmp:
        eep = os.path.join(tmp, "fly.bin"); shutil.copy(os.path.join(os.getcwd(), "sim/wings/pod_abs.bin"), eep)
        sp = os.path.join(tmp, "sticks.csv")
        open(sp, "w").writelines(",".join(f"{v:.4f}" for v in r) + "\n" for r in stick_rows())
        cmd = [wt.TOOL, "replay", "--wing", os.path.abspath(S.WING), "--eeprom", eep, "--sticks", sp,
               "--logms", "4", "--start", start, "--hold", str(wt.BOOT_S + HOLD), *extra]
        out = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=600).stdout
    lines = out.splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("t,armed"))
    cols = lines[h].split(",")
    a = np.array([[float(v) for v in r.split(",")] for r in lines[h + 1:] if r[:1].isdigit() and r.count(",") == len(cols) - 1])
    d = {c: a[:, i] for i, c in enumerate(cols)}
    t = d["t"] - wt.BOOT_S - HOLD
    on = t >= 0
    return {k: v[on] for k, v in d.items()}, t[on]

def hover_angles(d):
    w, x, y, z = d["fq0"], d["fq1"], d["fq2"], d["fq3"]
    u = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)   # R row 2
    return np.degrees(np.arctan2(u[:, 1], u[:, 0])), np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))

for lab, extra in [("BF angle", ()), ("MPC", ("--mpc",))]:
    d, t = fly(extra)
    roll, pitch = hover_angles(d)
    r0, p0 = roll[(t > 0.5) & (t < 1)].mean(), pitch[(t > 0.5) & (t < 1)].mean()
    def win(a, b): return (t > a) & (t < b)
    print(f"{lab}: before sticks hover roll {r0:+.1f} pitch {p0:+.1f} deg")
    k = win(2.0, 3.0)
    kk = win(1, 3); i90 = np.argmax(np.abs(pitch[kk] - p0) > 0.9 * np.abs(pitch[k] - p0).mean())
    print(f"   pitch stick +0.5 (1-3 s): hover pitch change {pitch[k].mean() - p0:+5.1f} deg (90% at {t[kk][i90] - 1:.2f} s), hover roll {roll[k].mean() - r0:+5.1f}; rcCmd1 {d['rcCmd1'][k].mean():.0f}")
    k = win(5.0, 6.0)
    kk = win(4, 6); i90 = np.argmax(np.abs(roll[kk] - r0) > 0.9 * np.abs(roll[k] - r0).mean())
    print(f"   yaw   stick +0.5 (4-6 s): hover roll change {roll[k].mean() - r0:+5.1f} deg (90% at {t[kk][i90] - 4:.2f} s), hover pitch {pitch[k].mean() - p0:+5.1f}; rcCmd3 {d['rcCmd3'][k].mean():.0f}")
    k = win(7.5, 8.0)
    print(f"   roll  stick +0.5 (7-8 s): gyro roll {d['gyro0'][k].mean():+6.1f} deg/s, hover tilt change {np.hypot(roll[k] - r0, pitch[k] - p0).max():4.1f} deg max; rcCmd0 {d['rcCmd0'][k].mean():.0f}")
    print(f"   height change over run {d['posy'][-1] - d['posy'][0]:+.1f} m (posy)")
