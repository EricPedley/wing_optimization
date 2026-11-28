"""Create INDI eeprom variants from sim/wings/pod_abs_c.bin (tune C).

Each variant = tune C PID gains + INDI enabled on roll/pitch (bitmask 3)
with a different G mode.  G settings are stored x100 (see indi.h).
Run with SIMITL_WS_BASE_PORT set to a free base so the CLI websocket does
not collide with other agents' SITL instances.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from sim import load_cli  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "sim", "wings", "pod_abs_c.bin")
OUT = os.path.join(ROOT, "sim", "wings")

COMMON = [
    "set indi_enabled = 3",      # roll + pitch (bitmask 1<<axis)
    "set indi_k = 300",          # K = 30.0 (x0.1)
    "set indi_f_alpha = 250",    # 25.0 Hz (x0.1)
    "set indi_tau_ms = 20",      # actuator lag, matches tune fits (tau=0.02)
    "set indi_delay_ms = 0",     # tune fits have L_ms = 0
]
# G = accel (deg/s^2) per pidsum unit, x100, from pod_abs_tune.json fits:
#   roll  hover 7.133 / fast 21.955 ; pitch hover 13.750 / fast 31.003
G = [
    "set indi_g_hover_roll = 713",  "set indi_g_hover_pitch = 1375",
    "set indi_g_hover_yaw = 0",
    "set indi_g_fast_roll = 2196",  "set indi_g_fast_pitch = 3100",
    "set indi_g_fast_yaw = 0",
]

for name, gmode in [("fixed", "FIXED"), ("sched", "SCHEDULED"), ("online", "ONLINE")]:
    dst = os.path.join(OUT, f"pod_abs_indi_{name}.bin")
    import shutil
    shutil.copyfile(BASE, dst)   # seed with tune C, then apply INDI lines
    lines = COMMON + [f"set indi_g_mode = {gmode}"] + G
    skipped, unsupported, errors, sent = load_cli.load(dst, lines)
    if errors:
        print(f"{name}: {len(errors)} errors -> NOT written")
        for ln, reply in errors[:6]:
            print(f"   {ln} :: {reply[-120:]}")
        continue
    problems, _ = load_cli.verify_file(dst, lines)
    if problems:
        print(f"{name}: {len(problems)} read-back mismatches")
        for p in problems:
            print(f"   {p}")
        continue
    print(f"{name}: sent {sent} lines, verified, wrote {dst}")
    for ln, why in unsupported:
        print(f"   n/a {ln} ({why})")
