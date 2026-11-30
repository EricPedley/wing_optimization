"""Turn a `diff all` backup into CLI lines that restore it, plus optional extra lines.

    python -m sim.fc.restore_lines backup.txt [--extra extra.txt] [--drop "aux 2 "] > lines.txt

Use it when a firmware flash resets part of the config (e.g. a PG version bump resets the PID
profiles) or to re-apply a known-good config: the backup verbatim (its `profile N` / `rateprofile N`
switches included, minus batch/save/defaults/identity lines), then --drop removes lines by prefix
(e.g. an aux slot you are reassigning), then the --extra file's lines are appended (one per line;
`profile N` lines inside it switch profiles as in the CLI).

The same list builds a sim eeprom: sim.load_cli.load(eeprom, lines + SIM_ONLY), which keeps the
SITL in step with the real FC.  SIM_ONLY are the lines the SITL needs that the real FC must not get.
"""
import argparse

SKIP = ("#", "batch", "save", "defaults", "diff", "version", "board_name", "manufacturer_id",
        "mcu_id", "signature")

# SITL-only overrides for pod_abs eeproms built from the real FC config:
# no DShot in the SITL (it blocks arming), the sim mounts the FC at fcYawDeg 180 (the real
# board is aligned 0), the sim's own accelerometer calibration, and the SITL's fake blackbox
# writes blackbox_device SERIAL to ./blackbox.bbl in the replay's working directory.
SIM_ONLY = ["set motor_pwm_protocol = PWM", "set align_board_yaw = 180",
            "set acc_calibration = -9,-3,-4104,1", "set blackbox_device = SERIAL"]


def lines(diff_path, extra=(), drop=()):
    out = [l.strip() for l in open(diff_path) if l.strip() and not l.strip().startswith(SKIP)]
    out = [l for l in out if not any(l.startswith(d) for d in drop)]
    return out + [l.strip() for l in extra if l.strip() and not l.strip().startswith("#")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("backup")
    ap.add_argument("--extra", help="file with lines appended after the backup")
    ap.add_argument("--drop", action="append", default=[], help="drop backup lines with this prefix")
    ap.add_argument("--sim", action="store_true", help="append the SITL-only lines")
    a = ap.parse_args()
    extra = open(a.extra).read().splitlines() if a.extra else []
    out = lines(a.backup, extra, a.drop) + (SIM_ONLY if a.sim else [])
    print("\n".join(out))


if __name__ == "__main__":
    main()
