"""Apply CLI lines to the FC, read every value back, and save only if all of them match.

    uv run --with pyserial python -m sim.fc.fc_restore lines.txt [--save]
        [--active-profile N] [--port /dev/ttyACM0]

Lines come from a file (one CLI line each, e.g. the output of sim.fc.restore_lines). Every line is
sent, the reply is checked for errors, then sim.load_cli.verify reads back each `set` (per profile /
rateprofile) and each mixer/smix/aux rule. With --save and zero problems it selects
--active-profile (default: the last `profile N` line in the file) and saves (the FC reboots).
Otherwise it exits the CLI WITHOUT saving, so a bad restore leaves the stored config untouched.
"""
import argparse
import re
import time

from sim import load_cli
from sim.fc.fc_cli import CLI


def apply(lines, port=None, save=False, active_profile=None):
    c = CLI(port)
    version = [l for l in c.cmd("version").splitlines() if "Betaflight" in l]
    print(version[:1])
    errs = []
    for l in lines:
        r = c.cmd(l, 3)
        if "Invalid" in r or "ERROR" in r.upper() or "Parse error" in r:
            errs.append((l, r.strip().splitlines()[-2:] if r.strip() else r))
    print("sent", len(lines), "errors", len(errs))
    for e in errs:
        print("  ERR", e)
    probs = load_cli.verify(c, lines)
    print("verify problems:", len(probs))
    for p in probs[:20]:
        print("  ", p)
    if active_profile is None:
        prof = [int(m.group(1)) for l in lines for m in [re.match(r"profile (\d)$", l)] if m]
        active_profile = prof[-1] if prof else None
    if save and not errs and not probs:
        if active_profile is not None:
            c.cmd(f"profile {active_profile}")
        try:
            c.s.write(b"save\r\n")
            c.s.flush()
            time.sleep(1.0)
        except Exception:
            pass                      # the FC reboots on save
        print("saved", f"(active profile {active_profile})" if active_profile is not None else "")
        return True
    c.close("exit")
    print("NOT saved (exit without save)")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lines")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--active-profile", type=int)
    ap.add_argument("--port")
    a = ap.parse_args()
    lines = [l.strip() for l in open(a.lines) if l.strip() and not l.strip().startswith("#")]
    ok = apply(lines, a.port, a.save, a.active_profile)
    raise SystemExit(0 if ok or not a.save else 1)


if __name__ == "__main__":
    main()
