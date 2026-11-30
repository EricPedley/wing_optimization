"""Minimal Betaflight CLI over USB serial.

    from sim.fc.fc_cli import CLI
    c = CLI()                      # $FC_PORT or /dev/ttyACM0
    print(c.cmd("diff all", 15))
    c.close("exit")                # "exit" leaves without saving; "save" saves and reboots

Configurator (or anything else holding the port) must be closed first.
"""
import os
import time

import serial


class CLI:
    def __init__(self, port=None, baud=115200):
        self.s = serial.Serial(port or os.environ.get("FC_PORT", "/dev/ttyACM0"), baud, timeout=0.2)
        time.sleep(0.5)
        self.cmd("#")                                   # enter the CLI

    def cmd(self, c, T=5.0):
        """Send one line, return everything up to the next prompt (or T seconds)."""
        self.s.write(c.encode() + (b"\r\n" if c != "#" else b""))
        self.s.flush()
        t, out = time.time(), b""
        while time.time() - t < T:
            out += self.s.read(65536)
            if out.endswith(b"\r\n# ") or (out.endswith(b"# ") and len(out) > 2):
                time.sleep(0.15)
                more = self.s.read(65536)
                if not more:
                    break
                out += more
        return out.decode(errors="replace")

    def close(self, exit_cmd="exit"):
        self.s.write((exit_cmd + "\r\n").encode())
        self.s.flush()
        time.sleep(0.5)
        self.s.close()

    def reboot_to_dfu(self):
        """`bl`: reboot into the STM32 system bootloader (0483:df11) for dfuse_flash.py."""
        self.s.write(b"bl\r\n")
        self.s.flush()
        time.sleep(1.0)
        self.s.close()
