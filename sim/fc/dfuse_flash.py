"""Minimal STM32 DfuSe flasher (system bootloader, 0483:df11) for a Betaflight .hex.

Erases only the pages the hex touches (like Configurator without full chip
erase), writes, reads everything back and compares, then leaves DFU so the
firmware starts.

    uv run --with pyusb python -m sim.fc.dfuse_flash firmware.hex [--dry-run] [--protect 08004000:08006000]

Reboot the FC into the bootloader first (CLI `bl`, see fc_cli.CLI.reboot_to_dfu). See README.md.
"""
import argparse, re, sys, time
import usb.core, usb.util

VID, PID = 0x0483, 0xDF11
DNLOAD, UPLOAD, GETSTATUS, CLRSTATUS, GETSTATE, ABORT = 1, 2, 3, 4, 5, 6
S_DNBUSY, S_DNIDLE, S_IDLE, S_ERROR, S_UPIDLE = 4, 5, 2, 10, 9


def parse_hex(path):
    mem, base = {}, 0
    for ln in open(path):
        ln = ln.strip()
        if not ln.startswith(":"):
            continue
        b = bytes.fromhex(ln[1:])
        n, addr, typ, data = b[0], (b[1] << 8) | b[2], b[3], b[4:4 + b[0]]
        assert (sum(b) & 0xFF) == 0, f"bad checksum: {ln}"
        if typ == 0:
            for i, v in enumerate(data):
                mem[base + addr + i] = v
        elif typ == 4:
            base = ((data[0] << 8) | data[1]) << 16
        elif typ == 2:
            base = ((data[0] << 8) | data[1]) << 4
        elif typ == 1:
            break
    return mem


def segments(mem):
    addrs = sorted(mem)
    segs, start, prev = [], addrs[0], addrs[0]
    for a in addrs[1:]:
        if a != prev + 1:
            segs.append((start, prev + 1)); start = a
        prev = a
    segs.append((start, prev + 1))
    return segs


def parse_layout(s):
    """'@Internal Flash  /0x08000000/256*02Kg' -> [(start, size)] pages."""
    m = re.match(r"@[^/]*/0x([0-9A-Fa-f]+)/(.*)", s)
    addr, pages = int(m.group(1), 16), []
    for part in m.group(2).split(","):
        n, sz, unit = re.match(r"\s*(\d+)\*(\d+)\s*([KMB ]?)", part).groups()
        size = int(sz) * {"K": 1024, "M": 1 << 20}.get(unit, 1)
        for _ in range(int(n)):
            pages.append((addr, size)); addr += size
    return pages


class Dfu:
    def __init__(self):
        self.dev = usb.core.find(idVendor=VID, idProduct=PID)
        if self.dev is None:
            raise SystemExit("no DFU device (0483:df11)")
        self.dev.set_configuration()
        cfg = self.dev.get_active_configuration()
        self.intf = cfg[(0, 0)]
        self.layout = usb.util.get_string(self.dev, self.intf.iInterface)
        # wTransferSize from the DFU functional descriptor (type 0x21) in the
        # configuration descriptor: blocks larger than it are rejected
        raw = bytes(self.dev.ctrl_transfer(0x80, 6, 0x0200, 0, 255))
        i, self.xfer = 0, 1024
        while i + 1 < len(raw):
            ln, ty = raw[i], raw[i + 1]
            if ty == 0x21 and ln >= 7:
                self.xfer = raw[i + 5] | (raw[i + 6] << 8)
            if ln == 0:
                break
            i += ln
        usb.util.claim_interface(self.dev, 0)
        self.dev.ctrl_transfer(0x01, 11, 0, 0)          # SET_INTERFACE alt 0
        self.clear()

    def status(self):
        r = self.dev.ctrl_transfer(0xA1, GETSTATUS, 0, 0, 6)
        return r[0], r[1] | (r[2] << 8) | (r[3] << 16), r[4]

    def clear(self):
        for _ in range(5):
            status, _, state = self.status()
            if status == 0 and state == S_IDLE:
                return
            if state == S_ERROR or status != 0:
                self.dev.ctrl_transfer(0x21, CLRSTATUS, 0, 0, None)
            else:
                self.dev.ctrl_transfer(0x21, ABORT, 0, 0, None)
        raise RuntimeError(f"DFU did not return to idle: {self.status()}")

    def _wait(self, what):
        for _ in range(2000):
            status, poll, state = self.status()
            if status != 0:
                raise RuntimeError(f"{what}: DFU status {status} state {state}")
            if state in (S_DNIDLE, S_IDLE, S_UPIDLE):
                return state
            time.sleep(max(poll, 1) / 1000.0)
        raise RuntimeError(f"{what}: timeout")

    def cmd(self, data, what):
        self.dev.ctrl_transfer(0x21, DNLOAD, 0, 0, bytes(data))
        self._wait(what)

    def set_addr(self, a):
        self.cmd([0x21] + list(a.to_bytes(4, "little")), f"set address {a:#x}")

    def erase(self, a):
        self.cmd([0x41] + list(a.to_bytes(4, "little")), f"erase {a:#x}")

    def write(self, a, data):
        self.set_addr(a)
        self.dev.ctrl_transfer(0x21, DNLOAD, 2, 0, bytes(data))
        self._wait(f"write {a:#x}")

    def read(self, a, n):
        self.set_addr(a)
        self.dev.ctrl_transfer(0x21, ABORT, 0, 0, None)
        self.status()
        out = bytearray()
        blk = 2
        while len(out) < n:
            k = min(self.xfer, n - len(out))
            out += bytes(self.dev.ctrl_transfer(0xA1, UPLOAD, blk, 0, k)); blk += 1
        self.dev.ctrl_transfer(0x21, ABORT, 0, 0, None)
        self.status()
        return bytes(out)

    def leave(self, a=0x08000000):
        self.set_addr(a)
        try:
            self.dev.ctrl_transfer(0x21, DNLOAD, 0, 0, None)
            self.status()
        except usb.core.USBError:
            pass                                          # device resets: expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hex"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--protect", default="",
                    help="start:end (hex) region that must not be erased (e.g. the config)")
    a = ap.parse_args()
    mem = parse_hex(a.hex); segs = segments(mem)
    print("hex segments:", ", ".join(f"{s:#010x}-{e:#010x} ({e - s} B)" for s, e in segs))
    if a.dry_run and not usb.core.find(idVendor=VID, idProduct=PID):
        return
    d = Dfu(); print("DFU layout:", d.layout, "| transfer size", d.xfer)
    pages = parse_layout(d.layout)
    erase = [p for p in pages if any(s < p[0] + p[1] and e > p[0] for s, e in segs)]
    print(f"pages to erase: {len(erase)} ({erase[0][0]:#x} .. {erase[-1][0] + erase[-1][1]:#x}), page size {erase[0][1]}")
    if a.protect:
        ps, pe = (int(x, 16) for x in a.protect.split(":"))
        bad = [p for p in erase if p[0] < pe and p[0] + p[1] > ps]
        if bad:
            raise SystemExit(f"refusing: would erase protected {ps:#x}-{pe:#x}: {bad}")
    if a.dry_run:
        return
    t0 = time.time()
    for p in erase:
        d.erase(p[0])
    print(f"erased in {time.time() - t0:.1f} s")
    for s, e in segs:
        for c in range(s, e, d.xfer):
            n = min(d.xfer, e - c)
            d.write(c, [mem.get(c + i, 0xFF) for i in range(n)])
    print(f"written in {time.time() - t0:.1f} s")
    for s, e in segs:
        got = d.read(s, e - s)
        want = bytes(mem.get(s + i, 0xFF) for i in range(e - s))
        if got != want:
            bad = next(i for i in range(len(want)) if got[i] != want[i])
            raise SystemExit(f"VERIFY FAILED at {s + bad:#x}: still in DFU, re-run to retry")
    print(f"verified in {time.time() - t0:.1f} s; leaving DFU")
    d.leave()


if __name__ == "__main__":
    main()
