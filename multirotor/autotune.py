"""Automatic Betaflight roll tune: Pareto frontier of responsiveness vs
robustness, flown in SimITL.

Stability axis: peak sensitivity Ms = max |1/(1+L(jw))| of the feedback
loop (1/Ms is the Nyquist distance to -1; Ms <= 2 guarantees >= 6 dB gain
and >= 29 deg phase margin). Feedforward never enters L, so Ms is set by
P/I/D alone.

Pipeline per quad:
  1. identify   fly stock P/D x (0.6, 1.0, 1.4) with F=0; fit the loop model
                (delay L, rc-smoothing cutoff, plant-gain scale) to the
                three steps (delay_pid.fit_delay).
  2. feedback   for each Ms cap, the integer P/I/D minimizing predicted
                IAE(stick step) + IAE(torque disturbance) on the fitted
                model (delay_pid.pareto_feedback); fly each with F=0 as a
                check on the model.
  3. feedforward  search F / ff_boost / ff_smooth *in flight* for each
                design (it can't change Ms, so flying it is safe, and BF's
                packet-level feedforward is hard to model): a full combo
                sweep on the middle design, then an F line search on the
                rest, minimizing J = rise + 0.1 settle + 2 max(0, ov - 10%).
  4. frontier   per design: Ms, predicted disturbance IAE, measured step
                with and without FF; stock (with its own FF search) as the
                reference point. Written to quad_design_outputs/autotune/.

Run:
  uv run --with websocket-client python -u -m multirotor.autotune [presets...]
  uv run --with websocket-client python -u -m multirotor.autotune hq-51mm-micro \\
      --cfg-root SimITL/tools/simitl-playback/config \\
      --eeprom SimITL/tools/simitl-playback/test.bin --default-adv
"""

import argparse
import json
import os
import shutil
import time

import numpy as np

from multirotor import bf_pid_experiment as bfx
from multirotor import delay_pid as dp
from multirotor import preset_pid_eval as ppe

OUT_DIR = os.path.join(ppe.REPO, "quad_design_outputs/autotune")
MS_LEVELS = (1.5, 1.8, 2.1, 2.5, 3.0)
IDENT_SCALES = (0.6, 1.0, 1.4)
MAX_OV = 10.0       # % overshoot allowed before J starts penalizing
D_IN = 0.05         # throttle-units torque step for the disturbance metric


def write_tune(*args, retries=3, **kw):
    """_write_tune with retries: the idle sim occasionally drops the first
    MSP websocket handshake."""
    for attempt in range(retries):
        try:
            return _write_tune(*args, **kw)
        except (OSError, AssertionError) as e:
            if attempt == retries - 1:
                raise
            print(f"    (MSP write failed: {e!r}; retrying)")
            time.sleep(2)


def _write_tune(wd, preset, base_pid, P, I, D, F=0, boost=None, smooth=None):
    """One idle session: roll P/I/D (other axes kept) + roll F / ff_boost /
    ff_smooth (None keeps the eeprom value), saved to eeprom."""
    import websocket
    proc = ppe._idle(wd, preset)
    time.sleep(3)
    try:
        ws = websocket.create_connection("ws://localhost:5761", timeout=5)
        ws.settimeout(3)
        bfx.msp(ws, 202, bytes([P, I, D] + base_pid[3:]))
        adv = bytearray(ppe._msp_payload(ws, 94))
        adv[32], adv[33] = F & 0xFF, F >> 8
        if smooth is not None:
            adv[51] = smooth
        if boost is not None:
            adv[52] = boost
        bfx.msp(ws, 95, bytes(adv))
        bfx.msp(ws, 250)
        pid = list(ppe._msp_payload(ws, 112))[:3]
        chk = ppe._msp_payload(ws, 94)
        ws.close()
    finally:
        proc.kill()
        proc.wait()
        time.sleep(1)
    assert pid == [P, I, D] and (chk[32] | chk[33] << 8) == F, "tune write failed"


class Bench:
    """A quad's workdir + ghost; flies tunes and caches results."""

    def __init__(self, preset, **setup_kw):
        self.preset = preset
        self.pl, self.st, self.wd, self.ghost = ppe.setup(preset, **setup_kw)
        self.base = self.st["pid"]
        self.cache = {}
        self.log = []

    def fly(self, P, I, D, F=0, boost=0, smooth=0, tag=""):
        P, I, D = (int(round(np.clip(x, 0, 255))) for x in (P, I, D))
        F, boost, smooth = int(round(np.clip(F, 0, 1000))), int(np.clip(boost, 0, 255)), int(smooth)
        key = (P, I, D, F, boost if F else 0, smooth if F else 0)
        if key in self.cache:
            return self.cache[key]
        write_tune(self.wd, self.preset, self.base, P, I, D, F, boost, smooth)
        m = ppe.step_metrics(ppe.fly(self.wd, self.preset, self.ghost))
        if m["min_alt"] < 0.5 or abs(m["overshoot_pct"]) > 300 or abs(m["steady_dps"]) < 20:
            raise RuntimeError(
                f"invalid flight for {key} (min alt {m['min_alt']:.1f} m, steady "
                f"{m['steady_dps']:.0f} dps): crashed, or the eeprom was reset to "
                "BF defaults (simulator build / eeprom layout mismatch?)")
        m.update(P=P, I=I, D=D, F=F, boost=boost, smooth=smooth, tag=tag,
                 J=objective(m))
        self.cache[key] = m
        self.log.append(m)
        print(f"    {tag:14s} P{P:3d} I{I:3d} D{D:3d} F{F:3d} b{boost:2d} s{smooth:2d}  "
              f"rise {m['rise_ms']:4.0f} ms ov {m['overshoot_pct']:5.1f}% "
              f"settle {m['settle_ms']:4.0f} ms  J {m['J']:6.1f}")
        return m

    def close(self):
        shutil.rmtree(self.wd, ignore_errors=True)


def objective(m):
    return (m["rise_ms"] + 0.1 * m["settle_ms"]
            + 2.0 * max(0.0, m["overshoot_pct"] - MAX_OV))


def ff_line_search(bench, pid, smooth, bfrac, tau_ms, F_seeds, tag):
    """Coarse F scan at fixed (smooth, boost = bfrac * tau), then refine
    around the best by +/-15%. Returns the best flown result."""
    boost = int(round(bfrac * tau_ms))
    res = [bench.fly(*pid, F=F, boost=boost, smooth=smooth, tag=tag) for F in F_seeds]
    best = min(res, key=lambda m: m["J"])
    for F in (best["F"] * 0.85, best["F"] * 1.15):
        if F > 0:
            res.append(bench.fly(*pid, F=F, boost=boost, smooth=smooth, tag=tag))
    return min(res, key=lambda m: m["J"])


def ff_full_search(bench, pid, tau_ms, tag):
    """Sweep ff_smooth x boost fraction x F, refine F on the best combo.
    Returns (best result, (smooth, bfrac))."""
    best, combo = None, None
    for smooth in (0, 65):
        for bfrac in (0.0, 0.5, 1.0):
            boost = int(round(bfrac * tau_ms))
            for F in (60, 120, 180):
                m = bench.fly(*pid, F=F, boost=boost, smooth=smooth, tag=tag)
                if best is None or m["J"] < best["J"]:
                    best, combo = m, (smooth, bfrac)
    best = min([best] + [bench.fly(*pid, F=F, boost=best["boost"], smooth=combo[0], tag=tag)
                         for F in (best["F"] * 0.75, best["F"] * 1.25)],
               key=lambda m: m["J"])
    return best, combo


def autotune(preset, ms_levels=MS_LEVELS, **setup_kw):
    print(f"== {preset}")
    b = Bench(preset, **setup_kw)
    P0, I0, D0 = b.base[:3]
    pl = b.pl
    tau_ms = pl["tau"] * 1e3

    # 1. identify
    ident = []
    for k in IDENT_SCALES:
        m = b.fly(P0 * k, I0, D0 * k, tag=f"ident x{k:g}")
        ident.append((ppe.bf_to_pid(m["P"], m["I"], m["D"]), np.array(m["trace"]) / ppe.STEP_DPS))
    fit = dp.fit_delay(pl["K"], pl["tau"], ident, amp_dps=ppe.STEP_DPS)
    K = pl["K"] * fit["kscale"]
    print(f"  model: L {fit['L']*1e3:.1f} ms, K x{fit['kscale']:.2f}, "
          f"rc pt3 {fit['f_sp']:.0f} Hz, fit rms {fit['rms']:.3f}")

    def predict(P, I, D):
        g = ppe.bf_to_pid(P, I, D)
        yd = dp.simulate_step(K, pl["tau"], g, fit["L"], fit["f_sp"], T=0.15,
                              amp_dps=ppe.STEP_DPS, d_in=D_IN, setpoint=False)[::10]
        return dict(Ms=dp.peak_sensitivity(K, pl["tau"], fit["L"], *g),
                    iae_dist_ms=float(np.abs(yd).sum()),
                    peak_dist_dps=float(np.abs(yd).max() * ppe.STEP_DPS))

    # 2. feedback frontier
    fb = dp.pareto_feedback(K, pl["tau"], fit["L"], fit["f_sp"], ms_levels,
                            amp_dps=ppe.STEP_DPS, d_in=D_IN)
    designs = [("stock", (P0, I0, D0))] + [(f"Ms<={c:g}", r["bf"]) for c, r in fb.items()]
    points = []
    for tag, pid in designs:
        m = b.fly(*pid, tag=tag)
        points.append(dict(design=tag, pid=list(pid), **predict(*pid),
                           noff={k: m[k] for k in ("rise_ms", "overshoot_pct", "settle_ms", "J")},
                           pred_noff=dict(rise_ms=fb[float(tag[4:])]["pred_rise_ms"],
                                          overshoot_pct=fb[float(tag[4:])]["pred_ov"])
                           if tag != "stock" else None))

    # 3. feedforward: full search on the middle design, line search elsewhere
    # the full sweep runs on the design nearest Ms 2.1 (mid-frontier)
    mid = min(range(len(points)), key=lambda i: abs(points[i]["Ms"] - 2.1)
              if points[i]["design"] != "stock" else np.inf)
    order = [mid] + [i for i in range(len(points)) if i != mid]
    combo, F_ref = None, None
    for i in order:
        p = points[i]
        if combo is None:
            best, combo = ff_full_search(b, p["pid"], tau_ms, p["design"] + "+FF")
        else:
            seeds = [F_ref * s for s in (0.6, 1.0, 1.4)]
            best = ff_line_search(b, p["pid"], combo[0], combo[1], tau_ms, seeds,
                                  p["design"] + "+FF")
        F_ref = F_ref or best["F"]
        p["ff"] = {k: best[k] for k in ("F", "boost", "smooth", "rise_ms",
                                         "overshoot_pct", "settle_ms", "J")}

    b.close()
    return dict(preset=preset, model=dict(K=K, tau=pl["tau"], **fit),
                points=points, flights=[{k: v for k, v in m.items() if k != "trace"}
                                        for m in b.log])


def print_frontier(r):
    print(f"\n  frontier for {r['preset']} (dist = IAE of a {D_IN:g}-throttle torque step, model)")
    print(f"  {'design':10s} {'P/I/D':>12s} {'Ms':>5s} {'dist':>6s} | "
          f"{'no FF rise/ov/settle':>22s} | {'F/boost/smooth':>15s} {'with FF rise/ov/settle':>24s}")
    for p in sorted(r["points"], key=lambda p: p["Ms"]):
        n, f = p["noff"], p["ff"]
        print(f"  {p['design']:10s} {'/'.join(map(str, p['pid'])):>12s} {p['Ms']:5.2f} "
              f"{p['iae_dist_ms']:6.1f} | {n['rise_ms']:5.0f} ms {n['overshoot_pct']:5.1f}% "
              f"{n['settle_ms']:5.0f} ms | {f['F']:5d}/{f['boost']:2d}/{f['smooth']:2d}   "
              f"{f['rise_ms']:5.0f} ms {f['overshoot_pct']:5.1f}% {f['settle_ms']:5.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("presets", nargs="*", default=list(ppe.PRESETS))
    ap.add_argument("--cfg-root", default=ppe.CFG_ROOT)
    ap.add_argument("--eeprom")
    ap.add_argument("--default-adv", action="store_true")
    a = ap.parse_args()
    ppe.CFG_ROOT = os.path.abspath(a.cfg_root)
    os.makedirs(OUT_DIR, exist_ok=True)
    for preset in a.presets:
        r = autotune(preset, eeprom=a.eeprom, default_adv=a.default_adv)
        with open(os.path.join(OUT_DIR, preset + ".json"), "w") as f:
            json.dump(r, f, indent=1)
        print_frontier(r)


if __name__ == "__main__":
    main()
