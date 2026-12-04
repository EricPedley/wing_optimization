"""INDI vs PID robustness study for the pod_abs rate loops.

Run from the repo root:

    uv run python -m sim.indi.study            # everything, writes results.json
    uv run python -m sim.indi.study --axis pitch --quick

Linear plants (see indi.py): the shared loop.py flight SID fits and the
wing_tune.json fits for pod_abs, at hover and fast (18 m/s) conditions,
with corners on control effectiveness (stands in for unknown airspeed),
attitude stiffness / CG, servo lag and transport delay, and gyro noise.

The headline controller is the synchronised INDI (INDI v2 in indi.py):
the acceleration estimate and the actuator-state estimate share the same
filter H, so u = act_est + (nu_r - alpha_hat)/G_est inverts the dynamics
without the delay recursion that kills the naive incremental form.
"""

import argparse
import json
import os

import numpy as np

from .indi import (DT, PID, INDI, sim_plant, metrics, U2D)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TUNE = json.load(open(os.path.join(ROOT, "sim", "tunes", "pod_abs_tune.json")))

# --- plant parameter sets ---------------------------------------------------
# flight SID fits (shared loop.py): (Mq, Mth, Md) per deg elevon -> G = Md*U2D.
# L=40 ms below is the *effective* loop delay measured in flight, so the
# plant uses a pure transport delay (tau=0), matching loop.py.
FLIGHT = {
    "hovA": ("L6 12-17", (9.5, 26.0, 90.5)),
    "fastA": ("L7 48-56", (6.0, 46.6, 119.9)),
    "hovB": ("L6 22-26", (5.4, 23.1, 94.0)),
    "fastB": ("L7 9-19", (6.8, 56.0, 116.9)),
}
# tuner fits: (b, lam, k, ka); G = b ; L_ms and tau come from the fit
TUNE_FITS = {
    "pitch": {
        "hover": TUNE["axes"]["pitch"]["fit"]["hover"],
        "fast": TUNE["axes"]["pitch"]["fit"]["fast"],
    },
    "roll": {
        "hover": TUNE["axes"]["roll"]["fit"]["hover"],
        "fast": TUNE["axes"]["roll"]["fit"]["fast"],
    },
}

# PID references (P, I, D) in Betaflight units
PID_GAINS = {
    "tuneC": {"pitch": (60, 100, 50), "roll": (65, 80, 65)},
    "p80": {"pitch": (80, 60, 50), "roll": (65, 80, 65)},
    "design": {"pitch": (150, 100, 25), "roll": (145, 120, 0)},
}

# tuned INDI defaults from the study sweeps
INDI_K = 30.0
INDI_FA = 25.0


def tune_params(axis, cond):
    f = TUNE_FITS[axis][cond]
    return (f["b"], f["lam"], f["k"], f["ka"]), f["b"], f


def flight_params(name):
    _label, (Mq, Mth, Md) = FLIGHT[name]
    return (Mq, Mth, Md), Md * U2D


def doublet_script(amp=60.0, t0=2.0, hold=0.4, settle=0.8, proxy_fn=None):
    """Rate setpoint: kick-free doublet +-amp deg/s starting at t0."""
    def s(t, k):
        if t < t0:
            q_sp = 0.0
        elif t < t0 + hold:
            q_sp = amp
        elif t < t0 + 2 * hold:
            q_sp = -amp
        elif t < t0 + 2 * hold + settle:
            q_sp = 0.0
        else:
            q_sp = 0.0
        proxy = proxy_fn(t) if proxy_fn else 0.0
        return q_sp, proxy
    return s


def fmt_m(m):
    if m.get("diverged"):
        return "DIVERGE"
    return (f"{m['char']:>18s}  iae {m.get('iae', 0):7.0f}  "
            f"u_rms {m.get('u_rms', 0):6.1f}  u_max {m['u_absmax']:5.0f}  "
            f"ss {m.get('ss_err', 0):+6.1f}  ptp {m.get('q_tail_ptp', 0):5.1f}")


def run_one(kind, M, G_plant, ctrl, L_ms, tau, T=6.0, q0=20.0,
            script=None, G_scale=1.0, Mth_scale=1.0, noise=0.0):
    if kind == "flight" and Mth_scale != 1.0:
        M = (M[0], M[1] * Mth_scale, M[2])
    ctrl.reset()
    d = sim_plant(kind, M, G_plant, ctrl, L_ms=L_ms, tau=tau, T=T,
                  q0=q0, script=script, G_true_scale=G_scale, noise=noise)
    return metrics(d), d


# --- INDI factory ------------------------------------------------------------

def make_indi(G_nom, g_mode="fixed", proxy_of=None, K=INDI_K,
              f_alpha=INDI_FA, tau_est=0.02, L_est_ms=0.0, sync=True):
    """proxy_of: callable(proxy)->G_est for g_mode='scheduled'."""
    return INDI(K, G_nom, f_alpha=f_alpha, v2=sync, g_mode=g_mode,
                g_sched=proxy_of, tau_est=tau_est, L_est_ms=L_est_ms)


def flight_indi(G_nom, gm="fixed", **kw):
    """INDI matched to the flight plant: pure 40 ms delay, no servo lag."""
    kw.setdefault("tau_est", 0.0)
    kw.setdefault("L_est_ms", 40.0)
    return make_indi(G_nom, g_mode=gm, **kw)


def tune_indi(G_nom, gm="fixed", fit=None, **kw):
    """INDI matched to a tune-fit plant: its tau and (zero) delay."""
    kw.setdefault("tau_est", (fit or {}).get("tau", 0.02))
    kw.setdefault("L_est_ms", (fit or {}).get("L_ms", 0.0))
    return make_indi(G_nom, g_mode=gm, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="pitch", choices=("pitch", "roll"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--T", type=float, default=6.0)
    args = ap.parse_args()
    axis = args.axis
    T = args.T

    results = {}

    # ============ PHASE 1: nominal doublet, flight model =============
    print("=" * 100)
    print(f"PHASE 1  axis={axis}  flight SID model, pure-delay plants, "
          f"{T:.0f} s doublet")
    print("=" * 100)
    conds = (["hovA", "fastA"] if args.quick else
             ["hovA", "fastA", "hovB", "fastB"])
    G_mid = 0.5 * (flight_params("hovA")[1] + flight_params("fastA")[1])
    for cname in conds:
        M, G = flight_params(cname)
        print(f"\n--- {cname}  G={G:.2f} ---")
        ctrls = []
        for gname in ("tuneC", "p80", "design"):
            P, I, D = PID_GAINS[gname][axis]
            ctrls.append((f"PID {gname} {P}/{I}/{D}", PID(P, I, D)))
        for gm in ("fixed", "oracle", "online"):
            ctrls.append((f"INDI-sync {gm}",
                          flight_indi(G_mid, gm=gm)))
        # unsynchronised incremental form for contrast
        ctrls.append(("INDI-n(sync off)",
                      flight_indi(G_mid, gm="oracle", sync=False)))
        for name, c in ctrls:
            m, _ = run_one("flight", M, G, c, L_ms=40, tau=0.0, T=T,
                           script=doublet_script())
            key = f"{axis}|flight|{cname}|{name}"
            results[key] = m
            print(f"{name:30s}{fmt_m(m)}")

    # ============ PHASE 2: G mismatch + corners, flight fast plant =====
    print()
    print("=" * 100)
    print(f"PHASE 2  axis={axis}  fastA corners: G error, delay, Mtheta")
    print("=" * 100)
    M, G = flight_params("fastA")
    G_hov = flight_params("hovA")[1]

    def row_for(name, mk):
        cells = []
        for gs in (0.5, 0.7, 1.0, 1.5, 2.0):
            c = mk()
            m, _ = run_one("flight", M, G, c, L_ms=40, tau=0.0, T=T,
                           script=doublet_script(), G_scale=gs)
            results[f"{axis}|flight|fastA|Gx{gs}|{name}"] = m
            cells.append("  DIV" if m.get("diverged")
                         else f" {m['char'][:11]:>11s}")
        print(f"{name:22s}" + "".join(f"{s:>14s}" for s in cells))

    hdr = "".join(f"{'Gx' + str(g):>14s}" for g in (0.5, 0.7, 1.0, 1.5, 2.0))
    print(f"{'controller':22s}{hdr}   (plant G = fast x factor; "
          f"est stays at hover/mid)")
    row_for("PID tuneC", lambda: PID(*PID_GAINS["tuneC"][axis]))
    row_for("PID p80", lambda: PID(*PID_GAINS["p80"][axis]))
    for gm in ("fixed", "oracle", "online"):
        row_for(f"INDI-sync {gm}",
                lambda gm=gm: flight_indi(G_mid, gm=gm))

    corners = [("L20", dict(L_ms=20)), ("L60", dict(L_ms=60)),
               ("tau60", dict(tau=0.06)),
               ("Mth x0.5", dict(Mth_scale=0.5)),
               ("Mth x2", dict(Mth_scale=2.0))]
    print(f"\n-- corners on fastA (doublet) --")
    names = [("PID tuneC", lambda: PID(*PID_GAINS["tuneC"][axis])),
             ("PID p80", lambda: PID(*PID_GAINS["p80"][axis])),
             ("INDI-sync fixed", lambda: flight_indi(G_mid, gm="fixed")),
             ("INDI-sync oracle", lambda: flight_indi(G_mid, gm="oracle"))]
    for cname, kw in corners:
        L_ms = kw.get("L_ms", 40)
        tau = kw.get("tau", 0.0)
        ms = kw.get("Mth_scale", 1.0)
        print(f"-- {cname} --")
        for name, mk in names:
            c = mk()
            m, _ = run_one("flight", M, G, c, L_ms=L_ms, tau=tau, T=T,
                           script=doublet_script(), Mth_scale=ms)
            results[f"{axis}|flight|fastA|{cname}|{name}"] = m
            print(f"  {name:18s}{fmt_m(m)}")

    # ============ PHASE 3: tune-fit plants, both conditions ==============
    print()
    print("=" * 100)
    print("PHASE 3  tuner-fit plants (wing_tune.json), both conditions")
    print("=" * 100)
    for cond in ("hover", "fast"):
        (b, lam, k, ka), G, fit = tune_params(axis, cond)
        G_nom = tune_params(axis, "hover")[1]
        tpa = TUNE["tpa_d"][cond]
        L_ms, tau = fit["L_ms"], fit["tau"]
        print(f"\n--- tune {axis} {cond}: b={G:.2f} lam={lam:.2f} k={k:.0f} "
              f"L={L_ms} tau={tau * 1e3:.0f}ms tpa_d={tpa:.2f} ---")
        ctrls = [("PID tuneC", PID(*PID_GAINS["tuneC"][axis], tpa=tpa)),
                 ("PID design", PID(*PID_GAINS["design"][axis], tpa=tpa))]
        for gm in ("fixed", "oracle", "online"):
            ctrls.append((f"INDI-sync {gm}",
                          tune_indi(G_nom, gm=gm, fit=fit)))
        ctrls.append(("INDI-nosync oracle",
                      tune_indi(G_nom, gm="oracle", fit=fit, sync=False)))
        for name, c in ctrls:
            m, _ = run_one("tune", (b, lam, k, ka), G, c, L_ms=L_ms,
                           tau=tau, T=T, script=doublet_script())
            results[f"{axis}|tune|{cond}|{name}"] = m
            print(f"{name:26s}{fmt_m(m)}")

    # ============ PHASE 4: noise + scheduling + aggressive doublet ======
    print()
    print("=" * 100)
    print("PHASE 4  pitch fast: gyro noise, G scheduling, big doublet")
    print("=" * 100)
    (b, lam, k, ka), G, fit = tune_params("pitch", "fast")
    G_hov = tune_params("pitch", "hover")[1]
    for noise in (0.0, 1.0, 4.0):
        print(f"-- gyro noise {noise} deg/s RMS --")
        for name, c in [("PID tuneC", PID(*PID_GAINS["tuneC"]["pitch"])),
                        ("INDI-sync online",
                         tune_indi(G_hov, gm="online", fit=fit))]:
            m, _ = run_one("tune", (b, lam, k, ka), G, c, L_ms=0, tau=0.02,
                           T=T, script=doublet_script(), noise=noise)
            results[f"pitch|tune|fast|noise{noise}|{name}"] = m
            print(f"  {name:22s}{fmt_m(m)}")

    # G scheduled by airspeed proxy ramping 0->1 over t=2..4 s
    def ramp_script(t, k):
        proxy = min(max((t - 2.0) / 2.0, 0.0), 1.0)
        q_sp = 60.0 if 3.0 <= t < 3.4 else (-60.0 if 3.4 <= t < 3.8 else 0.0)
        return q_sp, proxy
    gmap = lambda p: G_hov + (G - G_hov) * p
    print("-- proxy ramp 0->1 (hover->fast effectiveness), doublet in ramp --")
    for gm in ("fixed", "scheduled", "online"):
        c = tune_indi(G_hov, gm=gm, fit=fit,
                      proxy_of=gmap if gm == "scheduled" else None)
        m, _ = run_one("tune", (b, lam, k, ka), G, c, L_ms=0, tau=0.02,
                       T=T, script=ramp_script)
        results[f"pitch|tune|fast|Gsched|{gm}"] = m
        print(f"  INDI {gm:10s}{fmt_m(m)}")

    # aggressive doublet: +-100 deg/s, 0.2 s legs
    print("-- aggressive doublet +-100 deg/s, 0.2 s legs --")
    for name, c in [("PID tuneC", PID(*PID_GAINS["tuneC"]["pitch"])),
                    ("PID design", PID(*PID_GAINS["design"]["pitch"])),
                    ("INDI-sync online",
                     tune_indi(G_hov, gm="online", fit=fit))]:
        m, _ = run_one("tune", (b, lam, k, ka), G, c, L_ms=0, tau=0.02,
                       T=T, script=doublet_script(amp=100.0, hold=0.2))
        results[f"pitch|tune|fast|bigdoublet|{name}"] = m
        print(f"  {name:22s}{fmt_m(m)}")

    out = os.path.join(ROOT, "sim", "indi", "results.json")
    json.dump(results, open(out, "w"), indent=1, default=str)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
