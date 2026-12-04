"""The oblong figure-eight (sim/trajectories.Oblong8): hover on the short
lobe, a transition to wing-borne flight on the long one, a turn at 11 m/s
and a transition back -- one lap, nominal plant, true state, through the
same Sim as the figure-eight comparisons.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.oblong [--only NAME] [--laps 1]
"""

import argparse

import numpy as np

from sim.flat_indi.controller import MW, FlatINDI
from sim.flat_indi.phi_model import fit
from sim.mpc import fig8 as F
from sim.mpc import linearize as L
from sim.mpc.plant import IP, IQ, IV, Plant, Sim, qmul, qrot
from sim.mpc.ref_mpc import RefTinyMPC
from sim.trajectories import Oblong8


def with_heading(xs, psi):
    """The trim rotated about the vertical to the flatness heading psi (NED, about z down)."""
    R = MW @ np.asarray(qrot(xs[IQ]))
    psi0 = np.arctan2(-R[0, 1], R[1, 1])
    a = -(psi - psi0) / 2                    # about world y (up) = -z_NED
    x = np.asarray(xs).copy()
    x[IQ] = np.asarray(qmul(np.r_[np.cos(a), 0.0, np.sin(a), 0.0], x[IQ]))
    return x


def fly(P, xs, ctrl, ref, T, hold=0.0, max_err=5.0, sim_dt=1.0 / 8000, ctrl_dt=F.DT):
    # no hold: the reference starts in motion, and INDI winds up against a pinned airframe
    x0 = np.asarray(xs).copy()
    p0, v0, _ = ref(0.0)
    x0[IP], x0[IV] = p0, v0
    Ts, X, U = Sim(P, dt=sim_dt).run(x0, ctrl, T, ctrl_dt, hold=hold)
    R = np.array([np.asarray(ref(t)[0]) for t in Ts])
    e = np.linalg.norm(X[:, IP] - R, axis=1)
    bad = ~np.all(np.isfinite(X), axis=1) | (e > max_err)
    end = int(np.argmax(bad)) if bad.any() else len(Ts)
    nose_up = np.array([np.asarray(qrot(x[IQ]))[1, 0] for x in X[:end]])
    return dict(T=Ts[:end], X=X[:end], U=U[:end], ref=R[:end], e=e[:end], crashed=bool(bad.any()) or end < len(Ts),
                pitch=np.degrees(np.arcsin(np.clip(nose_up, -1, 1))))


def report(name, r, total):
    e, X = r["e"], r["X"]
    sp = np.linalg.norm(X[:, IV], axis=1)
    status = f"CRASH at {r['T'][-1]:.1f}s" if r["crashed"] else "ok"
    print(f"{name:22s} {status:15s} err rms {np.sqrt(np.mean(e ** 2)):5.2f} max {e.max():5.2f} m  "
          f"speed max {sp.max():5.1f} m/s  nose above horizon min {r['pitch'].min():5.1f} deg  "
          f"flown {r['T'][-1] / total * 100:3.0f}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--laps", type=float, default=1.0)
    a = ap.parse_args()
    traj = Oblong8()
    print(traj.summary())
    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    # every controller starts (and the MPCs are linearized) at the trim turned to
    # the coordinated heading of the reference's start.  (Holding the long lobe's
    # outbound heading instead puts the hover lobe's turn on the weak, elevon-only
    # belly/back axis: FlatINDI saturates the elevons and crashes in 5 s.)
    vN = MW @ traj(0.0)[1]
    xs = with_heading(xs0, np.arctan2(vN[1], vN[0]))
    # the envelope it flies: any alpha in hover, pre-stall (<= 8 deg) from 6 m/s
    model = fit(P, speed=(0.0, 12.0), alpha_deg=(-10.0, 100.0), envelope=(2.0, 6.0, 8.0))
    ctrls = {
        "TinyMPC": lambda: F.PosTinyMPC(P, xs, us, lambda t: traj(t)[0]),
        "TinyMPC+ref": lambda: RefTinyMPC(P, xs, us, traj),
        "FlatINDI fixed heading": lambda: FlatINDI(P, xs, us, traj, model=model, heading="fixed"),
        "FlatINDI coordinated": lambda: FlatINDI(P, xs, us, traj, model=model, heading="velocity"),
        "FlatINDI blended": lambda: FlatINDI(P, xs, us, traj, model=model, heading="blend"),
    }
    T = a.laps * traj.period
    for name, make in ctrls.items():
        if a.only and a.only != name:
            continue
        report(name, fly(P, xs, make(), traj, T), T)


if __name__ == "__main__":
    main()
