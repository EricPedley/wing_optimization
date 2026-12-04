"""The TinyMPC paper's figure-eight (its Fig. 4) flown by the tailsitter in hover:
a position-level TinyMPC against a Betaflight-style cascaded PID.

    uv run python -m sim.mpc.fig8 [--periods 5 3] [--out fig8_tailsitter.pdf]

Plant: sim/mpc/plant.py (full aero, servo lag/slew, ESC delay, motor rpm ODE,
resistive battery), stepped at 8 kHz; controllers at 250 Hz on the true state.
The figure-eight is in the horizontal plane at a fixed height: its long axis
(x = 1.2 sin wt) along the span (world x), its short axis (0.6 sin 2wt) along
the belly (world z).  As in the paper's setup, the reference is position only
(no velocity/acceleration feedforward).

TinyMPC: Riccati-cached ADMM (the paper's Algorithm 1, shifted warm start, as
tinympc_c/tiny.c) on the secant hover linearization with position added:
  e = [p - p_ref, v, phi, om, servo, rpm, int(p - p_ref)]  (n = 19; the ESC
  PWM lowpass residualized), u = elevon L/R (deg), PWM R/L, box-constrained.
Both tuned by grid search on the same objective: summed rms position error
over 2 laps at 5 s and 3 s in both orientations (a crash scores 9 m).
Cascaded PID: position P -> velocity PI -> thrust direction + collective ->
attitude P (Betaflight angle mode, rate-capped) -> rate PID -> a static mixer
(the model's own control effectiveness) -> per-actuator clipping.
"""

import argparse
import os

import numpy as np
from scipy.linalg import solve_discrete_are

from sim.mpc import linearize as L
from sim.mpc.controller import residualize
from sim.mpc.plant import G, IP, IQ, IR, IS, IV, IW, Plant, Sim, qmul, qrot, rot2q

WING = os.environ.get("TSMPC_WING", "sim/wings/pod_abs_trim.json")
DT = 0.004
AX, AY, H0 = 1.2, 0.6, 0.0
# TSMPC_FIG8_SWAP=1: the long axis belly-wise and the short (twice as fast) one span-wise
SWAP = os.environ.get("TSMPC_FIG8_SWAP", "0") == "1"


def figure8(t, period):
    """World position (x span-wise, y up, z belly-ward)."""
    w = 2 * np.pi / period
    a, b = AX * np.sin(w * t), AY * np.sin(2 * w * t)
    return np.array([b, H0, a]) if SWAP else np.array([a, H0, b])


def rotvec(q_ref, q):
    """Body-frame rotation vector of q relative to q_ref."""
    dq = np.asarray(qmul(q_ref * np.array([1, -1, -1, -1]), q))
    if dq[0] < 0:
        dq = -dq
    s = np.linalg.norm(dq[1:])
    return dq[1:] * (2 * np.arctan2(s, dq[0]) / s if s > 1e-9 else 2.0)


def model(P, xs, us, dt=DT):
    """Continuous secant model in [v, phi, om, servo, rpm] (pwmf settled), and
    the discrete position model with p and int(p) added."""
    A, B, _ = L.linearize_secant(P, xs, us)
    A, B = A[np.ix_(L.FULL, L.FULL)], B[L.FULL]          # v, phi, om, servo, rpm, pwmf
    A, B = residualize(A, B, [13, 14])                   # 13 states
    n = 3 + A.shape[0] + 3
    Ac = np.zeros((n, n)); Bc = np.zeros((n, 4))
    Ac[0:3, 3:6] = np.eye(3)                              # p' = v
    Ac[3:16, 3:16] = A; Bc[3:16] = B
    Ac[16:19, 0:3] = np.eye(3)                            # int' = p - p_ref
    Ad, Bd = L.discretize(Ac, Bc, dt)
    return (A, B), (Ad, Bd)


class PosTinyMPC:
    """tilt_max (deg): a box on the two tilt components of the attitude error
    (body y: belly/back, body z: toward a wingtip) over the horizon -- a state
    constraint, so (as TinyMPC) rho joins Q in the cached Riccati solution."""
    N = 15

    def __init__(self, P, xs, us, ref, q_p=(3e4, 3e4, 3e4), q_v=(4, 4, 4), q_phi=(40, 10, 40), q_om=(8, 64, 8),
                 q_int=(5, 5, 5), r_elevon=1e-3, r_pwm=2.0, rho=10.0, max_iter=10, tol=1e-3, int_lim=0.5,
                 pwm_min=0.05, pwm_max=1.0, tilt_max=35.0, mpc_dt=DT):
        self.P, self.xs, self.us, self.ref = P, np.asarray(xs), np.asarray(us), ref
        # mpc_dt > DT: a longer horizon from coarser knots (solved every DT,
        # warm-started unshifted then, since a call moves less than a knot)
        self.shift = abs(mpc_dt - DT) < 1e-12
        _, (A, B) = model(P, xs, us, mpc_dt)
        Q = np.diag(list(q_p) + list(q_v) + list(q_phi) + list(q_om) + [1e-4] * 2 + [1e-6] * 2 + list(q_int))
        R = np.diag([r_elevon] * 2 + [r_pwm] * 2)
        e = P.emax
        self.u_lo = np.array([-e, -e, pwm_min, pwm_min]) - self.us
        self.u_hi = np.array([e, e, pwm_max, pwm_max]) - self.us
        # scaled problem (one rho for every constraint), as controller.TinyMPC
        self.sx = np.array([1.0] * 3 + [3.0] * 3 + [0.5] * 3 + [5.0] * 3 + [45.0] * 2 + [5000.0] * 2 + [0.5] * 3)
        self.su = np.array([e, e, 0.3, 0.3])
        Sx, Su = np.diag(self.sx), np.diag(self.su)
        As, Bs = np.linalg.solve(Sx, A @ Sx), np.linalg.solve(Sx, B @ Su)
        Qs, Rs = Sx @ Q @ Sx, Su @ R @ Su
        n, m, N = As.shape[0], 4, self.N
        self.xcon = tilt_max is not None
        Qr = Qs + rho * np.eye(n) if self.xcon else Qs
        Rr = Rs + rho * np.eye(m)
        Pinf = solve_discrete_are(As, Bs, Qr, Rr)
        self.Quu = np.linalg.inv(Rr + Bs.T @ Pinf @ Bs)
        self.K = self.Quu @ Bs.T @ Pinf @ As
        self.AmBKt = (As - Bs @ self.K).T
        self.As, self.Bs, self.Pinf, self.rho, self.tol, self.max_iter = As, Bs, Pinf, rho, tol, max_iter
        self.ulo, self.uhi = self.u_lo / self.su, self.u_hi / self.su
        self.xlo, self.xhi = -np.inf * np.ones((N, n)), np.inf * np.ones((N, n))
        if self.xcon:
            lim = np.radians(tilt_max) / self.sx[7]
            self.xlo[1:, 7:9], self.xhi[1:, 7:9] = -lim, lim       # not on the measured x0
        self.z = np.zeros((N - 1, m)); self.y = np.zeros((N - 1, m))
        self.v = np.zeros((N, n)); self.g = np.zeros((N, n))
        self.int, self.int_lim = np.zeros(3), int_lim
        self.iters, self.converged = [], []

    def __call__(self, t, x):
        x = np.asarray(x)
        ep = x[IP] - self.ref(max(t, 0.0))
        if t >= 0:
            self.int = np.clip(self.int + ep * DT, -self.int_lim, self.int_lim)
        e = np.concatenate([ep, x[IV], rotvec(self.xs[IQ], x[IQ]), x[IW], x[IS] - self.xs[IS],
                            x[IR] - self.xs[IR], self.int])
        x0 = e / self.sx
        N, rho, K, Quu, C2, A, B = self.N, self.rho, self.K, self.Quu, self.AmBKt, self.As, self.Bs
        sh = lambda a: np.r_[a[1:], a[-1:]]
        if self.shift:
            z, y, v, g = sh(self.z), sh(self.y), sh(self.v), sh(self.g)    # shifted warm start
        else:
            z, y, v, g = self.z, self.y, self.v, self.g
        ok = False
        X = np.empty((N, A.shape[0]))
        for it in range(1, self.max_iter + 1):
            r = -rho * (z - y)
            q = -rho * (v - g) if self.xcon else np.zeros_like(v)   # the error-state reference is 0
            p = q[-1]
            d = np.empty_like(z)
            for k in range(N - 2, -1, -1):
                d[k] = Quu @ (B.T @ p + r[k])
                p = q[k] + C2 @ p - K.T @ r[k]
            X[0] = x0; u = np.empty_like(z)
            for k in range(N - 1):
                u[k] = -K @ X[k] - d[k]; X[k + 1] = A @ X[k] + B @ u[k]
            zn = np.clip(u + y, self.ulo, self.uhi)
            y = y + u - zn
            pri, dua = np.abs(u - zn).max(), rho * np.abs(zn - z).max()
            z = zn
            if self.xcon:
                vn = np.clip(X + g, self.xlo, self.xhi)
                g = g + X - vn
                pri, dua = max(pri, np.abs(X - vn).max()), max(dua, rho * np.abs(vn - v).max())
                v = vn
            if pri < self.tol and dua < self.tol:
                ok = True
                break
        self.z, self.y, self.v, self.g = z, y, v, g
        self.iters.append(it); self.converged.append(ok)
        return self.us + z[0] * self.su


class CascadePID:
    """Position P -> velocity PI -> attitude P (angle mode) -> rate PID -> mixer."""

    def __init__(self, P, xs, us, ref, kp_pos=3.0, kp_vel=8.0, ki_vel=1.0, k_att=5.0, w_max=8.0,
                 kp_rate=(30.0, 30.0, 30.0), ki_rate=(21.0, 21.0, 21.0), kd_rate=(0.0, 0.0, 0.0),
                 a_max=14.0, v_max=4.0, pwm_min=0.05, pwm_max=1.0):
        self.P, self.xs, self.us, self.ref = P, np.asarray(xs), np.asarray(us), ref
        (A, B), _ = model(P, xs, us)
        # static control effectiveness: body angular acceleration per input,
        # with the servo and rpm settled
        Ar, Br = residualize(A, B, list(range(9, 13)))          # v, phi, om
        self.Geff = Br[6:9]                                       # 3 x 4
        # collective thrust direction: common PWM; rotation: least-norm in
        # actuator-range units over the remaining inputs
        e = P.emax
        self.su = np.array([e, e, 0.3, 0.3])
        Gs = self.Geff * self.su
        self.mix = self.su[:, None] * np.linalg.pinv(Gs)        # 4 x 3: du for unit alpha
        self.kp_pos, self.kp_vel, self.ki_vel, self.k_att, self.w_max = kp_pos, kp_vel, ki_vel, k_att, w_max
        self.kp_rate, self.ki_rate, self.kd_rate = map(np.asarray, (kp_rate, ki_rate, kd_rate))
        self.a_max, self.v_max = a_max, v_max
        self.lo = np.array([-e, -e, pwm_min, pwm_min]); self.hi = np.array([e, e, pwm_max, pwm_max])
        self.iv, self.ir, self.w_prev = np.zeros(3), np.zeros(3), np.zeros(3)
        R0 = np.asarray(qrot(self.xs[IQ]))
        self.R0 = R0
        self.thrust_dir0 = R0[:, 0]                              # body x (thrust axis) at trim, world

    def __call__(self, t, x):
        x = np.asarray(x)
        p, v, q, w = x[IP], x[IV], x[IQ], x[IW]
        run = t >= 0
        # position -> velocity -> acceleration (world)
        v_des = np.clip(self.kp_pos * (self.ref(max(t, 0.0)) - p), -self.v_max, self.v_max)
        ev = v_des - v
        if run:
            self.iv = np.clip(self.iv + ev * DT, -2.0, 2.0)
        a = self.kp_vel * ev + self.ki_vel * self.iv
        n = np.linalg.norm(a)
        if n > self.a_max:
            a *= self.a_max / n
        f = a + np.array([0.0, G, 0.0])
        # attitude: the trim's attitude tilted so its thrust axis points along f
        b = f / np.linalg.norm(f)
        c = np.cross(self.thrust_dir0 * 0 + np.array([0.0, 1.0, 0.0]), b)
        s, cth = np.linalg.norm(c), np.array([0.0, 1.0, 0.0]) @ b
        if s > 1e-9:
            ang = np.arctan2(s, cth); ax = c / s
            qt = np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]
        else:
            qt = np.array([1.0, 0, 0, 0])
        q_des = np.asarray(qmul(qt, self.xs[IQ]))
        # collective: thrust ~ pwm^2 near trim; the share along the body axis
        Rb = np.asarray(qrot(q))
        tz = max(f @ Rb[:, 0], 0.2 * G) / G
        pwm_c = self.us[2] * np.sqrt(tz)
        # angle mode: attitude error -> rate setpoint, capped
        phi = rotvec(q_des, q)                                    # body frame
        w_des = np.clip(-self.k_att * phi, -self.w_max, self.w_max)
        ew = w_des - w
        if run:
            self.ir = np.clip(self.ir + ew * DT, -1.0, 1.0)
        alpha = self.kp_rate * ew + self.ki_rate * self.ir - self.kd_rate * (w - self.w_prev) / DT
        self.w_prev = w.copy()
        du = self.mix @ alpha
        u = self.us + du
        u[2:] += pwm_c - self.us[2]
        return np.clip(u, self.lo, self.hi)


# --- closed loop ---------------------------------------------------------------------

def fly(P, xs, ctrl, period, laps=2, hold=0.3):
    sim = Sim(P)
    x0 = np.asarray(xs).copy()
    x0[IP] = figure8(0.0, period)
    Ts, X, U = sim.run(x0, ctrl, laps * period, DT, hold=hold)
    ref = np.array([figure8(t, period) for t in Ts])
    nose = np.array([np.asarray(qrot(x[IQ]))[:, 0] for x in X])
    tilt = np.degrees(np.arccos(np.clip(nose[:, 1], -1, 1)))
    ok = len(Ts) == round(laps * period / DT) and np.all(np.isfinite(X))
    crash = (~ok) | (tilt > 90) | (np.linalg.norm(X[:, IP] - ref, axis=1) > 3)
    end = np.argmax(crash) if crash.any() else len(Ts)
    lo = np.array([-P.emax, -P.emax, 0.05, 0.05]); hi = np.array([P.emax, P.emax, 1.0, 1.0])
    sat = np.any((U <= lo + 1e-6) | (U >= hi - 1e-6), axis=1)
    return dict(T=Ts[:end], X=X[:end], U=U[:end], ref=ref[:end], tilt=tilt[:end], sat=sat[:end],
                crashed=bool(crash.any()))


def summary(name, period, r, ctrl):
    X, ref = r["X"], r["ref"]
    e = np.linalg.norm(X[:, IP] - ref, axis=1)
    h = X[:, IP][:, 1] - H0
    it = getattr(ctrl, "iters", None)
    s = (f"{name:12s} T={period:g}s {'CRASH at %.2fs' % r['T'][-1] if r['crashed'] else 'ok':15s} "
         f"err rms {np.sqrt(np.mean(e ** 2)):.2f} max {e.max():.2f} m  height {h.min():+.2f}..{h.max():+.2f} m  "
         f"speed max {np.linalg.norm(X[:, IV], axis=1).max():.2f} m/s  tilt max {r['tilt'].max():4.1f} deg  "
         f"saturated {100 * r['sat'].mean():3.0f}%")
    if it:
        s += f"  iters mean {np.mean(it):.1f} max {max(it)} (unconverged {100 * (1 - np.mean(ctrl.converged)):.0f}%)"
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", nargs="*", type=float, default=[5.0, 3.0])
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--out", default="fig8_tailsitter.pdf")
    a = ap.parse_args()
    P = Plant(WING)
    xs, us, z, _ = L.hover_trim(P)
    print(f"{WING}: mass {P.mass * 1e3:.0f} g, trim tilt {np.degrees(z[0]):.2f} deg, elevon {z[1]:.2f} deg, "
          f"pwm {z[2]:.3f}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from functools import partial
    ctrls = [("Cascaded PID", CascadePID, "#0072BD", "-"), ("TinyMPC, 10 iters", PosTinyMPC, "red", "-"),
             ("TinyMPC, converged", partial(PosTinyMPC, max_iter=300), "#A2142F", "--")]
    fig, axs = plt.subplots(len(a.periods), 1, figsize=(3.6, 2.7 * len(a.periods)), squeeze=False)
    for ax, period in zip(axs[:, 0], a.periods):
        ref = lambda t, T=period: figure8(t, T)
        tt = np.linspace(0, period, 400)
        rr = np.array([figure8(t, period) for t in tt])
        i, j = (2, 0) if SWAP else (0, 2)            # the long axis across the page
        ax.plot(rr[:, i], rr[:, j], "k:", lw=2.2, label="Reference")
        for name, C, color, ls in ctrls:
            c = C(P, xs, us, ref)
            r = fly(P, xs, c, period, a.laps)
            summary(name, period, r, c)
            ax.plot(r["X"][:, i], r["X"][:, j], ls, color=color, lw=1.6, label=name)
            if r["crashed"]:
                ax.plot(r["X"][-1, i], r["X"][-1, j], "*", color=color, ms=12)
        ax.set_xlim(-1.4, 1.4); ax.set_ylim(-0.8, 0.8); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        lx, ly = ("belly-wise", "span-wise") if SWAP else ("span-wise", "belly-wise")
        ax.set_xlabel(f"{lx} [m], period = {period:g} s"); ax.set_ylabel(f"{ly} [m]")
    axs[-1, 0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(); fig.savefig(a.out); fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
