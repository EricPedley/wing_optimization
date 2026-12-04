"""The position TinyMPC (fig8.PosTinyMPC) given the full reference over its
horizon, not just the position now: position, velocity, the attitude whose
thrust axis points along the reference's required force m (a_ref - g) (the
hover model's own notion of attitude: the trim tilted, as fig8.CascadePID
does, capped at the tilt box), its rate, the position integrator's path,
and the collective that force needs (thrust ~ PWM^2 about the trim).  These enter TinyMPC's
linear cost terms (q_k = -Q x_ref,k, the terminal -P_inf x_ref,N), so the
solver previews the reference instead of chasing it.

ref(t) -> (p, v, a), our world frame.
"""

import inspect

import numpy as np

from sim.mpc.fig8 import DT, PosTinyMPC, rotvec
from sim.mpc.plant import G, IP, IQ, IR, IS, IV, IW, qmul


class RefTinyMPC(PosTinyMPC):
    # tuned for the previewed reference (main(): 0.650 on fig8's objective, the
    # position-only weights' q_p = 3e4 saturates from the first step)
    WEIGHTS = dict(q_p=(1e3, 1e3, 1e3), q_v=(40.0, 40.0, 40.0))

    def __init__(self, P, xs, us, ref, mpc_dt=DT, **kw):
        kw = {**self.WEIGHTS, **kw}
        self.ref_pva = ref
        self.tilt_ref_max = np.radians(kw.get("tilt_max", 35.0) or 89.0)
        super().__init__(P, xs, us, lambda t: np.asarray(ref(t)[0]), mpc_dt=mpc_dt, **kw)
        self.h = mpc_dt
        # the stage cost the parent built (it keeps only the Riccati cache)
        w = {k: v.default for k, v in inspect.signature(PosTinyMPC.__init__).parameters.items()
             if v.default is not inspect.Parameter.empty}
        w.update(kw)
        self.R = np.diag([w["r_elevon"]] * 2 + [w["r_pwm"]] * 2)
        self.Q = np.diag(list(w["q_p"]) + list(w["q_v"]) + list(w["q_phi"]) + list(w["q_om"]) + [1e-4] * 2
                         + [1e-6] * 2 + list(w["q_int"]))
        self.up = np.array([0.0, 1.0, 0.0])

    def att_ref(self, a):
        """The trim attitude tilted so its thrust axis lies along a - g."""
        f = np.asarray(a) + np.array([0.0, G, 0.0])
        b = f / np.linalg.norm(f)
        c = np.cross(self.up, b)
        s, ct = np.linalg.norm(c), self.up @ b
        if s < 1e-9:
            return self.xs[IQ]
        ang = min(np.arctan2(s, ct), self.tilt_ref_max)        # inside the tilt box
        qt = np.r_[np.cos(ang / 2), np.sin(ang / 2) * c / s]
        return np.asarray(qmul(qt, self.xs[IQ]))

    def x_ref(self, t):
        """The reference over the horizon in the controller's (unscaled) error
        coordinates: [p - p_ref(t), v, phi, om, servo, rpm, int]."""
        N, h = self.N, self.h
        ts = t + h * np.arange(N + 1)
        R = [self.ref_pva(s) for s in ts]
        p0 = np.asarray(R[0][0])
        phi = np.array([rotvec(self.xs[IQ], self.att_ref(r[2])) for r in R])
        X = np.zeros((N, len(self.sx)))
        for k in range(N):
            X[k, 0:3] = np.asarray(R[k][0]) - p0
            X[k, 3:6] = R[k][1]
            X[k, 6:9] = phi[k]
            X[k, 9:12] = (phi[k + 1] - phi[k]) / h
        X[:, 16:19] = self.int + np.cumsum(np.r_[np.zeros((1, 3)), X[:-1, 0:3]], 0) * h
        # the collective for the required force (thrust ~ PWM^2 about the trim)
        Uref = np.zeros((N - 1, 4))
        for k in range(N - 1):
            n = np.linalg.norm(np.asarray(R[k][2]) + np.array([0.0, G, 0.0])) / G
            Uref[k, 2:4] = self.us[2:4] * (np.sqrt(n) - 1.0)
        return X, Uref

    def __call__(self, t, x):
        x = np.asarray(x)
        tr = max(t, 0.0)
        ep = x[IP] - self.ref(tr)
        if t >= 0:
            self.int = np.clip(self.int + ep * DT, -self.int_lim, self.int_lim)
        e = np.concatenate([ep, x[IV], rotvec(self.xs[IQ], x[IQ]), x[IW], x[IS] - self.xs[IS],
                            x[IR] - self.xs[IR], self.int])
        x0 = e / self.sx
        Xr, Ur = self.x_ref(tr)
        Xr, Ur = Xr / self.sx, Ur / self.su
        N, rho, K, Quu, C2, A, B = self.N, self.rho, self.K, self.Quu, self.AmBKt, self.As, self.Bs
        # the Riccati cache holds Q + rho I with the tilt box on; the reference's pull is Q's
        Qs = np.diag(self.sx) @ self.Q @ np.diag(self.sx)
        sh = lambda a: np.r_[a[1:], a[-1:]]
        if self.shift:
            z, y, v, g = sh(self.z), sh(self.y), sh(self.v), sh(self.g)
        else:
            z, y, v, g = self.z, self.y, self.v, self.g
        qref = -Xr @ Qs.T
        Rs = np.diag(self.su) @ self.R @ np.diag(self.su)
        rref = -Ur @ Rs.T
        pN = -self.Pinf @ Xr[-1]
        ok = False
        X = np.empty((N, A.shape[0]))
        for it in range(1, self.max_iter + 1):
            r = rref - rho * (z - y)
            q = qref - rho * (v - g) if self.xcon else qref
            p = pN - rho * (v[-1] - g[-1]) if self.xcon else pN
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


def main():
    """Grid search of the weights on the figure-eight objective of fig8.py
    (summed rms over 2 laps at 5 s and 3 s, a crash 9 m): the position-only
    tune (q_p = 3e4) chases a previewed reference far too hard.

        PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.mpc.ref_mpc [q_p ...]

    (q_int barely matters: 0.758 at 0.5, 0.757 at 5, q_p 300 q_v 4.)
    """
    import itertools
    from sim.flat_indi.compare import fig8_ref
    from sim.mpc import fig8 as F
    from sim.mpc import linearize as L
    from sim.mpc.plant import Plant
    P = Plant(F.WING)
    xs, us, _, _ = L.hover_trim(P)
    import sys
    qps = [float(a) for a in sys.argv[1:]] or [3e2, 1e3, 3e3]
    out = []
    for qp, qv, qi in itertools.product(qps, [4.0, 40.0], [5.0]):
        kw = dict(q_p=(qp,) * 3, q_v=(qv,) * 3, q_int=(qi,) * 3)
        sc = 0.0
        for period in (5.0, 3.0):
            r = F.fly(P, xs, RefTinyMPC(P, xs, us, fig8_ref(period), **kw), period, 2)
            e = np.linalg.norm(r["X"][:, IP] - r["ref"], axis=1)
            sc += 9.0 if r["crashed"] else float(np.sqrt(np.mean(e ** 2)))
        out.append((sc, qp, qv, qi))
        print(f"{sc:6.3f} q_p {qp:g} q_v {qv:g} q_int {qi:g}", flush=True)
    print("best", sorted(out)[:3])


if __name__ == "__main__":
    main()
