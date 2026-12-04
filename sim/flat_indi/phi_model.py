"""The control model of Tal & Karaman ("Global incremental flight control for
agile maneuvering of a tailsitter flying wing", arXiv 2207.13218; the
flatness transform is from their "Aerobatic trajectory generation for a VTOL
fixed-wing aircraft using differential flatness", arXiv 2207.03524), fitted
to our plant (sim/mpc/plant.py: the strip/lifting-line aero of wing_jax).

Their model (phi-theory, Lustosa et al. 2019) is a few bilinear terms in
thrust and airspeed, no angle-of-attack tables, no lateral force, no wing
moment -- what it leaves out INDI's feedback absorbs.  In body axes (x nose,
y right wing, z belly), with the zero-lift and thrust angles folded into the
fitted thrust coefficients (kx = cos(abar)(1 - c_DT), kz = sin(abar)(c_LT - 1)):

  Fx = kx T - c_DV |v| v_x
  Fz = kz T - c_LV |v| v_z - c_dT (T_R d_R + T_L d_L) - c_dV |v| v_x (d_L + d_R)
  Fy = 0
  g_i = c_dT T_i + c_dV |v| v_x       (elevon i's force per degree)
  M  = W [T_R - T_L, T_R + T_L, g_R d_R - g_L d_L, g_R d_R + g_L d_L, 1]

T_i the thrust per side {right, left}, d_i the elevon deflection (deg), v the
body air velocity, T = T_R + T_L.  The moment rows have their structure (roll
from the elevon difference and the props' torque, pitch from the elevon sum
and the thrust, yaw from the thrust difference) but every entry fitted, as
their flight-data regression does for the forces.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.phi_model [wing.json]
"""

import sys
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from sim.mpc import linearize as L
from sim.mpc.plant import IR, IS, IV, IQ, IW, NX, Plant, qrot


@dataclass
class PhiModel:
    kx: float
    kz: float
    c_DV: float
    c_LV: float
    c_dT: float
    c_dV: float
    W: np.ndarray          # (3, 5) moment map
    cT: float              # T = cT rpm^2 (static)
    r2: dict
    alpha0: float = 0.0    # rad, the zero-lift angle: the model lives in the zero-lift frame
    Wa: np.ndarray = None  # (3, 7) the airframe's own moment on the airstream (fit(aero_moment=True))

    def C(self):
        """Body -> zero-lift frame (x along the zero-lift line)."""
        c, s = np.cos(self.alpha0), np.sin(self.alpha0)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    # --- forward model ----------------------------------------------------------------

    def gains(self, T_rl, vb):
        """Elevon force per degree, {right, left}."""
        va = self.C() @ np.asarray(vb)
        return self.c_dT * np.asarray(T_rl) + self.c_dV * np.linalg.norm(va) * va[0]

    def force(self, T_rl, d_lr, vb):
        """Body force (N) for thrust {R, L}, elevons {L, R} (deg), air velocity."""
        T_rl, d_lr = np.asarray(T_rl), np.asarray(d_lr)
        C = self.C()
        va = C @ np.asarray(vb)
        U, T = np.linalg.norm(va), T_rl.sum()
        fx = self.kx * T - self.c_DV * U * va[0]
        fz = (self.kz * T - self.c_LV * U * va[2] - self.c_dT * (T_rl[0] * d_lr[1] + T_rl[1] * d_lr[0])
              - self.c_dV * U * va[0] * d_lr.sum())
        return C.T @ np.array([fx, 0.0, fz])

    @staticmethod
    def aero_features(va, om):
        """[1, |v| v_x, |v| v_z, |v| v_y, |v| om] (zero-lift frame velocity): the
        wing's own moment -- Cm0, the pitch stiffness, sideslip, rate damping --
        all scaling with the airstream."""
        U = np.linalg.norm(va)
        return np.r_[1.0, U * va[0], U * va[2], U * va[1], U * np.asarray(om)]

    def moment_act(self, T_rl, d_lr, vb):
        """The actuators' part of the moment."""
        g = self.gains(T_rl, vb)
        d, s = g[0] * d_lr[1] - g[1] * d_lr[0], g[0] * d_lr[1] + g[1] * d_lr[0]
        return self.W[:, :4] @ np.array([T_rl[0] - T_rl[1], T_rl[0] + T_rl[1], d, s])

    def moment_aero(self, vb, om=np.zeros(3)):
        """The airframe's own part (a constant without the airstream terms)."""
        if self.Wa is None:
            return self.W[:, 4].copy()
        return self.Wa @ self.aero_features(self.C() @ np.asarray(vb), om)

    def moment(self, T_rl, d_lr, vb, om=np.zeros(3)):
        return self.moment_act(T_rl, d_lr, vb) + self.moment_aero(vb, om)

    # --- inversions -------------------------------------------------------------------

    def actuators(self, m_c, T_c, vb, emax, T_max, m_aero=None):
        """The thrusts {R, L} and elevons {L, R} giving moment m_c at total
        thrust T_c (their moment inversion: the thrust difference, then the
        elevons from what is left), saturated."""
        W = self.W
        A = W[:, [0, 2, 3]]
        rhs = m_c - W[:, 1] * T_c - (self.moment_aero(vb) if m_aero is None else m_aero)
        dT, d, s = np.linalg.solve(A, rhs)
        T_r = np.clip(0.5 * (T_c + dT), 0.0, T_max)
        T_l = np.clip(0.5 * (T_c - dT), 0.0, T_max)
        g = self.gains([T_r, T_l], vb)
        g = np.where(np.abs(g) < 1e-4, np.copysign(1e-4, g + 1e-12), g)
        d_r, d_l = 0.5 * (s + d) / g[0], 0.5 * (s - d) / g[1]
        return np.array([T_r, T_l]), np.clip(np.array([d_l, d_r]), -emax, emax)


def fit(P, n=6000, seed=0, speed=(0.0, 10.0), alpha_deg=(-30.0, 100.0), envelope=None,
        alpha0_deg=np.arange(-10.0, 2.01, 0.5), aero_moment=False, rate_std=1.5):
    """Least squares on the plant's loads at random air velocities in (near)
    the symmetry plane, thrusts and elevon deflections, zero body rate.

    envelope=(U0, U1, a_hi): the angle of attack the aircraft actually flies
    at each speed -- any (alpha_deg) up to U0, narrowing linearly to
    (alpha_deg[0], a_hi) at U1 and above.  Without it a wide speed range is
    dominated by high-alpha samples that no fast flight sees, and the linear
    lift comes out about half the plant's at cruise (as their fit, from
    flight data, would not).

    alpha0_deg: the zero-lift angles tried (the one with the least force
    residual is kept).  Their phi-theory model is written in the zero-lift
    frame; our wing is cambered (zero lift near -6 deg), and at alpha0 = 0 the
    model misses ~1 W of lift at 11 m/s.

    aero_moment: also fit the airframe's own moment on the airstream (Wa;
    their model has none, leaving it all to INDI's lagged estimate -- too late
    for this wing's pitch divergence at cruise), with body rates (rate_std,
    rad/s per axis) in the samples for the damping."""
    xs, us, _, _ = L.hover_trim(P)
    rng = np.random.default_rng(seed)
    U = rng.uniform(*speed, n)
    if envelope is None:
        a = np.radians(rng.uniform(*alpha_deg, n))
    else:
        U0, U1, a_hi = envelope
        hi = np.interp(U, [U0, U1], [alpha_deg[1], a_hi])
        a = np.radians(rng.uniform(alpha_deg[0], hi))
    b = np.radians(rng.normal(0.0, 3.0, n))
    VB = U[:, None] * np.stack([np.cos(b) * np.cos(a), np.sin(b), np.cos(b) * np.sin(a)], 1)
    RPM = xs[IR][None, :] * rng.uniform(0.4, 1.4, (n, 2))
    D = rng.uniform(-P.emax, P.emax, (n, 2))
    OM = rng.normal(0.0, rate_std, (n, 3)) if aero_moment else np.zeros((n, 3))

    def one(vb, rpm, d, om):
        x = (jnp.zeros(NX).at[IQ].set(jnp.array([1.0, 0, 0, 0])).at[IV].set(vb).at[IR].set(rpm).at[IS].set(d)
             .at[IW].set(om))
        R, vbb, thr, F, M, Q, dQ = P.loads(x)
        # the motors' reaction torque at steady rpm (= the props' torque), as accel adds it
        M = M.at[0].add(jnp.sum(-P.spin * Q))
        return thr, F, M

    thr, F, M = map(np.asarray, jax.jit(jax.vmap(one))(jnp.asarray(VB), jnp.asarray(RPM), jnp.asarray(D),
                                                                 jnp.asarray(OM)))
    T = thr.sum(1)
    Un = np.linalg.norm(VB, axis=1)
    r2 = {}

    def lsq(X, y, name):
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        r2[name] = 1 - np.var(y - X @ c) / np.var(y)
        return c

    def forces_fit(a0):
        c, s_ = np.cos(a0), np.sin(a0)
        C = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
        VA, FA = VB @ C.T, F @ C.T
        Xx = np.stack([T, Un * VA[:, 0]], 1)
        Xz = np.stack([T, Un * VA[:, 2], thr[:, 0] * D[:, 1] + thr[:, 1] * D[:, 0], Un * VA[:, 0] * D.sum(1)], 1)
        cx = np.linalg.lstsq(Xx, FA[:, 0], rcond=None)[0]
        cz = np.linalg.lstsq(Xz, FA[:, 2], rcond=None)[0]
        sse = np.sum((FA[:, 0] - Xx @ cx) ** 2) + np.sum((FA[:, 2] - Xz @ cz) ** 2)
        return sse, VA, FA, Xx, Xz

    a0 = np.radians(min(alpha0_deg, key=lambda a: forces_fit(np.radians(a))[0]))
    _, VA, FA, Xx, Xz = forces_fit(a0)
    kx, mdv = lsq(Xx, FA[:, 0], "Fx")
    kz, mlv, mdt, mdvv = lsq(Xz, FA[:, 2], "Fz")
    c_dT, c_dV = -mdt, -mdvv
    g = c_dT * thr + c_dV * (Un * VA[:, 0])[:, None]
    Xm = np.stack([thr[:, 0] - thr[:, 1], T, g[:, 0] * D[:, 1] - g[:, 1] * D[:, 0],
                   g[:, 0] * D[:, 1] + g[:, 1] * D[:, 0], np.ones(n)], 1)
    Wa = None
    if aero_moment:
        Xa = np.stack([PhiModel.aero_features(va, om) for va, om in zip(VA, OM)])
        Wf = np.stack([lsq(np.hstack([Xm[:, :4], Xa]), M[:, i], "M" + "xyz"[i]) for i in range(3)])
        W = np.hstack([Wf[:, :4], np.zeros((3, 1))])
        Wa = Wf[:, 4:]
    else:
        W = np.stack([lsq(Xm, M[:, i], "M" + "xyz"[i]) for i in range(3)])
    # static thrust per rpm^2
    rpm = np.linspace(0.5, 1.4, 20) * xs[IR][0]
    Ts = np.array([float(P.prop(r, 0.0)[0]) for r in rpm])
    cT = float(np.sum(Ts * rpm ** 2) / np.sum(rpm ** 4))
    return PhiModel(kx=float(kx), kz=float(kz), c_DV=float(-mdv), c_LV=float(-mlv), c_dT=float(c_dT),
                    c_dV=float(c_dV), W=W, cT=cT, r2=r2, alpha0=float(a0), Wa=Wa)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sim/wings/pod_abs_trim.json"
    P = Plant(path)
    m = fit(P)
    print(f"{path}: mass {P.mass * 1e3:.0f} g")
    print(f"  alpha0 {np.degrees(m.alpha0):+.1f} deg  kx {m.kx:.3f}  kz {m.kz:+.3f}  c_DV {m.c_DV:.4f} kg/m  c_LV {m.c_LV:.4f} kg/m  "
          f"c_dT {m.c_dT:.4f} /deg  c_dV {m.c_dV:.5f} kg/m/deg  cT {m.cT:.3e} N/rpm^2")
    print("  W (rows Mx My Mz; cols dT, T, g d diff, g d sum, 1):")
    print(np.array2string(m.W, precision=5, suppress_small=True))
    print("  R^2", {k: round(v, 3) for k, v in m.r2.items()})


if __name__ == "__main__":
    main()
