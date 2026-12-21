"""The wing's flight-mechanics model fitted to a flight: sim/wing_jax.py's aerodynamics with the
SITL's prop, servo and rigid-body terms, its physical parameters and a set of aero corrections
adjusted until it explains what the IMU measured.

    uv run python -m sim.sysid.fit sim/logs/20261216_170709/flight.03.flight.npz [--t0 42 --t1 143]

The estimator is equation error through the full nonlinear model: for every sample the model
takes the measured state -- attitude and ground velocity (the flashed INS, sim.sysid.ins_replay),
the body rate (gyro), the commanded elevons through a servo model, the prop rpm -- and an
unknown wind (piecewise linear in time, a knot every few seconds), and predicts the specific
force (accelerometer) and the angular acceleration (gyro derivative).  Every state the forces
depend on is measured, so feedback (the controller moving the elevons with the rates) does not
bias the fit the way a regression that leaves states out is biased.  The wind absorbs both the
real wind and the INS's slow velocity error; a prior keeps its vertical part near zero, which is
what makes the lift and the angle of attack separable.

Both sides are low-passed with the same zero-phase FIR before they are compared, so the gyro's
derivative noise and the props' vibration stay out.

Parameters (prior mean +- sigma), all in PARAMS: the CG, the elevon effectiveness and drag, the
servo lag and delay, the servo neutral offsets, the thrust scale and yaw authority, the parasite
drag, the accelerometer's offset from the CG, and coefficient corrections the strip/lattice
model may lack (pitching moment at zero alpha and its slope, rate damping, sideslip derivatives,
elevon yaw).  A correction that stays at its prior is one the data doesn't ask for.
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from sim import wing_config, wing_jax

WING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "wings",
                    "pod_abs_trim.json")
FS = 250.0
DEG = np.pi / 180

# name: (prior mean, prior sigma, kind).  kind "lin" is used as is, "log" is a log scale factor.
PARAMS = {
    "d_cgx_mm":     (0.0, 10.0, "lin"),    # CG shift, mm forward
    "k_flap":       (0.0, 0.7, "log"),     # flap_effectiveness scale
    "k_flapdrag":   (0.0, 0.5, "log"),     # flap_drag_k scale (elevon drag: adverse yaw)
    "servo_tau":    (np.log(0.04), 0.7, "log_abs"),
    "servo_delay":  (np.log(0.008), 1.0, "log_abs"),
    "elev_sym0":    (0.0, 2.0, "lin"),     # neutral offset, deg, both TE down
    "elev_diff0":   (0.0, 2.0, "lin"),     # neutral offset, deg, left down / right up
    "k_thrust":     (0.0, 0.5, "log"),     # thrustScale factor
    "k_yawauth":    (0.0, 0.7, "log"),     # thrust split factor (SITL yawAuthorityScale)
    "k_cda":        (0.0, 0.5, "log"),     # parasite drag area factor
    "dCL0":         (0.0, 0.3, "lin"),     # lift corrections (per qbar S)
    "dCLa":         (0.0, 1.0, "lin"),     #   per rad
    "dCY_b":        (0.0, 0.5, "lin"),     # side force per rad of sideslip
    "dCm0":         (0.0, 0.05, "lin"),    # pitching moment (qbar S cbar)
    "dCm_a":        (0.0, 0.3, "lin"),     #   per rad
    "dCm_q":        (0.0, 3.0, "lin"),     #   per q cbar / 2V
    "dCl_b":        (0.0, 0.1, "lin"),     # rolling moment (qbar S b) per rad of sideslip
    "dCl_p":        (0.0, 0.3, "lin"),     #   per p b / 2V
    "dCl_r":        (0.0, 0.3, "lin"),
    "dCn_b":        (0.0, 0.1, "lin"),     # yawing moment (qbar S b)
    "dCn_p":        (0.0, 0.3, "lin"),
    "dCn_r":        (0.0, 0.3, "lin"),
    "dCn_da":       (0.0, 0.1, "lin"),     #   per rad of differential elevon (half difference)
    "dCm_de":       (0.0, 0.1, "lin"),   # pitch per symmetric elevon (rad)
    "dCl_da":       (0.0, 0.1, "lin"),   # roll per differential elevon (rad)
    "k_Ixx":        (0.0, 0.03, "log"),    # inertia scale factors: held at the CAD estimate's
    "k_Iyy":        (0.0, 0.03, "log"),    #   (a free inertia trades against every moment)
    "k_Izz":        (0.0, 0.03, "log"),
    # the accelerometer's offset from the CG, mm (aero axes): the as-built layout's FC centre
    # (sim/components.py: 31 mm aft of the root LE, on the battery) against cgX 78 mm aft
    "imu_x_mm":     (47.0, float(os.environ.get("FIT_IMU_SIG", 3.0)), "lin"),
    "imu_y_mm":     (0.0, float(os.environ.get("FIT_IMU_SIG", 3.0)), "lin"),
    "imu_z_mm":     (-5.0, float(os.environ.get("FIT_IMU_SIG", 3.0)), "lin"),
}
NAMES = list(PARAMS)
WIND_KNOT_S = 3.0
WIND_SIG = (4.0, 0.4, 4.0)        # absolute prior, world x (west), y (up), z (north), m/s
WIND_STEP_SIG = (1.0, 0.3, 1.0)   # knot-to-knot change
HEAD_SIG, HEAD_STEP_SIG = 20.0 * DEG, 5.0 * DEG   # the INS heading's error, rad (same knots)
BETA_SIG = 10.0 * DEG             # pseudo-measurement: the wing flies near zero sideslip


def fir_lowpass(fc, fs=FS, taps=61):
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * fc / fs * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


def lp(x, h):
    """Zero-phase FIR along axis 0 (same length, edges unreliable: masked by the caller)."""
    pad = len(h) // 2
    xp = jnp.pad(x, ((pad, pad),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    if x.ndim == 1:
        return jnp.convolve(xp, h, mode="valid")
    return jax.vmap(lambda c: jnp.convolve(c, h, mode="valid"), 1, 1)(xp)


def quat_rot(q):
    """Rotation matrices (n,3,3) of quaternions (n,4) w x y z."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jnp.stack([
        jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


class Model:
    def __init__(self, wing_path=WING):
        self.cfg = json.load(open(wing_path))
        self.p = wing_config.load(wing_path)
        self.w = wing_jax.wing_from_params(self.p)
        self.s = wing_jax.strips(self.w, self.p.num_strips)
        c = self.cfg
        self.mass = c["mass"]
        I = c["inertia"]
        self.I = jnp.array([[I["xx"], -I["xy"], -I["xz"]], [-I["xy"], I["yy"], -I["yz"]],
                            [-I["xz"], -I["yz"], I["zz"]]])
        self.Iinv = jnp.linalg.inv(self.I)
        pr = c["propeller"]
        self.ct = jnp.array([pr["ct"]["x"], pr["ct"]["y"], pr["ct"]["z"]])
        self.cp = jnp.array([pr["cp"]["x"], pr["cp"]["y"], pr["cp"]["z"]])
        self.Jp = pr.get("inertia", 1.15e-7)
        self.D = c["propDiameter"]
        self.tscale = c["thrustScale"]
        self.spin = jnp.array([c["motorSpinDir"]["right"], c["motorSpinDir"]["left"]], float)
        self.S = self.p.wing_area
        self.b = c["span"]
        self.cbar = self.S / self.b
        sv = c["servo"]
        self.servo_rate = sv["rateDps"]
        self.emax = c["elevonMaxDeg"]

    # --- parameters -----------------------------------------------------------------------
    @staticmethod
    def unpack(theta):
        out = {}
        for i, n in enumerate(NAMES):
            kind = PARAMS[n][2]
            out[n] = jnp.exp(theta[i]) if kind in ("log", "log_abs") else theta[i]
        return out

    @staticmethod
    def prior():
        return (np.array([PARAMS[n][0] for n in NAMES], np.float32),
                np.array([PARAMS[n][1] for n in NAMES], np.float32))

    # --- pieces ---------------------------------------------------------------------------
    def servo(self, cmd, tau, delay):
        """Commanded elevon deg (n,2) at FS -> deflection: a pure delay (linear interpolation),
        a first-order lag and the servo's slew limit (SITL tailsitter updateServos)."""
        n = cmd.shape[0]
        ts = jnp.arange(n) - delay * FS
        i0 = jnp.clip(jnp.floor(ts).astype(int), 0, n - 1)
        i1 = jnp.clip(i0 + 1, 0, n - 1)
        f = jnp.clip(ts - jnp.floor(ts), 0.0, 1.0)[:, None]
        c = cmd[i0] * (1 - f) + cmd[i1] * f
        dt = 1.0 / FS
        a = 1.0 - jnp.exp(-dt / tau)
        rmax = self.servo_rate * dt

        def step(x, u):
            dx = jnp.clip(a * (u - x), -rmax, rmax)
            x = x + dx
            return x, x
        _, y = jax.lax.scan(step, c[0], c)
        return jnp.clip(y, -self.emax, self.emax)

    def prop(self, rpm, u, kT):
        n = rpm / 60.0
        vd = u[:, None] / self.D
        k = wing_jax.RHO * self.D ** 4 * self.tscale * kT
        T = k * (self.ct[0] * n * n + self.ct[1] * n * vd + self.ct[2] * vd * vd)
        Q = k * self.D / (2 * np.pi) * (self.cp[0] * n * n + self.cp[1] * n * vd + self.cp[2] * vd * vd)
        return T, Q

    def wing(self, P):
        w = dict(self.w)
        w["cgX"] = self.w["cgX"] + P["d_cgx_mm"] * 1e-3
        w["flap_effectiveness"] = self.w["flap_effectiveness"] * P["k_flap"]
        w["flap_drag_k"] = self.w["flap_drag_k"] * P["k_flapdrag"]
        w["parasite_cda"] = self.w["parasite_cda"] * P["k_cda"]
        return w

    def aero(self, P, va, om, el, Tlr):
        """Aero force and moment (with the props' thrust and its arms, not their torque), aero
        frame about the CG, with the coefficient corrections -- what the patched SITL's
        computeForces plus thrust gives.  va, om (n,3); el (n,2) deflection deg; Tlr (n,2) N."""
        w = self.wing(P)
        F, M = jax.vmap(lambda v, o, e, t: wing_jax.forces_moments(w, self.s, v, o, e, t))(va, om, el, Tlr)
        V = jnp.linalg.norm(va, axis=1) + 1e-6
        qS = 0.5 * wing_jax.RHO * V * V * self.S
        al = jnp.arctan2(va[:, 2], va[:, 0])
        be = jnp.arcsin(jnp.clip(va[:, 1] / V, -1, 1))
        ph, qh, rh = om[:, 0] * self.b / (2 * V), om[:, 1] * self.cbar / (2 * V), om[:, 2] * self.b / (2 * V)
        da = 0.5 * (el[:, 0] - el[:, 1]) * DEG
        ds = 0.5 * (el[:, 0] + el[:, 1]) * DEG
        on = (V > 1.0).astype(F.dtype)
        dL = on * qS * (P["dCL0"] + P["dCLa"] * al)
        F = F + jnp.stack([dL * jnp.sin(al), on * qS * P["dCY_b"] * be, -dL * jnp.cos(al)], 1)
        M = M + on[:, None] * jnp.stack([
            qS * self.b * (P["dCl_b"] * be + P["dCl_p"] * ph + P["dCl_r"] * rh + P["dCl_da"] * da),
            qS * self.cbar * (P["dCm0"] + P["dCm_a"] * al + P["dCm_q"] * qh + P["dCm_de"] * ds),
            qS * self.b * (P["dCn_b"] * be + P["dCn_p"] * ph + P["dCn_r"] * rh + P["dCn_da"] * da)], 1)
        return F, M, dict(V=V, alpha=al, beta=be)

    def predict(self, theta, wind_knots, d, head_knots=None):
        """Specific force (n,3) and angular acceleration (n,3), aero body, at every sample.
        wind_knots: (nk*3,) world wind; head_knots: (nk,) the INS heading's error (rad, about
        world up), rotating the motion through the air before it is put in the body."""
        P = self.unpack(theta)
        # wind: piecewise linear between knots
        wk = jnp.reshape(wind_knots, (-1, 3))
        x = d["knot_pos"]
        k0 = jnp.clip(jnp.floor(x).astype(int), 0, wk.shape[0] - 2)
        fr = (x - k0)[:, None]
        wind = wk[k0] * (1 - fr) + wk[k0 + 1] * fr
        R = d["R"]
        vr = d["vel"] - wind
        if head_knots is not None:
            hk = jnp.asarray(head_knots)
            psi = hk[k0] * (1 - fr[:, 0]) + hk[k0 + 1] * fr[:, 0]
            c, sn = jnp.cos(psi), jnp.sin(psi)
            # rotate about world y (up): x' = c x + s z, z' = -s x + c z
            vr = jnp.stack([c * vr[:, 0] + sn * vr[:, 2], vr[:, 1], -sn * vr[:, 0] + c * vr[:, 2]], 1)
        va = jnp.einsum("nji,nj->ni", R, vr)                       # body air velocity
        om = d["gyro"]
        el = self.servo(d["elev_cmd"], P["servo_tau"], P["servo_delay"])
        el = el + jnp.stack([P["elev_sym0"] + P["elev_diff0"], P["elev_sym0"] - P["elev_diff0"]])
        T, Q = self.prop(d["rpm"], va[:, 0], P["k_thrust"])
        tm, tsplit = 0.5 * (T[:, 0] + T[:, 1]), 0.5 * P["k_yawauth"] * (T[:, 0] - T[:, 1])
        Tlr = jnp.stack([tm + tsplit, tm - tsplit], 1)

        F, M, fa = self.aero(P, va, om, el, Tlr)
        V, al, be = fa["V"], fa["alpha"], fa["beta"]
        # props: reaction torque about x (motor torque = prop torque + J d(omega_prop)/dt) and spin
        wp = d["rpm"] * (2 * np.pi / 60)
        mt = Q + self.Jp * d["rpm_dot"] * (2 * np.pi / 60)
        M = M.at[:, 0].add(-jnp.sum(self.spin * mt, 1))
        L = self.Jp * jnp.sum(self.spin * wp, 1)
        M = M - jnp.cross(om, jnp.stack([L, 0 * L, 0 * L], 1))
        I = self.I * jnp.sqrt(jnp.outer(jnp.stack([P["k_Ixx"], P["k_Iyy"], P["k_Izz"]]),
                                        jnp.stack([P["k_Ixx"], P["k_Iyy"], P["k_Izz"]])))
        wdot = jnp.einsum("ij,nj->ni", jnp.linalg.inv(I), M - jnp.cross(om, jnp.einsum("ij,nj->ni", I, om)))
        r = jnp.stack([P["imu_x_mm"], P["imu_y_mm"], P["imu_z_mm"]]) * 1e-3
        f_imu = F / self.mass + jnp.cross(wdot, r) + jnp.cross(om, jnp.cross(om, jnp.broadcast_to(r, om.shape)))
        aux = dict(va=va, alpha=al, beta=be, V=V, el=el, T=Tlr, M=M, F=F, wind=wind)
        return f_imu, wdot, aux


def prepare(path, t0, t1, fc=12.0):
    """The flight table cut to [t0, t1], with the measured angular acceleration and the
    rotation matrices, on device."""
    z = dict(np.load(path))
    k = (z["t"] >= t0) & (z["t"] < t1)
    z = {n: v[k] for n, v in z.items()}
    t = z["t"]
    h = fir_lowpass(fc)
    gyro_lp = np.asarray(lp(jnp.asarray(z["gyro"], jnp.float32), h))
    wdot = np.gradient(gyro_lp, 1 / FS, axis=0)
    rpm_lp = np.asarray(lp(jnp.asarray(z["rpm"], jnp.float32), fir_lowpass(30.0)))
    rpm_dot = np.gradient(rpm_lp, 1 / FS, axis=0)
    knot_pos = (t - t[0]) / WIND_KNOT_S
    nk = int(np.ceil(knot_pos[-1])) + 1
    q = jnp.asarray(z["q"], jnp.float32)
    d = dict(t=t, vel=z["vel"], gyro=z["gyro"], elev_cmd=z["elev_cmd"], rpm=z["rpm"],
             rpm_dot=rpm_dot, knot_pos=knot_pos, acc=z["acc"], wdot=wdot, indi=z["indi"],
             ins_wind=z["ins_wind"])
    d = {n: jnp.asarray(v, jnp.float32) for n, v in d.items()}
    d["R"] = quat_rot(q / jnp.linalg.norm(q, axis=1, keepdims=True))
    d["nk"] = nk
    d["h"] = jnp.asarray(h)
    return d


class Fit:
    """Levenberg-Marquardt on [global parameters, wind knots] with Gaussian priors."""

    def __init__(self, model, d, sig_f=(0.5, 0.5, 0.8), sig_w=(6.0, 12.0, 4.0), stride=2, edge=40,
                 weight=None, w_lo_hz=1.0, w_lo_scale=4.0):
        """Angular acceleration is compared in two bands: above w_lo_hz (the rate loop's, where
        the measured state is good) at sig_w, and below it at w_lo_scale * sig_w (slow moment
        errors are mostly the flow angles' errors, but the trim lives there)."""
        self.m, self.d = model, d
        self.np_ = len(NAMES)
        self.nk = d["nk"]
        n = d["t"].shape[0]
        mask = np.zeros(n, bool)
        mask[edge:n - edge:stride] = True
        if weight is not None:
            mask &= weight
        self.idx = jnp.asarray(np.nonzero(mask)[0])
        self.sig_f = jnp.asarray(sig_f, jnp.float32)
        self.sig_w = jnp.asarray(sig_w, jnp.float32)
        self.mu, self.sd = Model.prior()
        h = d["h"]
        hlo = jnp.asarray(fir_lowpass(w_lo_hz, taps=401))
        self.hlo = hlo
        acc_lp = lp(d["acc"], h)
        self.acc_lp = acc_lp[self.idx]
        wm_lo = lp(d["wdot"], hlo)
        self.wdot_m = (d["wdot"] - wm_lo)[self.idx]
        self.wdot_lo = wm_lo[self.idx]
        self.lo_scale = w_lo_scale

        nw = self.nk * 3

        def resid(x):
            th, wk, hk = x[:self.np_], x[self.np_:self.np_ + nw], x[self.np_ + nw:]
            f, wd, aux = model.predict(th, wk, d, hk)
            f = lp(f, h)[self.idx]
            wd = lp(wd, h)
            wlo = lp(wd, hlo)
            whi = (wd - wlo)[self.idx]
            wlo = wlo[self.idx]
            be = aux["beta"][self.idx[::5]]
            r = jnp.concatenate([((f - self.acc_lp) / self.sig_f).ravel(),
                                 ((whi - self.wdot_m) / self.sig_w).ravel(),
                                 be / BETA_SIG * jnp.sqrt(5.0),
                                 ((wlo - self.wdot_lo) / (self.sig_w * self.lo_scale)).ravel()])
            return r
        self.resid = jax.jit(resid)

        @jax.jit
        def jac_chunk(x, E):
            _, f_jvp = jax.linearize(resid, x)
            return jax.vmap(f_jvp)(E)
        self._jac_chunk = jac_chunk

    def jac(self, x, cols=None, chunk=int(os.environ.get("FIT_JAC_CHUNK", "8"))):
        """Columns `cols` of the residual's Jacobian (rows x len(cols)), a chunk of directions
        at a time (forward mode, bounded memory)."""
        n = len(x)
        cols = np.arange(n) if cols is None else np.asarray(cols)
        out = []
        for i in range(0, len(cols), chunk):
            c = cols[i:i + chunk]
            E = np.zeros((chunk, n), np.float32)
            E[np.arange(len(c)), c] = 1.0
            out.append(np.asarray(self._jac_chunk(jnp.asarray(x), jnp.asarray(E)))[:len(c)])
        return np.concatenate(out, 0).T

    def prior_terms(self, x):
        nw = self.nk * 3
        th, wk, hk = x[:self.np_], np.reshape(x[self.np_:self.np_ + nw], (-1, 3)), x[self.np_ + nw:]
        r = [(th - self.mu) / self.sd]
        r.append((wk / np.array(WIND_SIG)).ravel())
        r.append((np.diff(wk, axis=0) / np.array(WIND_STEP_SIG)).ravel())
        r.append(hk / HEAD_SIG)
        r.append(np.diff(hk) / HEAD_STEP_SIG)
        return np.concatenate(r)

    def prior_jac(self, x):
        n = len(x)
        rows = [np.eye(n)[:self.np_] / self.sd[:, None]]
        nk = self.nk
        A = np.zeros((nk * 3, n))
        A[:, self.np_:self.np_ + nk * 3] = np.diag(np.tile(1 / np.array(WIND_SIG), nk))
        rows.append(A)
        B = np.zeros(((nk - 1) * 3, n))
        for k in range(nk - 1):
            for c in range(3):
                B[k * 3 + c, self.np_ + (k + 1) * 3 + c] = 1 / WIND_STEP_SIG[c]
                B[k * 3 + c, self.np_ + k * 3 + c] = -1 / WIND_STEP_SIG[c]
        rows.append(B)
        o = self.np_ + nk * 3
        C = np.zeros((nk, n))
        C[:, o:] = np.eye(nk) / HEAD_SIG
        rows.append(C)
        Dm = np.zeros((nk - 1, n))
        for k in range(nk - 1):
            Dm[k, o + k + 1], Dm[k, o + k] = 1 / HEAD_STEP_SIG, -1 / HEAD_STEP_SIG
        rows.append(Dm)
        return np.vstack(rows)

    def x0(self):
        return np.concatenate([self.mu, np.zeros(self.nk * 4, np.float32)]).astype(np.float32)

    def cost(self, x):
        r = np.asarray(self.resid(jnp.asarray(x)), np.float64)
        p = self.prior_terms(x)
        return 0.5 * (r @ r + p @ p), r

    def solve(self, x=None, iters=25, lam=1e-2, free=None, verbose=True):
        """free: indices of x to adjust (others held)."""
        x = self.x0() if x is None else np.array(x, np.float32)
        free = np.arange(len(x)) if free is None else np.asarray(free)
        c, _ = self.cost(x)
        Jp = self.prior_jac(x)
        for it in range(iters):
            t0 = time.time()
            J = self.jac(x, free).astype(np.float64)
            r = np.asarray(self.resid(jnp.asarray(x)), np.float64)
            p = self.prior_terms(x)
            Jpf = Jp[:, free]
            H = J.T @ J + Jpf.T @ Jpf
            g = J.T @ r + Jpf.T @ p
            while True:
                step = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-9 * np.eye(len(free)), g)
                xn = x.copy()
                xn[free] = x[free] + step.astype(np.float32)
                cn, _ = self.cost(xn)
                if np.isfinite(cn) and cn < c:
                    x, lam = xn, max(lam / 3, 1e-6)
                    break
                lam *= 4
                if lam > 1e6:
                    break
            dc = c - cn
            c = min(c, cn) if np.isfinite(cn) else c
            if verbose:
                print(f"  it {it:2d} cost {c:12.1f} (-{dc:9.2f}) lam {lam:.1e} {time.time() - t0:.1f}s", flush=True)
            if lam > 1e6 or (0 <= dc < 1e-4 * c):
                break
        self.H, self.free = H, free
        return x

    def report(self, x):
        th = x[:self.np_]
        cov = np.linalg.pinv(self.H)
        sd = np.full(len(x), np.nan)
        sd[self.free] = np.sqrt(np.clip(np.diag(cov), 0, None))
        P = {n: float(v) for n, v in Model.unpack(jnp.asarray(th)).items()}
        lines = []
        for i, n in enumerate(NAMES):
            mu, s, kind = PARAMS[n]
            z = (th[i] - mu) / s
            unc = sd[i]
            if kind in ("log", "log_abs"):
                lines.append(f"{n:12s} {P[n]:9.4f}  (x{np.exp(unc):.2f} 1-sigma)   prior z {z:+5.1f}")
            else:
                lines.append(f"{n:12s} {P[n]:9.4f}  +- {unc:.4f}          prior z {z:+5.1f}")
        return P, sd, "\n".join(lines)

    def fit_quality(self, x):
        r = np.asarray(self.resid(jnp.asarray(x)))
        n = len(self.idx)
        rf = r[:n * 3].reshape(n, 3) * np.asarray(self.sig_f)
        rw = r[n * 3:n * 6].reshape(n, 3) * np.asarray(self.sig_w)
        vf = np.var(np.asarray(self.acc_lp), 0)
        vw = np.var(np.asarray(self.wdot_m), 0)
        return dict(acc_rms=np.sqrt((rf ** 2).mean(0)), acc_R2=1 - (rf ** 2).mean(0) / vf,
                    wdot_rms=np.sqrt((rw ** 2).mean(0)), wdot_R2=1 - (rw ** 2).mean(0) / vw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight")
    ap.add_argument("--t0", type=float, default=42.0)
    ap.add_argument("--t1", type=float, default=143.0)
    ap.add_argument("--wing", default=WING)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--init", help="start from this fit's x (same window)")
    a = ap.parse_args()
    m = Model(a.wing)
    d = prepare(a.flight, a.t0, a.t1)
    f = Fit(m, d)
    x = f.x0()
    if a.init:
        xi = np.load(a.init)["x"]
        x[:min(len(xi), len(x))] = xi[:min(len(xi), len(x))]
    q0 = f.fit_quality(x)
    print("prior model:", {k: np.round(v, 2) for k, v in q0.items()})
    # wind first, the model held, then everything
    x = f.solve(x, iters=10, free=np.arange(f.np_, len(x)))
    print("wind and heading only:", {k: np.round(v, 2) for k, v in f.fit_quality(x).items()})
    x = f.solve(x, iters=a.iters)
    print("fitted:", {k: np.round(v, 2) for k, v in f.fit_quality(x).items()})
    P, sd, txt = f.report(x)
    print(txt)
    out = a.out or os.path.splitext(a.flight)[0] + ".fit.npz"
    np.savez(out, x=x, names=np.array(NAMES), sd=sd, t0=a.t0, t1=a.t1, nk=f.nk)
    print("saved", out)


if __name__ == "__main__":
    main()
