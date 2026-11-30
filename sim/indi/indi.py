"""Incremental nonlinear dynamic inversion (INDI) rate control, studied on
the pod_abs linear rate-loop models.

Plant (per axis, 1 kHz):

    q'   = f(q, th, t) + G * act          angular accel = disturbance + G*act
    act  = pt1(tau) o delay(L) (u)        actuator: command -> lag -> effective input

with u the PID-sum units Betaflight's mixer consumes, G the control
effectiveness (accel per pidsum unit), f everything else (airframe damping,
attitude stiffness, trim, coupling).  Two model families feed it:

  * flight SID fits (shared loop.py):  f = Mq*q + Mth*th,  G = Mdelta*U2D
  * tuner fits (sim/tunes/pod_abs_tune.json): f = k - lam*q (+ka*th),
    G = fit["b"]  (accel per pidsum unit; c and the servo lag are inside)

Controllers
  * PID    -- Betaflight's P/I/D on the same plant (loop.py semantics)
  * INDI v1 -- incremental:  u += (nu_r - alpha_hat)/G_est   (accumulating)
  * INDI v2 -- dynamic-inversion flavour:
               u  = act_est + (nu_r - alpha_hat)/G_est
               where act_est is the controller's own estimate of the
               actuator state (delay+lag model of its past commands).
               No accumulation: the correction is re-derived every step
               from the measured acceleration, so constant disturbances
               and constant G error both give zero steady-state error.

nu_r = K_rate * (q_sp - q)  is the desired angular acceleration (the outer
loop is a plain rate P; INDI supplies the "inverse dynamics").

alpha_hat is the synchronously-filtered angular acceleration: the gyro rate
is low-passed (biquad, cutoff f_alpha) and differentiated.  The SAME filter
is applied to the command when G is estimated online, so the estimate is
not biased by the filter's own dynamics.  f_alpha is the knob that trades
acceleration-estimate noise for loop lag -- the "lag cost" the study
quantifies.
"""

import numpy as np

DT = 1e-3
SP, SI, SD = 0.032029, 0.244381, 0.000529     # BF P/I/D scales (pid.h)
U2D = 0.0628                                   # pidsum unit -> elevon deg (flight logs)
U_LIM = 500.0                                  # pidsum limit


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------

class BiquadLPF:
    """RBJ 2nd-order Butterworth low-pass (Q = 1/sqrt(2))."""

    def __init__(self, fc, dt=DT, Q=0.70710678):
        w0 = 2 * np.pi * fc * dt
        alpha = np.sin(w0) / (2 * Q)
        cw = np.cos(w0)
        b0 = (1 - cw) / 2
        a0 = 1 + alpha
        self.b0, self.b1, self.b2 = b0 / a0, (1 - cw) / a0, b0 / a0
        self.a1, self.a2 = -2 * cw / a0, (1 - alpha) / a0
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    def step(self, x):
        y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 \
            - self.a1 * self.y1 - self.a2 * self.y2
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y


class ActuatorEstimator:
    """The controller's model of the servo chain: command -> delay(L_est) ->
    pt1(tau_est).  States are in command (pidsum) units, matching the plant's
    `act` state so INDI-v2 can use it directly."""

    def __init__(self, tau, L_ms=0, dt=DT):
        self.tau = max(tau, 1e-4)
        self.a = 1.0 - np.exp(-dt / self.tau)
        self.n = int(round(L_ms * dt / DT))
        self.hist = np.zeros(max(self.n, 0) + 1)
        self.x = 0.0

    def step(self, u):
        self.hist = np.roll(self.hist, 1)
        self.hist[0] = u
        ud = self.hist[self.n] if self.n else u
        self.x += self.a * (ud - self.x)
        return self.x


# ---------------------------------------------------------------------------
# controllers
# ---------------------------------------------------------------------------

class PID:
    """Betaflight P/I/D as in shared loop.py: P on rate error, I on the
    integrated error, D on the 75 Hz-filtered gyro derivative, TPA factor."""

    def __init__(self, P, I, D, tpa=0.83):
        self.P, self.I, self.D, self.tpa = P, I, D, tpa
        self.integ = 0.0
        self.qf = 0.0
        self.qprev = 0.0
        self.a_d = 1 - np.exp(-2 * np.pi * 75 * DT)

    def step(self, q, q_sp, q_sp_prev, u_prev, act_est, t, **_kw):
        e = q_sp - q
        self.integ += e * DT
        self.qf += self.a_d * (q - self.qf)
        u = self.P * SP * e + self.I * SI * self.integ \
            - self.D * self.tpa * SD * (self.qf - self.qprev) / DT
        self.qprev = self.qf
        return np.clip(u, -U_LIM, U_LIM)

    def reset(self):
        self.integ = self.qf = self.qprev = 0.0


class INDI:
    """Incremental nonlinear dynamic inversion for the rate loop.

    alpha_hat : synchronously filtered angular acceleration estimate
    nu_r      : desired angular acceleration = K_rate * rate error
    G_est     : control effectiveness estimate (per pidsum unit)
    v1 accumulates the correction on the command (integral action);
    v2 commands act_est + correction (no accumulation).
    """

    def __init__(self, K_rate, G_nom, f_alpha=25.0, v2=True,
                 g_mode="fixed", g_sched=None, online=False,
                 tau_est=0.02, L_est_ms=0.0, ff=0.0):
        self.K, self.G_nom = K_rate, G_nom
        self.v2 = v2                                # v3 ignores this (always sync form)
        self.ff = ff                                # setpoint-rate feedforward gain
        self.g_mode = g_mode                        # fixed|oracle|scheduled|online
        self.g_sched = g_sched or (lambda proxy: G_nom)
        self.f_alpha = f_alpha
        self.tau_est = tau_est
        self.L_est_ms = L_est_ms
        self.proxy = 0.0                            # airspeed proxy, set by the sim
        self.G_est = G_nom
        # synchronised filtering: the SAME biquad H acts on the gyro
        # derivative (-> alpha_hat) and on the command (-> act_est).  Because
        # H commutes with the LTI servo chain, alpha_hat = H.f + G.act_est,
        # so u = act_est + (nu_r - alpha_hat)/G_est collapses to the clean
        # inversion u = (nu_r - H.f)/G_est -- no delay recursion.
        self.accel_lpf = BiquadLPF(f_alpha)
        self.u_lpf = BiquadLPF(f_alpha)
        self.q_prev = 0.0
        self.act_est = ActuatorEstimator(tau_est, L_est_ms)
        self.alpha = 0.0
        # online G estimator: correlation of synchronously-filtered
        # accel and actuator-state increments over a ~0.4 s leaky window
        self.a_prev = 0.0
        self.act_prev = 0.0
        self.g_num = G_nom                          # seed at nominal
        self.g_den = 1.0
        self.g_beta = DT / 0.4
        self.g_min, self.g_max = 0.2 * G_nom, 5.0 * G_nom
        self.u_last = 0.0

    def g_update(self):
        """Leaky correlation estimate of G from increments of the
        synchronously filtered accel and actuator state."""
        da = self.alpha - self.a_prev
        du = self.act_est.x - self.act_prev
        self.a_prev, self.act_prev = self.alpha, self.act_est.x
        self.g_num += self.g_beta * (da * du - self.g_num)
        self.g_den += self.g_beta * (du * du - self.g_den)
        if self.g_den > 1e-9:
            g = self.g_num / self.g_den
            if np.isfinite(g) and self.g_min < g < self.g_max:
                self.G_est = g

    def step(self, q, q_sp, q_sp_prev, u_prev, act_est_unused, t, G_true=None):
        # synchronously filtered angular acceleration: H(dq/dt)
        alpha_raw = (q - self.q_prev) / DT
        self.q_prev = q
        self.alpha = self.accel_lpf.step(alpha_raw)
        if self.g_mode == "oracle" and G_true is not None:
            self.G_est = G_true
        elif self.g_mode == "scheduled":
            self.G_est = self.g_sched(self.proxy)
        elif self.g_mode == "online":
            self.g_update()
        nu_r = self.K * (q_sp - q) + self.ff * (q_sp - q_sp_prev) / DT
        if self.v2:
            # synchronised form: command = filtered actuator estimate +
            # accel-error correction (see module docstring)
            u = self.act_est.x + (nu_r - self.alpha) / self.G_est
        else:
            # plain incremental: u += correction (no synchronisation)
            u = self.u_last + (nu_r - self.alpha) / self.G_est
        u = float(np.clip(u, -U_LIM, U_LIM))
        # the estimator sees the FILTERED command, matching alpha_hat's H
        self.act_est.step(self.u_lpf.step(u))
        self.u_last = u
        return u

    def reset(self):
        self.accel_lpf = BiquadLPF(self.f_alpha)
        self.u_lpf = BiquadLPF(self.f_alpha)
        self.q_prev = 0.0
        self.act_est = ActuatorEstimator(self.tau_est, self.L_est_ms)
        self.alpha = 0.0
        self.a_prev = self.act_prev = 0.0
        self.u_last = 0.0


# ---------------------------------------------------------------------------
# plant
# ---------------------------------------------------------------------------

def make_disturbance(kind, M):
    """Return f(q, th) -> accel for the two model families.

    kind 'flight': f = Mq*q + Mth*th           (loop.py SID fits)
    kind 'tune'  : f = k - lam*q (+ ka*th)     (wing_tune.json fits)
    """
    if kind == "flight":
        Mq, Mth, _Md = M
        return lambda q, th: Mq * q + Mth * th
    if kind == "tune":
        _b, lam, k, ka = M
        return lambda q, th: k - lam * q + ka * th
    raise ValueError(kind)


def sim_plant(kind, M, G, ctrl, L_ms=40, tau=0.02, T=6.0,
              q0=20.0, script=None, G_true_scale=1.0, extra_f=None,
              noise=0.0, seed=1):
    """Closed-loop sim.  M is the model-family parameter tuple, G the
    pidsum->accel effectiveness actually in the plant (may differ from the
    controller's estimate -- that mismatch is the robustness question).

    script(t, k) -> (q_sp, proxy) optional exogenous inputs; default q_sp=0.
    noise: RMS gyro measurement noise in deg/s added to the rate the
    controller sees (the plant integrates the true rate).
    Returns dict of time series at 1 kHz."""
    n = int(T / DT)
    L = int(round(L_ms * DT / DT))
    f = make_disturbance(kind, M)
    Gp = G * G_true_scale
    rng = np.random.default_rng(seed)
    hist = np.zeros(L + 1)
    act = 0.0
    a_servo = 1.0 - np.exp(-DT / max(tau, 1e-4))
    q = q0
    th = 0.0
    q_sp_prev = 0.0
    out = {k: np.zeros(n) for k in
           ("t", "q", "th", "u", "act", "alpha", "q_sp", "proxy", "G_est")}
    for k in range(n):
        t = k * DT
        if script is not None:
            q_sp, proxy = script(t, k)
        else:
            q_sp, proxy = 0.0, 0.0
        if hasattr(ctrl, "proxy"):
            ctrl.proxy = proxy
        q_meas = q + (rng.normal(0.0, noise) if noise else 0.0)
        u = ctrl.step(q_meas, q_sp, q_sp_prev, 0.0, act, t, G_true=Gp)
        q_sp_prev = q_sp
        hist = np.roll(hist, 1)
        hist[0] = u
        act += a_servo * ((hist[L] if L else u) - act)
        alpha_true = f(q, th) + Gp * act
        if extra_f is not None:
            alpha_true += extra_f(t)
        q += alpha_true * DT
        th += q * DT
        out["t"][k] = t
        out["q"][k] = q
        out["th"][k] = th
        out["u"][k] = u
        out["act"][k] = act
        out["q_sp"][k] = q_sp
        out["proxy"][k] = proxy
        out["G_est"][k] = getattr(ctrl, "G_est", np.nan)
        if not np.isfinite(q) or abs(q) > 1e4:
            for key in out:
                out[key] = out[key][:k + 1]
            out["diverged"] = True
            return out
    out["diverged"] = False
    return out


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def char(y, dt=DT):
    """Oscillation character of a rate trace: freq (Hz) and envelope zeta,
    same method as shared loop.py."""
    if len(y) < 500:
        return "short"
    z = np.flatnonzero(np.diff(np.sign(y)) > 0)
    if len(z) < 3:
        return "no osc"
    f = 1 / np.median(np.diff(z)) / dt
    a1 = np.abs(y[: len(y) // 4]).max()
    a2 = np.abs(y[-len(y) // 4 :]).max()
    g = np.log(max(a2, 1e-9) / a1) / (len(y) * dt - 0.25 * len(y) * dt)
    zeta = -g / (2 * np.pi * f)
    return f"{f:4.1f} Hz zeta {zeta:+.2f}"


def metrics(d):
    """Summary metrics for a sim_plant result."""
    q, u, q_sp = d["q"], d["u"], d["q_sp"]
    m = {"diverged": bool(d.get("diverged"))}
    if m["diverged"]:
        return m
    n2 = int(2.0 / DT)                     # last 2 s: post-input ringing
    tail = q[-n2:] if len(q) > n2 else q
    m["q_tail_ptp"] = float(np.ptp(tail))
    m["q_tail_absmax"] = float(np.abs(tail).max())
    m["q_absmax"] = float(np.abs(q).max())
    m["u_absmax"] = float(np.abs(u).max())
    m["u_rms"] = float(np.sqrt(np.mean(u * u)))
    # tracking: where |q_sp| > 1 deg/s
    on = np.abs(q_sp) > 1.0
    if on.any():
        err = q - q_sp
        m["iae"] = float(np.sum(np.abs(err[on])) * DT)
        m["ss_err"] = float(err[-200:].mean())
    else:
        m["iae"] = 0.0
        m["ss_err"] = float(q[-200:].mean())
    m["char"] = char(tail)
    return m
