"""Delay-aware dominant-pole PID design for the Betaflight rate loop.

Loop model (one axis, small-signal):

    plant   G(s)  = K / (s (tau s + 1)) * M(s) * e^{-sL}
    motor   M(s)  = 1 / (s/wm + 1)                SimITL's 100 Hz voltage lowpass
    gyro    Fg(s) = pt1(250 Hz) pt1(500 Hz)        BF gyro lpf1 (dyn min) + lpf2
    dterm   Fd(s) = pt1(75 Hz) pt1(150 Hz)         BF dterm lpf1 (dyn min) + lpf2
    PID     u = (kp + ki/s) (r - Fg y) - kd s Fd Fg y      (D on measurement)

L lumps everything without a clean model: SimITL's 2 ms ESC delay, PID
loop sampling, and dynamic notch lag. It is fit per quad from flown step
responses (`fit_delay`), together with a pt1 on the setpoint that stands in
for BF's rc smoothing.

Closed-loop characteristic function

    D(s) = 1 + (kp + ki/s + kd s Fd(s)) Fg(s) G(s)

is a quasi-polynomial (infinitely many roots) but is *linear in the gains*,
so forcing a chosen complex pair s* and a real root -alpha*wn to be exact
roots is a 3x3 linear solve (`place`). Dominance of those roots is then
checked on a Pade-approximated polynomial, and robustness via the exact
peak sensitivity Ms = max |1/(1+L(jw))| (`check`). `auto_design` sweeps wn
upward and keeps the fastest design that stays dominant, within Ms, and
within BF's u8 gain range.
"""

from math import factorial

import numpy as np

from multirotor import bf_pid_experiment as bfx

TWO_PI = 2 * np.pi
WM = TWO_PI * 100.0                       # SimITL pwmLowPassFilter cutoff
GYRO_LPF = (TWO_PI * 250.0, TWO_PI * 500.0)
DTERM_LPF = (TWO_PI * 75.0, TWO_PI * 150.0)


# --------------------------------------------------------------------------
# frequency domain
# --------------------------------------------------------------------------

def _pt1s(s, poles):
    out = 1.0
    for p in poles:
        out = out / (s / p + 1.0)
    return out


def loop_parts(s, K, tau, L):
    """Return (A, Fd) with A = Fg G e^{-sL}, so L_open = (kp + ki/s + kd s Fd) A."""
    G = K / (s * (tau * s + 1.0)) * _pt1s(s, (WM,)) * np.exp(-s * L)
    return G * _pt1s(s, GYRO_LPF), _pt1s(s, DTERM_LPF)


def place(K, tau, L, wn, zeta=0.7, alpha=1.5):
    """Gains making s* = wn(-zeta + j sqrt(1-zeta^2)) (and its conjugate)
    and -alpha*wn exact closed-loop roots. Returns (kp, ki, kd)."""
    rows, rhs = [], []
    s1 = wn * (-zeta + 1j * np.sqrt(1 - zeta ** 2))
    A, Fd = loop_parts(s1, K, tau, L)
    c = np.array([A, A / s1, s1 * Fd * A])       # D(s1)=0  <=>  c . k = -1
    rows += [c.real, c.imag]
    rhs += [-1.0, 0.0]
    s3 = -alpha * wn
    A, Fd = loop_parts(s3, K, tau, L)
    rows.append(np.real([A, A / s3, s3 * Fd * A]))
    rhs.append(-1.0)
    return tuple(np.linalg.solve(np.array(rows), np.array(rhs)))


def _poly_pt1s(poles):
    p = np.array([1.0])
    for w in poles:
        p = np.polymul(p, [1.0 / w, 1.0])
    return p


def _pade(L, n):
    """(num, den) of the [n/n] Pade approximant of e^{-sL}, highest power first."""
    c = [factorial(2 * n - k) * factorial(n)
         / (factorial(2 * n) * factorial(k) * factorial(n - k)) for k in range(n + 1)]
    num = np.array([c[k] * (-L) ** k for k in range(n + 1)])[::-1]
    den = np.array([c[k] * L ** k for k in range(n + 1)])[::-1]
    return num, den


def closed_loop_roots(K, tau, L, kp, ki, kd, pade_order=6, scale=1e3):
    """Roots of the Pade-approximated characteristic polynomial (rad/s).
    Polynomials are built in z = s/scale to keep coefficients sane."""
    S = scale
    def sc(p):            # p(s) -> p(S z)
        n = len(p) - 1
        return np.array([c * S ** (n - i) for i, c in enumerate(p)])
    pn, pd = _pade(L, pade_order)
    Gd = np.polymul(np.polymul([1.0, 0.0], [tau, 1.0]), _poly_pt1s((WM,)))
    Fgd, Fdd = _poly_pt1s(GYRO_LPF), _poly_pt1s(DTERM_LPF)
    # s Fdd Fgd Gd Pd + K Pn [ (kp s + ki) Fdd + kd s^2 ]
    lhs = np.polymul(np.polymul(np.polymul([1.0, 0.0], Fdd), np.polymul(Fgd, Gd)), pd)
    ctl = np.polyadd(np.polymul([kp, ki], Fdd), [kd, 0.0, 0.0])
    rhs = K * np.polymul(pn, ctl)
    char = np.polyadd(sc(lhs), sc(rhs))
    return np.roots(char) * S


def peak_sensitivity(K, tau, L, kp, ki, kd, n_w=4000):
    """Ms = max_w |1/(1+L(jw))| on the exact loop (delay included). Gains
    may be arrays; returns a float for scalars, else an array of Ms."""
    w = np.logspace(0, 4.5, n_w)
    s = 1j * w
    A, Fd = loop_parts(s, K, tau, L)
    kp, ki, kd = (np.asarray(g, float)[..., None] for g in (kp, ki, kd))
    Lo = (kp + ki / s + kd * s * Fd) * A
    ms = np.max(np.abs(1.0 / (1.0 + Lo)), axis=-1)
    return float(ms) if ms.ndim == 0 else ms


def is_stable(K, tau, L, kp, ki, kd):
    return bool(np.all(closed_loop_roots(K, tau, L, kp, ki, kd).real < 0))


def pareto_feedback(K, tau, L, f_rc, ms_levels, amp_dps=100.0,
                    P=np.arange(10, 161, 5), I=np.arange(20, 251, 10),
                    D=np.arange(5, 101, 5), T=0.15, d_in=0.05):
    """For each Ms cap, the BF-integer P/I/D (on the grid) minimizing
    IAE(stick step, no FF) + IAE(input torque step of d_in throttle), both
    over T in setpoint units, subject to Ms <= cap and a stable closed loop.
    The disturbance term is what values I; the grid bounds double as
    actuator/noise limits.
    Returns {cap: dict(bf=(P,I,D), gains, Ms, iae, iae_d, pred_rise_ms, pred_ov)}."""
    PP, II, DD = np.meshgrid(P, I, D, indexing="ij")
    kp, ki, kd = (np.asarray(x) for x in _bf_to_gains(PP, II, DD))
    ms = peak_sensitivity(K, tau, L, kp, ki, kd, n_w=800)
    ok = ms <= max(ms_levels)
    sel = np.nonzero(ok.ravel())[0]
    g = [x.ravel()[sel] for x in (kp, ki, kd)]
    y = simulate_step(K, tau, g, L, f_rc, T=T, amp_dps=amp_dps)[::10]
    yd = simulate_step(K, tau, g, L, f_rc, T=T, amp_dps=amp_dps,
                       d_in=d_in, setpoint=False)[::10]
    iae_d = np.abs(yd).sum(axis=0) * 1e-3
    iae = np.abs(1.0 - y).sum(axis=0) * 1e-3 + iae_d
    out = {}
    for cap in ms_levels:
        cand = np.nonzero(ms.ravel()[sel] <= cap)[0]
        for c in cand[np.argsort(iae[cand])]:          # best first, skip unstable
            gi = tuple(float(x[c]) for x in g)
            if not is_stable(K, tau, L, *gi):
                continue
            i = sel[c]
            yc = y[:, c]
            out[cap] = dict(bf=(int(PP.ravel()[i]), int(II.ravel()[i]), int(DD.ravel()[i])),
                            gains=gi, Ms=float(ms.ravel()[i]), iae=float(iae[c]),
                            iae_d=float(iae_d[c]),
                            pred_rise_ms=float(np.argmax(yc >= 0.9)),
                            pred_ov=float((yc.max() - 1) * 100))
            break
    return out


def _bf_to_gains(P, I, D):
    k = bfx.SU * bfx.RAD2DEG
    return P * k * bfx.SP, I * k * bfx.SI, D * k * bfx.SD


def check(K, tau, L, gains, wn, zeta=0.7, alpha=1.5, dom_ratio=1.5):
    """Dominance + robustness report for a placed design."""
    kp, ki, kd = gains
    r = closed_loop_roots(K, tau, L, kp, ki, kd)
    s1 = wn * (-zeta + 1j * np.sqrt(1 - zeta ** 2))
    placed = [s1, np.conj(s1), -alpha * wn]
    others = [x for x in r if min(abs(x - p) for p in placed) > 0.02 * wn]
    rightmost_other = max(o.real for o in others)
    slowest_placed = max(p.real for p in placed)
    return dict(
        stable=bool(np.all(r.real < 0)),
        dominant=bool(rightmost_other < dom_ratio * slowest_placed),
        rightmost_other=complex(max(others, key=lambda o: o.real)),
        Ms=peak_sensitivity(K, tau, L, kp, ki, kd))


def auto_design(K, tau, L, f_sp=300.0, ms_max=2.0, max_overshoot=0.15,
                zetas=(0.5, 0.6, 0.7, 0.8, 0.9), alphas=(1.0, 1.5, 2.0, 3.0),
                f_grid_hz=np.arange(4.0, 30.01, 0.5), dom_ratio=1.0, amp_dps=100.0):
    """Search the dominant-pole family (wn, zeta, alpha) for the fastest
    predicted step (rise to 90%) subject to: all roots stable, the placed
    roots rightmost (others at <= dom_ratio * their real part), peak
    sensitivity Ms <= ms_max, predicted overshoot <= max_overshoot, and
    gains within BF's u8 range. The step prediction includes iterm_relax
    and the fitted setpoint smoothing."""
    best = None
    for zeta in zetas:
        for alpha in alphas:
            for f in f_grid_hz:
                wn = TWO_PI * f
                with np.errstate(divide="ignore", invalid="ignore"):
                    g = place(K, tau, L, wn, zeta, alpha)
                if not np.all(np.isfinite(g)) or min(g) < 0:
                    continue        # real root on a filter pole, or infeasible
                bf = bfx.pid_to_bf(*g)
                if max(bf) > 255:
                    continue
                c = check(K, tau, L, g, wn, zeta, alpha, dom_ratio)
                if not (c["stable"] and c["dominant"] and c["Ms"] <= ms_max):
                    continue
                y = simulate_step(K, tau, g, L, f_sp, T=0.25, amp_dps=amp_dps)[::10]
                ov = y.max() - 1.0
                if ov > max_overshoot:
                    continue
                rise_ms = float(np.argmax(y >= 0.9))
                if best is None or rise_ms < best["pred_rise_ms"]:
                    best = dict(f_hz=f, zeta=zeta, alpha=alpha, gains=g, bf=bf,
                                pred_rise_ms=rise_ms, pred_overshoot_pct=ov * 100, **c)
    return best


# --------------------------------------------------------------------------
# feedforward
# --------------------------------------------------------------------------

FF_SCALE = 0.013754 * 0.01     # pid_init.c: Kf = FEEDFORWARD_SCALE * F / 100


def ff_gains(F, boost):
    """BF F / ff_boost -> (kf, kb) in throttle per rad/s^2 (per rad/s^3).
    BF: pidSum_F = Kf * (sp' + 0.001 * boost * sp''), sp in deg/s."""
    kf = bfx.SU * FF_SCALE * np.asarray(F, float) * (180.0 / np.pi)
    return kf, kf * 0.001 * np.asarray(boost, float)


def matched_ff(K, tau):
    """Exact inversion of K/(s(tau s+1)): u = (tau r'' + r')/K."""
    F = 1.0 / (K * bfx.SU * FF_SCALE * (180.0 / np.pi))
    return F, tau * 1e3


def fit_ff(K, tau, L, f_rc, runs, amp_dps=100.0, T=0.15,
           scale_grid=np.geomspace(0.5, 2.0, 25),
           Lff_grid=np.arange(0.0, 0.0121, 0.001)):
    """Fit the feedforward path's gain scale and extra delay to flown FF
    steps (filters are known: shared rc pt3 + ff_smooth pt1s).
    runs: list of (gains, F, boost, smooth, trace). Returns dict."""
    SS, LL = np.meshgrid(scale_grid, Lff_grid, indexing="ij")
    n_ms = int(T * 1e3)
    sse = np.zeros(SS.shape)
    for gains, F, boost, smooth, trace in runs:
        kf, kb = ff_gains(F, boost)
        y = simulate_step(K, tau, gains, L, f_rc, T=T, amp_dps=amp_dps, kf=kf, kb=kb,
                          ff_smooth=smooth, ff_scale=SS, L_ff=LL)[::10][:n_ms]
        sse += np.sum((y - np.asarray(trace[:n_ms])[:, None, None]) ** 2, axis=0)
    i, j = np.unravel_index(np.argmin(sse), sse.shape)
    return dict(ff_scale=float(scale_grid[i]), L_ff=float(Lff_grid[j]),
                rms=float(np.sqrt(sse[i, j] / (n_ms * len(runs)))))


def design_ff(K, tau, L, f_rc, gains, max_overshoot=0.10, amp_dps=100.0,
              F_grid=np.arange(0, 256, 5), boost_grid=np.arange(0, 61, 5),
              smooth_grid=(0, 25, 65), ff_scale=1.0, L_ff=0.0):
    """Fastest predicted step (rise to 90%, settle as tiebreak) over BF
    (F, ff_boost, ff_smooth) with overshoot <= max_overshoot, for fixed
    feedback gains. FF acts only on the setpoint path, so the loop's roots
    and Ms are unchanged. Returns None if nothing meets the overshoot cap."""
    FF, BB, SM = np.meshgrid(F_grid, boost_grid, np.asarray(smooth_grid), indexing="ij")
    kf, kb = ff_gains(FF, BB)
    y = simulate_step(K, tau, gains, L, f_rc, T=0.2, amp_dps=amp_dps,
                      kf=kf, kb=kb, ff_smooth=SM, ff_scale=ff_scale, L_ff=L_ff)[::10]
    ov = y.max(axis=0) - 1.0
    rise = np.where((y >= 0.9).any(axis=0), np.argmax(y >= 0.9, axis=0), 999)
    out = np.abs(y - 1.0) > 0.05            # settle: last ms outside +/-5%
    settle = np.where(out.any(axis=0), y.shape[0] - np.argmax(out[::-1], axis=0), 0)
    score = np.where(ov <= max_overshoot, rise + 0.01 * settle, np.inf)
    if not np.isfinite(score).any():
        return None
    i = np.unravel_index(np.argmin(score), score.shape)
    return dict(F=int(FF[i]), boost=int(BB[i]), smooth=int(SM[i]),
                pred_rise_ms=float(rise[i]), pred_overshoot_pct=float(ov[i] * 100),
                pred_settle_ms=float(settle[i]))


# --------------------------------------------------------------------------
# time domain (for fitting L against flown steps)
# --------------------------------------------------------------------------

PT3_STAGE = 1.0 / np.sqrt(2 ** (1 / 3) - 1)   # BF pt3FilterGain: per-stage cutoff / f_cut


def ff_smooth_hz(smooth):
    """BF feedforward_smooth_factor -> cutoff of its two pt1s (pid_init.c:
    tau = (1/250 s) * k / (1 - k), k = smooth / 100)."""
    k = np.asarray(smooth, float) * 0.01
    tau = 0.004 * k / np.maximum(1 - k, 1e-6)
    return np.where(k > 0, 1.0 / (TWO_PI * np.maximum(tau, 1e-9)), np.inf)


def simulate_step(K, tau, gains, L, f_rc, ramp_s=0.01, T=0.1, dt=1e-4,
                  amp_dps=100.0, relax_hz=15.0, relax_dps=40.0, kf=0.0, kb=0.0,
                  ff_smooth=0.0, ff_scale=1.0, L_ff=0.0, d_in=0.0, setpoint=True):
    """Closed-loop response to a unit ramped stick step (setpoint units).

    d_in adds a constant input disturbance of d_in throttle units from t=0
    (a torque step, e.g. motor imbalance); setpoint=False drops the stick
    step, giving the pure disturbance response, still in setpoint units.

    Setpoint path (BF rc.c): ramp -> pt3(f_rc) -> r (rc smoothing; f_rc is
    0.375 x the rx rate in auto mode).
    Feedforward path: setpointSpeed = d(ramp)/dt -> pt1(ff_smooth);
    boost term = d(that)/dt -> pt1(ff_smooth); ff = kf*speed + kb*accel
    (see ff_gains) -> the same pt3(f_rc); times ff_scale, delayed by L_ff
    (BF's ff_averaging over rx packets, fit from FF flights).
    Loop: PID with D on measurement through BF's gyro/dterm lowpasses,
    pure delay L, SimITL motor lowpass, plant K/(s(tau s+1)).
    Nonlinear only in BF's default iterm_relax (RP, setpoint type): the I
    input is scaled by max(0, 1 - |r - pt1(r, 15 Hz)| / 40 dps), which needs
    the real step size amp_dps; relax_dps=None disables it.

    L, f_rc, kf, kb, ff_smooth, ff_scale broadcast together so a whole
    parameter grid runs at once (the gains too). Returns y, shape
    (n_steps, *grid_shape)."""
    arrs = [np.asarray(v, float) for v in (*gains, L, f_rc, kf, kb, ff_smooth, ff_scale, L_ff)]
    shape = np.broadcast(*arrs).shape
    kp, ki, kd, L, f_rc, kf, kb, ff_smooth, ff_scale, L_ff = (
        np.broadcast_to(v, shape) for v in arrs)
    n = int(round(T / dt))
    nd = np.maximum(1, np.round(L / dt).astype(int))
    nff = np.round(L_ff / dt).astype(int)
    ff_hist = np.zeros((n + 1,) + shape)

    def k(w):
        return 1 - np.exp(-dt * w)
    krc = k(TWO_PI * PT3_STAGE * f_rc)
    ksm = k(TWO_PI * ff_smooth_hz(ff_smooth))
    km, kg1, kg2 = k(WM), k(GYRO_LPF[0]), k(GYRO_LPF[1])
    krel = k(TWO_PI * relax_hz)
    kd1, kd2 = k(DTERM_LPF[0]), k(DTERM_LPF[1])
    z = lambda: np.zeros(shape)
    s1 = s2 = r = m = x = y = g1 = g2 = d1 = d2 = integ = r_lp = d_prev = z()
    spd = acc = spd_prev = f1 = f2 = f3 = z()
    u_hist = np.zeros((n + 1,) + shape)
    out = np.empty((n,) + shape)
    idx = tuple(np.indices(shape)) if shape else ()
    d_norm = d_in / (amp_dps * np.pi / 180.0)   # y is in units of amp_dps
    for i in range(n):
        t = i * dt
        raw = min(1.0, t / ramp_s) if setpoint else 0.0
        raw_speed = (1.0 / ramp_s) if (t < ramp_s and setpoint) else 0.0
        s1 = s1 + krc * (raw - s1)
        s2 = s2 + krc * (s1 - s2)
        r = r + krc * (s2 - r)
        spd = spd + ksm * (raw_speed - spd)
        acc = acc + ksm * ((spd - spd_prev) / dt - acc)
        spd_prev = spd
        ff_hist[i] = ff_scale * (kf * spd + kb * acc)
        jf = i - nff
        ffr = np.where(jf >= 0, ff_hist[(np.maximum(jf, 0),) + idx], 0.0)
        f1 = f1 + krc * (ffr - f1)
        f2 = f2 + krc * (f1 - f2)
        f3 = f3 + krc * (f2 - f3)
        g1 = g1 + kg1 * (y - g1)
        g2 = g2 + kg2 * (g1 - g2)
        d1 = d1 + kd1 * (g2 - d1)
        d2 = d2 + kd2 * (d1 - d2)
        e = r - g2
        r_lp = r_lp + krel * (r - r_lp)
        relax = (1.0 if relax_dps is None else
                 np.maximum(0.0, 1.0 - np.abs(r - r_lp) * amp_dps / relax_dps))
        integ = integ + e * relax * dt
        u = kp * e + ki * integ - kd * (d2 - d_prev) / dt + f3
        d_prev = d2
        u_hist[i] = u
        j = i - nd
        ud = np.where(j >= 0, u_hist[(np.maximum(j, 0),) + idx], 0.0)
        m = m + km * (ud + d_norm - m)
        x = x + dt / tau * (m - x)
        y = y + K * x * dt
        out[i] = y
    return out


def fit_delay(K, tau, runs, T=0.1, L_grid=np.arange(0.0, 0.01201, 0.0005),
              fsp_grid=np.geomspace(10, 300, 12), kscale_grid=np.geomspace(0.6, 2.5, 15),
              amp_dps=100.0):
    """Grid-fit (L, f_sp = rc-smoothing pt3 cutoff, K scale) to flown steps.

    runs: list of (gains, trace), trace = roll rate / amp sampled every 1 ms
    from step onset. K scale absorbs plant-gain error in the linearization
    (battery voltage, BF vbat sag compensation, mixer scaling); L lumps the
    unmodeled delay. Gains spanning low to high bandwidth are needed to
    separate the two: low-gain runs constrain K, high-gain ringing fixes L.
    Returns dict(L, f_sp, kscale, rms).
    """
    LL, FF = np.meshgrid(L_grid, fsp_grid, indexing="ij")   # FF: rc pt3 cutoff
    n_ms = int(T * 1e3)
    best = (np.inf, None)
    for ks in kscale_grid:
        sse = np.zeros(LL.shape)
        for gains, trace in runs:
            y = simulate_step(K * ks, tau, gains, LL, FF, T=T, amp_dps=amp_dps)
            y_ms = y[::10][:n_ms]
            meas = np.asarray(trace[:n_ms])[:, None, None]
            sse += np.sum((y_ms - meas) ** 2, axis=0)
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        if sse[i, j] < best[0]:
            best = (sse[i, j], (L_grid[i], fsp_grid[j], ks))
    sse, (L, f_sp, ks) = best
    return dict(L=float(L), f_sp=float(f_sp), kscale=float(ks),
                rms=float(np.sqrt(sse / (n_ms * len(runs)))))
