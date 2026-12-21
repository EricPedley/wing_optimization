"""The flown firmware's INDI rate law (flight/indi.c, INDI_G_MODEL) on one axis against a one-axis
plant, to map where it limit-cycles: the plant's true effectiveness against the firmware's G,
the plant's rate damping, the servo's lag and delay.

Plant (pitch, firmware units): qdot = Gt * d + Mq * q, deg/s^2 per PID-sum unit and per (deg/s);
d = the servo's response to the command (pure delay, first-order lag, the +-45 deg travel as a
clamp on the PID-sum it can realise).  Firmware, at the PID rate (3.2 kHz): alpha = H(dq/dt) and
the command's H with a 2nd-order 40 Hz low-pass H (indi_f_alpha 400), the actuator model (no
delay, 60 ms lag), the damping the filtered increment hasn't seen U * D * (q - H q), nu = K (r - q),
u = actX + (nu - alpha - aero) / G, clamped to the PID-sum limit.

    uv run python -m sim.sysid.indi_axis
"""
import numpy as np
from scipy.signal import butter

FS = 3200.0
K = 60.0                 # indi_k 600 x 0.1
F_ALPHA = 40.0           # indi_f_alpha 400 x 0.1
TAU_MODEL = 0.060        # indi_tau_ms
D_PITCH = -1.21268491    # indiModelDamping[pitch][pitch]
D_ROLL = -0.796286584    # indiModelDamping[roll][roll]
PIDSUM_LIMIT = 1000.0
DEG_PER_PIDSUM = 0.7 * 0.09      # PID_SERVO_MIXER_SCALING x deg per us
SERVO_MAX = 45.0 / DEG_PER_PIDSUM


class LP2:
    """2nd-order Butterworth low-pass, direct form II transposed."""

    def __init__(self, fc, fs=FS):
        self.b, self.a = butter(2, fc, fs=fs)
        self.z = np.zeros(2)

    def __call__(self, x):
        b, a, z = self.b, self.a, self.z
        y = b[0] * x + z[0]
        z[0] = b[1] * x - a[1] * y + z[1]
        z[1] = b[2] * x - a[2] * y
        return y


def run(Gt, Gfw, Mq=0.0, U=12.0, tau_s=0.020, delay_s=0.015, dur=6.0, kick=50.0, aero=True,
        tau_m=TAU_MODEL, delay_m=0.0, k=K, damping=D_PITCH, Ma=0.0, Za=8.5):
    """Returns time, pitch rate (deg/s), command (PID-sum).  tau_m, delay_m: the firmware's
    actuator model (indi_tau_ms, indi_delay_ms); k: indi_k / 10; damping: the firmware's
    indiModelDamping on this axis (D_ROLL for roll).  Ma (1/s^2): the moment per degree of
    alpha (pitch stiffness; 0 = the one-state plant); Za (1/s): alpha's lift decay,
    alpha_dot = q - Za alpha."""
    dt = 1 / FS
    n = int(dur * FS)
    nd = max(int(round(delay_s * FS)), 0)
    buf = [0.0] * (nd + 1)
    bi = 0
    a_s = 1 - np.exp(-dt / tau_s)
    a_m = 1 - np.exp(-dt / tau_m)
    ndm = max(int(round(delay_m * FS)), 0)
    bufm = [0.0] * (ndm + 1)
    bm = 0
    Ha, Hu, Hq = LP2(F_ALPHA), LP2(F_ALPHA), LP2(F_ALPHA)
    q, d, actX, qprev, al_ = kick, 0.0, 0.0, kick, 0.0
    Q = np.zeros(n); Ucmd = np.zeros(n)
    for i in range(n):
        al = Ha((q - qprev) * FS)
        qprev = q
        qF = Hq(q)
        aero_t = U * damping * (q - qF) if aero else 0.0
        nu = k * (0.0 - q)
        u = min(max(actX + (nu - al - aero_t) / Gfw, -PIDSUM_LIMIT), PIDSUM_LIMIT)
        bufm[bm] = Hu(u)
        bm = (bm + 1) % (ndm + 1)
        actX += a_m * (bufm[bm] - actX)
        # servo: delay, lag, travel
        buf[bi] = u
        bi = (bi + 1) % (nd + 1)
        d += a_s * (min(max(buf[bi], -SERVO_MAX), SERVO_MAX) - d)
        q, al_ = q + (Gt * d + Mq * q + Ma * al_) * dt, al_ + (q - Za * al_) * dt
        Q[i], Ucmd[i] = q, u
    return np.arange(n) * dt, Q, Ucmd


def cycle(Q, U, fs=FS, t0=3.0):
    k = int(t0 * fs)
    q = Q[k:]
    if not np.all(np.isfinite(q)) or np.abs(q).max() > 3000:
        return np.inf, np.nan, np.nan
    amp = 0.5 * np.ptp(q)
    f = np.fft.rfftfreq(len(q), 1 / fs)
    s = np.abs(np.fft.rfft(q - q.mean()))
    el = 0.5 * np.ptp(U[k:]) * DEG_PER_PIDSUM
    return amp, f[np.argmax(s[1:]) + 1], el


if __name__ == "__main__":
    print("pitch: rate amplitude (deg/s), frequency, elevon amplitude (deg) after 3 s, from a 50 deg/s kick")
    print("Gt and Gfw in deg/s^2 per PID-sum; flight: Gt ~5 (4-6), Gfw 8-27, Mq +3..+7 /s")
    for Gfw in (8.0, 15.0, 27.0):
        for Gt in (4.0, 6.0, 9.0, 27.0):
            for Mq in (0.0, 6.0):
                for tau_s, dl in ((0.020, 0.015), (0.060, 0.0)):
                    t, Q, Uc = run(Gt, Gfw, Mq=Mq, tau_s=tau_s, delay_s=dl, dur=5.0)
                    a, f, el = cycle(Q, Uc)
                    tag = "diverges" if not np.isfinite(a) else (f"{a:6.1f} deg/s at {f:4.2f} Hz, elevon {el:5.1f}" if a > 1 else "damped")
                    print(f"Gfw {Gfw:4.0f} Gt {Gt:4.0f} Gt/Gfw {Gt/Gfw:4.2f} Mq {Mq:+4.1f} servo {tau_s*1e3:.0f}+{dl*1e3:.0f} ms: {tag}")
