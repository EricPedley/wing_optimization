"""Betaflight's fixed-wing speed estimate (TPA speed, basic model), as in
flight/pid.c calcWingTpaArgument and pid_init.c tpaSpeedBasicInit
(betaflight e5ffa24): no airspeed sensor or GPS -- a 1D integration of

    dv/dt = t^2 TWR g - k v^2 + g sin(pitch)        (v >= 0)

t the RMS motor output times the battery's voltage / max-voltage factor,
pitch Betaflight's (positive nose down, so a dive speeds it up),
TWR = 1 / gravity^2, k = 1 / ((2 / ln 3)^2 TWR g delay^2).  Its magnitude is
all it gives: the direction of the airflow is not known.

    PYTHONPATH=. JAX_PLATFORMS=cpu uv run python -m sim.flat_indi.bf_speed   # accuracy on the planned lap
"""

import numpy as np

G = 9.80665
# the flown profile (sim/fc/pod_abs_fc_diff.txt): basic model
FLOWN = dict(delay=630, gravity=70, max_voltage=390)


class BFSpeed:
    def __init__(self, delay=FLOWN["delay"], gravity=FLOWN["gravity"], max_voltage=FLOWN["max_voltage"], v0=0.0):
        gf, d = gravity / 100.0, delay / 1000.0
        self.twr = 1.0 / (gf * gf)
        mdr = (2.0 / np.log(3.0)) ** 2 * self.twr * G * d * d
        self.k = 1.0 / mdr
        self.v_max = np.sqrt(mdr * self.twr * G + G)
        self.max_voltage = max_voltage / 100.0
        self.v = v0

    def throttle(self, motors, vbat):
        rms = float(np.sqrt(np.mean(np.square(motors))))
        f = np.clip(vbat / self.max_voltage, 0.0, 1.0) if self.max_voltage > 0 else 1.0
        return rms * f

    def accel(self, t, pitch):
        return t * t * self.twr * G - self.k * self.v * self.v + G * np.sin(pitch)

    def step(self, dt, motors, pitch_bf, vbat):
        """motors: outputs 0..1; pitch_bf: rad, positive nose down; vbat: V."""
        self.v = max(0.0, self.v + self.accel(self.throttle(motors, vbat), pitch_bf) * dt)
        return self.v

    def steady(self, motors, pitch_bf, vbat):
        """Its equilibrium at a throttle and pitch."""
        t = self.throttle(motors, vbat)
        return float(np.sqrt(max(0.0, (t * t * self.twr * G + G * np.sin(pitch_bf)) / self.k)))


def pitch_bf(R):
    """Betaflight's pitch (rad, positive nose down) of a body -> world (y up) rotation."""
    return -float(np.arcsin(np.clip(R[1, 0], -1.0, 1.0)))


def main():
    from sim.flat_indi import plan as PL
    from sim.flat_indi.controller import FlatINDI, qrot_np
    from sim.flat_indi.oblong import fly, with_heading
    from sim.flat_indi.phi_model import fit_flight
    from sim.mpc import fig8 as F
    from sim.mpc import linearize as L
    from sim.mpc.plant import IF, IQ, IR, IV, Plant

    P = Plant(F.WING)
    xs0, us, _, _ = L.hover_trim(P)
    model = fit_flight(P)
    traj = PL.make_traj()
    xs = with_heading(xs0, traj.psi(0.0))
    traj.fit_time(PL.make_feasible(FlatINDI(P, xs, us, traj, model=model, heading="ref"), PL.thrust_max_table(P)))
    xs = with_heading(xs0, traj.psi(0.0))
    c = FlatINDI(P, xs, us, traj, model=model, heading="ref", f_lpf=40.0, servo_lead=0.5,
                 k_att_fast=(150.0,) * 3, k_rate_fast=(25.0,) * 3)
    r = fly(P, xs, c, traj, traj.period + 1.0)
    X, U, T = r["X"], r["U"], r["T"]
    est = BFSpeed()
    dt = T[1] - T[0]
    v_true, v_est = [], []
    for x, u in zip(X, U):
        R = qrot_np(x[IQ])
        vbat = float(P.vbat(x[IF], x[IR]))
        v_est.append(est.step(dt, x[IF], pitch_bf(R), vbat))
        v_true.append(float(np.linalg.norm(x[IV])))
    v_true, v_est = np.array(v_true), np.array(v_est)
    print(f"planned lap ({T[-1]:.1f} s), flown by FlatINDI: true airspeed vs Betaflight's speed estimate")
    for t0 in np.arange(0.0, T[-1], 1.0):
        k = int(t0 / dt)
        print(f"  t {T[k]:5.1f} s  true {v_true[k]:5.1f}  estimate {v_est[k]:5.1f} m/s  "
              f"({100 * (v_est[k] / v_true[k] - 1) if v_true[k] > 1 else 0:+4.0f}%)")
    fast = v_true > 6
    rel = v_est[fast] / v_true[fast] - 1
    print(f"  above 6 m/s: error mean {100 * rel.mean():+.0f}%, rms {100 * np.sqrt(np.mean(rel ** 2)):.0f}%, "
          f"range {100 * rel.min():+.0f}..{100 * rel.max():+.0f}%")


if __name__ == "__main__":
    main()
