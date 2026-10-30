"""The wing's powertrain -- motor, propeller, avionics -- as fitted to its own
flight logs, and the electrical power a cruise condition costs.

Where the numbers come from:

  Motor.  A 1002 21000 kV (9N12P: 6 pole pairs) through the AIO board's ESC.
  Fitted to 67 steady 1-second windows of three blackbox logs
  (/tmp/bbl_wing/wing_gliderport_flights.0[234].csv: duty from the DSHOT
  motor output, rpm from eRPM x 100 / 6, battery voltage and current):
  battery current = sum(duty_i (duty_i V - rpm_i/kV) / R) + avionics, to
  0.03 A rms.  R is the effective resistance of winding, ESC and wiring --
  4.5x the winding's datasheet value, which is why the datasheet undershot.
  I0 comes from the motor's own static thrust table (Gemfan props at 3.7 V),
  fitted jointly with a bench R; it is the least certain of the three.

  Propeller.  Gemfan 2009-3 (51.3 mm, 22.9 mm pitch, 3 blades; catalogue
  multirotor/data/prop_datasheets.csv) from multirotor/prop_aero_model's
  blade-element model with the handoff's measured zero-lift offset
  (multirotor/PROP_FACTOR_GRAPH_HANDOFF.md section 1: 5.4 deg), a 2 pi lift
  slope, 12% chord and Cd0 0.02, fitted as C_T(J) and C_P(J) quadratics on
  J in [0, zero-thrust J].  PROVISIONAL: no bench data exists for this
  motor/prop pair, and at cruise the prop runs near its pitch speed, where
  the curve is most sensitive to the effective pitch.  A static
  thrust/rpm/current run (nose-down on a scale, blackbox logging) pins it.

  Parasitic drag.  Everything that is not wing: booms (11 mm dia) and motor
  bells (12 mm) frontal area x Cd ~1.  PLACEHOLDER until that same run plus
  a cruise log calibrate it: the logs put the real airframe drag at roughly
  1.7-3.3x the wing model's at 10 m/s, and this accounts for ~1.3x.
"""

import numpy as np

RHO = 1.225

MOTOR_KV = 22550.0          # rpm/V
MOTOR_R = 0.313             # ohm, winding + ESC + wiring, effective
MOTOR_I0 = 0.94             # A, no-load
AVIONICS_CURRENT = 0.47     # A at the battery: FC, receiver, servos
TORQUE_CONSTANT = 8.3       # N m per A x kV, as TailsitterPhysics uses
BATTERY_VOLTAGE = 4.0       # V, a cruise-representative 1S voltage

PROP_DIAMETER = 0.0513      # m, Gemfan 2009-3
PROP_CT = (0.24378, -0.25088, -0.16881)    # C_T = c0 + c1 J + c2 J^2
PROP_CP = (0.10823, 0.00446, -0.21227)     # C_P likewise (Q = C_P rho n^2 D^5 / 2 pi)
PROP_ZERO_THRUST_J = 0.67

PARASITE_CDA = 2 * (0.25 * np.pi * 0.011 ** 2 * 1.0 + 0.25 * np.pi * 0.012 ** 2 * 0.8)


def sim_config():
    """The sim JSON blocks (as_built.json) for this powertrain."""
    return {
        "motor": {"kv": MOTOR_KV, "r": MOTOR_R, "i0": MOTOR_I0,
                  "rth": 35.0, "cth": 2.5, "maxT": 180.0},
        "prop_coeffs": {"ct": dict(zip("xyz", PROP_CT)), "cp": dict(zip("xyz", PROP_CP))},
        "avionicsCurrent": AVIONICS_CURRENT,
        "parasiteCdA": PARASITE_CDA,
    }


def thrust_torque(rpm, v, xp=np):
    """Per prop: thrust (N) and shaft torque (N m) at rpm and axial inflow v."""
    D = PROP_DIAMETER
    n, vd = rpm / 60.0, v / D
    T = RHO * D ** 4 * (PROP_CT[0] * n * n + PROP_CT[1] * n * vd + PROP_CT[2] * vd * vd)
    Q = RHO * D ** 5 / (2 * np.pi) * (PROP_CP[0] * n * n + PROP_CP[1] * n * vd + PROP_CP[2] * vd * vd)
    return T, Q


def rpm_for_thrust(thrust, v, xp=np):
    """The rpm at which one prop makes ``thrust`` at inflow v: the positive
    root of the thrust quadratic in n."""
    D = PROP_DIAMETER
    a = RHO * D ** 4 * PROP_CT[0]
    b = RHO * D ** 3 * PROP_CT[1] * v
    c = RHO * D ** 2 * PROP_CT[2] * v * v - thrust
    n = (-b + xp.sqrt(xp.maximum(b * b - 4 * a * c, 0.0))) / (2 * a)
    return 60.0 * n


def electrical_power(drag, v, xp=np):
    """Battery power, W, to fly at airspeed v against ``drag`` (N): two
    props sharing it, each motor's winding current from its shaft torque
    plus I0, the voltage that current and the back-EMF need, and the
    avionics on top.  The ESC is an ideal buck converter, so battery power
    is motor voltage x motor current."""
    rpm = rpm_for_thrust(0.5 * drag, v, xp)
    _, Q = thrust_torque(rpm, v, xp)
    I = Q * MOTOR_KV / TORQUE_CONSTANT + MOTOR_I0
    Vm = I * MOTOR_R + rpm / MOTOR_KV
    return 2.0 * Vm * I + BATTERY_VOLTAGE * AVIONICS_CURRENT
