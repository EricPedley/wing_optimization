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

# Everything below is module state, read when a function is called, so a
# design study can swap the whole powertrain with use() before it traces
# anything.  The defaults are the built wing's.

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

# The FPV cruiser's powertrain (airfoil/fpv_cruiser.py): HGLRC Specter
# 1202.5 11000 kV on HQProp 65 mm 2-blade ("HQ T65R"), 1S.
#
#   Calibrated to HGLRC's bench table for exactly this pair at 3.7 V:
#   100% throttle 5.9 A, 118 g; 50% 1.7 A, 44 g.  The prop keeps the shape in
#   J of the blade-element fit used for the Gemfan above (65 mm, 25.4 mm
#   pitch, 5.4 deg zero-lift offset, 2 pi, 12% chord, Cd0 0.02; zero thrust
#   at J 0.613), with its static C_T and C_P scaled by 1.387 and 1.369, and
#   the motor's effective R (winding, ESC, leads) 0.188 ohm -- the least-squares
#   fit of those three to the four numbers, within 5%, with I0 the T-Motor
#   M1103-11000's 0.52 A (no Specter figure published), TORQUE_CONSTANT the
#   sim's 8.3, and the bench ESC's throttle exponent 0.789
#   (multirotor.prop_factor_graph) for the 50% row.  The table is the maker's
#   and on the optimistic side (5.4 g/W at full throttle), and the shape in J
#   -- what cruise and top speed run on -- is the fit's alone: a static run
#   cannot see it.  A car-roof or wind-tunnel thrust run at 10-20 m/s pins it.
#   Avionics.  The built wing's 0.47 A plus a VTX at 25 mW (0.30 A), its
#   camera (0.12 A) and an M10 GPS (0.08 A), all at the cell through the BEC.
#   Drag.  1202.5 bells are 15.5 mm; the camera's face, faired into the nose
#   (14 mm square, Cd 0.3), and the VTX whip (1.5 x 40 mm, Cd 1.2).
POWERTRAINS = {
    "built": dict(
        MOTOR_KV=MOTOR_KV, MOTOR_R=MOTOR_R, MOTOR_I0=MOTOR_I0,
        AVIONICS_CURRENT=AVIONICS_CURRENT, PROP_DIAMETER=PROP_DIAMETER,
        PROP_CT=PROP_CT, PROP_CP=PROP_CP, PROP_ZERO_THRUST_J=PROP_ZERO_THRUST_J,
        PARASITE_CDA=PARASITE_CDA),
    "ex1202_hq65": dict(
        MOTOR_KV=11000.0, MOTOR_R=0.188, MOTOR_I0=0.52,
        AVIONICS_CURRENT=0.47 + 0.30 + 0.12 + 0.08,
        PROP_DIAMETER=0.065,
        PROP_CT=tuple(1.387 * c for c in (0.16861, -0.18342, -0.14950)),
        PROP_CP=tuple(1.369 * c for c in (0.06316, 0.02080, -0.17309)),
        PROP_ZERO_THRUST_J=0.613,
        PARASITE_CDA=(2 * (0.25 * np.pi * 0.011 ** 2 * 1.0 + 0.25 * np.pi * 0.0155 ** 2 * 0.8)
                      + 0.014 ** 2 * 0.3 + 0.0015 * 0.040 * 1.2)),
}


# Throttle ceiling: Betaflight's motor_output_limit, as a fraction of the
# cell voltage the ESC can put on the motor.  Set by duty_cap to keep a motor
# inside its ESC channel's current rating.
DUTY_MAX = 1.0

# The HQ 65 mm bench fit's correction on the blade-element prop, applied to
# every prop built by propeller(): an assumption for any but that one.
PROP_CT_SCALE = 1.387
PROP_CP_SCALE = 1.369


def use(name):
    """Make ``name`` (a POWERTRAINS key) the powertrain every function here,
    and every model reading this module, uses."""
    globals().update(POWERTRAINS[name])
    globals()["DUTY_MAX"] = 1.0


def propeller(diameter, pitch, blades, ct_scale=PROP_CT_SCALE, cp_scale=PROP_CP_SCALE):
    """PROP_* entries for any prop, from the same blade-element fit as the
    Gemfan and the HQ 65 mm (5.4 deg zero-lift offset, 2 pi, 12% chord, Cd0
    0.02, C_T(J) and C_P(J) quadratics up to zero thrust), with the HQ 65 mm
    bench's static correction."""
    from multirotor import prop_aero_model as pam
    peff = pitch + np.radians(5.4) * 0.75 * np.pi * diameter
    rpm = 30000.0
    n = rpm / 60.0
    tq = lambda J: [float(v) for v in pam.bemt_thrust_torque(
        rpm, J * n * diameter, diameter, peff, blades, 0.12, 2 * np.pi, 0.02, 1.0)]
    Js = np.linspace(0.0, 2.0, 2001)
    T = np.array([tq(J)[0] for J in Js])
    j0 = float(Js[np.argmax(T <= 1e-9)])
    Js = np.linspace(0.0, j0, 60)
    TQ = np.array([tq(J) for J in Js])
    ct = TQ[:, 0] / (RHO * n ** 2 * diameter ** 4)
    cp = TQ[:, 1] * 2 * np.pi / (RHO * n ** 2 * diameter ** 5)
    return dict(PROP_DIAMETER=diameter,
                PROP_CT=tuple(ct_scale * c for c in np.polyfit(Js, ct, 2)[::-1]),
                PROP_CP=tuple(cp_scale * c for c in np.polyfit(Js, cp, 2)[::-1]),
                PROP_ZERO_THRUST_J=j0)


def specter_1202(kv):
    """MOTOR_* entries for the Specter 1202.5 wound for ``kv``: the 11000 kV
    bench fit's R scaled as 1/kV^2 (same copper, turns ~ 1/kV) and I0 as kV
    (iron loss with the no-load speed)."""
    return dict(MOTOR_KV=kv, MOTOR_R=0.188 * (11000.0 / kv) ** 2,
                MOTOR_I0=0.52 * kv / 11000.0)


def motor_current(rpm, vm):
    """Motor (phase-side) current, A, at rpm and motor voltage vm."""
    return (vm - rpm / MOTOR_KV) / MOTOR_R


def duty_cap(i_max, vbat):
    """The DUTY_MAX that holds a motor's static full-throttle current to
    i_max on a vbat cell -- where its current is highest: the prop unloads
    with airspeed."""
    def static_current(d):
        global DUTY_MAX
        saved, DUTY_MAX = DUTY_MAX, d
        try:
            return float(motor_current(full_throttle_rpm(0.0, vbat), d * vbat))
        finally:
            DUTY_MAX = saved
    if static_current(1.0) <= i_max:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if static_current(mid) < i_max else (lo, mid)
    return lo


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


def full_throttle_rpm(v, vbat, xp=np, iterations=30):
    """Per prop: the rpm at full throttle (DUTY_MAX), airspeed v and battery
    voltage vbat, where motor torque (back-EMF and R) meets the prop's.
    Bisection, so it is safe to trace and batch."""
    vm = vbat * DUTY_MAX
    lo = xp.zeros_like(xp.asarray(v, dtype=float) + vm)
    hi = lo + vm * MOTOR_KV

    def excess(rpm):
        _, Q = thrust_torque(rpm, v, xp)
        I = (vm - rpm / MOTOR_KV) / MOTOR_R
        return (I - MOTOR_I0) * TORQUE_CONSTANT / MOTOR_KV - Q

    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        up = excess(mid) > 0.0
        lo, hi = xp.where(up, mid, lo), xp.where(up, hi, mid)
    return 0.5 * (lo + hi)


def full_throttle_thrust(v, vbat, xp=np):
    """Per prop thrust, N, at full throttle (see full_throttle_rpm)."""
    return thrust_torque(full_throttle_rpm(v, vbat, xp), v, xp)[0]
