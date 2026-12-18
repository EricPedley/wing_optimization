# Flight-data system identification (pod_abs_trim, 2026-12-16 flight 3)

The goal: a plant model of the flown airframe, from its design (CAD, `wing_jax`, CFD) and the flight
log, that has the same rate-control problems as the flight. Flight 3 of
`BTFL_BLACKBOX_LOG_20261216_170709_BETAFPVG473_WING.BBL` was flown in acro the whole way, with INDI
on from 35.9 to 110.1 s and the PID controller after that. During INDI the pitch rate oscillates
at about 2.4 Hz, ±30-60 deg/s.

## Result

**The 2.4 Hz oscillation is an INDI limit cycle.** Two things drive it:

1. The firmware's pitch effectiveness (`INDI_G_MODEL`) is 2-5× the airframe's in forward flight.
2. The airframe's in-band pitch rate term is destabilising.

The mismatch is worst at high throttle. There the modelled G grows with Betaflight's TPA airspeed
estimate and the prop thrust, while the real effectiveness barely changes. That throttle
dependence is why the cycle comes and goes.

| | flight | design model / firmware |
|---|---|---|
| pitch control power, 1-8 Hz (rad/s² per deg symmetric elevon) | -1.2 (low rpm) .. -1.6 (high rpm) | wing_jax -3.5 .. -5.8 (ratio 0.28-0.33 at every rpm) |
| the same in firmware units (deg/s² per PID-sum) | 4.2 .. 5.9 | firmware G (reconstructed): 8 (low throttle) .. 27 (high) |
| roll control power ratio, flight / wing_jax | 1.6-2.0 | the firmware's own hover calibration: 1.9 |
| pitch rate term, 1-8 Hz (rad/s² per rad/s) | +3 .. +7 (destabilising) | wing_jax -6 .. -10; firmware damping compensation assumes ≈ -15 |
| servo | 20-25 ms lag + 15-18 ms delay | SITL 60 ms lag; INDI's actuator model 60 ms, no delay |
| pitch rate / elevon in the limit cycle, 2-3 Hz | \|H\| 5.0 (deg/s)/deg, phase +36° | an integrator (+90°) behind ≈50° of lag |
| elevon in the cycle | ±8-32° symmetric, up to the ±45° travel | |
| cycle vs condition (INDI, 1 s blocks) | stronger with throttle (r 0.63), rpm (0.56), speed (0.42); strongest with the sticks centred | |

How robust these numbers are:
- **Pitch control power.** Three methods agree: ordinary least squares, instrumental variables
  using the pilot's setpoints, and the limit cycle's frequency response. The value doesn't depend
  on amplitude, so it isn't free play.
- **Rate terms.** The rate terms (damping) are less certain than the control powers. With the
  servo delay misjudged, the self-test returned 1.4× the true pitch damping. The sign holds in
  every rpm bin.

**Reproduction.** `indi_axis.py` runs the firmware's INDI law exactly as `flight/indi.c` does: 3.2 kHz,
synchronised 40 Hz filters, the 60 ms actuator model, the damping compensation and the PID-sum
clamp. It drives a one-axis pitch plant that has the flight's numbers.
- **High throttle** (firmware G 27, true G 4-6, rate term +5..+7 /s, the real servo): a 7-27 deg/s
  cycle at 2.0-2.7 Hz.
- **Low throttle** (firmware G 8-10): damped.

That matches the flight. The cycle region is narrow and borders divergence, which fits a
flight that sat on the edge.

What does *not* produce it:
- The servo timing alone.
- The G mismatch alone, without the positive rate term.

## Fix candidates (one-axis model only: not checked in the full SITL or in flight)

| change | high throttle | low throttle |
|---|---|---|
| as flown | cycle 2.0-2.7 Hz | damped |
| pitch G ≈ 8-10 fixed, keep the 60 ms actuator model | damped across Gt 4-7, rate term +3..+9 | damped |
| pitch G × 0.3 (CAL_PITCH 0.85 → 0.25) | damped | 9-10 Hz over-gain |
| actuator model 20 ms + 15 ms delay (matching the servo) | much worse | much worse |
| `indi_k` 600 → 300 | worse | |

Roll is different. MODEL mode works for roll, and a fixed roll G of 8-10 over-gains at high
throttle. So the candidate fix is to cap pitch G at about 8 in `indiModelG` (the config already
carries `indi_g_fast_pitch = 800`) and leave roll alone. SCHEDULED mode can't do this, because
below 16.8 m/s TPA speed it stays at the hover value for both axes.

## Plant model

`wings/pod_abs_trim_flight1216.json`: the design config with:
- **Servo:** the flight's timing.
- **Lift and Cm_α:** CFD's.
- **Elevon moment scales:** the flight's (pitch 0.3, roll 1.8).
- **Pitch rate term:** the flight's (dCm_q +0.6).
- **Right servo centre:** the FC's 1550 µs.

With these, PID cruise in the SITL trims at the flight's elevon: 8-11° against 9-12° measured. The
weak pitch elevon explains the trim offset, so no extra Cm0 is needed.

It needs the sysid SimITL: `simitl_sysid.patch` against SimITL 961d211, the Eros `_simitl_rnn`
worktree. The patch adds:
- **Wing config fields:** `servo.delaySec` and `servo.offsetDeg{L,R}`, the `aeroCorrection` block,
  and `elevonMomentScale`.
- **Replay option:** `replay --pilot` (attitude hold).
- **INDI calibration:** `INDI_SITL_REAL_CAL`, so the SITL's INDI uses the real FC's calibration
  (roll 1.9, pitch 0.85), not 1.0.

To fly the SITL like the real FC, also give it `indi_g_scale = 100`. The real config has 100; the
SITL eeprom used so far had 50.

**Not yet reproduced in the full SITL.** In cruise with a pilot holding attitude, the full SITL
with this plant doesn't show the bounded 2.4 Hz cycle at high throttle while staying calm at low
throttle. The INDI loop goes from calm to departure over a small change in dCm_q, and at low
throttle it winds the elevon into saturation. The SITL's firmware G at low throttle (14-17) is
also higher than the flight's reconstruction (8-12). The window replays of the real sticks aren't
a usable check yet: every window starts with the I-term at zero and the elevon away from trim, so
even the design model departs in 7-9 of 21-23 windows.

## Other findings

- **INS wind:** the flashed INS's wind estimate is poor in forward flight. It shows a steady
  2.3 m/s "downdraft", and with it alpha comes out -13° (median) and beta ±41°. The RNN policy is
  fed this wind.
- **Static aero:** CFD lift is 20-25% below wing_jax. CFD Cm sits near +0.03 from alpha 0 to 12°
  (wing_jax +0.004..+0.013), but jumps from -0.004 at -4°. That looks like a flow-regime change
  worth a closer look (`sim/cfd/README.md`).
- **Full fit (`fit.py`):** the nonlinear equation-error fit of everything at once isn't
  identifiable on this flight. Runs with different priors land far apart: elevon neutral -4° vs
  -22°, pitch inertia scale 2.3 vs 8, IMU offset up to 60 mm. The in-band linear methods
  (`derivs.py`, `corr.py`) are the reliable ones.

## Files

| file | what |
|---|---|
| `ins_replay.py`, `ins_replay/` | the flashed INS replayed over the log (full state at 250 Hz) |
| `flight.py` | the flight table (`<log>.<idx>.flight.npz`) |
| `fit.py` | nonlinear equation-error fit (wing_jax + props + servo + rigid body, wind and heading knots) |
| `derivs.py` | in-band derivatives, flight vs model, by the same regression (OLS / IV; `--selftest`) |
| `corr.py` | coefficient corrections by in-band least squares, design parameters held |
| `indi_axis.py` | the firmware's INDI law on a one-axis plant: limit-cycle map, fix candidates |
| `export.py`, `replay.py`, `trim.py` | SITL wing from a fit, window replays and their score, level trim |
| `simitl_sysid.patch` | the SimITL changes the exported wings need |
| `wings/pod_abs_trim_flight1216.json` | the combined plant model |

```sh
uv run python -m sim.sysid.flight LOG.BBL --index 3              # flight table
uv run python -m sim.sysid.derivs FLIGHT.npz --fit FIT.npz [--iv]  # in-band derivatives
uv run python -m sim.sysid.indi_axis                             # INDI limit-cycle map
```
