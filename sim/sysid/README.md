# Flight-data system identification (pod_abs_trim, 2026-12-16 flight 3)

The goal: a plant model of the flown airframe, from its design (CAD, `wing_jax`, CFD) and the flight
log, that has the same rate-control problems as the flight. Flight 3 of
`BTFL_BLACKBOX_LOG_20261216_170709_BETAFPVG473_WING.BBL` was flown in acro the whole way, with INDI
on from 35.9 to 110.1 s and the PID controller after that. During INDI the pitch rate oscillates
at about 2.4 Hz, ±30-60 deg/s.

## Result

**What is measured (robust).** In forward flight the airframe's pitch effectiveness is about 0.3×
the design model's. The firmware's INDI pitch G (`INDI_G_MODEL`) is 2-5× the real one, and the gap
is largest at high throttle and speed. There the modelled G grows with Betaflight's TPA airspeed
estimate and the prop thrust, while the real effectiveness barely changes. The cycle shows up at
high throttle.

| | flight | design model / firmware |
|---|---|---|
| pitch control power, 1-8 Hz (rad/s² per deg symmetric elevon) | -1.2 (low rpm) .. -1.6 (high rpm) | wing_jax -3.5 .. -5.8 (ratio 0.28-0.33 at every rpm) |
| the same in firmware units (deg/s² per PID-sum) | 4.2 .. 5.9 | firmware G (reconstructed): 8 (low throttle) .. 27 (high) |
| roll control power ratio, flight / wing_jax | 1.6-2.0 | the firmware's own hover calibration: 1.9 |
| pitch rate term, 1-8 Hz (rad/s² per rad/s) | +3 .. +7 (destabilising) | wing_jax -6 .. -10; firmware damping compensation assumes ≈ -15 |
| pitch stiffness, 1-8 Hz (rad/s² per deg alpha) | -1.5 (Cm_α ≈ -0.015, near neutral) | wing_jax +0.57; CFD Cm_α ≈ -0.02 |
| servo | 20-25 ms lag + 15-18 ms delay | SITL 60 ms lag; INDI's actuator model 60 ms, no delay |
| pitch rate / elevon in the limit cycle, 2-3 Hz | \|H\| 5.0 (deg/s)/deg, phase +36° | an integrator (+90°) behind ≈50° of lag |
| elevon in the cycle | ±8-32° symmetric, up to the ±45° travel | |
| cycle vs condition (INDI, 1 s blocks) | stronger with throttle (r 0.63), rpm (0.56), speed (0.42); strongest with the sticks centred | |

How robust these numbers are:
- **Pitch control power.** Three methods agree: ordinary least squares, instrumental variables
  using the pilot's setpoints, and the limit cycle's frequency response. The value doesn't depend
  on amplitude, so it isn't free play.
- **Rate and stiffness terms.** These are less certain than the control powers. With the servo
  delay misjudged, the self-test returned 1.4× the true pitch damping.

**Mechanism (plausible, not proven).** `indi_axis.py` runs the firmware's INDI law exactly as
`flight/indi.c` does: 3.2 kHz, synchronised 40 Hz filters, the 60 ms actuator model, the damping
compensation and the PID-sum clamp. It drives a pitch plant (rate and alpha) that has the
flight's numbers. The stiffness is Ma = -60 /s², between the flight's and CFD's estimates.
- **Low throttle** (firmware G 10): damped across the measured plant range.
- **High throttle** (firmware G 27): on the stability boundary. There's a small 2.0-2.3 Hz cycle
  at true G 4. A large cycle appears at the top of the rate-term range (+9 /s) or with 15 ms more
  servo delay.

This is the flight's throttle dependence, and a flight sitting on the boundary fits a cycle that
comes and goes. But the model has no soft amplitude limit: past the boundary it goes straight to
saturated, hundreds-of-deg/s cycles. The flight's ±30-60 deg/s cycle is moderate. Without the
stiffness, the one-axis model cycles more readily, at 7-27 deg/s and 2.0-2.7 Hz.

What does *not* produce it on its own:
- The servo timing.
- The G mismatch without the positive rate term.

## Settings to try (one-axis model with stiffness; not checked in the full SITL or in flight)

| pitch | measured servo (20+15 ms) | servo 15 ms slower (20+30 ms) |
|---|---|---|
| as flown: MODEL G (27 at high throttle), `indi_k` 600 | boundary: small 2 Hz cycle, large at the high rate term | 2 Hz saturated cycle |
| pitch G 10, `indi_k` 600 | damped | 3-4 Hz saturated cycle |
| pitch G 10, `indi_k` 250 | damped | damped (a 3 deg/s trace at rate term +9) |
| pitch G × 0.3 (CAL_PITCH 0.85 → 0.25) | damped at high throttle | 9-10 Hz over-gain at low throttle (G 3) |
| actuator model 20 ms + 15 ms delay (matching the servo) | much worse | much worse |

Roll is different. MODEL mode works for roll (its 1.9 calibration agrees with the flight), and a
fixed roll G of 8-10 over-gains into 10 Hz at high throttle. So the candidate is pitch-only: cap
pitch G near 10 in `indiModelG` and lower the pitch rate gain. That means firmware, because
`indi_k` is shared by roll and pitch. SCHEDULED mode can't do it, because below 16.8 m/s TPA speed
it stays at the hover value for both axes. In the full SITL with the combined plant, a pitch-G cap
of 8 left high-throttle INDI calm. That's no proof: the as-flown G was calm there too.

Next flight: log `debug_mode = INDI`. Its channels are G, u and alpha_hat per axis, so the
firmware's G and the loop's increments are recorded and don't have to be reconstructed. A few
pitch chirps or doublets at two throttles would pin down the rate and stiffness terms.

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

**Not reproduced in the full SITL.** I ran a cruise test with a pilot holding attitude. INDI was
switched on 6 s after release, from a trimmed PID state, as in the flight (Eros
`sysid_1216/cruise.py` with `INDI_AT`). With the firmware G matched to the flight's reconstruction
(pitch 27 at +0.11 throttle in both), this plant is calm in pitch at both throttles, the same side
of the boundary as the one-axis model with the measured numbers. Its neighbours (pitch scale
0.2-0.22, dCm_q 0.8) are calm too. Raising dCm_q further takes the SITL straight to departure.

Two artifacts to avoid when testing:
- **INDI at release.** Engaging INDI at the release transient winds its pitch command to the clamp,
  and the airframe settles into a second trim with the elevons at -40/-45° and zero rates. The
  incremental law has no reason to unwind from there.
- **Window replays.** Each replay window starts with the I-term at zero and the elevon away from
  trim, so even the design model departs in 7-9 of 21-23 windows.

## CFD check of the elevon's pitch power (inconclusive)

`sim/cfd`: coarse RANS, props off, 11 m/s, both elevons +10° (TE down). The neutral cases are
interpolated between the neighbouring alpha runs.

| alpha | ΔCL CFD / wing_jax | ΔCm CFD / wing_jax | pitch power ratio |
|---|---|---|---|
| 2° | +0.144 / +0.108 | -0.0006 / -0.0106 | 0.06 |
| 6° | +0.085 / +0.075 | -0.0209 / -0.0104 | 2.0 |

CFD's elevon pitch power swings from about zero to twice wing_jax's over 4° of alpha. Neutral Cm
also jumps between -4° and 0°. Together these look like a flow-regime change (separation) that a
coarse, fully turbulent RANS at Re ≈ 75k doesn't resolve reliably (`sim/cfd/README.md`). The
flight's trim alpha isn't known well enough to choose between them: the INS wind is poor. So the
CFD neither confirms nor rules out the flight's 0.3× yet.

Differential elevons (left +10°, right -10°):

| alpha | Cl CFD / wing_jax | roll power ratio | Cn (adverse yaw) CFD / wing_jax |
|---|---|---|---|
| 2° | 0.0334 / 0.0215 | 1.55 | -0.0042 / -0.0025 |
| 6° | 0.0223 / 0.0220 | 1.01 | -0.0053 / -0.0015 |

At 2° the CFD's roll power is close to the flight's 1.6-2.0×; at 6° it equals wing_jax's. That's
the same alpha dependence as pitch, and at 2° both axes point the same way as the flight: weak
pitch, strong roll. CFD's adverse yaw from the elevons is 1.7-3.5× wing_jax's.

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
