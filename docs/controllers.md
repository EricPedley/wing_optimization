# Tailsitter controllers: what we've tried and where it's going

A running record of the flight-control approaches for the tailsitter flying wings
(`sim/wings/pod_abs*.json`, flown on Betaflight with the SimITL sim). For each
approach: what it is, where the code lives, what it showed, and what's still open.
Newest results are at the bottom of each section.

## The airframe as a control problem

The numbers below are for `pod_abs_trim` (the current build candidate), from
`sim/mpc/plant.py` and `sim/flat_indi/phi_model.py`.

- **77 g, thrust-to-weight about 1.46.** Hover PWM is 0.69 on a full pack, and full
  PWM gives about 0.55 N per side. Little throttle is left for manoeuvring, and a
  sagging pack eats into it. Any position task that needs more than about 0.5 g of
  lateral acceleration saturates the throttle (see *the RL env* below).
- **Hover pitch (belly/back) is elevon-only and weak.** Full elevon throw gives
  about 3 mN·m. A 3.5 m/s wind on the belly alone asks for about 2.9 mN·m and a
  34° lean. Hover roll (about the thrust axis) comes from differential elevon, at
  about 13 mN·m full throw. Hover yaw (toward a wingtip) comes from differential
  thrust and is strong.
- **Slow servos.** τ = 60 ms on the build, plus a slew limit. The PWM reaches the
  ESC about 2 ms late. Pitch is the axis that rings when a loop is pushed.
- **The model is good in hover and uncertain at speed.** The aero is a strip /
  lifting-line model (`sim/wing_jax.py`). Matching it to the flight logs moved
  elevon effectiveness by 2×. Model-based controllers therefore have to tolerate
  model error that grows with airspeed.

## 1. PID (Betaflight rate loop) — flying

- **Where:** `sim/wing_tune.py`, tunes in `sim/tunes/`, firmware config in `sim/fc/`.
- **Hover rate control:** easy. The plant is close to a double integrator with an
  actuator lag, and a standard tune works.
- **Forward flight (higher airspeed): hard.** Control effectiveness grows
  roughly with dynamic pressure, so a hover-tuned loop oscillates at speed. We hit
  a 5–6 Hz roll oscillation that grows with speed, with servo lag in the loop.
  Getting a tune that holds to about 18 m/s needed:
  - plant fits (system ID) at several airspeeds,
  - a worst-case robust tuning objective across CG and speed corners,
  - TPA-style scheduling.
  The system ID and tuning at speed were the expensive part.
- **Status:** the flown baseline (tune C).

## 2. INDI (incremental nonlinear dynamic inversion) — rate loop prototyped

- **Where:** branch `main`: `sim/indi/` and `REPORT.md`. Firmware is in the
  `SimITL-indi` worktree (`devin/indi`).
- **What:** per-axis rate-loop INDI. The command is the current (estimated)
  actuator state plus the angular-acceleration error divided by the control
  effectiveness G. The filter on the gyro derivative is the same one applied to
  the actuator estimate ("synchronised"). G is estimated online.
- **Results in SimITL:**
  - Beat PID tune C in 24 of 28 sweep cells and never diverged.
  - Hover pitch overshoot dropped from 33% to 7%.
  - Fast-flight pitch overshoot dropped from 17% to 0%.
  - Fixed-G and TPA-scheduled-G variants diverge on pitch at 18 m/s. Online G was
    the only variant that covered the whole envelope.
  - Weak spot: more ringing than PID with a 150 °/s servo slew.
- **Assessment so far:** as a *rate* controller the gain over a robust PID didn't
  justify the extra machinery (actuator model, synchronised filters, G
  estimation). INDI's real value is that the same increment works one level up,
  on **linear acceleration**. That makes it a full attitude, velocity and
  position controller, which is §4.

### 2b. Rate control at airspeed: PID vs FlatINDI's inner loop (`sim/flat_indi/rate.py`)

Run with `python -m sim.flat_indi.rate`.

**Setup.**
- **Plant:** the full plant (SimITL's physics), not the per-axis linear fits the
  earlier rate studies used.
- **Trims:** level flight at 5 m/s (a 39° nose-up, partly prop-borne trim) and at
  10, 15 and 18 m/s (wing-borne).
- **Doublets:** roll ±150 °/s and pitch ±100 °/s through Betaflight's PT3 rc
  smoothing. Loops at 1 kHz, physics at 8 kHz.
- **Plant cases:** nominal, servo 80 ms (the models assume 60 ms), and elevon
  effectiveness ×0.7 and ×1.4.
- **Metric:** rms rate error. Noise-free, true state.

**Controllers.**
- **PID:** `wing_tune`'s Betaflight loop (scales, gyro and D-term filters), with
  Betaflight's default feedforward (the flown diff sets none), the 500 PID-sum
  limit and the CUSTOMAIRPLANE mixer from `sim/fc/pod_abs_fc_diff.txt`. TPA off,
  as flown.
- **RateINDI:** FlatINDI's inner loop alone: INDI on angular acceleration, the
  airstream moment model cancelled on the current airflow, servo lead, and
  inflow-aware thrust.
  - **With airspeed:** given the true body airspeed, or ×0.8 / ×1.2.
  - **Without:** its model at zero airspeed, i.e. rate INDI without an estimate.

  Each INDI variant and the PID got its own gain sweep on the 10–18 m/s cells.

rms error, roll / pitch, °/s (X = diverged):

| 18 m/s | nominal | servo 80 ms | elevon ×0.7 | elevon ×1.4 |
|---|---|---|---|---|
| PID tune C (flown) | X | X | X | 32 / 32 |
| PID profile 3 (active) | 36 / 28 | X | X | 32 / 23 |
| PID retuned (P×3, I×4, D×2.5, F×2.5) | 32 / 24 | 34 / 29 | 36 / 59 | 28 / 16 |
| same, gains × (15/V)² | 31 / 24 | 34 / 28 | 36 / 59 | 28 / 16 |
| INDI, no airspeed | 31 / 25 | 32 / 26 | 35 / 34 | 28 / 22 |
| **INDI + airspeed** | 31 / **18** | 32 / **18** | 35 / **20** | 29 / 17 |

| 15 m/s | nominal | servo 80 ms | elevon ×0.7 | elevon ×1.4 |
|---|---|---|---|---|
| PID tune C | 41 / 344 | X | X | 36 / 40 |
| PID retuned | 35 / 25 | 38 / 33 | 40 / 54 | 31 / 19 |
| INDI, no airspeed | 32 / 20 | 33 / 20 | 36 / 37 | 28 / 15 |
| INDI + airspeed | 33 / 19 | 34 / 20 | 37 / 30 | 30 / 17 |

**Findings.**

- **The flown tunes don't hold high speed in this plant.** Tune C diverges at
  18 m/s (and at 15 m/s once perturbed), and its pitch already rings at 10 m/s
  (290 °/s rms). That matches how hard forward flight was to tune.
- **Retuned, the PID holds everywhere.** It needs about 3× the flown gains, which
  only works because the sim is noise-free; a real gyro would cap that.
  Scheduling it on (V₀/V)² adds almost nothing.
- **INDI with airspeed is the best at 15–18 m/s, and the gain is in pitch.** Its
  pitch error is 25–35% lower than the retuned PID, and about 3× lower than the
  PID when the elevon effectiveness is mis-modelled (×0.7 at 18 m/s: 20 vs 59).
  Roll is lag-limited and about the same for every controller.
- **The airspeed estimate matters only at the top speed.** It helps at 18 m/s
  (pitch 18 vs 25 without) and in the ×0.7 cases. At 10–15 m/s INDI without
  airspeed is as good, because incremental feedback absorbs the effectiveness
  error.
- **A wrong estimate costs little.** A ±20% airspeed error changes things only
  slightly; ×0.8 is even slightly better, i.e. more effective gain.
- **At 5 m/s the PID wins in pitch.** The retuned, scheduled PID gets 27 against
  INDI's 54–61. That trim is at 39° angle of attack, outside the model's fit
  envelope. The transition regime needs either a model fitted there or INDI's
  model-free fallback.

**Which airspeed does it need?** Betaflight has no airspeed vector, only a
model-based speed *magnitude* (`tpaSpeed`, ported in `sim/flat_indi/bf_speed.py`).
Pitch rms error, °/s, nominal case:

| airspeed input | 10 m/s | 15 m/s | 18 m/s |
|---|---|---|---|
| true vector | 25 | 19 | 18 |
| magnitude only, along the nose | 25 | 19 | 18 |
| magnitude + α solved from the accelerometer | 24 | 18 | 18 |
| **Betaflight's estimate** | **27** | **21** | **17** |
| none | 34 | 35 | 35 |

- **The magnitude carries the benefit.** It stands in for dynamic pressure,
  which scales the elevon effectiveness. The α-dependent pitch-stiffness term
  hardly matters at rate level, because INDI's increment absorbs it.
- **Betaflight's estimate in steady flight** reads 5–10% low at every trim from
  5 to 18 m/s (the safe side: reading 20% high is what hurts).
- **On the planned lap above 6 m/s** it is −3% mean and 14% rms, but +31% in the
  banked turn, where its 1D model misses the turn's drag.
- **Through the transitions** it lags (−60% → +80%), but only by about 1 m/s.
- **5 m/s rate doublets** are mixed with it. Same transition weakness as above.

**Fitting the transition** (`phi_model.fit_flight`). The first fit's envelope
stopped short of the transition's level-flight angles of attack: 63° at 2 m/s,
39° at 5 m/s, about 12° at 7 m/s. At the 5 m/s trim the model was 40% low on
pitch effectiveness.
- **Corridor sampling** (speed/angle-of-attack knots, half the samples at
  2–9 m/s). It barely changes the effectiveness, but it takes the planned
  oblong lap from 0.38 / 1.70 m to 0.32 / 1.46 m, so it is the default now.
- **Stall blend** (an optional second set of elevon and airframe-moment
  coefficients weighted by a 10–20° smoothstep in α). It brings the
  transition's effectiveness to 20% low. But it adds nothing to the lap and
  makes 5 m/s rate doublets worse (pitch about 90–100 vs 55–60 °/s), because
  their ±30° α swing crosses the blend. It is off by default.
- **What still doesn't fit.** At 3 m/s (58°) the airframe's pitch moment
  changes the other way with α in every fit, and the cruise stiffness is
  1.4–2× too high. At 5 m/s the best INDI pitch error is about 55 °/s against
  the scheduled PID's 27, at any gain, with or without the blend.

**Caveats.**
- Noise-free sim, with the true state apart from the airspeed variants.
- Short doublets with no attitude loop.
- The INDI model is fitted to this same plant. The ×0.7 / ×1.4 elevon and servo
  cases are the only stand-in for real model error.
- The flown config has `indi_enabled = 7` on every profile. It's worth checking
  what that firmware did in flight before calling the flown loop "PID".

### 2c. Rate INDI with the model, in Betaflight (flyable in `wingsim`)

**Firmware.** Betaflight branch `rate-indi-model` (SimITL branch `rate-indi-model`
in the in-repo `SimITL` checkout; `main` still pins `flap-main`) adds
`indi_g_mode = MODEL` to the INDI rate loop:
- **Roll/pitch G** comes from the fitted model at Betaflight's own speed estimate
  (`tpaSpeed`, magnitude only). Thrust is from DShot rpm, or the hover thrust
  without telemetry, as in the SITL.
- **Rate-damping NDI term.**
- **Yaw** keeps its fixed G.
- **Constants** are generated by `python -m sim.flat_indi.export_bf` into
  `flight/indi_model.h`.
- **Python twin:** `FwIndi` in `sim/flat_indi/rate.py` is the reference for the C.

**Eeprom.** `sim/wings/pod_abs_trim_indi_model.bin`, built by `load_cli` from
`sim/fc/pod_abs_trim_indi_model_cli.txt`:
- **Base:** the flown config.
- **INDI settings** (every PID profile): MODEL mode, K 60, f_α 40 Hz, τ 60 ms,
  `pidsum_limit` 1000, `indi_g_scale` 30, lead off.
- **Switch:** INDI on **AUX3 (ch7) high**. In the sim, ch6 is the
  passthru/acro/angle switch.
- **Sim-only lines:** the SITL's `align_board_yaw = 180` and `acc_calibration`.
  The real board's values flip the sim's gyro signs and the aircraft tumbles.

Fly it:
`sim/frontend/build/wingsim --wing pod_abs_trim --eeprom sim/wings/pod_abs_trim_indi_model.bin`.

**Headless check** in the real SITL (`python -m sim.flat_indi.sitl_check`): rms
rate error vs stick, °/s, the profile the sim flies (PID) → INDI with K 60,
G × 0.3, no lead:

| condition | roll | pitch |
|---|---|---|
| hover | 70.3 → 70.4 | 85.7 → **62.6** |
| 10 m/s | 38.6 → 35.1 | 19.3 → **5.8** |
| 15 m/s | 32.6 → 31.2 | 11.0 → **6.0** |
| 18 m/s | 31.5 → 29.5 | 9.4 → **6.2** |

**How the "pitch worse at speed" was found and fixed** (the replay log now carries
Betaflight's `debug[]` and its TPA speed):

1. **The sim never flew the INDI settings.** `load_cli`'s sim-only lines end on
   `profile 0`, and the MODEL settings were only in profile 3. Every earlier
   "INDI" run was the flown profile 0: FIXED G (pitch 8.0), K 30. At 18 m/s the
   true G is about 50, so that was about 6× over-gained: an 11 Hz limit cycle.
   The settings now go in every profile.
2. **With MODEL really active**, the matched G (about 50 at 18 m/s) left the loop
   without phase lead through the 60 ms servo. Pitch was worse than PID at
   15–18 m/s, and lowering K made it worse.
3. **Two firmware knobs fixed it:**
   - **A bounded lead:** out = u + lead·(u − PT1_τ(u)). The raw-derivative lead
     saturated on transients at 8 kHz.
   - **`indi_g_scale`**: the model G scaled down, so each increment overdrives
     the servo.

   Lead 50% with full G gives pitch 8.7–9.6 at 10–18 m/s (about the PID's). G at
   30% without lead is best and beats the PID in every cell. 20% still works and
   15% breaks.

The SITL's servo chain was checked against the model: 0.063°/unit (the model
assumes 0.0697), a 60 ms first-order lag, 1 ms delay. So the actuator model was
never the problem.

**Not done yet:**
- The real FC: real airspeed-estimate error and gyro noise.
- Moving `main` to this firmware: the PID-profile version bump means every other
  `sim/wings/*.bin` must be regenerated first.

### 2d. Angle modes with INDI: a native attitude law

Switches (real FC and sim alike):

| switch | positions |
|---|---|
| AUX3 (ch7) | low: hover angle (TAILSITTER ANGLE) · mid: acro · high: forward angle (ANGLE) |
| AUX4 (ch8) | low: PID · high: INDI |
| AUX2 (ch6) | arm (AUX1 unused): the order the FC gets over ELRS. `wingsim` passes the USB remote's channels straight through (`sim/frontend/calib.json`) |

Max tilt `angle_limit = 45`. The lines are in `sim/fc/indi_angle_switches.txt`.

**With the PID**, the angle modes are Betaflight's level loop. Its outer loop is a
P on the Euler angle error (`p_level`) → rate setpoint, through a 50 Hz PT3, on a
500 Hz attitude. **INDI under that loop** is structurally the tracker's attitude
PD (K_ξ = K_rate · K_level), but not the law the trajectory tracker uses.

**Native law** (`indi_att = ON`, Betaflight `flight/indi.c`; Python twin
`sim/flat_indi/att_indi.py`):

ν = K_Ω · (min(K_ξ/K_Ω · ζ, rate cap) + Ω_ref − ω)

- **ζ** is the rotation-vector error to the stick-commanded attitude.
- **The command** is the level loop's targets in its frame (hover or plain), with
  the frame's heading kept (held near vertical) and the combined tilt capped at
  45°.
- **Ω_ref** is the hover spin (roll stick) or the forward yaw rate (yaw stick).
- **Gains:** K_ξ / K_Ω are 60/12 in hover and 150/25 fast, blended over the TPA
  speed 2–6 m/s (the tracker's), with a 250 °/s rate cap.

SITL, 13° steps (`python -m sim.flat_indi.sitl_angle`), angle error ° rms:

| mode / axis | PID | INDI under level loop | INDI native |
|---|---|---|---|
| hover belly/back | 20.5 → 13.5 | 23.5 → 9.5 | **4.4 → 4.5** |
| hover sideways | 4.1 | 4.4 | 4.4 |
| forward pitch | 31.5 → 8.1 | 6.5 → 5.2 | **3.7 → 3.8** |
| forward bank | 5.9 | 4.9 | **3.9** |

(before → after the pitch-damping fix of section 2e)

**Full stick (45°):**
- **Hover**, both axes: reaches 43–44° with less than 1° overshoot.
- **Forward bank:** holds 45°.
- **Forward pitch:** steps past about 25° at 15 m/s depart for **every** controller
  (PID and the cascade already at 18°; the native law holds 18° and departs from
  30°). The elevons saturate the other way while the nose keeps going: the wing's
  negative-α pitch, not the law. `indi_att_fwd_pitch_max` (default 0 =
  `angle_limit`) caps forward pitch alone; about 20° is what the sim supports.

**Coordinated turns (forward angle).** Holding the commanded attitude at zero
body rate damps the yaw and pitch rates a banked turn needs. The lift curves the
path away from the nose, and with the sim airframe's near-zero weathercock
stiffness (Cnβ −0.0006; AVL +0.009) the sideslip grows to 50–70° within about 2 s
of held bank before the wing departs. That is what hand-flown forward angle mode
did, with INDI and PID alike. The figure-eight tracker never saw it: it pointed
the nose along the true velocity. The law now adds the coordinated turn's body
rate, Rᵀ(x_nose × g·z_h / (z·up · V)), with V the TPA speed estimate (floored at
6 m/s) and a 120 °/s cap. SITL at 15 m/s with a 45° bank held for 4 s: sideslip
about −4°. The PID level loop at an 18° bank reaches 45°.

Also found: the level-loop hover pitch oscillation (about 2.5 Hz, ±30°) is the same
with PID and INDI as the inner loop. It belongs to the outer loop.

### 2e. Sim fidelity: the strip model had no pitch damping

`python -m sim.avl_check` now also compares the rate derivatives with AVL.
`pod_abs_trim`, 12 m/s, α 4°, stability axes:

| | CLα | margin | Cmq | Clp | Cnr |
|---|---|---|---|---|---|
| strip model, before | 1.52 | −4.5% | **+0.017** | −0.49 | −0.026 |
| strip model, now | 1.52 | −4.5% | −0.55 | −0.49 | −0.025 |
| AVL | 2.71 | −14.1% | −0.35 | −0.24 | −0.012 |

**Cause.** For a tailless wing, pitch damping comes mostly from the chordwise
curvature that a pitch rate gives the onset flow. Thin-airfoil theory turns that
into lift at the 3/4-chord angle (a_q above the c/4 angle) and a moment
Cm_c/4 = −π/4·a_q. The lattice saw this in its right-hand side. The stall clip
then replaced each strip's 2D input with the section's c/4 angle and threw it
away. The section now carries a_q (`sim/wing_jax._frame`, and the C++ twin in
SimITL `tailsitter.cpp`; parity test passes). It only acts when the airframe
is rotating, so trim and the static derivatives are unchanged.

**Effect.** The sim airframe had near-zero (slightly destabilising) pitch
damping. The PID angle modes paid for it most:
- hover angle: 20.5 → 13.5° rms
- forward angle: 31.5 → 8.1° rms
- PID pitch-rate error at 10/15/18 m/s: 19.3/11.0/9.4 → 12.0/7.5/6.8 °/s

The INDI model constants were refitted. Its pitch rate damping went from +0.055
to −1.21 (`indi_model.h`). The sim build and both FC hexes were rebuilt.

**Still off vs AVL** (not fixed; the design optimizer shares this model):
- CLα and elevon power are about half of AVL's: simple sweep theory at a 75°
  leading edge.
- The neutral point is 10% MAC further aft.
- Roll and yaw damping are about 2× AVL's.
- Cmq overshoots AVL by about 1.6×.

So the sim is still too sluggish in lift and elevon response and overdamped in
roll. The full-stick forward-pitch departure above was found before this fix
and has not been re-checked.

## 3. TinyMPC (linear MPC, ADMM) — hover attitude and position

- **Where:** `sim/mpc/`. A JAX copy of SimITL's tailsitter physics is in
  `plant.py`. The other files:
  - `linearize.py`: hover trim and secant linearization.
  - `controller.py`: attitude/rate TinyMPC and LQR.
  - `fig8.py`: position MPC vs cascaded PID on the TinyMPC paper's figure-eight.
  - `tinympc_c/`: C solver and an STM32G473 timing bench.

  This work started for the ECE285 project. The code is self-contained in this
  repo; the class repo only holds the report figures.
- **Formulation:**
  - Error state about the hover trim: position, velocity, attitude error, body
    rates, servo positions, rpm, and position integrators. The ESC's PWM lowpass is
    residualized out.
  - Box limits on the inputs, and a tilt box as a state constraint.
  - Riccati-cached ADMM with a shifted warm start.
  - The flight candidate (13 states, N = 10, 3 iterations) solves in 1.03 ms mean
    on the G473 at 168 MHz.
- **Results:** figure-eight with a position-only reference, 2 laps, nominal model
  (`python -m sim.mpc.fig8`):

  | lap period | rms err | max err | saturated |
  |---|---|---|---|
  | 5 s | 0.48 m | 0.72 m | 0% |
  | 3 s | 0.80 m | 1.20 m | 76% |

  At 3 s the throttle is saturated and the aircraft loses 0.46 m of height. That
  lap asks for about 1 g of lateral acceleration, more than this airframe has.
- **Limitations:** one linearization at hover. There's no model of the airflow
  from its own velocity (handled as a disturbance), and no throttle-trim
  adaptation beyond the position integrator. Under the RL environment's model
  randomization it is robust to model-parameter errors alone. It fails when model
  error, wind and a disturbed start are combined (see §6).

### NMPC (planned, not started)

Same plant, nonlinear model over the horizon, run offline (no real-time
requirement). The point is an **upper bound**: which manoeuvres the airframe can
fly at all, given perfect state and model, with actuator limits and lags. It
should be the reference that the other controllers' tracking error is judged
against. That matters most for forward flight and transitions, where a
hover-linearized MPC means nothing.

## 4. Differential flatness + global INDI (Tal & Karaman) — prototyped

- **Papers:**
  - E. Tal, S. Karaman, *Global incremental flight control for agile manoeuvring
    of a tailsitter flying wing* (arXiv 2207.13218), for the controller.
  - E. Tal, G. Ryou, S. Karaman, *Aerobatic trajectory generation for a VTOL
    fixed-wing aircraft using differential flatness* (arXiv 2207.03524; T-RO
    2023), for the flatness transform and min-snap trajectories.
- **Where:** `sim/flat_indi/`:
  - `phi_model.py`: their model structure, fitted to our plant.
  - `controller.py`: the controller.
  - `compare.py`: against TinyMPC.
  - `tune.py`: the same grid search the MPC got.
- **How their modelling differs from ours.** They use a φ-theory model:
  - **Forces** are a few terms bilinear in thrust and airspeed (lift ∝ ‖v‖·v_z
    rather than C_L(α) tables). Elevon force is linear in deflection and scaled by
    prop-wash thrust and by airspeed.
  - **No lateral force and no wing moment.** Pitch moment and damping are left to
    INDI, which estimates and cancels the unmodelled force and moment from
    filtered measurements.
  - **Global inversion.** The model is inverted in closed form, so a commanded
    force gives attitude and thrust directly, with no small-angle or
    hover-linearization assumption.

  That is why one controller covers hover, transition, knife-edge and loops.
  Their flight results include 8 m/s circles at 0.15 m rms and hover↔forward
  transitions at 0.10–0.15 m rms.
- **Our port:**
  - **Model fit.** The same regression they ran on flight data, run on our plant
    over 0–4 m/s. R² is 0.81–0.99 for the forces and for Mx and Mz, but only 0.70
    for pitch. Over 0–10 m/s the pitch fit drops to 0.24, matching their remark
    that a pitch-moment fit was inconsistent.
  - **The loop chain:**
    1. Position PD with acceleration feedforward.
    2. INDI on the measured linear acceleration.
    3. The flatness force inversion, giving attitude and thrust.
    4. Attitude PD plus the reference's angular velocity.
    5. INDI on angular acceleration.
    6. The model's moment inversion, giving thrusts and elevons.
    7. Thrust to rpm to PWM, with an integral on measured rpm.
  - **Differences from the paper, forced by our hardware:**
    - The elevon positions aren't measured, so a servo model estimates them.
    - It runs at 250 Hz, not 2 kHz.
    - There's no flap-transient high-pass.
- **First results (nominal model, hand gains before tuning):**
  - 5 s lap: 0.43 m rms, 0.98 m max, and it climbed 0.48 m.
  - 3 s lap: crashed.
  - Attitude gains above about 40 (rad/s²)/rad set off a growing ~2 Hz pitch
    oscillation in hover recovery, from the 60 ms servo lag and the weak pitch
    authority.
- **Tuned:** `python -m sim.flat_indi.tune`, the same summed-rms objective as the
  MPC's grid search, 81 points, results in `tune.json`. Best gains: kx = 4, kv = 4,
  k_att = 60, k_rate = 12; objective 0.64, against TinyMPC's 1.28.
  - kx and kv landed on the grid's lowest value, so the search should be extended
    downward.
  - In the full figure-eight, k_att = 60 is stable even though it oscillated in
    the hand-tuned hover test. That was with the outer gains at their old values.
- **Caveat on the comparison:** FlatINDI gets the reference velocity and
  acceleration, plus Ω_ref from the flatness map. TinyMPC gets the position
  reference only, as in its paper's benchmark. Part of the gap is feedforward
  rather than the control law. The full-reference TinyMPC (§5b, §6) is the fair
  comparison: the same figure-eight tracking, and more robust under
  randomization.
- **Not done yet:**
  - Their min-snap trajectory generation and feasibility time-scaling.
  - Forward-flight and transition references.
  - The flap-transient compensation.
  - A firmware port.

  The trajectory side is a natural fit for the NMPC "what can it fly" question.

## 5. Reinforcement learning — environment set up, no training yet

*(The JAX environment below is not trained. A recurrent policy trained in a
PufferLib C port of the same plant flies the oblong lap more robustly than
FlatINDI: §5c.)*

- **Where:** `sim/rl/env.py` (environment) and `sim/rl/check_mpc.py` (validation
  against the MPC).
- **Environment:**
  - Pure JAX, in the gymnax/PureJaxRL style: `reset(key)` and
    `step(state, action)` are array functions, so thousands of environments are
    one `vmap` and a rollout is one `scan`, on the GPU next to the policy.
  - Episodes reset themselves.
  - The plant is `sim/mpc/plant.py`, unmodified. `Perturbed` swaps in that
    episode's parameters as traced arrays and adds wind, an external force and
    torque, and an elevon effectiveness scale.
  - Physics runs at 8 kHz with the ESC delay; the policy acts at 250 Hz.
- **Task:** the MPC's.
  - Track a figure-eight of random size, period and heading, or hold a position,
    starting from a disturbed attitude and velocity.
  - Reference amplitudes are capped at 5 m/s² peak (the MPC benchmark's 3 s lap
    peaks at 10.5).
- **Observation:** what the flight controller has:
  - position and velocity errors, and the reference velocity,
  - the rotation matrix and the gyro,
  - rpm (bidirectional DShot),
  - the previous action,
  - with sensor noise.

  Not the servo positions or the ESC filter state.
- **Action:** elevons and PWM about the hover trim, in [-1, 1].
- **Reward:** the MPC's stage cost J (same Q and R) mapped to exp(−J/3000),
  minus an action-rate penalty. A crash ends the episode with zero reward.
- **Randomization** (per episode, `Randomization`):
  - mass ±10%, inertia ±25% per axis, thrust ±5%,
  - servo τ ×/÷1.5 and slew ×/÷1.3,
  - motor kv ±5% and resistance ×/÷1.2, prop inertia ×/÷1.3,
  - elevon effectiveness ×/÷1.3,
  - pack resistance ×/÷1.5 and 3.7–4.2 V per cell,
  - ESC delay 1–4 ms,
  - wind ±1 m/s mean per axis plus a 0.5 m/s OU gust,
  - a constant force of ±0.03 N and torque of ±0.8 mN·m (a CG / trim error),
  - sensor noise.

  The ranges were scaled down after finding that the first ones (3 mN·m torque,
  2 m/s wind) asked for the whole pitch authority.
- **Validation:**
  - Flying `PosTinyMPC` through the nominal env reproduces `fig8.fly` exactly
    (0.484 vs 0.48 m rms, 0.716 vs 0.72 m max).
  - On randomized episodes (12 per row, the MPC given the true state):

    | randomization | start | MPC crashes |
    |---|---|---|
    | none | mild | 0/12 |
    | full | calm | 1/12 |
    | full | mild (the default) | 5/12 |
    | full | 60°, 2 rad/s, 1 m/s, 1 m offset | 9/12 |

    Each model parameter on its own is fine. The single-factor failures came only
    from the powertrain (motor R, pack R, cell voltage), via throttle saturation.
    The env is therefore hard enough that the hover-linearized MPC has clear room
    to be beaten.
- **Speed:** about 0.7 ms per step for one environment on CPU, and about
  1700 env-steps/s for a batch of 16 on CPU. The GPU hasn't been measured (it was
  busy).
- **Caveats:**
  - The plant forces float64, which is slow on consumer GPUs. A float32 check of
    the aero is needed before large training runs.
  - The reference gives the policy v_ref, while the MPC gets only the position
    reference. That favours the policy; give the MPC full-state references when
    comparing.

### RL plan, and where RAPTOR fits

RAPTOR (*a foundation policy for quadrotor control*) trains one small recurrent
policy over a very wide distribution of quadrotors. Per-airframe RL teachers are
distilled into the recurrent student, which then adapts in context, from its own
recent states and actions, to an airframe it has never seen. The recurrence
amounts to an implicit online system identification.

For us the question is narrower. We have a model, and we care about robustness to
*its errors* and to disturbances, not about having no model. So:

1. **First: an MLP with domain randomization** over the airframe's own uncertainty
   (the ranges above). This is the simplest thing at inference time, and with the
   MPC as baseline it is the main test.
2. **Then: the same with a GRU.** The memory buys what INDI's online G and an
   integrator buy: estimating effectiveness, trim and wind from recent history.
   Comparing (1) and (2) on held-out parameter draws shows whether the recurrence
   is worth it at our distribution width. A privileged critic that sees the
   episode's parameters (asymmetric actor-critic) is cheap and usually helps both.
3. **RAPTOR-style training only if we want the policy across designs.**
   `sim/wings/` and the design optimizer generate many airframes. Training a
   student across them would give one policy that survives design iterations
   without retuning, and in-context adaptation to a new build. That is a real
   benefit for a project whose airframe changes weekly, but it is a wider
   distribution than robustness needs. The teacher-student distillation it uses
   (privileged teacher, then a recurrent student) is also the usual fix if
   training (2) directly is hard.
4. **Forward flight and transitions:** extend the reference family (velocity
   commands, hover↔forward), with NMPC or flatness + INDI as the comparison.

**Trainer:** PPO in pure JAX (PureJaxRL-style, reading `cleanrl/ppo_continuous_action`
for reference), not added yet. It needs `optax`/`flax` added to `pyproject.toml`,
deferred while the design-optimization run uses this environment.

## 5b. Hover ↔ forward flight: the oblong figure-eight

**Result: flatness + INDI flies it.**
- **Path:** a hover lobe, a transition to wing-borne flight (11.8 m/s; nose down
  to −2° above the horizon), a turn, a transition back, and hover again.
- **Error:** 0.32 m rms / 1.46 m max over a 23.0 s lap (0.38 / 1.70 with the first
  model fit), 8 kHz physics, true state.
- **Waypoints:** 19, with the direction of travel pinned at the 45° crossing,
  along the long lobe's legs and at its far apex. The first plan (12 waypoints,
  free velocities) gave a fish-shaped lobe and flew at 0.56 / 2.44 m.
- **Reproduce:** `python -m sim.flat_indi.plan`
- **Animate:** `python -m sim.flat_indi.render --out flatindi_oblong.gif` (chase
  view and top-down).

Getting there took a chain of fixes, recorded here because each one was hiding the
next.

**The reference has to come from a planner, not be prescribed** (`sim/minsnap.py`,
as in Tal, Ryou & Karaman):
- **Waypoints:** a few, metres apart, none in the middle of a turn, with hover at
  both ends.
- **Position:** minimum snap, which through fixed waypoints is exactly the
  C⁶ degree-7 spline, so one linear solve per axis.
- **Yaw:** minimum yaw acceleration, coordinated at the waypoints.
- **Directions of travel** at chosen waypoints, as their manoeuvre design does.
  This makes the solve an equality-constrained QP (KKT) coupling the axes; with
  no directions it is the same spline.
- **Timing:** time-scaled by bisection to the fastest plan inside their feasible
  set. That set means the flatness attitude and thrust, the body rates, and the
  moment inversion all stay within the props' thrust at that inflow, 80% of
  elevon throw and 10 rad/s.

`sim/trajectories.Oblong8`, my first attempt, prescribed both the speed profile and
the turn shape. It is kept as a stress test but isn't a fair reference.

**Model fixes** (`sim/flat_indi/phi_model.py`), each checked against the plant:
- **Zero-lift angle.** Their model lives in a zero-lift frame, and I had set
  α₀ = 0. Our wing is cambered (fitted α₀ = −7°). At α₀ = 0 the model missed about
  1 W of lift at 11 m/s.
- **Fit envelope.** Fit over the angle of attack actually flown: anything in
  hover, pre-stall (≤ 8°) from 6 m/s. Fitting −30…100° at every speed let
  post-stall samples halve the lift slope.
- **Prop thrust with inflow.** T(rpm, v_axial), not their T = c_T·ω². Our small
  props lose most of their thrust at cruise; at 11 m/s the static map's rpm makes
  negative thrust. The motor equation at that inflow gives the PWM.
- **Airstream moments.** The airframe's own moment, as a function of the airstream
  (‖v‖·v_x, ‖v‖·v_z, ‖v‖·v_y, ‖v‖·ω, plus a constant), fitted with body rates in
  the samples. Their model has no wing moment and leaves it all to INDI. Pitch R²
  goes from 0.91 to 0.98, and the error at speed from about 1.5 to about
  0.2 mN·m. The controller cancels it on the current airflow (NDI) and INDI
  handles the remainder.

**Controller fixes** (`sim/flat_indi/controller.py`):
- **Branch-selection frame bug.** The φ-branch choice compared a NED vector with a
  y-up one. It flipped the attitude between upright and inverted whenever the
  heading moved.
- **Coordinated yaw through a reversing turn.** It must be followed continuously
  (2π unwrap). Unwrapping modulo π took the 64° short way across a 180° turn,
  leaving the span along the velocity mid-turn.
- **The flatness solve's pitch branch** (θ or θ + π) is chosen by continuity
  with the current nose, with T clipped at 0. Their rule picks T ≥ 0, but where
  the wing carries the weight the required thrust is about 0, and on noise that
  rule flipped the commanded nose by 180° while decelerating out of forward
  flight. Figure-eight results are unchanged, except one randomized episode now
  crashes late (4/12, same mean return).
- **No pinned-pose hold at the start.** INDI winds up against a pinned airframe.
- **Servo lead.** Command d + 0.5·τ·ḋ. This was the decisive control fix: the
  wing is statically unstable in pitch at cruise angles of attack (about 15 rad/s
  divergence at 10 m/s; strip model −4.5% margin, AVL −14%), and INDI through the
  60 ms servo has no phase lead, where a rate PID's D-term does.
- **Inner loop.** 40 Hz filters (the paper's 15 Hz costs phase), and attitude gains
  scheduled with airspeed: 60 / 12 in hover, 150 / 25 above 6 m/s.

Lap results at servo lead 0.5 (12-point grid, 2 kHz physics). Without lead, every
setting crashes at 9–10 s:

| filter | fast gains 60 / 12 | fast gains 150 / 25 |
|---|---|---|
| 15 Hz | crash at 15.3 s | ok, 0.58 m rms |
| 40 Hz | ok, 0.70 m rms | **ok, 0.54 m rms** |

Not done yet:
- Randomized robustness on this task.
- The flap-transient compensation.
- Sensor noise and state estimation (true state so far).
- The full-reference MPC on the planned lap crashes at 14.2 s (58%), in the
  wing-borne turn. Expected: it is linearized at hover. An NMPC or a
  speed-scheduled MPC is the comparison to make.

**Speed.** The controller is now numpy in its loop; it had been making eager JAX
calls at about 1 ms each. A lap takes seconds instead of 25 minutes.

### MPC with the full reference (`sim/mpc/ref_mpc.py`)

`RefTinyMPC` previews the reference over its horizon, through TinyMPC's linear cost
terms:
- position,
- velocity,
- the trim attitude tilted along the required force (capped at the tilt box),
- its rate,
- the integrator's path,
- the collective (PWM) that force needs.

With the position-only tune (q_p = 3·10⁴) the previewed reference drives the
actuators into saturation from the first step:
- 5 s lap: 0.31 m rms but 0.9 m height loss.
- 3 s lap: crashes in 0.16 s.
- Randomized episodes: 9/12 crash.
- A *converged* solve (100 iterations) crashes even the 5 s lap, so the truncated
  10-iteration ADMM had been acting as a regulariser.

Lowering q_p to 3·10³ gives 0.24 m rms / 0.48 m max on the 5 s lap with no height
loss, so it needs its own weights. `python -m sim.mpc.ref_mpc` grid-searches them:
- Best: q_p = 10³, q_v = 40, objective 0.650 (q_int barely matters).
- Position-only TinyMPC scored 1.28 on the same objective, and FlatINDI 0.639.
- These are now `RefTinyMPC.WEIGHTS`.

Result: same tracking as FlatINDI on the figure-eight, and the only controller so
far with no crashes on the randomized episodes (§6). Most of the gap to the
position-only MPC was the reference, not the control law.

## 5c. A recurrent policy vs FlatINDI on the oblong lap (PufferLib 4.0)

**Result: a 2-layer MinGRU trained with PPO in PufferLib beats FlatINDI on the
planned oblong lap (§5b).** Robustness was the target and tracking error the
tiebreak.
- **Inside the training range:** fewer crashes at every randomization scale
  (×1.0, true state: 1/48 against 9/48) and lower error (0.19 vs 0.36 m rms,
  0.41 vs 1.61 m max nominal).
- **Sensor noise:** the RNN is unaffected; FlatINDI crashes almost every
  episode.
- **Past the range** (×1.25–1.5): still fewer crashes than FlatINDI, though the
  survivors' error grows faster.

![RNN vs FlatINDI](rnn_vs_indi_oblong.png)

**Benchmark** (`python -m sim.rl.puffer.bench`):
- **Plant:** the JAX plant at 8 kHz that FlatINDI was developed on, not the C
  port the policy trained in. Policy inference is numpy; its observation and
  action mapping come from the env's own C code (`bench_lib.c`).
- **Lap:** plan.py's lap plus 1 s, from plan.py's start.
- **Episodes:** each draws a randomized plant at a scale *f* of
  `sim/rl/env.py`'s `Randomization`, the same ranges the C env trains on:
  - mass ±10%, inertia ±25% per axis, thrust ±5%;
  - servo τ ×/÷1.5, slew ×/÷1.3;
  - kv ±5%, motor R ×/÷1.2, prop inertia ×/÷1.3;
  - elevon effectiveness ×/÷1.3;
  - pack resistance ×/÷1.5, cell 3.7–4.2 V;
  - ESC delay 1–4 ms;
  - mean wind ±1 m/s per axis, plus a 0.5 m/s OU gust;
  - constant force ±0.03 N and torque ±0.8 mN·m;
  - sensor noise: gyro 0.05 rad/s, attitude 0.01 rad, position 0.02 m,
    velocity 0.05 m/s, rpm 200.
- **Crash:** position error > 5 m (oblong.fly's limit).
- **Two variants:**
  - **true state:** everything but the sensor noise, which is FlatINDI's
    development setting;
  - **+ noise:** everything.
- **Seeds:** 48 held-out episodes per cell (seeds 100–147; selection used
  seeds 0–11).

crashes / rms of the survivors (m):

| condition | FlatINDI | RNN (sweep trial 5, 200 M steps) | RNN (final, 600 M steps, `final600`) |
|---|---|---|---|
| nominal, true state | 0/1, 0.355 (max 1.61) | 0/1, **0.197 (max 0.63)** | 0/1, **0.193 (max 0.41)** |
| true state ×0.5 | 0/48, 0.40 | 0/48, **0.21** | 0/48, 0.21 |
| true state ×0.75 | 3/48, 0.46 | **0/48, 0.25** | 0/48, 0.24 |
| true state ×1.0 | 9/48, 0.45 | **2/48, 0.35** | **1/48**, 0.37 |
| + noise ×0.5 | 45/48, 1.05 | **0/48, 0.21** | 0/48, 0.21 |
| + noise ×0.75 | 48/48 | **0/48, 0.25** | 0/48, 0.25 |
| + noise ×1.0 | 48/48 | **2/48, 0.32** | 3/48, **0.31** |
| true state ×1.25 (24, beyond training) | 12/24, 0.57 | 7/24, 0.55 | **5/24, 0.44** |
| true state ×1.5 (24, beyond training) | 16/24, 0.52 | **12/24**, 0.95 | 13/24, 0.75 |

**Robustness against precision: wider training.** Two fine-tunes of `final600`
at ×1.5 randomization, 400 M steps each:
- **wide15:** the sensor noise also ×1.5.
- **wide15n:** the noise capped at ×1.0 (`noise_cap`).

Both buy robustness and give up tracking error. The same benchmark:

| condition | FlatINDI | final600 | wide15n | wide15 |
|---|---|---|---|---|
| nominal rms / max (m) | 0.36 / 1.61 | **0.19 / 0.41** | 0.40 / 0.78 | 0.57 / 1.39 |
| true state ×1.0 (48) | 9, 0.45 | 1, **0.37** | 1, 0.47 | **0**, 0.64 |
| + noise ×1.0 (48) | 48 | 3, **0.31** | **0**, 0.47 | **0**, 0.63 |
| true state ×1.25 (24) | 12, 0.57 | 5, **0.44** | 4, 0.56 | **3**, 0.77 |
| true state ×1.5 (24) | 16, 0.52 | 13, 0.75 | 9, 0.67 | **7**, 0.92 |

(crashes, rms of the survivors; ×0.5 and ×0.75 are crash-free for all three
RNNs.)
- **`final600`** is the one that beats FlatINDI on every axis inside the
  training range.
- **`wide15n`** has FlatINDI's nominal rms with half its max error, and it is
  much more robust past the range.
- **`wide15`** is the most robust and the least precise.

**Where the nominal rms comes from** (figure, left):
- In the hover lobe and along the straight legs FlatINDI is the more precise of
  the two (≈0.05 m against the RNN's 0.1–0.3 m).
- The RNN's lower rms and max come from the far turn at 11 m/s, where
  FlatINDI's error peaks at 1.6 m and the RNN's at 0.4 m.

**What breaks FlatINDI** (one factor at a time at ×1.0, 8 episodes each):
- Sensor noise crashes all 8. FlatINDI differentiates the gyro and rpm, and its
  40 Hz filters don't cover noise at these levels.
- Wind crashes 2. Model error, delay and the constant force/torque crash none.
- So the like-for-like comparison is the true-state rows: FlatINDI is very
  robust to model error, and the RNN is still ahead there.

**What broke the first RNNs** (same per-factor test): steady disturbances (the
constant torque and the mean wind) — a pure feedback law leaves an offset that
INDI's incremental form removes. A leaky integral of the position error in the
observation (τ = 2 s) took the C-env crash rate from 84% to 54% at the same
hyperparameters; the sweep did the rest.

**Environment** (`~/code/PufferLib-tailsitter`, branch `eric/tailsitter`,
`ocean/tailsitter/`):
- **Plant:** `plant.h` ports `sim/mpc/plant.py` and the strip + vortex-lattice
  aero of `sim/wing_jax.py`.
  - The per-wing constants come from `sim/rl/puffer/export.py`, evaluated
    there with the JAX code.
  - It matches the JAX plant to ~1e-7 in force and moment, and to ~1e-8 over
    0.1 s of steps, nominal and perturbed (`sim/rl/puffer/check_c.py`).
  - Physics runs at 1 kHz. FlatINDI flies the lap the same at 1, 2 and 8 kHz
    (0.35 / 1.60 m), and the policies transfer to the 8 kHz JAX plant.
  - About 150 k steps/s on 14 threads.
- **Task:** the planned lap, looped with a 1.5 s hover between laps; 12 s
  episodes.
  - Episodes start at a random phase from FlatINDI's nominal flight of the lap,
    with ±0.3 m, ±0.3 m/s, ±0.3 rad/s and ~6° of perturbation. 15% start where
    the benchmark starts.
  - The randomization above ramps from 0.2 to full scale over the first ~100 M
    steps.
- **Action:** elevons ±29° and PWM ±0.43 about the planner's **flatness
  feedforward**. This is the same model inversion FlatINDI's planner makes
  (`plan.flatness_profile`), turned into PWM through the prop and motor
  equations.
- **Observation (52):** what the FC has, with noise, in the measured body frame:
  - position and velocity error;
  - the reference velocity and acceleration, and the reference 0.2 / 0.5 / 1 s
    ahead;
  - gravity's direction and the rest of the attitude;
  - the flatness nose and belly;
  - the gyro and rpm;
  - the previous action and the feedforward;
  - the error integral.

  World-frame errors trained ~5× slower: a tailsitter's response to a world
  error flips between hover and wing-borne flight.
- **Reward:** scaled so returns stay O(1) (PufferLib clamps rewards to ±1).
  - Survival plus exp(−e/0.26 m) on position, plus velocity and attitude
    terms, less rate and action-rate costs.
  - A crash (> 3 m, > 30 rad/s, non-finite) is −1.

**Training:** PufferLib 4.0's CUDA PPO with the Muon optimizer.
- Muon needs a learning rate of ~0.005–0.02. At 5e-4 the policy didn't move.
- A Protein sweep of 6 trials at 200 M steps each. Its score is the C env's
  end-of-run eval at full randomization with noise: survived − 0.2·rms.
- **Trial 5** (score 0.90: 2.7% crashes, 0.33 m) was the jump, from trial 2's
  0.43. It used:
  - lr 0.0043, γ 0.9983, λ 0.982, replay ratio 2.7, clip 0.13;
  - horizon 128, minibatch 32768;
  - 2 × 256 MinGRU;
  - position scale 0.26 m, reward scale 0.045.

  These are the defaults in `config/ocean/tailsitter.ini`.
- The MinGRU state is zeroed at each episode end (a `RESET_STATE_ON_DONE`
  patch), as a deployed controller boots.
- Reproduce:
  - `./ts_train.sh NAME` (build: see `CLAUDE.md` / the memory note);
  - `ts_bench/bench_run.sh RUN_ID` for the benchmark.

**Caveats:**
- **Sim only:** sim-to-sim (C at 1 kHz to JAX at 8 kHz), on the plant both
  controllers were developed on. Real model error is not in either.
- **Feedforward:** the policy gets the flatness feedforward and a 1 s
  reference preview. FlatINDI gets the reference's p/v/a and Ω from flatness.
  Neither sees the randomized parameters.
- **Sensor noise:** FlatINDI was tuned on true state. A real FC filters the
  gyro, and an estimator smooths position and velocity, so its noise row is
  pessimistic. The true-state rows are the fair ones.
- **Not on the FC yet:** inference is a 52 → 256 matmul and two 768 × 256
  layers per 4 ms tick.

## 5d. Replacing the planner too: waypoint racing (PufferLib, `tailsitter_wp`)

**Result: without the planner the policy flies the lap faster but is much
less robust.** Here the policy sees only the next three of plan.py's sparse
waypoints, as in drone racing: no min-snap trajectory, no timing, no flatness
feedforward.
- **Nominal:** it flies the lap in 20.0 s against the planned 22.6 s.
- **Gate error:** 0.44 m mean, against FlatINDI's 0.09 m on the planned path.
- **Randomized:** it fails far more often (scale ×1.0: 20/24 against 12/24).

Robustness comes first, so planner + FlatINDI — or planner + the tracking RNN
of §5c — remains the better system.

**Benchmark** (`python -m sim.rl.puffer.bench_wp`, the 8 kHz JAX plant, true
state, held-out seeds):
- **Course:** one lap from the start podium through gates 1–18.
- **Gates:** each is a plane through a waypoint, normal to plan.py's pinned
  direction of travel or to the chord of its neighbours, passed within 1 m.
- **Scoring:** both controllers are scored through the same C gate code.
- **Failure:** a crash, or any gate crossed outside the radius.

| | planner + FlatINDI | RNN on waypoints (`wp5`, 400 M steps) |
|---|---|---|
| nominal: lap, gate error mean / max | 22.56 s, 0.09 / 0.55 m | **19.96 s**, 0.44 / 0.79 m |
| ×0.5: failed (24) | **3** (gate misses only) | 16 |
| ×1.0: failed (24) | **12** (7 crashes) | 20 |
| clean laps at ×0.5 / ×1.0 | 22.8 / 22.8 s | 21.8 / 20.7 s |

**Environment** (`ocean/tailsitter_wp`): the same plant, randomization and
sensor noise as §5c.
- **Observation (42), all in the body frame:**
  - the next three gates' positions, normals and nominal speeds;
  - velocity, attitude, gyro, rpm, the previous action.
- **Action:** elevons and PWM about the hover trim.
- **Reward:** progress toward the next gate, plus a gate bonus scaled by how
  central the pass is.
  - A miss costs 0.5 and is not fatal. Making misses fatal taught it to stay
    away from the planes and hover.
  - A crash (> 5 m from the leg, > 30 rad/s) is −1.
- **Starts:** 30% from the podium, the rest mid-lap from FlatINDI's flight.
- **Curriculum:** the gate radius shrinks from 3 m to 1 m over the ramp.

**What it took:**
- **Pure progress reward:** gives a kamikaze racer. At ~12 m/s average, with
  laps of ~18 s in the C env, it crashed in 96% of episodes. Most crashes came
  arriving at the hover lobe, a 1.4 m turn the planner flies at 1–3 m/s.
  - A heavier crash penalty did not help: γ = 0.998 is a ~2 s horizon, shorter
    than "too fast into the last legs".
- **Nominal speeds:** what made it work is the planner's own input besides the
  waypoints, its nominal speed per segment.
  - Each gate's speed goes into the observation.
  - Paid progress is capped at 1.2× the leg's speed (and at 11 m/s), with a
    soft penalty past 1.5× + 1 m/s.
  - Also γ 0.999.
- **Fine-tuning:** continuing `wp5` for another 400 M steps (`wp6`) collapsed
  to ~100% crashes. It was not tuned further: no sweep was run for this env.

**Open:**
- A Protein sweep (the tracking env's jump came from one).
- More gates of lookahead.
- A privileged teacher (the planned lap) distilled into the waypoint student: done, §5d-2.
- Or keep the planner and use RL only for tracking (§5c), which is the robust
  combination so far.

The build holds one env at a time. To retrain the tracking policy, rebuild with
`./local/build.sh tailsitter --float` (plus the flags in `CLAUDE.md` / the
memory note).

### 5d-2. Distilling the planner into the waypoint policy (DAgger)

**Result: distillation works.** A student that sees only the next three gates
and their nominal speeds, trained by DAgger from the §5c tracking policy
(`final600`: planned reference + feedforward), flies the lap in the planner's
time.
- **Accuracy:** about half the RL racer's gate error.
- **Robustness:** more robust than planner + FlatINDI at every scale. No
  planner runs at inference.

Same gate benchmark as above (`bench_wp`, 24 held-out episodes, failures =
crash or a missed gate):

| | planner + FlatINDI | RL from scratch (`wp5`) | **distilled student** |
|---|---|---|---|
| nominal: lap, gate error mean / max | 22.56 s, 0.09 / 0.55 m | 19.96 s, 0.44 / 0.79 m | 22.61 s, 0.23 / 0.43 m |
| true state ×0.5: failed | 3 | 16 | **0** |
| true state ×1.0: failed | 12 | 20 | **5** |
| + noise ×0.5: failed | 24 | | **0** |
| + noise ×1.0: failed | 24 | | **4** |

**How** (`~/code/PufferLib-tailsitter/ts_distill/distill.py`,
`ocean/tailsitter_wp/distill_lib.c`):
- **Two views of one state:** 2048 C envs (OpenMP) give both the student's
  waypoint observation and the teacher's tracking observation.
- **Each iteration:** a 2 s rollout.
  - A fraction β of the envs is flown by the teacher (β 1 → 0 over 40
    iterations); the student flies the rest.
  - The teacher labels every state with its action, mapped into the student's
    action space (elevons ±45° and PWM ±0.64 about the hover trim, to cover
    the feedforward's range).
  - The student is trained by BPTT (MSE on the actions) on the last 6
    iterations.
- **Scale:** 150 + 100 iterations, ~40 min on one GPU. The student is saved in
  PufferLib's weight format.
- **The one non-obvious step: re-phasing the teacher.** The teacher's
  reference is time-indexed.
  - A student running late leaves the teacher chasing a reference that is
    metres ahead. Those labels can't be inferred from gates, so the loss
    climbed and the teacher crashed.
  - Re-phasing the teacher's reference each step to the nearest point of the
    planned lap (−0.5 … +1 s) fixes that.
  - It is done only where the lap is flown at > 2 m/s. At a rest point the
    nearest point is "stay here", and the first student learned to wait on
    the podium (27–30 s laps).

**Caveat:** the student was distilled from one planned lap. It is the planner
compiled into a policy for *this* course. It has never seen another waypoint
set, and generalization to new courses is untested. That would need teachers
on many planned courses (the RAPTOR-style direction of §5).

## 5e. Wind limits (`python -m sim.rl.puffer.wind_stress`)

How much wind each controller survives on the oblong lap: the 8 kHz JAX plant,
true state, nominal parameters, 12 episodes per row.
- **Controllers:**
  - **INDI:** planner + FlatINDI;
  - **track:** planner + the §5c tracking RNN;
  - **student:** the §5d-2 waypoint student, no planner.
- **Wind:** a steady wind from a random horizontal direction, plus a 3-axis OU
  gust (std per axis, time constant τ).
- **Failure:** > 5 m from the planned *path*. The tracking figures are distance
  to the path, for the survivors.
- **Training range** of both RNNs: mean wind ±1 m/s per axis, gust std
  0.5 m/s (τ 0.5 s). Every row past that is out of distribution.

failed / 12 (mean, max distance to the path; time within 0.5 m):

| steady | gust std (τ) | INDI | track | student |
|---|---|---|---|---|
| 0 | 0.5 (0.5 s) | 0 (0.12, 1.15; 94%) | 0 (0.14, 0.45; 100%) | 0 (0.25, 0.71; 94%) |
| 0 | 1.0 (0.5 s) | 2 (0.24, 1.68; 89%) | 0 (0.20, 0.69; 95%) | 0 (0.27, 0.74; 92%) |
| 0 | 1.5 (0.5 s) | 6 (0.35, 1.94; 80%) | 9 (0.31, 1.29; 82%) | 5 (0.35, 1.24; 80%) |
| 0 | 2.0 (0.5 s) | 10 | 12 | 10 |
| 0 | ≥ 3.0 (0.5 s) | 12 | 12 | 12 |
| 2 | 0 | 1 (0.26, 2.19; 88%) | 0 (0.19, 0.70; 96%) | 0 (0.29, 0.73; 89%) |
| 4 | 0 | 2 (0.32, 2.26; 82%) | 7 (0.61, 2.53; 54%) | 4 (0.40, 1.58; 69%) |
| 6 | 0 | 12 | 12 | 9 (0.66, 3.04; 46%) |
| 8 | 0 | 12 | 12 | 12 |
| 0 | 1.0 (0.1 s) | 1 (0.26, 1.82; 87%) | 3 (0.21, 1.01; 95%) | 4 (0.32, 1.26; 86%) |
| 0 | ≥ 2.0 (0.1 s) | 12 | 12 | 12 |

**Reading:**
- **All three hit the same wall.** Survival collapses past ~1–1.5 m/s of gust
  per axis (peaks of 3–4.5 m/s) and ~4–6 m/s of steady wind. That is about
  where the airframe's authority runs out: a ~3.5 m/s belly wind already
  saturates hover pitch at full elevon (§5).
- **Inside the limit,** the RNNs keep the path tighter. Their maximum
  deviation is 0.5–0.7 m, against INDI's 1.2–2.2 m.
- **Near the limit there is no clear winner.** INDI survives steady 4 m/s a
  little better, the student survives 6 m/s steady and 1.5 m/s gusts a little
  better, and the tracking RNN degrades first.
- **Out of distribution:** these winds are outside what the RNNs were trained
  on. Their margin over INDI under model error and sensor noise (§5c) does not
  carry over to wind they never saw.

### 5e-2. Training in wind (`~/code/PufferLib-tailsitter/ts_wind.sh`)

**Result: training in wide wind moves the RNNs' limit past FlatINDI's, at a
cost in calm-air precision.**

**Recipe:**
- **Wind model** (`ocean/tailsitter/wind.h`): per episode, a steady
  horizontal wind U(0, 5) m/s from a random direction, ±0.5 m/s vertical, and
  an OU gust of std U(0, 1.5) m/s with τ U(0.1, 0.6) s. It ramps in with the
  randomization.
- **`track_wind`:** `final600` fine-tuned in that wind, 400 M steps.
- **`student_wind`:** the waypoint student re-distilled from `track_wind` by
  DAgger in the same wind, starting from `student3`, 120 iterations.

Same benchmark as §5e, failed / 12 (mean, max distance to the path; time
within 0.5 m):

| steady | gust (τ) | INDI | track_wind | student (§5d-2) | student_wind |
|---|---|---|---|---|---|
| 0 | 0.5 (0.5 s) | 0 (0.12, 1.15; 94%) | 0 (0.33, 1.44; 82%) | 0 (0.25, 0.71; 94%) | 0 (0.34, 1.27; 82%) |
| 0 | 1.0 (0.5 s) | 2 (0.24, 1.68; 89%) | 0 (0.38, 1.43; 78%) | 0 (0.27, 0.74; 92%) | 0 (0.35, 1.27; 80%) |
| 0 | 1.5 (0.5 s) | 6 | 2 | 5 | **1** (0.42, 1.69; 73%) |
| 0 | 2.0 (0.5 s) | 10 | 10 | 10 | **7** |
| 0 | ≥ 3.0 | 12 | 12 | 12 | 12 |
| 4 | 0 | 2 | **0** | 4 | **0** (0.38, 1.72; 74%) |
| 6 | 0 | 12 | 10 | 9 | **2** (0.65, 2.66; 54%) |
| 8 | 0 | 12 | 12 | 12 | **8** |
| 0 | 1.0 (0.1 s) | **1** | **1** | 4 | 2 |
| 0 | ≥ 2.0 (0.1 s) | 12 | 12 | 12 | 12 |
| 2 | 1.0 (0.3 s) | 5 | **0** | – | **0** (0.35, 1.26; 79%) |
| 4 | 1.0 (0.3 s) | 11 | 3 | – | **0** (0.46, 1.72; 68%) |
| 4 | 1.5 (0.3 s) | 11 | 11 | – | **8** |
| 5 | 1.5 (0.3 s) | 12 | 12 | – | **10** |

**Reading:**
- **Steady wind:** `student_wind` survives far more. It loses 2/12 at 6 m/s,
  where everything else loses 9–12, and it still finishes 4/12 laps at 8 m/s.
- **Gusts:** its limit moves only a little (2 m/s: 7/12 against 10/12).
  - The gust wall is near the airframe's authority: peaks of 4–6 m/s on the
    belly.
  - Sharp gusts (τ 0.1 s) are no better than INDI's. The 60 ms servos can't
    answer them.
- **Combined steady + gust,** where INDI fails almost everything from 4 m/s:
  the wind policies hold at 4 m/s + 1 m/s gusts (0/12 and 3/12 against 11/12).
- **The price:** tracking in light wind.
  - Mean distance to the path rises from 0.25 to ~0.35 m, and the max from
    0.7 to ~1.3 m. It is within 0.5 m ~80% of the time instead of 92–94%.
  - The same trade as the ×1.5 fine-tunes (§5c): a policy trained on a wider
    world flies more conservatively and less precisely.
- **The student beats its teacher.** It is better than `track_wind` in steady
  wind, perhaps because it flies the path by position rather than chasing a
  time reference that a strong headwind puts out of reach.

### 5e-3. Drift or crash? (`wind_stress --physical`)

Here drift is allowed. A crash is a ground strike (the lap flown at a given
height), a sustained spin (> 25 rad/s for 0.25 s), or a non-finite state.
Controllers:
- INDI;
- `student_wind`;
- `track_surv`: `track_wind` fine-tuned with a survival objective. Episodes
  end only on a ground strike, a spin or > 30 m off; the reward is mostly for
  staying up; the wind goes to 8 m/s steady and 3.5 m/s gusts.

**Results:**
- **At 10 m every failure is a ground strike, not a spin.** The controllers
  fall rather than drift.
- **The falls are in wing-borne flight,** at 5–10 m/s airspeed, not in the
  hover lobe. A 2–3 m/s vertical gust at that speed is 15–20° of angle of
  attack, beyond the stall margin.
- **The survival objective did not move the 10 m limit.** At 3 m/s it crashed
  8/8, like everything else.
- **With altitude to fall through, the falls are recoverable:**

crashed / 8 (gust std, τ):

| ground below the lap | INDI 2 (0.5 s) | INDI 3 (0.5 s) | INDI 2 (0.1 s) | student_wind 2 / 3 / 2 sharp | track_surv 2 / 3 / 2 sharp |
|---|---|---|---|---|---|
| 10 m | 5 | 8 | 7 | 3 / 8 / 8 | 4 / 8 / 8 |
| 30 m | 2 | 6 | 4 | 3 / 7 / 7 | 2 / 8 / 6 |
| 100 m | **1** | **1** | **1** | 1 / 6 / 3 | 1 / 4 / 2 |

- **INDI recovers best.** It loses 25–55 m and flies on.
- **The RNNs never trained a recovery.** Every training episode ended a few
  metres off or 10 m down, so they fall 80–100 m.
- **"Never crash" is a matter of altitude:** the airframe gets knocked down,
  not out.

Next levers, both untried:
- Train the survival policy with a deep ground (100 m) so it learns stall
  recovery.
- Plan the wing-borne legs faster in gusty conditions: the same gust is less
  angle of attack at higher speed.

### 5e-4. A wind-aware flatness planner + INDI

The phi model is written in air velocity. Planner and controller used to pass
the ground velocity, which assumes still air; now they can take the wind
(`FlatINDI.wind_now / wind_at / wind_lead`, `plan.flatness_profile(...,
wind=)`). Three rungs (`wind_stress --kinds indi_wa,indi_wf,indi_wft`):
- **indi_wa:** the current wind is known. Each step the aero model (force,
  moments, elevon gains, thrust at inflow, the online flatness solve) sees
  measured velocity − wind. Tracking stays on the ground.
- **indi_wf:** also the forecast (the episode's whole wind, smoothed
  zero-phase at 3 Hz because the flatness map differentiates it).
  - The reference attitude and its body-rate feedforward come from planned
    velocity − forecast.
  - The attitude command is solved for the wind 60 ms (a servo lag) ahead.
- **indi_wft:** also plan.py's time-scaling refit with the forecast airspeeds.

Same episodes as §5e-3, ground 10 m down. Crashed / 8 (mean / max distance to
the path of the survivors, m):

| steady | gust (τ) | INDI | indi_wa | indi_wf | indi_wft | student_wind |
|---|---|---|---|---|---|---|
| 0 | 1.5 (0.5 s) | 5 (0.45 / 2.5) | 1 (0.28 / 2.3) | 1 (0.20 / 1.4) | 1 | 0 (0.42 / 1.8) |
| 0 | 2 (0.5 s) | 5 | 3 | 4 | 4 | 3 |
| 0 | 3 (0.5 s) | 8 | 6 | 7 | 7 | 8 |
| 0 | 4 (0.5 s) | 8 | 8 | 8 | 8 | 8 |
| 0 | 2 (0.1 s) | 7 | 7 | 4 | 4 | 8 |
| 0 | 3 (0.1 s) | 8 | 8 | 8 | 8 | 8 |
| 2 | 1 (0.3 s) | 2 | 0 | 0 | 0 | 0 |
| 4 | 1 (0.3 s) | 4 | 2 | 0 (0.55 / 4.1) | 0 | 0 (0.41 / 1.7) |
| 4 | 1.5 (0.3 s) | 7 | 1 | 0 (0.73 / 4.6) | 0 | 5 |
| 5 | 1.5 (0.3 s) | 8 | 1 | 0 (0.91 / 5.7) | 0 | 6 |
| 6 | 0 | 8 | 5 | 0 (1.42 / 7.7) | 1 (0.69 / 4.1) | 0 (0.89 / 3.2) |
| 8 | 0 | 8 | 6 | 1 (1.09 / 8.0) | 1 | 2 (0.86 / 3.9) |

**Reading:**
- **Current wind:** knowing it does most of the work. Running the aero on
  air velocity takes steady + gust from 7–8/8 to ~1/8.
- **Forecast:** adds the steady-wind cases (6–8 m/s) and is the only thing so
  far that helps sharp gusts (7 → 4).
- **Wind-aware INDI vs the student:** it now matches or beats the
  wind-trained student almost everywhere, by far with steady + gust. The
  student still keeps the worst-case deviation lower in strong steady wind
  (2–4 m against 4–8 m).
- **The gust wall** (3–4 m/s at τ 0.5 s, 3 m/s sharp) stays even with the
  future known. The 3 Hz forecast smoothing removes part of a sharp gust; a
  sharper forecast is untried.
- **The time-scaling refit (`wft`)** only binds in strong steady wind. There it
  slows the lap 2–2.8× and halves the drift, without changing the crashes.
- **Noise:** 8 episodes a cell; differences of one or two are noise.

### 5e-5. Hill-climbing wind robustness (overnight 2026-12-06/07)

**Target:** zero crashes on the physical wind grid (`wind_stress --physical
--grid hard`: the ground 10 m below the lap, drift allowed).

**INDI variants** (`--indi NAME=JSON`, the five failing conditions, 40
episodes each; crashes):

| variant | crashes |
|---|---|
| wind-aware INDI with the forecast (`indi_wf`, 60 ms lead) | 16 |
| + thrust floor 0.5 / 0.8 of the weight | 39 / 40 |
| + PWM floor 0.3 | 17 |
| aero airspeed capped at 6 / 4 m/s | 18 / 18 |
| weathervane heading (`heading="air"`) | 29 |
| altitude-priority acceleration clipping | 18 |
| **30 ms wind lead** (`indi_vl3`) | **12** |

- **Thrust floor:** breaks wing-borne flight, where the right thrust is about
  zero.
- **Weathervane:** puts a hover-lobe crosswind on the wrong axis.

Traces of the wind-aware INDI's crashes show the hover lobe at −70 to −150°
of flow angle, with the elevons bang-bang and the thrust cut to its floor. The
model, shown the true airflow, extrapolates far outside its fitted envelope.

**RL with the oracle wind** (`TS_WIND_OBS`: the true wind now and 0.25 / 0.5 /
1 s ahead, body frame). Training:
- a survival objective: episodes end only on a ground strike, a spin or 30 m
  off, with mostly an alive reward;
- wind up to 8 m/s steady and 4 m/s gusts;
- fine-tuned from `track_surv`, its encoder padded with zero columns.

Crashes / 8 on the hard grid:

| wind | best INDI (`indi_vl3`) | oracle, 600 M (4.0) | oracle +1 B (5.0 GPU) | + path following, +1 B |
|---|---|---|---|---|
| gust 1.5 | 0 | 0 | 0 | 0 |
| gust 2 | 2 | 0 | 0 | 1 |
| gust 3 | 7 | 7 | 3 | 3 |
| gust 4 | 8 | 8 | 6 | 7 |
| sharp 2 (τ 0.1 s) | 2 | 4 | 3 | 1 |
| sharp 3 (τ 0.1 s) | 8 | 8 | 7 | 6 |
| steady 6 | 0 | 1 | 0 | 0 |
| steady 8 | 1 | 7 | 4 | 2 |
| steady 4 + gust 1.5 | 0 | 1 | 0 | 1 |
| **total / 72** | 28 | 36 | 23 | **21** |

- **Training length is the lever.** 1 B more steps took the 3 m/s gusts from
  7/8 to 3/8 crashes, so the gust "wall" of §5e was partly undertraining.
- **Path following** (`ref_sync`: the reference re-phased to the airframe's
  progress along the lap, where it is flown above 2 m/s) fixes the strong
  steady wind. The policy no longer chases a timetable a headwind makes
  impossible: steady 8 m/s goes 4 → 2.

**Speed: PufferLib 5.0 and a CUDA env.** Experiments got cheaper by porting
the env to PufferLib 5.0 (`~/code/PufferLib5`, branch `eric/tailsitter5`). 5.0
is a native C/CUDA trainer with CUDA-backend envs. The GPU env uses one warp
per airframe in the vortex-lattice aero and a float core generated from the
same CPU sources.

| | steps / s |
|---|---|
| 4.0, CPU env (14 threads) | ~150 k |
| 5.0, CPU env | ~130 k (needs `-O3` for nvcc: its default `-O2` overrides the host flags, 3× slower) |
| 5.0, GPU env, one thread per airframe | ~230–315 k |
| 5.0, GPU env, one warp per airframe | **~420–475 k** (env kernel alone ~800 k) |

- **Parity:** `final600` evaluates the same on the CPU and GPU envs (score
  0.920 / 0.919, crash 1.5 / 1.6%, 0.33 m).
- **5.0's PPO from scratch** matches 4.0: 0.908 at 189 M against 0.90 at
  200 M.
- **flashrl** was looked at and not used: toy-env benchmarks, a single
  unclipped policy-gradient step, and days-old code.

**Protein sweep and harsher fine-tunes (5.0 GPU env).** The sweep ran from
`oracle5_b` with 300 M steps per trial and swept PPO plus the reward
weights. After 19 trials, trial 1 was best:
- PPO: lr 6.5e-4, γ 0.9964, λ 0.938, replay 2.9;
- rewards: w_alive 0.18, w_pos 0.28, pos_scale 2.6.

Its hard-grid result was **8/72** (gust 3: 1, gust 4: 5, sharp 3: 2), and
**2/72** at 30 m. Then two fine-tunes from trial 1, with the same
hyperparameters:
1. `ft_r1_g5`: gusts up to 5 m/s, strengths drawn toward the maximum
   (`wind_pow` 0.5).
2. `ft_deep_long` (1 B steps, lr 3e-4, `wind_pow` 0.35, checkpoint at
   891 M):
   - the ground is drawn per episode from 10–60 m (`ground_max`);
   - 60 m of drift is allowed.

   The change came from a crash trace: after a ~30 m sink the earlier
   policy kept descending, out of its training distribution.

Final policy `ft_deep_long`, crashes per 32 episodes:

| wind | ground 10 m | 50 m | 100 m |
|---|---|---|---|
| gust 1.5 / 2 (τ 0.5 s) | 0 / 0 | 0 / 0 | |
| gust 3 (τ 0.5 s) | 3 | 0 | |
| gust 4 (τ 0.5 s) | 17 | 1 | **0** |
| sharp 2 / 3 (τ 0.1 s) | 0 / 10 | 0 / 0 | |
| steady 6 / 8 | 0 / 0 | | |
| steady 4 + gust 1.5 | 0 | | |

- **Below 3 m/s gust std, nothing crashes even 10 m up.** That is 0/192 over
  six conditions, including steady 8 m/s.
- **Given enough altitude, nothing crashes in any condition.** Gusts of 3 m/s
  need 50 m and gusts of 4 m/s need 100 m.
- Median max drift is ~3 m up to 2 m/s gusts, 7–8 m at 3 m/s and 10–15 m at
  4 m/s.

**What's left is the airframe, not the policy.**
- A survival-only fine-tune (w_pos 0.05, no velocity term) crashes as often
  as the tracking objective on the GPU eval: 13% vs 12.5% at 10 m. Reward
  balance is not what limits it.
- At full throttle from hover, the 77 g airframe accelerates upward at only
  ~3.4 m/s² (trims at 0.69 PWM, so T/W ≈ 1.35). Its climb rate levels off near
  4 m/s.
- The 4 m/s gust std applies to all three axes, so 8 m/s downdrafts are
  routine. The traces show full throttle and still sinking in the hover lobe.
- For scale, the MIL-F-8785C low-altitude model puts the vertical gust std
  at ~2.3 m/s even in *severe* turbulence. A gust std of 3–4 m/s on all three
  axes is beyond that.

Notes:
- `ts_evalw.sh MODEL BIN` is the GPU-env eval used for checkpoint selection.
  The in-process end-of-training eval after GPU training reports a crash rate
  of 1.0 regardless of the policy, so sweeps run with `eval_episodes=0`.
- A 2 B-step fine-tune at lr 2e-3 (`oracle5_c`) collapsed. Shorter fine-tunes
  with checkpoint selection were the method that worked.

### 5e-6. Realistic turbulence: Dryden, scaled by height

The 3-axis OU gusts above put as much turbulence on the vertical axis as on
the horizontal ones, with no altitude dependence. Real low-altitude
turbulence is different. The new model is MIL-F-8785C / MIL-HDBK-1797
low-altitude Dryden turbulence. It is the env's `wind_model 1` (`wind.h`) and
`wind_stress --grid dryden`; h is the height above the ground:
- **One knob, W20:** the wind speed 20 ft up, from a random direction.
- **Mean wind:** a log profile, W(h) = W20 ln(h/z0) / ln(20 ft/z0), with
  z0 = 0.15 ft. W20 = 8 m/s gives 8.8 / 10.6 / 11.4 m/s at 10 / 30 / 50 m.
- **Intensities:** σ_w = 0.1 W20, and σ_u = σ_v = σ_w / (0.177 + 0.000823
  h_ft)^0.4. That is ~1.9× σ_w at 10 m and ~1.6× at 50 m.
- **Length scales:** L_w = h and L_u = L_v = h / (0.177 + 0.000823 h_ft)^1.2.
  u uses a first-order filter; v and w use the Dryden second-order shape,
  (1 + √3 T s) / (1 + T s)².
- **Time constants:** T = L / V, with V = max(W(h_lap), 6 m/s): the airframe
  flies through a frozen field at about the lap speed.
- **Generation:** the gust is generated at unit variance for the lap height.
  Each step the mean wind and intensities are applied at the airframe's
  *current* height, so a sinking airframe sees less mean wind and stronger,
  shorter vertical gusts.
- **Ground:** the lap height below the lap, so flying higher buys margin but
  more mean wind.

The C stats test matches the analytic 1 s autocorrelations to ±0.01. The GPU
and CPU envs agree (crash 6.6 / 6.1% for `ft_deep_long`).

**Spec turbulence levels.** The spec calls W20 = 15 kt (7.7 m/s) *light* and
30 kt *moderate*. At W20 = 8 m/s, σ_w = 0.8 m/s. That is far below the 4 m/s
OU wall of §5e-5. The hard part in realistic turbulence is the mean wind.

Crashes / 16 (same seeds, ground = the lap height below):

| W20 | lap height | INDI (`indi_vl3`) | RNN `ft_deep_long` | RNN `ft_dryden` |
|---|---|---|---|---|
| 2 | 10 / 30 / 50 m | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 4 | 10 / 30 / 50 m | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 6 | 10 / 30 / 50 m | 5 / 6 / 3 | 0 / 1 / 0 | 0 / 0 / 0 |
| 8 | 10 / 30 / 50 m | 8 / 8 / 7 | 3 / 5 / 1 | 2 / 0 / 1 |
| **total / 192** | | **38** | **10** | **3** |

- **`ft_dryden`:** `ft_deep_long` fine-tuned for 500 M steps in Dryden wind
  (W20 ≤ 10, `wind_pow` 0.7, lap 10–50 m up, lr 3e-4). It has no crashes
  below W20 = 8.
- **Light wind:** INDI tracks tighter. At W20 = 2, its median max drift is
  0.8 m vs the RNN's 1.6–2.0 m.
- **From W20 = 6:** INDI crashes in a third to a half of the episodes.
- **W20 = 8 at 30–50 m:** the RNN doesn't crash but is blown 100+ m
  downwind. The mean wind there is 10.6–11.4 m/s, and the lap's hover lobe
  can't hold against it. Only 0–2/16 laps are finished from W20 = 6 at height.
- **On the old OU grid,** `ft_dryden` crashes slightly more than
  `ft_deep_long` (GPU eval 15.7% vs 12.5%). Pick the model that matches the
  weather.

### 5f. The policy inside Betaflight (SITL)

`ft_dryden` (§5e-6) runs as Betaflight firmware in SimITL. It flies the
oblong lap there as it does on the JAX plant.

**Where the code lives.** SimITL and Betaflight are on branch `rnn-policy`, in
worktree `~/code/flap_simulation-wt/_simitl_rnn`.
- **Firmware `flight/rnn_policy.c`:**
  - It ports the training env's observation, reference re-phasing and action
    mapping without the noise, plus the 2 × 256 MinGRU. It runs every 4 ms.
  - It hooks in where the tailsitter MPC did: after `mixTable` for the motors,
    and at the servo writes. It drives the elevons and motors directly.
  - It engages while armed in TAILSITTER ANGLE and anchors the lap where it
    engages.
- **State feed (SimITL `bf.cpp`):** every physics step it passes the
  simulator's true state in the training plant's frames. It is enabled with
  `RNN_POLICY=1`.
- **Data:** `sim/rl/puffer/export_bf.py` generates the weights and the lap.
  The lap is the env's own reference, read with the env's loader.

**Checks**
- **Host parity** (`check_bf.py`): the firmware code built for the host and
  the bench's path (the env's C observation + numpy MinGRU) get the same
  recorded states. Elevon differences are 6e-5° mean and 0.07° max (float vs
  double). The port also flies the JAX lap itself: 22.47 s, 0.48 m mean.
- **SITL** (`sitl_rnn.py`): it holds the hover trim at the lap heading through
  boot and 2 s of spool-up, then switches TAILSITTER ANGLE on at release.

| | lap | path distance mean / max |
|---|---|---|
| JAX plant (bench) | 22.22 s | 0.48 / 0.82 m |
| **Betaflight SITL** | **22.39 s** | **0.49 / 0.93 m** |

**Notes**
- **Eeprom:** the eeproms from before the INDI firmware reset to defaults on
  this build and won't arm. The driver builds a copy of
  `pod_abs_trim_indi_model.bin` with the replay's switches: arm on AUX1,
  TAILSITTER ANGLE on AUX2, INDI off.
- **Wind input:** SimITL has no wind, so the oracle-wind inputs are zeros,
  which is the truth there.

**Not ready for the real FC**
- **Weights:** the policy has 410k float weights, 1.6 MB. The STM32G473 has
  512 KB of flash.
- **Compute:** one step is ~140 µs on this desktop CPU (scalar, -O2). That
  extrapolates to several ms on a 170 MHz Cortex-M4F, over the 4 ms budget.
- **State:** the policy needs position, velocity and attitude. Betaflight has
  no position/velocity estimator good enough to feed it.
- **What that implies:** distill into a small policy (~64 hidden, ~30k
  weights, int8 possible), add an estimator (GPS + baro + accel), and train
  with that estimator's noise.

### 5g. Flying on the flight controller's sensors (GPS + IMU, no baro or magnetometer)

The FC has a gyro, an accelerometer and an HGLRC M100 mini GPS. The GPS is a
u-blox M10 at 10 Hz, switched to UBX for 3D velocity. There is no baro and
no magnetometer.

**The estimator: `ts_ins.h` (PufferLib5 `ocean/tailsitter`).** One header,
used unchanged by the training env, the bench and the firmware.
- **Sensor model:**
  - gyro and accelerometer with per-episode biases and white noise
    (vibration-level);
  - GPS every 25 control steps (10 Hz), 100 ms old;
  - GPS position error: a Gauss-Markov drift (0.8 m horizontal, 1.5 m
    vertical, τ 60 s) plus 0.2 m of white noise;
  - GPS velocity noise: 0.08 m/s horizontal, 0.15 m/s vertical.
- **Filter:** a 15-state error-state EKF (position, velocity, attitude,
  gyro bias, accel bias). It propagates the IMU at 250 Hz and corrects with
  GPS position and velocity: each fix is compared with the estimate from
  100 ms back, and the correction is applied now.
- **Height:** comes from GPS altitude, GPS vertical velocity and the
  accelerometer.
- **Heading:** comes from accelerations, i.e. GPS velocity against the
  integrated accelerometer. The lap is defined in the estimator's own frame
  and anchored at engage, so absolute heading never matters.

Over laps the estimate errs by 0.4–0.75 m RMS in position (0.25–0.55 m in
height), 0.09 m/s in velocity and 1–2° in attitude.

**What the estimate costs.** `ft_dryden` on the JAX Dryden grid, crashes / 96:

| | crashes |
|---|---|
| true state, oracle wind (§5e-6) | 3 |
| true state, no oracle wind | 19 |
| INS estimate (no oracle in flight) | 24 |

Most of the loss is the oracle wind, not the estimator. Without it, the
policy is blown off by strong mean winds (W20 ≥ 6).

**Retraining on the estimate.** Env flags:
- `ins=1`: the policy observes the INS estimate; reward and crashes stay on
  the true state;
- `ins_scale=2`: the sensor noise is randomized ×0.5–2 per episode;
- `oracle=0`: the wind observation is zeros.

Training:
- **Teacher `ft_ins`:** `ft_dryden` fine-tuned for 1 B steps in Dryden wind
  with these flags.
- **Student `student64`:** a 2 × 64 MinGRU with 29k weights, 14× fewer.
  `ts_distill5.py` builds it by DAgger compression; teacher and student see
  the same INS observation. That took 150 iterations, ~30 min.

| | GPU eval crash (W20 ≤ 8 / ≤ 4) | JAX Dryden grid, estimate: crashes / 96 |
|---|---|---|
| `ft_dryden` (oracle-trained) | 10.4% / – | 24 |
| `ft_ins` (2 × 256) | 6.1% / 0.2% | 18 |
| **`student64` (2 × 64)** | **5.2% / 0.2%** | **8** |

`student64` has no crashes for W20 ≤ 4. Its mean path distance is 0.8–1 m
at W20 = 2 and 1.5–2 m at W20 = 4. From W20 = 6 it survives mostly but is
blown off the lap.

**In Betaflight (SITL), on its own sensors.**
- **Estimator inputs:** the firmware runs `ts_ins.h` on Betaflight's own
  `gyro.gyroADCf` and `acc.accADC`, mapped from Betaflight body axes to the
  plant's.
- **GPS:** SimITL's `bf.cpp` emulates the M10 from the true motion with the
  same model and hands fixes to the firmware (`rnnPolicyGpsFix`).
- **Eeprom:** the SITL copy zeroes the real FC's `acc_calibration`. Its
  -4104-count z offset would otherwise bias SITL's ideal accelerometer.

| in Betaflight SITL | lap | path distance mean / max |
|---|---|---|
| 2 × 256, true state (§5f) | 22.39 s | 0.49 / 0.93 m |
| 2 × 256 `ft_dryden`, firmware INS | – | 0.67 / 2.37 m |
| **`student64`, firmware INS** | **22.11 s** | **0.49 / 1.03 m** |

The firmware's estimate errs by 0.3 / 0.17 / 0.22 m RMS (x / height / z).

**Toward the real FC**
- **Done:** inference is 7.9 µs per step on the host, 18× faster than the
  2 × 256 policy. The weights are 116 KB.
- **Lap table:** the reference (6126 samples × 22 floats, ~540 KB) is now the
  flash problem. The waypoint student (§5h) removes it. A tracking policy
  would need it downsampled: everything but one elevon step at the lap's end
  interpolates to < 1 mm at 10 Hz cubic, ~47 KB.
- **Hardware GPS:** `rnnPolicyGpsFix` needs UBX NAV-PVT NED mapped into the
  estimator frame. Its 100 ms latency should be checked against the real
  module.
- **Start-up:** the filter should run from power-up and converge on the
  ground; SITL starts it from the true state.
- **Speed:** the EKF on one GPU lane drops training from ~575k to ~420k
  steps/s.

### 5h. Waypoints only, and generalizing across courses

**The student sees gates, not a reference trajectory.**
- **Inputs:** the next 3 gates (position, plane normal, the plan's speed
  into each), plus velocity, attitude, body rates, rpm and its previous
  action, all from the INS estimate.
- **Outputs:** elevons and PWM about the hover trim.
- **Training:** distilled by DAgger from a tracking teacher. The teacher
  sees the reference, the student the gates, both of the same estimated
  state (`ts_wp.h`, `distill_wp_lib.c`, `ts_distill_wp.py`).
- **Firmware data:** only the gate list. The flight code needs no planner and
  no lap table.

**On the oblong lap.** `wp64` is a 2 × 64 MinGRU (28k weights) distilled from
`ft_ins`.

| on the INS estimate, no oracle wind | JAX Dryden grid: crashes / 96 | W20 ≤ 4: mean path distance |
|---|---|---|
| `ft_ins` (2 × 256, tracking) | 18 | |
| `student64` (2 × 64, tracking) | 8 | 0.8–2.0 m |
| **`wp64` (2 × 64, gates only)** | **6** | 1.0–2.4 m |

In the C env with wide wind, `wp64` crashes less than its teacher (0.10 vs
0.16 per 10 s flown), with gate error median 1.7 m against the teacher's
1.4 m.

**Random courses** (`sim/rl/puffer/courses.py`). Each course:
- **Shape:** a closed loop of 6–10 points on a jittered, rotated ellipse
  (15–35 × 6–15 m, ±2 m height), flown either way.
- **Ends:** a hover start and finish 4–6 m off the loop.
- **Speeds:** from a lateral-acceleration budget on the local turn radius,
  capped at 7–11 m/s.
- **Planning:** the same as the oblong lap (min-snap, time-fitted for
  feasibility). All 300 training courses (laps 17–72 s) and all 40 held-out
  courses (other seeds) were feasible, at ~70 s of planning per course.
- **In the env:** `$TAILSITTER_COURSES` with `course_mode` (0 the lap,
  1 random courses, 2 any) draws a course per episode. Reference pointers
  are per env, and gates per course.

**Generalist teacher, then student.** The tracker is reference-conditioned,
so one generalist plays the "track expert" for every course. Per-course
specialists weren't needed.
- **Teacher `ft_gen`:** `ft_ins` fine-tuned for 1 B steps on the lap plus the
  300 courses.
- **Student `wp64_gen`:** `wp64` distilled further from `ft_gen` over the
  courses.

Evaluation: W20 ≤ 4, INS estimate, no oracle wind; 12 s segments mostly
started mid-course, scored at each gate's plane on the true position.
Crashes were ≈ 0 for all.

| tracking rms (GPU eval) | 40 held-out courses | oblong |
|---|---|---|
| `ft_ins` (lap only) | 2.38 m | 1.60 m |
| `ft_gen` (lap + 300) | **2.10 m** | **1.52 m** |

| gate error | held-out: median / > 2 m | oblong: median / > 2 m |
|---|---|---|
| `wp64` (lap only) | 2.20 m / 54% | **0.90 m / 17%** |
| **`wp64_gen`** (300 courses) | **1.34 m / 30%** | 1.15 m / 24% |
| `ft_gen` (teacher, full reference) | 1.32 m / 33% | |

- **Generalization works:** on courses it has never seen, the waypoint
  student matches its full-reference teacher.
- **The lap-only student** flies unseen courses without crashing but misses
  gates by much more.
- **Cost:** generality costs ~0.25 m on the oblong.

**In Betaflight (SITL).** The firmware has a waypoint mode (`RNN_WP`,
`export_bf.py --kind wp`).
- **Gates:** the gate list is anchored where the policy engages. The next
  gate advances when the estimated position crosses its plane. The
  observation and action mapping are `ts_wp.h`'s.
- **Host parity:** against the bench's waypoint path, the max elevon
  difference is 8e-4° (`check_bf.py --kind wp`).
- **Cost:** 9.8 µs per step on the host. All the data is 108 KB (weights +
  19 gates), against ~650 KB for the tracking version.

| oblong lap, on Betaflight's gyro / accel + the emulated M10 | lap | path distance mean / max |
|---|---|---|
| tracking `student64` (§5g) | 22.11 s | 0.49 / 1.03 m |
| **waypoint `wp64_gen`** (the firmware's data) | **24.41 s** | 0.99 / 2.21 m |
| waypoint `wp64` (lap only) | gates 1–16 by 19.9 s | 0.62 / 1.25 m |

- **`wp64_gen` vs the JAX plant:** the same policy on the true state flies
  24.61 s, 0.95 / 2.31 m.
- **`wp64`'s last two gates:** these are the finish's slow hover gates. The
  firmware's gate counter (on the estimate) registered them and started a
  second lap; the true-position checker did not, within the estimator's
  ~0.5 m error. A waypoint policy with a looping gate list keeps lapping.
  Landing or holding at the finish would need a "stop" gate.

**What is left for hardware**
- The UBX NED mapping and EKF start-up (§5g).
- Course selection: upload the gate list per flight. Any feasible loop the
  planner can produce is in distribution for `wp64_gen`.

### 5i. The estimator: heading from a standing start, and wind

**Heading without a magnetometer (SITL).** SITL can start the firmware's
filter with its heading off the truth by `RNN_YAW0_DEG`, with
`RNN_YAW_SIGMA_DEG` as its prior. Everything else starts from the truth. The
policy is `wp64_gen`, flying the oblong lap in SITL on Betaflight's sensors.

| start heading error (prior σ) | error at 1 s | 3 s | 6 s | < 5° for good from | path mean / max |
|---|---|---|---|---|---|
| 0° (σ 180°) | −63° | −18° | 3° | 9.0 s | 0.93 / 1.94 m |
| 10° (σ 180°) | −51° | −19° | −16° | 9.0 s | 0.93 / 2.09 m |
| 30° (σ 180°) | −31° | −11° | −2° | 7.3 s | 1.00 / 2.21 m |
| 90° (σ 180°) | 69° | 50° | −7° | 14.9 s | 1.20 / 2.50 m |
| 180° (σ 180°) | −76° | 0.5° | 11° | 8.0 s | 1.07 / 2.18 m |
| 30° (σ 3°, overconfident) | 28° | 22° | −8° | 6.6 s | 0.94 / 2.23 m |

The converged-start reference is 0.99 / 2.21 m.
- **No crash from any heading.** The lap starts slowly around the hover
  point. Its first gentle accelerations let GPS velocity pull the heading
  in, within 3–15 s, before the fast legs.
- **A wide prior has a cost.** With σ = 180° even a correct start swings to
  −63° in the first second: noisy GPS updates spin the heading while it's
  barely observable in hover.
- **Better start-ups:** a yaw-hypothesis bank (PX4's EKF-GSF), or a moderate
  prior from a heading the pilot sets at takeoff.
- **Not tested:** a takeoff from the ground. SITL releases the airframe in a
  hover.

**Wind.** GPS + IMU alone can't see the air. Wind (the oracle input) was the
main loss when flying on sensors (§5g: 3 → 19 Dryden crashes). The filter
now estimates it as in ArduPilot EKF3's drag fusion (`ts_ins.h`
`ts_ins_aero`, env `wind_est=1`):
- **States:** 3 wind states (18 states in all), each a random walk.
- **Measurement:** every 20 ms the accelerometer's mean, body x and z,
  against a force model's specific force. The model's inputs are body
  airspeed = Rᵀ(v − w), thrust per side from the measured rpm, and the
  elevons. The Jacobian is by finite differences.
- **Update:** Schmidt-style, wind only. The full update let model error tilt
  the attitude estimate, 1.5° → 3–5.5°.
- **Policy input:** the estimate fills the policy's wind slots (now and all
  look-ahead slots).

**The force model matters most.** FlatINDI's phi model is fine for INDI
(feedback absorbs its error), but in flight its z specific force is biased
by +2 to +5 m/s² (std 2–4). Wind estimates from it were 1.2–4.5 m/s off.
`sim/rl/puffer/fit_force.py` fits an estimation model instead:
- **What it is:** linear in 16 features of body airspeed, thrust and
  elevons.
- **What it's fitted on:** the true specific force over closed-loop Dryden
  flights, i.e. the states the policy actually visits. It is stored as
  tailsitter.dat's `fmodel` record.
- **Held-out residual:** x 0.17 m/s², z 0.85 m/s², unbiased at every
  airspeed.
- **Resulting wind error:** 0.9–1.1 m/s RMS at W20 ≤ 4, which includes gusts
  the filter lags, and 1.5–1.8 m/s at W20 = 6.

**Results.** Dryden grid, on the estimate:

| | JAX Dryden grid: crashes / 96 | W20 ≤ 4: mean path distance | GPU eval W20 ≤ 8: crash / rms |
|---|---|---|---|
| `ft_ins` (no wind information) | 18 | 0.8–2.1 m | 6.1% / 5.13 m |
| `wp64` / `student64` (distilled, no wind) | 6 / 8 | 1.0–2.4 / 0.8–2.0 m | |
| `ft_dryden` + wind estimate (not retrained) | 4 | 0.7–1.1 m | 4.1% / 3.42 m |
| **`ft_westim`** (trained with the estimate, 1 B) | **5** (all W20 = 8) | **0.66–0.78 m** | **3.2% / 3.00 m** |
| `ft_dryden` + true wind (oracle, §5e-6) | 3 | | |

The wind estimate recovers nearly all of the oracle's benefit.

**In Betaflight (SITL).** The firmware fuses the same model on Betaflight's
accelerometer (`export_bf.py --wind-est`, `RNN_WIND_EST`). `ft_westim` flies
the lap at 22.10 s, 0.55 / 1.02 m.

**Caveat:** SimITL has no wind, yet the estimate reads 1.1 m/s RMS (max
2.7) of it. The model was fitted to the JAX plant's flights, and SimITL's
specific force and accelerometer path differ a little. On the real airframe
the model must be refitted to flight logs: accelerometer, GPS, rpm and
elevons with known-calm segments. That's the analogue of what Betaflight's
ad-hoc airspeed estimator is tuned on.

### 5j. The wind estimate in the waypoint student

`ft_westim` (§5i) was distilled into the gates-only student, keeping the
course generalization:
- **Teacher `ft_westim_gen`:** `ft_westim` fine-tuned on the lap plus the 300
  courses (~400 M steps, `course_mode=2`). On held-out courses it tracks at
  1.39 m RMS, against 2.10 m for `ft_gen` without the wind estimate.
- **Student `wp64w_gen`:** 2 × 64, 45 inputs: the 42 gate observations plus
  the INS wind estimate in the body frame (/5 m/s). It starts from
  `wp64_gen` with zero encoder columns for the wind. It was distilled by
  DAgger over the courses with the wind estimator on (`ts_distill_wp.py
  --wind-est 1`), 200 iterations.

| 40 held-out courses | W20 ≤ 4: crashes / 10 s, gate error median, > 2 m | W20 ≤ 8: same |
|---|---|---|
| `wp64_gen` (no wind) | 0.000, 1.34 m, 30% | 0.044, 1.65 m, 42% |
| **`wp64w_gen`** | 0.001, **1.01 m, 17%** | **0.022, 1.14 m, 25%** |
| teacher `ft_westim_gen` | 0.004, 1.07 m, 20% | 0.032, 1.11 m, 26% |

| JAX Dryden grid on the INS (+ wind estimate) | crashes / 96 | W20 ≤ 4: mean path distance |
|---|---|---|
| `wp64` (lap only, no wind) | 6 | 1.0–2.4 m |
| `ft_westim` (2 × 256, tracking, the lap) | 5 | 0.66–0.78 m |
| **`wp64w_gen`** (2 × 64, gates only, any course) | **1** | 0.86–1.31 m |
| `ft_dryden` + true wind (§5e-6) | 3 | |

- **Fewest crashes on the grid.** `wp64w_gen` has the fewest crashes of any
  policy so far, including the oracle-wind one. At W20 = 8 it gets blown
  far off but survives.
- **It tracks looser than the lap-specific tracker,** at the lap's slow
  finish especially.

**SITL** (the firmware's current data, `export_bf.py --kind wp --ins
--wind-est`, 109 KB): the oblong at 0.76 / 1.47 m path mean / max. It
passes 18 gates; the true-position checker misses the slow final gate as in
§5h. The phantom wind in calm SITL is 0.6 m/s RMS.

### 5k. On the airframe: MAVLink, a hand-launch start, the flight controller's budget

The waypoint student (`wp64w_gen`) as it goes on the real FC (field procedure: sim/fc/README.md,
"RNN policy + MAVLink: field guide").  Betaflight branch `rnn-policy` is now on upstream 2026.12.1,
which brought MAVLink as the radio protocol (ELRS MAVLink mode), the MAVLink mission protocol and a
flight plan store.

- **Flow.** QGroundControl on a laptop over the ELRS TX backpack's WiFi; the course is a MAVLink
  mission (absolute lat/lon, heights relative to home), read from the flight plan when the policy
  engages and converted into the INS's local frame (x west, y up, z north).  The pilot hand-launches
  in TAILSITTER ANGLE, flies until the INS reports settled, and engages with a switch of its own
  (BOXRNN, AUX2) near waypoint 0; the policy hands back on GPS loss, a degraded estimate, a lost
  heading or 25 m off the course.  State goes to QGC as STATUSTEXT, the INS to the blackbox
  (`debug_mode = RNN`).
- **No truth.**  The INS reads the IMU, the u-blox solution (NED velocity), the elevons through the
  servo model from the pulses actually written, the rpm from bidirectional DShot.  The actuator map
  comes from Betaflight's own config (servo middles; the right motor from the mixer), so the
  replacement board's swapped motors (`yaw_motors_reversed = ON`) map correctly.
- **Heading from a hand launch.**  An EKF started with a +-180 deg heading invents heading
  information (the bias-rate coupling rotates tilt errors into it; the linearization is invalid that
  far off), and one started 75-85 deg off settled there and never recovered.  So the INS starts as a
  gravity-referenced AHRS (any attitude, a fast pull toward the accelerometer for 5 s); the AHRS's
  1 s velocity changes are fitted to the GPS's (a rotation about the vertical, 8 s memory), using only
  windows with no throw or hard manoeuvre in them and once >= 5 excited windows agree; then the
  18-state EKF starts on that heading.  The same fit keeps running on the EKF's own attitude: it must
  confirm the heading before the INS reports settled, and > 20 deg off sends it back to the search.
- **The budget.**  The G474 has 512 KB of flash and a BMI270 at 3.2 kHz.  The weights are int8 with
  per-row scales (28 KB; SITL lap 0.73 / 1.89 m vs 0.73 / 1.83 float); the EKF's covariance updates
  use F's few non-identity blocks and a closed-form Joseph update (~5x less work, the same to float
  rounding); a policy step is spread over the PID loops in small units (INS predict; the GPS fix in
  two; the heading check; the force model in three; observation; encoder; each layer's rows in 12
  blocks, then its update; decoder), each loop running as many as fit 120 us by their measured costs
  (the FC self-test had fixed chunks up to 260 us).  The build keeps MAVLink, GPS, blackbox and the
  flight plan and drops OSD, CRSF, LED strip, VTX and the other protocols: 89 % of the 488 KB code
  region.

SITL (simitl-wing `flight`: a pilot model in TAILSITTER ANGLE, Dryden wind at the airframe's height,
the FC's DShot300 and loop rate, the M10 emulated into `gpsSol`):

- `python -m sim.fc.mavlink_sitl linktest`: RC_CHANNELS_OVERRIDE as the only RC, a relative-altitude
  mission refused before home, arming over MAVLink, a 19-item upload and readback, the switch's
  refusal -- all pass (on a SITL UART's websocket, without the ELRS framing).
- `python -m sim.rl.puffer.sitl_flight --mavlink`: hand launch, the course uploaded after arming in
  real time, heading found 20.7 s, settled 36.7 s, engaged at 40 s: 20 gates, miss median 1.33 m.
- Ten hand launches (45-90 deg from nose-up, W20 0-5 m/s, held-out courses): nine fly their course
  (gate miss median 1.6-2.1 m in true position, ~1.6 m of it the GPS's altitude drift); heading error
  at engagement < 3 deg in all; the tenth was refused (the pilot model had drifted 8 m from the start).

### 5l. The first field lap, in SITL: speed, chatter, faster distillation

The 2026-12-10 field flight (§5k) flew its 4-corner mission (gates 26-50 m apart) slowly, nose
half up, with a ~6 Hz motor oscillation.  SITL with the same course and switch timing reproduces
both: gate times 18.9 / 26.9 / 39.8 s against the field's 17.8 / 25.9 / 40.8 s, speed 4.6 vs
3.9 m/s, the same oscillation (6.3 Hz in the field, 5.8-6.3 in SITL; continuous in the field,
in bursts in SITL).  (The field log's elevon fields were Betaflight's unused ANGLE mix, not the
policy's pulses -- fixed in the firmware since.)

**Slow: the gate speeds, not the policy.**  The firmware gave a mission the training courses'
hover ends (1 m/s into gate 1 and the last, <= 2.5 m/s next to them), so a plain 4-corner loop
had 1-2.5 m/s at every gate.  The student flies the speeds it is given:

| C env, the Eastgate lap, no wind | speed | nose elevation | wing-borne (nose < 35 deg) |
|---|---|---|---|
| teacher, the planned reference | 7.2 m/s | 17 deg | 89% |
| student, the planned gate speeds (8.2 m/s) | 6.8 m/s | 19 deg | 82% |
| student, the firmware's old speeds | 4.9 m/s | 42 deg | 26% |

The firmware now flies a mission that does not end on its start as a loop: every gate's speed
from its turn with its neighbours around the loop (`courseSpeeds`; a mission ending on its start
keeps the hover ends).  SITL, the mission 7 m higher: 7.3 m/s median, wing-borne 94%, gates 1-3
in 12 s instead of 21, banked turns (bank 16 deg where a coordinated turn needs 18; before: 5 of 13).
At its own 3-9 m it flew into the ground before waypoint 0: the policy has no height-above-ground
input, training keeps the ground 10-50 m below, and at speed it passes gates up to ~3.5 m low.
Gates must be >= 10 m above home (sim/fc/README.md).

**Is slow safer?**  In strong wind, yes.  The same student on the same lap (W20 <= 4: 64 starts
anywhere on the lap; 6 and 8: 256 hover starts):

| W20 | gate speeds | crashes / 10 s | gate error median |
|---|---|---|---|
| <= 4 | planned / slow | 0.005 / 0.000 | 2.2 / 2.4 m |
| <= 6 | planned / slow | 0.038 / 0.009 | 2.7 / 5.8 m |
| <= 8 | planned / slow | 0.091 / 0.025 | 4.0 / 5.4 m |

Slow, thrust-borne flight crashes ~4x less at W20 6-8 (the crashes are gust stalls in wing-borne
flight, §5e-3) but tracks much worse; in light wind fast is as safe and tracks better.  The student
also follows scaled speeds (x1.25: 7.5 m/s, gate error 1.4 m but crashes x4 in calm air): the 9 m/s
cap is kept.

**Chatter: inherited from the teacher.**  The RL teacher's actions carry 4-9 Hz energy (elevon /
PWM 0.25 / 0.21 rms, tanh units); the student copies it (0.15 / 0.21).  Low-passing the outputs does
not help (it is a closed-loop oscillation: tau 40 ms doubles the gate error before it shrinks), and
a 9x larger action-rate weight in the teacher's reward barely does (0.23 / 0.16: with the sampled
actions the rate penalty is mostly the exploration noise's).  In the distillation it works:

| test40 held-out, W20 <= 4 (128 x 30 s) | gate error median / mean / > 2 m | crashes / 10 s | 4-9 Hz elevon / PWM |
|---|---|---|---|
| `wp64w_gen` (flown 2026-12-10) | 1.03 / 1.31 m / 17% | 0.003 | 0.150 / 0.209 |
| same recipe, +100 iterations | 0.98 / 1.30 m / 15% | 0.003 | 0.146 / 0.217 |
| + action-rate penalty 10 | 1.00 / 1.27 m / 16% | 0.003 | 0.080 / 0.093 |
| **+ penalty 30 (`wp64w_sm30`)** | **0.94 / 1.23 m / 16%** | 0.003 | **0.049 / 0.040** |
| + penalty 100 | 1.04 / 1.31 m / 18% | 0.005 | 0.022 / 0.019 |
| labels low-passed at 5 Hz (zero phase) | 0.96 / 1.23 m / 16% | 0.005 | 0.056 / 0.048 |

(`ts_distill_wp.py --smooth 30`: 30 x the mean squared change of the action between steps, added to
the imitation loss.)  At W20 <= 8 over 6144 x 10 s: crashes 0.020 / 10 s against 0.019 for the same
recipe without it (0.017 for `wp64w_gen`), penalty 100 0.039.  `wp64w_sm30` is the firmware's data
(43170c7a7, int8): SITL motor 4-9 Hz 0.02 rms against 0.09-0.12, the held-out and oblong SITL
flights as before (gate miss median 1.6-1.9 m), the FC self-test re-recorded.

![SITL, the Eastgate mission: before, loop speeds, loop speeds + the smoothed student](rnn_eastgate_sitl.png)

**Faster distillation.**  95% of a DAgger iteration was the CPU env's step (the vortex-lattice aero
in double, ~14K env-steps/s per core, ~108K on 16); the INS and wind are negligible.
- `distill_wp_gpu.cu`: the same library API with the envs on the GPU, the physics a warp per
  airframe as the PPO env, the gates and student observation generated from `ts_wp.h`
  (`gen_wp_gpu.py`), device-pointer calls so the rollout never leaves the GPU.  Same results as the
  CPU library (test40: identical at W20 <= 4, within noise at <= 8); ~520-600K env-steps/s.
- BPTT by a parallel scan (`MinGRUPolicy.seq`): MinGRU's gates depend only on the layer's input, so
  each layer is a linear recurrence, solved in log2(T) steps; the same gradients (1e-7).
- An iteration (2048 envs x 512 steps) 13 s -> 4 s; a 100-iteration fine-tune 22 -> 6 min; 8192 envs
  (4x the data) 9 s.  `gen_gpu.py` also marks the INS's `TS_INS_HOT` parts as device functions (they
  were host-only in the generated core since the firmware-budget split).

**Racing the gates directly (2026-12-12).**  PPO on the gate course itself (PufferLib5 `TS_GATE`,
`TS_GATE_PROC`: procedural loops, random-gate starts, no planner or reference, no gate speeds,
125 Hz; reward progress + a gate term linear in the miss, `w_alive x max(1 - d / 2 m, -3)`), with the
airframe's sideways body drag (`bodySideCdA`, pod_abs_trim 25 cm2; without it the policy flew the
Eastgate lap at ~50 deg sideslip) and sideslip DR (side drag x0.67-1.5, yaw stiffness, roll from
sideslip).  `gate_proc_v2` (3B, cloud) then `gate_proc_v3` (+30% hover-to-hover courses ending on a
held start, 4B warm; the firmware's data, betaflight 150e2ee37):

| | Eastgate (offline): speed, miss median / > 2 m, sideslip | test40 + held finish, W20 <= 4: gates, crashes / 10 s | Eastgate SITL (firmware), +7 m: speed, misses |
|---|---|---|---|
| `wp64w_sm30` (distilled, tracking) | -- | -- | ~7 m/s, lap 24 s |
| `gate_proc_v2` | 16.5 m/s, 0.88 m / 7%, 5 deg | 3.87, 0.055 | 16.4 m/s, 0.1-3.2 m |
| `gate_proc_v3` | 18.9 m/s, 0.88 m / 7%, 8 deg | 4.38, 0.051 | 18.4 m/s, 0.6-1.9 m, lap 8.9 s |

Most test40 crashes are on the return to a held start (v3: 28 of 39), and neither policy hovers
there: they swoop in and out ~5 m around it, nose swinging -30..+80 deg.  A hold reward after the
finish (`w_alive x 0.5/s x max(0, 1 - d / 3 m)`, PufferLib5 50f66eb3; `gate_proc_v4`, 2B warm from
v3 -- at v3's learning rate the warm start collapsed, 1/4 of it held) changed nothing (wander 8.8 m,
6 m/s): the course's home is 4-6 m past the loop's first gate, too short to brake from 15 m/s, and
the policies never learn a hover.  Hand over to the pilot at the end of the mission for now.

**Ending in a hover (2026-12-13/14).**  The racers above never stopped at a held finish: they loitered
and sank into the ground.  What did not help: a hold reward alone (v4), finish-practice starts with a
farther home (A), a stronger hold reward with a speed penalty (B), a one-hot [race, hold] task input
(TS_GATE_MODE, the PufferLib drone env's).  Nearly all of their "crashes on the return" were during the
hold -- slow, sinking, wing-borne loiters, free in training with the ground drawn 6-50 m below.  What
did, each warm from the last (PufferLib5 build flags, defaults off; lr 1.5e-4; new inputs zero in the
encoder):

| run | change | finish test crashes / 128 | hold 20-40 s after the finish | test40 crashes / 10 s |
|---|---|---|---|---|
| v3 | -- | 33 | loiter ~6 m, 6.5 m/s | 0.051 |
| C1 | the ground 5-12 m below a hover-to-hover course (GATE_HOLD_GROUND) | 57 | 4 m, 3.4 m/s | 0.059 |
| C2 | ~30% of episodes pure holds (GATE_P_H2H 0.5, GATE_P_FIN 0.6); hold score 1 / (1 + d / 1 m + 0.5 v) (GATE_HOLD_SHARP) | 32 | 3.2 m*, 2.8 m/s | 0.046 |
| C3 | + body rate in the score (GATE_HOLD_OM 0.5) | 26 | 2.9 m, 2.3 m/s | 0.039 |
| C4 | + the next gate's offset, fine: tanh(body offset / 2 m) (WP_FINE) | 23 | 2.4 m, 1.6 m/s | 0.035 |
| C5 | score scale 0.5 m, 3B | 14 | 2.0 m, 1.1 m/s | 0.026 |
| **C6** | 3B more | **7** | **1.8 m, 0.8 m/s** | **0.025** |
| C7 | the home in any direction (GATE_HOME_RAND), 2.5B | 14 | 1.9 m, 0.9 m/s | 0.044 |

(* C1-C2 from where the finish plane was crossed, the rest from the waypoint: `gate_analysis hold
--courses`.)  Eastgate unchanged throughout (~19 m/s, miss median 0.7-0.8 m).  `gate_C6` is the
firmware's data (betaflight 4f5c6d65d, `export_bf --fine`, RNN_WP_FINE).  In SITL it holds the finish
at 0.1-0.4 m/s calm and 1-2.5 m/s in 5 m/s wind, but ~2 m below it (not thrust: SITL hovers on less
motor than the plant; racing passes the gates only 0.5-0.9 m low), and in 3 of 8 flights it sank 5-9 m
on the slow last legs before the finish (an overshoot and turnaround in wind, a slow corner) before
recovering.  C7 aimed at those turnarounds but crashed one SITL lap.  Open: the slow-flight sink, the
SITL hover offset.

### 5m. RL for the pilot's modes: acro, hover angle, forward angle, and one policy for all of them plus waypoints

Can the recurrent policy replace Betaflight's rate PID (acro) and the two angle modes (TAILSITTER ANGLE in
hover, ANGLE in forward flight)?  And can one 2x64 MinGRU fly all three plus the waypoint racer, told the mode
by a one-hot input?  Code: PufferLib5 branch `eric/manual-modes` (998d9873) -- `ocean/tailsitter/ts_manual.cuh` (random
pilot, commands, rewards, the PID baseline), `-DTS_MANUAL` kernels in `tailsitter.cu` (with `-DTS_GATE` the
joint policy), scripts `ts_man_{train,eval,iter}.sh`, `ts_joint_{train,eval}.sh`; knobs are `MAN_*` env vars.

**The task.** A random pilot: stick segments of 0.2-2.5 s (30% centred, 15% full deflection, steps or
30-400 ms ramps), Betaflight's ACTUAL rates (centre 70, max 400 deg/s), angle limit 45 deg, throttle
0.55-0.85 in hover angle (with a pilot's climb-rate correction), 0.2-1 otherwise.  Acro tracks the commanded
body rates; hover angle tracks the up-vector of TAILSITTER ANGLE's roll/pitch and the stick's spin rate;
forward angle tracks ANGLE's roll/pitch with no sideslip.  The policy outputs elevons (trim +- 45 deg) and a
motor difference about the pilot's throttle (Betaflight's airmode shift); throttle stays the pilot's.  Inputs
(26): body rates, the up vector in body axes, air velocity in body axes, rpm, the previous action, the
commanded rates and up vector, throttle, the mode one-hot.  Reward: exp(-|error| / sigma) per axis minus a
linear term and an action-change cost; crash -1.  Training in the fast env (`TS_FAKE_INS`, coarse lattice,
1 substep), evaluation on the full lattice at 1 kHz, mean actions, 1024 envs x 10 s, full and half stick.

**The baseline** is Betaflight's PID run inside the env at every substep on the true rates, the PROFILE3 gains
of `sim/flat_indi/rate.py` and a retuned set (P/I/D/F x 3, 4, 2.5, 2.5), gyro and D-term lowpasses,
CUSTOMAIRPLANE mixer, level loop (P 5 deg/s per deg, PT3 50 Hz) for the angle modes.

**Results** (all under the joint policy's randomization, `ts_logs/man_jdr_table.txt`; full stick / half stick):

| acro | mean rate error, deg/s | roll / pitch / yaw (full) | crashes / min | elevon change, deg/step |
|---|---|---|---|---|
| PID PROFILE3 | 197 / 68 | 110 / 127 / 17 | 0.21 / 0.02 | 0.74 |
| PID retuned | 188 / 53 | 104 / 122 / 10 | 0.34 / 0.02 | 1.10 |
| RL acroG (250 Hz) | 166 / 47 | 84 / 100 / 50 | 0.11 / 0.03 | 1.56 |
| RL acroG_h2 (125 Hz) | **161 / 40** | 50 / 84 / 63 | 0.11 / 0 | 2.32 |
| joint2 (125 Hz) | 196 / 70 | 97 / 128 / 40 | 0.38 / 0.01 | 0.90 |

| hover angle | tilt error, deg | spin-rate error, deg/s | crashes / min |
|---|---|---|---|
| PID PROFILE3 | 14.0 / 4.7 | 55 / 14 | 0.01 / 0 |
| PID retuned | 12.6 / 3.8 | 47 / 9 | 0.01 / 0 |
| RL hangC | **8.6 / 3.7** | 99 / 9 | 0 / 0 |
| joint2 | 9.8 / 4.2 | 90 / 11 | 0.01 / 0 |

| forward angle | attitude error, deg | sideslip, deg | crashes / min |
|---|---|---|---|
| PID PROFILE3 | 15.5 / 7.9 | 18.0 / 11.6 | 0 / 0 |
| PID retuned | 13.2 / 7.7 | 17.1 / 9.8 | 0 / 0 |
| RL fangA | 12.3 / 7.7 | 11.4 / 10.2 | 0.12 / 0.09 |
| joint2 | **9.2 / 5.3** | **7.3 / 5.5** | 0.06 / 0 |

| waypoints (125 Hz, the joint env) | good gates / 10 s | gates / 10 s | crashes / 10 s | miss, m |
|---|---|---|---|---|
| gate_SW21 (zero-padded into the joint's inputs) | 4.50 | 4.71 | 0.002 | 0.76 |
| joint1 (from scratch, 250 Hz, 6B) | 0.08 | 0.44 | 0.27 | 6.4 |
| **joint2** (from SW21, 4B) | 3.95 | 4.54 | 0.021 | 1.21 |
| joint3 (joint2 + 4B at lr 2.5e-4) | 3.64 | 4.37 | 0.028 | 1.38 |
| joint4 (from SW21, 50% racing, racing reward x2) | 4.17 | 4.54 | 0.016 | 1.01 |

(joint4 pays for it in every manual mode: acro 201 / 79 deg/s, hover angle 10.4 / 4.9 deg, forward angle
13.5 / 6.3 deg -- the task weighting moves the joint along a trade-off; joint2 is the balanced point.)

What mattered:

- **The discount.** With the gate racer's gamma 0.9975 at 250 Hz acro RL was worse than PID (232 deg/s);
  gamma 0.99 / lambda 0.95 (a 0.4 s horizon -- tracking is myopic) took it to 198, clipping actions instead
  of tanh and a smaller motor-difference range (0.25, `MAN_DIFF`) to 163.  At 125 Hz the same horizon is
  gamma 0.98 / lambda 0.9.  The joint uses a state-dependent discount: 0.9975 / 0.976 where the waypoint
  one-hot is set (`PUF_GAMMA2`, `PUF_GAMMA2_COL` in `pufferl.cu` / `algo.cu`).
- **Warm-starting the joint from the racer.** From scratch, 6B steps learned the three manual modes but not
  racing.  SW21's weights with its input matrix zero-padded for the 26 manual inputs (and the joint run at its
  125 Hz: every task holds the action two control steps, `-DGATE_HOLD=2`; racing actions always tanh)
  reproduce SW21 exactly in the joint env; 4B steps of all four tasks from there (30% racing episodes,
  lr 4e-4) learned the manual modes and kept most of the racing.  More training (joint3) let racing drift
  further.
- **Hover spin and acro yaw** are where RL is behind the PID (2-5x the error): a weak reward term next to the
  big roll/pitch errors.  A per-axis reward (acroJ), more yaw authority and the 125 Hz rate didn't fix it.
- **The cost is activity and departures.** RL moves the elevons 1.5-3x as much per step as the PID, and the
  angle modes leave the envelope more often in stress tests (`ts_logs/man_stress.txt`: forward angle at
  1.5x DR, 8 m/s wind: RL 0.05 crashes / min, PID 0).

Status: the specialists beat Betaflight's PID on the angle modes and roll/pitch acro in sim; the joint policy
flies all four tasks, matches the PID in acro, beats it in both angle modes, and races at ~88% of SW21's good
gates with 10x its (still small) crash rate.  Not tried: a wider joint network (it cannot start from SW21),
mode switches into racing mid-flight (racing episodes start fresh), anything on the flight controller (the
manual modes read the INS's air velocity, so acro and angle would depend on GPS lock).

### 5m-2. Closing the gaps to the PID, and flying the manual modes without GPS

Where 5m's policies were behind Betaflight's PID -- acro yaw, hover spin, departures in the angle modes --
and whether the manual modes need GPS at all.  Everything here at 125 Hz (`-DMAN_HOLD=2`; better than 250 Hz
for acro: 161 / 40 vs 166 / 47 deg/s), evaluated as in 5m (full lattice, 1 kHz, mean actions, the joint's
randomization; full / half stick).  "Stress": randomization x1.5, wind to 8 m/s.  New knobs (env vars):
`MAN_W_YAW`, `MAN_K_LIN_B`, `MAN_K_CAP` / `MAN_RATE_CAP`, `MAN_NOGPS`, `MAN_P_ACRO`; build flag
`MAN_DEBUG_CRASH` prints the state at every crash (PufferLib5 d5e57d5d).  PID tables: `ts_logs/man_pid_h2b.txt`,
`ts_logs/man_stress_h2.txt`.

**What fixed what.**

- **Acro yaw:** the reward's yaw term was weak next to roll / pitch.  `MAN_W_YAW` 3 brought yaw to
  14.8 / 6.1 deg/s (PID 10.6-17 / 4.2-9.1) at some cost to roll / pitch; 1.5 is the balance (18 / 8).
- **Hover spin:** a stronger exp-term barely helped (89 -> 84 deg/s); the error was simply too large for the
  exp term's gradient.  A linear term on it (`MAN_K_LIN_B` 0.2, also on forward sideslip) took it to
  44 / 6.6 deg/s, below the PID's 45-53 / 9-13.
- **Departures.**  A manual-mode crash is a body rate > 30 rad/s.  The forward-angle ones (`MAN_DEBUG_CRASH`)
  were two thirds flat spins about body z driven by a full motor difference (~12 500 rpm apart), the rest
  pitch tumbles; the PID never spins because it damps yaw.  A dense penalty on any body rate above 10 rad/s
  (beyond every mode's commands; `MAN_K_CAP` 0.3) cut forward-angle crashes 10x (0.11 -> 0.011 / min, stress
  1.13 -> 0.063) with no loss of tracking.  Tumble starts helped alone (stress 0.23 -> 0.09) but training at
  the stress randomization made forward angle worse twice (0.21-0.38 / min); it helped hover once (0.023) but
  not on top of the cap (0.069).

**Best single-mode policies** (125 Hz):

| | acro deg/s (yaw) | crashes / min | stress: error, crashes / min |
|---|---|---|---|
| PID PROFILE3 / retuned | 195 / 68 (17 / 9), 184 / 52 (11 / 4) | 0.21 / 0.02, 0.36 / 0.01 | 210, 0.26; 199, 0.35 |
| acroC (yaw 1.5, rate cap) | 164 / 50 (22 / 9) | 0.15 / 0.05 | 179, 0.24 |

| | hover tilt deg | spin deg/s | crashes / min | stress: tilt, crashes / min |
|---|---|---|---|---|
| PID PROFILE3 / retuned | 13.4 / 4.7, 12.2 / 3.8 | 53 / 13, 45 / 9 | 0 | 15.5, 0.069 (retuned) |
| hangCL (spin linear, rate cap) | 9.5 / 3.7 | 45 / 7 | 0 | 12.2, 0.074 |

| | forward attitude deg | sideslip deg | crashes / min | stress: attitude, crashes / min |
|---|---|---|---|---|
| PID PROFILE3 / retuned | 14.6 / 7.7, 12.8 / 7.6 | 17.5 / 11.2, 16.3 / 9.4 | 0 | 21.2, 0.023 (retuned) |
| fangC (sideslip linear, rate cap) | 7.0 / 4.6 | 5.0 / 4.3 | 0.011 / 0 | 13.1, 0.063 |

**One network for the three manual modes.**  The same recipe with the mode one-hot and a mode switch every
2-6 s (`MAN_MODES=7`), 4B steps:

| manual joint | acro deg/s (yaw) | hover tilt deg (spin deg/s) | forward deg (sideslip) | crashes / min |
|---|---|---|---|---|
| mjA, 2 x 64 | 179 / 62 (26 / 11) | 8.8 / 3.2 (44 / 7) | 7.4 / 4.4 (4.8 / 4.2) | <= 0.15 |
| **mjB, 2 x 128** (102k weights) | **159 / 50** (24 / 9) | **8.1 / 3.1** (39 / 6) | **6.6 / 4.0** (4.5 / 4.0) | <= 0.10 |
| mjB, stress | 176, 0.10 / min | 10.5, 0.097 / min | 10.7, 0.057 / min | |

mjB matches or beats every specialist and the PID everywhere but acro yaw at full stick (24 vs 11-17 deg/s)
and the stress crash rates of the angle modes (0.06-0.10 vs 0.02-0.07 / min).  Width matters: the 64-wide
net lags in acro.  Adding gate racing to it is what broke the earlier joints: joint5 / joint6 (64 wide, from
SW21, with these fixes) lost accuracy in every manual mode and in racing, and more acro episodes
(`MAN_P_ACRO` 0.5) didn't help.

**All four tasks in one 2 x 128 network** (`jointW128`): trained from scratch (a 128 net cannot start from
SW21), racing half the episodes at SW21's discount (`PUF_GAMMA2` 0.9975 / 0.976), the manual modes with this
section's reward and rate cap, the PPO settings of SW21 / mjB (lr 1.3e-3, replay 3.05, clip 0.068), 8B steps,
~2 h on the 5060 Ti:

| jointW128 | full / half stick | crashes / min |
|---|---|---|
| acro deg/s (yaw) | **154 / 40** (44 / 16) | 0.02 / 0.01 |
| hover tilt deg (spin deg/s) | 8.5 / 3.1 (37 / 5.5) | 0.02 / 0 |
| forward deg (sideslip) | 6.6 / 4.3 (4.6 / 4.0) | 0 / 0 |
| racing: good gates / gates per 10 s, crashes / 10 s, miss | 4.37 / 4.61, 0.009, 0.87 m (SW21: 4.50 / 4.71, 0.002, 0.76 m) | |

The best acro of any policy, angle modes as good as mjB, and 97% of SW21's good gates (it had 3.72 already
at 1.6B steps).  Behind the PID: acro yaw (44 vs 11-17 deg/s; the yaw weight 1.5 is not enough here) and
elevon activity (2-3 deg per step vs the PID's 0.7-1.1).  Not yet stress-tested or trained without GPS.

**Without GPS.**  What the flight controller has with no fix: the gyro, the accelerometer and Betaflight's
attitude (imu.c: Mahony, Kp 0.25, no integral, the accelerometer used only within 0.9-1.1 g after a 10 Hz
low-pass, residual gyro bias ~0.3 deg/s).  `MAN_NOGPS=1` models that filter on the plant's specific force
and rates; the policy's attitude input and the PID's level loop both read it, and the accelerometer replaces
the GPS-derived air velocity among the inputs.  The filter's tilt error is ~3-4 deg in this flying (the
accelerometer is gated out through hard manoeuvres and turns).  The PID loses ~2 deg in both angle modes.

| no GPS | RL | PID PROFILE3 / retuned |
|---|---|---|
| acro deg/s (yaw), crashes | acroCN 173 / 56 (25 / 10), 0.09 / 0.10 | unchanged: 195 / 68, 184 / 52 |
| acro stress | 189, 0.22 / min | 210, 0.26; 199, 0.35 |
| hover tilt deg (spin deg/s) | hangFN 12.6 / 5.9 (45 / 8) | 15.2 / 6.3 (56 / 14), 14.2 / 5.7 (47 / 9) |
| hover stress | 14.4, 0.086 / min | 17.1, 0.109 (retuned) |
| forward deg (sideslip) | fangFN 11.1 / 8.2 (10.7 / 10.1) | 16.5 / 10.1 (18.5 / 12.8), 14.9 / 9.9 (17.4 / 10.6) |
| forward stress | 14.1, 0.15 / min | 22.6, 0.017 (retuned) |
| **mjBN** (manual joint 2 x 128, no GPS): acro / hover / forward | 170 / 58 (22 / 11), crashes 0.53 / 0.09; 10.5 / 4.8 (38 / 6); 8.9 / 6.0 (9.7 / 9.5) | as above |
| mjBN stress: acro / hover / forward | 186, 0.55; 12.7, **0.017**; 13.1, 0.097 / min | 199-210, 0.26-0.35; 17.1, 0.109; 22.6, 0.017 |

So the manual modes fly without GPS, still ahead of the PID on tracking, from one network too (mjBN, which
also departs least in hover).  Open: acro departures in mjBN (0.53 / min at full stick, the single-mode acroCN
0.09) and forward-angle departures under stress (0.10-0.15 vs the PID's 0.02).
Part of the no-GPS error is the attitude filter's own 3-4 deg, which no controller on it can remove -- a
better estimate (the INS's force model without GPS) would help both.

Not done: anything on the flight controller.  A 2 x 128 network is 3.5x the 2 x 64's weights and multiply-adds;
whether it fits the G473's budget at 125 Hz, or distils to 64, is untested.

### 5m-3. Beating both PIDs on every metric

The target: one learned policy per manual mode that beats **both** PID tunings (PROFILE3 and the retuned
one) on every reported metric -- overall and per-axis tracking, spin / sideslip, crash rate and elevon
activity -- at full stick, half stick and under stress.  Compute is the one thing allowed to be worse.
`ts_dom_run.sh` trains a candidate and `ts_dom_cmp.py` counts the metrics on which it fails to beat the
better PID; `ts_dom_verify.sh` rescores it on another evaluation seed (`TS_SEED`, 4096 envs).  A tie at
zero crashes counts as a pass, any other tie as a fail.  Every winner below passes all its metrics on
seed 0 (the standard evaluation), seed 1 and seed 20; seed 20 was not used to choose anything.

**The baseline changed first.**  Until 5m-2 the PID read the plant's true body rates.  Now the policy and
the PID read one simulated gyro (`MAN_GYRO=1`: truth + bias + noise per substep; the PID takes the raw
samples through its own 250 + 500 Hz gyro and 75 + 150 Hz D-term low-passes, the policy the gyro-filtered
rate), so the PID's D term sees real noise.  Its elevon activity rose to 1.1-1.3 deg per step (PROFILE3)
and 2-3.3 (retuned); every PID number below is this gyro PID, re-measured
(`ts_logs/dom/gpid{1,2}_{acro,hang,fang}.txt`).

**What it took** (each a measured fix; the knobs are env vars read in `tailsitter.cu`, documented in
`ts_manual.cuh`):

- *Matched randomization.*  The fast training binaries lacked the evaluation's `-DTS_DR_*` flags (sideslip
  model errors, a 4.0 V cell floor, mass / motor / battery spreads), so the policy never met the flat
  low-voltage falls that crashed it in evaluation.  Building them in removed acro crashes the fast env
  could not show.
- *Crash weight.*  The trainer clamps every step's reward to [-1, 1] (`src/pufferl.cu`), so a crash
  multiplier above 1 does nothing.  A smaller `--env.reward_scale` (0.005; forward 0.002) makes a crash
  worth 200-500 steps of tracking instead.
- *Yaw authority.*  The PID's yaw output reaches 0.47 PWM per motor (`BF_CYAW` x 500); the policy's
  differential (`MAN_DIFF`) was capped at 0.25.  At 0.47 acro yaw passed the PID's.  In forward angle the
  same cap caused the policy's flat spins at low throttle: in the traced crashes it held the largest motor
  difference it had, one motor at the PWM floor, while the yaw rate grew from 3 to 14 rad/s.
- *Half stick.*  A per-episode stick scale U[0.3, 1] (`MAN_STICK_LO`) so small commands are trained as
  often as large ones; half-stick tracking had lagged the PID's.
- *Wind at the spawn.*  Episodes start from race-course states regardless of the wind, so under stress a
  hover attitude can meet 12 m/s of crosswind.  Training in wind up to `w20_max` 8 (hover, acro) or 12
  (forward) brought the stress crash rates under the PIDs'.
- *Speed in acro.*  RL acro flew above 12 m/s 24% of the time (PID ~10%) and its crashes were high-speed
  pitch tumbles; an airspeed penalty (`MAN_K_SPD` 0.05 per m/s above `MAN_V_CAP` 12) brought acro crashes
  below the PIDs'.
- *Roll weight in acro.*  With roll and pitch weighted equally, acro roll tied the retuned PID (within 0.7%
  across seeds).  `MAN_W_ROLL` 1.5 trades some of pitch's 6% margin for a 2-3% one on roll.
- *No elevon low-pass in forward angle.*  The 40 Hz output low-pass that calms hover cost forward-angle
  spawn survival.
- *Width.*  2 x 128 everywhere (2 x 64 lagged in acro roll and in hover spin).

Tried without gain: a share of training episodes at the stress randomization (`TS_P_STRESS`), a residual
on the PID (inherits its shake), averaging checkpoints within a run or across fine-tunes, a 250 Hz
forward-angle policy (worse), 3B forward steps (worse), training forward angle from scratch at dr 1.5
(twice the spawn crashes).

**Hover angle -- `hS13`** (2 x 128, `MAN_K_LIN` 0.25, `MAN_K_LIN_B` 0.45, `MAN_W_B` 1, `MAN_SIG_B` 1,
`MAN_W_DU` 0.03, 40 Hz output low-pass, `MAN_K_CAP` 1, reward_scale 0.005, w20 8, dr 1.25).  Seed 0, in
parentheses PROFILE3 / retuned:

| hS13 | tilt deg | spin deg/s | crashes / min | elevon deg / step |
|---|---|---|---|---|
| full stick | **10.87** (13.39 / 12.14) | **41.6** (52.5 / 44.7) | 0 (0 / 0.014) | **0.99** (1.29 / 2.86) |
| half stick | **3.55** (4.63 / 3.73) | **6.8** (13.3 / 8.8) | 0 (0 / 0) | **0.93** (1.36 / 3.31) |
| stress | **14.18** (16.83 / 15.30) | **53.7** (67.8 / 60.0) | **0.020** (0.046 / 0.054) | **1.08** (1.28 / 2.63) |

Seeds 1 and 20 agree to within 0.1 deg tilt; the thinnest margin anywhere is half-stick tilt (-4.5 to -4.8%).

**Acro -- `aR2`** (`aG20`: 2 x 128, `MAN_DIFF` 0.47, `MAN_W_YAW` 5, `MAN_SIG_YAW` 0.5, `MAN_K_SPD` 0.05,
`MAN_K_CAP` 1, 40 Hz low-pass, `MAN_W_DU` 0.02, `MAN_K_LIN` 0.2, reward_scale 0.005, w20 8, dr 1.25; then
500M steps more at `MAN_W_ROLL` 1.5).  Seed 0:

| aR2 deg/s | overall | roll | pitch | yaw | crashes / min | elevon deg / step |
|---|---|---|---|---|---|---|
| full stick | **175.9** (194.2 / 183.7) | **96.6** (106.6 / 99.5) | **113.2** (127.3 / 120.6) | **9.88** (16.7 / 10.27) | **0.080** (0.21 / 0.34) | **0.69** (1.14 / 2.08) |
| half stick | **48.3** (66.7 / 52.1) | **26.1** (36.6 / 28.1) | **32.3** (43.3 / 34.5) | **2.79** (8.98 / 4.23) | **0.003** (0.011 / 0.009) | **0.63** (1.33 / 2.94) |
| stress | **191.8** (209.3 / 199.6) | **104.6** (113.9 / 107.3) | **125.6** (139.3 / 133.1) | **10.73** (17.98 / 11.12) | **0.112** (0.24 / 0.38) | **0.76** (1.29 / 2.17) |

Across seeds 0 / 1 / 20 the thinnest margins against the retuned PID are full-stick roll (-2.1 to -2.9%),
yaw (-2.4 to -3.9%) and the half-stick crash rate (0.003-0.004 vs 0.006-0.017 / min: a few departures in
4096 episodes).  Acro roll is where this airframe's authority runs out for both controllers.

**Forward angle -- `fF6`** (`fS34`: 2 x 128, no output low-pass, `MAN_K_CAP` 6, `MAN_W_DU` 0.02,
`MAN_K_LIN` / `MAN_K_LIN_B` 0.2, reward_scale 0.002, w20 12, wind_pow 0.5, 1000-step episodes, dr 1.25,
gamma 0.98 / lambda 0.9, 1.5B steps; then 400M at `MAN_DIFF` 0.47, then 400M at dr 1.5).  Seed 0:

| fF6 | attitude deg | sideslip deg | crashes / min | elevon deg / step |
|---|---|---|---|---|
| full stick | **7.46** (15.0 / 13.4) | **5.15** (17.7 / 16.7) | 0 (0 / 0) | **0.69** (1.33 / 3.27) |
| half stick | **4.74** (8.07 / 7.75) | **4.51** (11.4 / 9.6) | 0 (0 / 0) | **0.56** (1.28 / 3.28) |
| stress | **10.1** (25.2 / 21.9) | **7.41** (20.3 / 19.5) | **0.009** (0.014 / 0.017) | **0.77** (1.32 / 3.11) |

Tracking error is half the PIDs', sideslip a third, elevon activity half or less.  The stress crash rate
is lower on all three seeds (0.009 / 0.003 / 0.003 vs the better PID's 0.014 / 0.004 / 0.004), but those
are a handful of events.  Counted properly, it is a tie (next paragraph).

**Forward-angle stress crashes, counted.**  `ts_crash_count.sh` runs 8192 stress episodes per seed and
records each crash with its episode's draws (`MAN_DEBUG_CRASH`).  `ts_trace_dump.sh` with `MAN_TRACE_ENV`
/ `MAN_TRACE_T0` prints one episode per control step under the policy or either PID: same seed and env,
so the same commands, wind and draws.  Seeds 10-11 and 0-6 were used to choose between runs; seeds 20-29
were held out and run once for the finalist:

| crashes, 8192 stress episodes x seeds | 10, 11, 0-6 (choosing) | 20-29 (held out) |
|---|---|---|
| PID PROFILE3 / retuned | 53 / 49 | 70 / 71 |
| fS34 (`MAN_DIFF` 0.25) | 53 | |
| **fF6** | **41** | **69** |
| fine-tunes of fF6 (wider servo-lag randomization, elevon-rate penalty, rate cap 6 rad/s, 2-4x crash weight, a weight average of six) | 39-48 | |

The choosing-seed lead (41 vs 49) did not survive the held-out seeds (69 vs 70 / 71).  On those seeds:

| held-out crashes | at spawn, all three crash | at spawn, not all three | in flight |
|---|---|---|---|
| fF6 | 37 | 25 | 7 |
| PID PROFILE3 | 37 | 29 | 4 |
| PID retuned | 37 | 33 | 1 |

- **Shared spawn crashes.**  Over half are within 4-25 control steps of a spawn into strong wind, where
  no controller acts in time.
- **Spawn crashes not all three share.**  The policy survives more of these than either PID.
- **In flight it departs more often.**  The policy's in-flight departures are one mechanism.  At 20+ m/s
  and near full throttle, with slow servos (1.7-1.8x nominal) and weak elevons (0.72-0.79x), it answers a
  pitch error with full elevon and the pitch oscillation grows until it tumbles.  The PIDs, lower-gain,
  ride the same episodes out.  It recurs in the same episodes in every fine-tune tried.
- **The PIDs fail differently.**  They don't tumble, but they can sit in a stall for seconds: elevons
  pegged, the nose 110 deg off the command, sinking.  The crash metric doesn't count that.  The tracking
  error does, which is why their stress error is twice the policy's.

So hover angle and acro are strictly better than both PIDs on every metric, on three evaluation seeds.
Forward angle is strictly better on every metric of the standard evaluation and both verification seeds.
On a held-out stress crash count it is tied (69 vs 70-71), and the reason is known.  Not done this round:
a joint network (acro wants `MAN_DIFF` 0.47, hover was trained at 0.25, so it needs a per-mode
differential), the no-GPS variants, and anything on the flight controller.

### 5m-4. No-GPS acro, and one network for acro and the waypoints on the flight controller

The goal: a firmware image with learned acro that tracks the sticks with or without a GPS fix, and the
waypoint racer (which needs GPS), in one network on the switch.  So the acro observation has to do
without GPS: attitude from Betaflight's own IMU (`MAN_NOGPS=1`, a Mahony filter, Kp 0.25, as `imu.c`),
and the 10 Hz accelerometer in place of the air velocity.  The baseline is the same gyro PID on that
attitude (`gpidN1/2`).

**Plain RL is not enough without GPS.**  `aN2` (aR2's recipe, no-GPS observation, 3B steps) failed 9 of
the 18 metrics, crash rate 0.26 vs 0.19 / min at full stick among them.

**A privileged teacher plus a supervised loss is.**  The env runs a teacher network itself
(`ts_kman_teacher` in `tailsitter.cu`: a batched MinGRU, 16 envs per block).  The teacher is aR2, the GPS
acro policy, fed the GPS observation (INS attitude and air velocity) of the same state.  A `-DTS_BC_OBS`
build appends 5 columns to the observation: a weight and the teacher's four action means.  The trainer
(`PUF_BC_COL`, `PUF_BC_COEF` in `src/algo.cu`) zeroes those columns' encoder weights and gradients, so the
student never reads them, and adds coef · w · |mean − teacher|² to the PPO loss.  Putting the same
signal into the reward instead (`MAN_W_BC`) helped much less.  `aB1` (2 x 128, `MAN_L_BC` 1, otherwise
aR2's knobs, 3B steps) passes all 18 metrics on seeds 0, 1 and 20.  Seed 0, in parentheses the better
no-GPS PID:

| aB1 deg/s | overall | roll | pitch | yaw | crashes / min | elevon deg / step |
|---|---|---|---|---|---|---|
| full stick | **176** (183) | **97.4** (99.6) | **113** (120) | **9.78** (10.3) | **0.132** (0.189) | **0.68** (1.14) |
| half stick | **48.8** (52.3) | **26.6** (28.6) | **32.4** (34.2) | **2.83** (4.23) | **0** (0.011) | **0.63** (1.34) |
| stress | **193** (199) | **106** (108) | **126** (133) | **10.7** (11.1) | **0.175** (0.246) | **0.75** (1.29) |

**The joint network.**  It has to fit the flight controller: 2 x 96 int8 is 62 KB of weights, the
largest that fits (2 x 128 does not).  Training setup:

- Observation: the 26 manual inputs (no-GPS acro, plus the one-hot), then the gate racer's 45.  Each
  task zeroes the other's part.  The manual part must also be zero in waypoint episodes: the first runs
  froze its AHRS and gyro filters there, and the network learned from the stale values.
- Episodes: half acro, half waypoints (`MAN_MODES=9`, `MAN_P_WP` 0.5; 0.4 in the fine-tune below), with
  per-task discounts (`PUF_GAMMA2` on the waypoint one-hot).
- Teachers: aR2 on acro, the flown racer `gate_SW21` on the gate part, both through the loss.

From scratch (4B steps), `jB3` (2 x 96) failed 1 acro metric: half-stick pitch, 34.5 vs 34.2.  `jB4`
(2 x 64) failed 4.  Both matched SW21 on gates.

The training log's acro numbers are misleading here.  They read ~140 deg/s against aB1's ~70 because
the joint's episodes switch mode mid-flight, so its acro often starts from race speed.  Under the
evaluation flags, jB3 at 0.7B was already within 4 deg/s of aB1 per axis.

The fix was **aB1 as the acro teacher, fed the student's own observation** (`MAN_TEACHER_RAW=1`).  A
student that already beats the PIDs is a better target than the privileged aR2, whose GPS inputs the
student cannot see.  `jF3`: jB3 + 1.5B steps at `MAN_L_BC` 2, lr 0.0005.  It passes all 18 acro
metrics on seeds 0, 1 and 20, as float and as the firmware's int8 (per-row, fake-quantized):

| jF3 deg/s | overall | roll | pitch | yaw | crashes / min | elevon deg / step |
|---|---|---|---|---|---|---|
| full stick | **178** (183) | **97.9** (99.6) | **114** (120) | **9.73** (10.3) | **0.146** (0.189) | **0.68** (1.14) |
| half stick | **49.4** (52.3) | **26.7** (28.6) | **33.0** (34.2) | **2.85** (4.23) | **0** (0.011) | **0.64** (1.34) |
| stress | **194** (199) | **106** (108) | **127** (133) | **10.7** (11.1) | **0.195** (0.246) | **0.75** (1.29) |

| gate racing, full env, 2048 episodes | good gates / 10 s | crashes / 10 s |
|---|---|---|
| SW21 (flown), seed 0 / 1 | 4.184 / 4.082 | 0.004 / 0.005 |
| jF3, seed 0 / 1 | **4.210 / 4.106** | 0.004 / **0.002** |
| jF3 int8 | 4.186 | 0.004 |

**In the firmware** (`bf-rnn-hw`, branch `rnn-joint`):

- The joint data comes from `export_bf --joint --bc-cols 5`.
- A new box, RNN ACRO (permanent id 103), joins RNN.  The two act as one 3-position switch: off, acro,
  waypoints.  Any change hands back and re-engages afresh.  Acro needs only arming; the waypoints keep
  their INS checks.
- The acro observation is built from Betaflight's gyro, `rMat` up, the accelerometer through a 10 Hz
  PT1, rpm, `getSetpointRate`, and the throttle stick.
- In acro, a 40 Hz low-pass smooths the elevon outputs.
- `sim/rl/puffer/check_bf_joint.py` holds the port to the Python formula: observation difference
  3e-7, int8 vs float elevon 0.4 deg mean.

**SITL** (`sim/rl/puffer/sitl_acro.py`) runs a seeded acro pilot (`simitl-wing` plan rows: 2 = RNN ACRO,
3 = Betaflight's acro).  Each test flies both controllers on the same sticks, in alternating order,
from 150 m, with 20 s of TAILSITTER ANGLE between them.  SITL found three firmware bugs:

- The throttle stick read 0: this Betaflight's `rcCommand[THROTTLE]` is already 0-1, not a pulse width.
- The elevons were pegged: `-gyro.targetLooptime` negated a `uint32_t`, so the low-pass gain came out
  −1.7e38.
- The first acro engagement after power-up flew on stale rpm: the acro observation took rpm from the
  estimator's state, which updates only once the INS predicts.  It now uses the measured rpm.

`RNN_RECORD` (the firmware's per-step input/output dump) found the first and third.  Two traps in the
harness itself:

- Betaflight's yaw setpoint is the stick negated (`rc.c`), and the sim's (sp_roll, −sp_pitch, −sp_yaw)
  convention already accounts for it.
- SimITL's battery sags over a long flight: full-throttle rpm falls from 30.6k at 20 s to 13.5k at
  210 s.  So the tests now run two per flight, three flights at a time.

Twelve tests, mean |rate error| deg/s, nothing on the ground:

| SITL acro | roll | pitch | yaw |
|---|---|---|---|
| jF3 RNN ACRO (int8, on the FC code) | **14.5** | **18.9** | **1.3** |
| Betaflight acro, same sticks | 21.3 | 31.0 | 7.3 |

With `SIM_GPS_OFF=1` (no fix ever; the INS never leaves its heading search), both controllers' numbers
are identical to the last digit: neither acro path reads the GPS.

The waypoints in SITL (`sitl_flight`, hand launch, the lap):

| SITL lap | calm | W20 4 m/s |
|---|---|---|
| jF3 | 18 of 18 gates, miss median 1.38 m | 18 of 18, 1.57 m |
| SW21 | 17 of 18, 1.47 m | 18 of 18, 1.55 m |

`sitl_flight --then-acro 8` moves the switch from the waypoints straight to RNN ACRO after the lap.  Acro
engaged at the switch.  On the same 8 s of sticks from race speed, the RNN bottomed out at 47.9 m from
100 m and Betaflight's acro at 54.4 m.

**On the flight controller.**  The image is `sim/fc/firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex`
(flash 97%, RAM 85%; the 2026-12-20 image without `-timing` was built without its options: do not flash it).  The self-test recording `sim/fc/selftest/joint_lap_acro.bin` (the lap, then
6 s of RNN ACRO) passes against SITL (`rnn_selftest run --sitl --rec ...`).  Flashed 2026-12-24.  The 2 x 96
network (the flown racer was 2 x 64) overran its 4 ms step on the FC, and a late step's delay counted twice in
the INS's time step, 8-67 deg of heading error in SITL on the FC's timing (`RNN_UNIT_US`).  Both fixed: the
flights then match SITL's own timing (sim/fc/README.md).  The extra CLI
line puts RNN ACRO on the RNN switch's middle position: `aux 5 103 1 1300 1700 0 0` (AUX2: low off,
mid acro, high waypoints).

## 6. Comparison (same plant, same figure-eight, true state)

Run with `python -m sim.flat_indi.compare --random 12`. The figure-eight is 2 laps
on the nominal model. "Randomized" means 12 episodes of the RL environment's task
under its full randomization, with the default mild starts.

| controller | 5 s lap rms / max | 3 s lap rms / max (saturated) | randomized: crashes, mean return, median rms err |
|---|---|---|---|
| TinyMPC (tuned, position-only reference) | 0.48 / 0.72 m | 0.80 / 1.20 m (76%) | 5/12, 474 / 1500, 0.38 m |
| TinyMPC + full reference (tuned, `RefTinyMPC`) | 0.29 / 0.53 m | 0.36 / 0.84 m (27%) | **0/12, 791 / 1500**, 0.34 m |
| Flatness + INDI (tuned, p/v/a reference) | **0.20 / 0.51 m** | 0.45 / 1.14 m (37%) | 3/12, 704 / 1500, 0.23 m |
| Cascaded PID | run `python -m sim.mpc.fig8` | | |
| RL | not trained on this task (see §5c for the oblong lap) | | |

On the planned hover ↔ forward-flight lap (§5b), flatness + INDI completes it at
0.56 m rms; the full-reference TinyMPC crashes at 58%.
