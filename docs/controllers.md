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

## 5b. The oblong figure-eight: hover ↔ forward flight (`sim/trajectories.py`)

`Oblong8` is a horizontal figure-eight whose long lobe has to be flown wing-borne and
whose short lobe has to be flown in hover. It is built from curvature along the arc,
so its accelerations are set directly (defaults):

- **Short lobe:** 1 m/s, 0.6 m turn radius (1.7 m/s²).
- **Long lobe:** 57 m long. The speed goes from 1 m/s at the crossing to 11 m/s
  (the wing flies on its own at about 9 m/s) at ±3 m/s² along the straight legs,
  then a 12 m radius turn at 10 m/s².
- **One lap:** 30.5 s and 138 m, starting at the short lobe's tip.

Run it with `python -m sim.flat_indi.oblong` (nominal plant, true state, no
pinned-pose hold). The hold `fig8.fly` uses makes INDI wind up against the pinned
airframe whenever the reference starts in motion.

First results (one lap; all crash so far):

| controller | flown | notes |
|---|---|---|
| TinyMPC (position only) | 4.9 s | |
| TinyMPC + full reference (tuned weights) | 18.2 s (60%) | The furthest so far. Reaches 14 m/s, overshooting the 11 m/s reference, and pitches nose-down to −89°: it is lost in the fast turn, 1.5 m rms until then. |
| FlatINDI, heading fixed at the start's coordinated heading | 14.7 s | Tracks the hover lobe, the crossing and the acceleration to 11 m/s within 1–10 cm. Loses it in the 11 m/s turn. The nose stays 60–75° above the horizon, so it is still thrust-borne and partly sideways: it never transitions. |
| FlatINDI, coordinated heading (span ⟂ velocity) | 1.3 s | The hover lobe spins the heading at the turn rate (1.7 rad/s). |
| FlatINDI, heading blended fixed → coordinated over 2–6 m/s | 11 s | Diverges during the ~90° heading change the blend asks for while accelerating. |
| same, but hovering at the long lobe's outbound heading | 5 s | Puts the hover lobe's turn on the weak, elevon-only belly/back axis; the elevons saturate. |

What this says so far:

- **Heading is the crux.** The flat output ψ has to change by about 90° between the
  hover lobe and the wing-borne lobe, and it must do so slowly, while the airframe
  isn't also accelerating hard. A heading with a limited rate, or turning during the
  low-speed part of the crossing, is the next thing to try.
- **The model fit at speed** (0–12 m/s) is weak on pitch (R² 0.24). The
  wing-borne turn is where that should show.
- **This airframe has little margin.** Thrust-to-weight is about 1.46, and the
  paper's aircraft had much more. Hover → 11 m/s at 3 m/s² may simply need a
  gentler `a_along` or `V_fwd`; the trajectory exposes both.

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

## 6. Comparison (same plant, same figure-eight, true state)

Run with `python -m sim.flat_indi.compare --random 12`. The figure-eight is 2 laps
on the nominal model. "Randomized" means 12 episodes of the RL environment's task
under its full randomization, with the default mild starts.

| controller | 5 s lap rms / max | 3 s lap rms / max (saturated) | randomized: crashes, mean return, median rms err |
|---|---|---|---|
| TinyMPC (tuned, position-only reference) | 0.48 / 0.72 m | 0.80 / 1.20 m (76%) | 5/12, 474 / 1500, 0.38 m |
| TinyMPC + full reference (tuned, `RefTinyMPC`) | 0.29 / 0.53 m | 0.36 / 0.84 m (27%) | **0/12, 791 / 1500**, 0.34 m |
| Flatness + INDI (tuned, p/v/a reference) | **0.20 / 0.49 m** | **0.44 / 1.12 m (14%)** | **3/12, 684 / 1500, 0.24 m** |
| Cascaded PID | run `python -m sim.mpc.fig8` | | |
| RL | not trained | | |
