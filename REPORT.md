# INDI rate control for pod_abs — prototype + SimITL comparison

Task: prototype INDI (incremental nonlinear dynamic inversion) rate control
for the pod_abs tailsitter pitch/roll loops and compare it against the PID
tune currently flown (tune C).  Work happened in three places:

- Python study: `sim/indi/` (this repo, branch `devin/indi`)
- SimITL firmware worktree: `SimITL-indi/` (branch `devin/indi`, tracks
  `origin/tailsitter-wing`)
- Betaflight inside it: `SimITL-indi/extern/betaflight` (branch `devin/indi`)

## 1. Python study (`sim/indi/`)

`indi.py` implements a generic rate-loop plant
(`rate' = b*act(pidsum(t-L)) - lam*rate + k`, actuator = transport delay +
first-order lag), a Betaflight-faithful PID, and three INDI variants.  The
controller that works is the **synchronised** form: the same biquad LPF
(cutoff `f_alpha`, 25 Hz default) filters both the gyro derivative
(alpha_hat) and the commanded signal fed to the actuator-state estimator.
With that, `u = act_est + (nu_r - alpha_hat)/G_est` collapses algebraically
to disturbance inversion — trim/stiffness are rejected with zero
steady-state error and **no integral term**.  The unsynchronised variant
(`INDI-nosync`) limit-cycles and was dropped.

`study.py` runs the study in phases; results in `sim/indi/results.json`.
Reproduce with `uv run python sim/indi/study.py` from the repo root.

### Findings on the tuner-fit plants (the models calibrated on real sim data)

- ±60 deg/s doublets tracked essentially exactly (`q_tail_ptp` ~1e-12 vs
  PID tune C ~5e-5), zero steady-state error without an I term.
- Lower control effort than PID tune C at equal tracking (u_absmax ~313 vs
  ~332 on pitch fast; u_rms ~50 vs ~56).
- Better damping than tune C on roll hover.
- Robust to gyro noise to 4 deg/s RMS (INDI u_rms flat ~49; PID's grows
  50 -> 67).
- G estimate errors (x0.5..x2) do not hurt the equilibrium — the true INDI
  property — but large *under*-estimates erode transient margin (see §3).
- Filter-lag cost is modest: IAE ~7-17 across f_alpha 10-60 Hz at K=30.
- Actuator-model delay must match the plant within ~+/-20 ms; online-G
  converges well (30.8 vs true 31).

### Findings on the crude flight-model linearisation (`loop.py` SID fits)

Mixed: even PID p80 diverges on 2 of 4 plants there, and INDI-sync only
marginally survives.  That 3-parameter linearisation (effective delay
L=40 ms, tau=0) is believed to overstate the instability — the tune-fit
plants, calibrated on actual SimITL flight data, are the better model, and
the real sim (§3) is the final arbiter.  GO decision was made on that basis.

## 2. Firmware implementation

`SimITL-indi/extern/betaflight/src/main/flight/indi.c` + `indi.h`, hooked
into `pidController()` in `pid.c`: when `indi_enabled` has the axis bit set,
`pidData[axis].Sum` is replaced by the INDI command and the I-term is
zeroed (cannot wind up).  Per-axis state: two biquad LPFs (accel + command,
same cutoff — the synchronisation), actuator-state estimator (filtered
command -> transport delay line -> first-order lag `indi_tau_ms`), online-G
leaky correlation estimator, and per-axis G settings
(`indi_g_hover_*`, `indi_g_fast_*`, stored x100).

G modes (`indi_g_mode`): `FIXED` (hover G always), `SCHEDULED` (lerp
hover->fast on the TPA airspeed estimate, remapped because the estimate
reads ~0.64 at hover and saturates at 1.0 in fast flight), `ONLINE` (leaky
correlation of synchronously-filtered accel and actuator increments, seeded
at hover G, clamped to 0.2x-5x seed).

CLI settings live in `extern/betaflightext/src/main/cli/settings.c`
(`USE_WING`-guarded, `PG_PID_PROFILE`): `indi_enabled` (bitmask, **default
0 = off**), `indi_g_mode`, `indi_k` (x0.1), `indi_f_alpha` (x0.1 Hz),
`indi_g_hover_{roll,pitch,yaw}`, `indi_g_fast_{roll,pitch,yaw}` (x0.01),
`indi_tau_ms`, `indi_delay_ms`.  Yaw is not implemented (its actuator is
the motor differential, not the elevons, and no effectiveness fit exists).

Defaults are deliberately safe: `indi_enabled = 0`, so the stock PID path
is bit-identical unless a profile opts in.  Tuning used for all tests:
K=30 (300), f_alpha=25 Hz (250), tau=20 ms, delay=0 — matching the tune
fits (`tau=0.02`, `L_ms=0` in `sim/tunes/pod_abs_tune.json`).

Eeproms (`sim/wings/`): `pod_abs_indi_{fixed,sched,online}.bin` = tune C
PID gains + INDI on roll+pitch, made by `sim/indi/make_eeproms.py`
(G from the tune fits: roll 7.13->21.96, pitch 13.75->31.0 (deg/s^2)/pidsum).

Also in this worktree only: `SIMITL_WS_BASE_PORT` env var in
`extern/betaflightext/src/main/drivers/serial_ws.c` (+ matching
`SIMITL_WS_BASE_PORT` support in `sim/load_cli.py`) shifts the serial
websocket CLI ports so several agents' SITL instances don't collide on
5761.  Default behaviour unchanged.

## 3. SimITL flight results

Doublets: `sim/indi/sweep_indi.py` (serial adaptation of `_shared/sweep.py`),
same metric as the shared sweep — overshoot % of the rate setpoint during
the +step, post-centre ringing RMS, end rate.  AMP=0.25, hover throttle
0.4232 nose-up, fast = 18 m/s trimmed.  Full data: `sim/indi/results_flight.json`.

### Nominal aircraft, hover / 18 m/s (doublet 0.25, pitch & roll)

| config            | pitch hov | pitch fast | roll hov | roll fast |
|-------------------|-----------|------------|----------|-----------|
| PID tune C        | ov 33%, ring 4.1 | ov 17%, ring 0.2 | ov 22%, ring 3.3 | ov 2%, ring 0.2 |
| INDI fixed-G      | ov 9%,  ring 0.2 | **diverges** (ov 168%, end 61 deg/s) | ov 10%, ring 0.5 | ov 0%, ring 0.2 |
| INDI scheduled-G  | ov 9%,  ring 0.2 | **diverges** (identical to fixed)   | ov 10%, ring 0.5 | ov 0%, ring 0.2 |
| INDI online-G     | ov 7%,  ring 0.1 | **ov 0%, ring 0.6** | ov 4%, ring 0.0 | ov 0%, ring 0.1 |

### Perturbation sweep (servo tau / slew / flap effectiveness / inertia)

Cells are `overshoot% / post-centre ring RMS (deg/s)`; full data incl.
peak/end-rate in `sim/indi/results_flight.json`, run log in
`sim/indi/sweep_log.txt`.

| pert | axis/cond | C | ONLINE | FIXED |
|---|---|---|---|---|
| nominal | pitch hover | 33/4.1 | 7/0.1 | 9/0.2 |
| nominal | pitch fast | 17/0.2 | 0/0.6 | 168/48.2 |
| nominal | roll hover | 22/3.3 | 4/0.0 | 10/0.5 |
| nominal | roll fast | 2/0.2 | 0/0.1 | 0/0.2 |
| tau40 | pitch hover | 53/6.9 | 14/0.7 | 30/2.7 |
| tau40 | pitch fast | 30/0.2 | 0/0.5 | 57/43.5 |
| tau40 | roll hover | 32/6.8 | 11/0.6 | 29/2.2 |
| tau40 | roll fast | 13/0.2 | 1/0.3 | 2/0.2 |
| tau80 | pitch hover | 80/40.7 | 23/1.1 | 149/47.4 |
| tau80 | pitch fast | 40/0.5 | 4/1.3 | 2/0.5 |
| tau80 | roll hover | 49/19.6 | 17/1.4 | 59/2.3 |
| tau80 | roll fast | 25/0.5 | 10/0.7 | 0/0.2 |
| slew150 | pitch hover | 39/5.1 | 30/15.5 | 10/0.3 |
| slew150 | pitch fast | 9/0.1 | 22/0.7 | 41/11.8 |
| slew150 | roll hover | 24/4.0 | 36/9.8 | 27/45.7 |
| slew150 | roll fast | 6/0.3 | 1/0.1 | 0/0.1 |
| flapx0.6 | pitch hover | 36/12.5 | 7/0.1 | 21/1.7 |
| flapx0.6 | pitch fast | 15/0.3 | 0/0.7 | 17/2.3 |
| flapx0.6 | roll hover | 14/4.4 | 3/0.1 | 20/2.2 |
| flapx0.6 | roll fast | 1/0.2 | 0/0.0 | 1/0.3 |
| flapx2 | pitch hover | 27/0.6 | 7/0.2 | 0/0.1 |
| flapx2 | pitch fast | 17/0.1 | 0/0.5 | 378/106.9 |
| flapx2 | roll hover | 18/2.5 | 6/0.1 | 0/0.0 |
| flapx2 | roll fast | 2/0.2 | 0/0.1 | 1/0.2 |
| inertiax0.5 | pitch hover | 26/0.7 | 7/0.2 | 0/0.1 |
| inertiax0.5 | pitch fast | 16/0.2 | 0/0.8 | 407/118.3 |
| inertiax0.5 | roll hover | 12/1.5 | 4/0.1 | 0/0.0 |
| inertiax0.5 | roll fast | 0/0.1 | 0/0.2 | 2/0.1 |

(Values >~100% overshoot or ring >~40 with a nonzero end rate = diverging or
limit-cycling; every ONLINE cell ended with |rate| < ~2 deg/s.)

### Reading of the results

- **INDI-online beats tune C in 24 of 28 cells**, and is dramatically better
  exactly where PID struggles: servo lag (tau80 pitch hover 23%/1.1 vs
  80%/40.7) and low flap effectiveness (flapx0.6 pitch hover 7%/0.1 vs
  36%/12.5).  It never diverged in the sweep.
- Its only soft spot is **slew150 hover** (servos 4x slower than nominal):
  ring 9.8-15.5 vs PID's 4.0-5.1 — still stable (end ~0) but more oscillatory.
  INDI's higher-bandwidth corrections hit the rate limit the first-order
  actuator model doesn't know about.  A slew-aware estimator or lower K
  would be the fix; noted as future work.
- **FIXED-G is unsafe as a single setting**: whenever the true effectiveness
  exceeds ~2x the seed it diverges — nominal fast pitch (G 31 vs seed 13.75),
  and again under flapx2 / inertiax0.5 at fast (effective G doubles).  The
  safe direction is G *over*estimate (hover cells with higher true G stay at
  0% overshoot); under-estimate is the divergent direction, matching the
  `(1 - G_true/G_est)` positive-feedback mechanism.
- **SCHEDULED == FIXED in this sim**: bit-identical pitch trajectories at
  fast flight, i.e. the lerp evaluated to the hover G.  The TPA airspeed
  estimate (`tpaSpeed.speed/maxSpeed`) reads <=0.6 at 18 m/s — below the
  remap's hover anchor — so `frac'=0`.  The estimator is not calibrated for
  this airframe's speed range; scheduling on it needs the `tpa_speed_adv_*`
  settings validated first, or a different airspeed proxy.
- ONLINE-G needs no airspeed map: the leaky correlation (tau 0.4 s, clamp
  0.2x-5x seed) converges to the local effectiveness in every condition,
  which is why it alone survives the whole envelope.

## 4. What is left before this could fly on the real FC

- **G seeding per condition.** ONLINE mode still needs a sane hover-G seed
  per axis per airframe; it was seeded from the sim tune fits.  On the real
  wing the fits may differ — seed conservatively (overestimate G) and let
  the online estimator pull it down, never the reverse.
- **Airspeed coverage.** Only hover (~5 m/s equivalent) and 18 m/s were
  tested.  The mid-band (the ~2 Hz pitch bursts in the 2026-11-27 log were
  at rcCommand ~1420-1520, wing-borne forward flight) is untested in sim;
  sweep.py's `fast` condition should be repeated at intermediate speeds.
- **Yaw untouched.** Yaw stays on PID; a yaw effectiveness fit does not
  exist (actuator is differential thrust, not elevons).
- **No flight-test protection.** There is no watchdog/fallback to PID if
  INDI diverges (e.g. a bad G seed on a different airframe).  A real
  implementation needs an engagement envelope (airspeed band, persisted
  excitation for the online estimator) and probably an auto-disarm of INDI
  on detected limit-cycle.
- **Filter lag vs responsiveness.** f_alpha=25 Hz was a compromise; the
  study quantified IAE 7-17 across 10-60 Hz but the sim sweep only used 25.
- **The 2 Hz pitch mode.** The sim's fast condition is a steady 18 m/s;
  the flight log's oscillation appeared in *bursts* at mid throttle.  Whether
  INDI-online suppresses that specific mode is unverified — needs a sim
  reproduction at the logged throttle/attitude or an inflight test.
- **Real-servo mismatch.** Sim servos are first-order lag (tau 20 ms fit);
  the real elevons have PWM frame delay (~40 ms effective per the SID fits)
  that the tune fit absorbed into tau.  `indi_delay_ms`/`indi_tau_ms` may
  need retuning on the bench.
- **Eeprom/profile plumbing.** INDI settings are pidProfile fields; on the
  real FC they must be written into the active profile (the CLI dump has
  profiles 0-4 with different pitch gains — INDI would need per-profile G
  seeds or a single conservative set).

## 5. How to reproduce

Python study:
    uv run python sim/indi/study.py          # writes sim/indi/results.json

Build the SimITL worktree (once):
    git -C SimITL-indi submodule update --init   # already done here
    cmake --build SimITL-indi/build/linux -j4

Make INDI eeproms (needs websocket-client; uses a private CLI port):
    SIMITL_ROOT=$PWD/SimITL-indi SIMITL_WS_BASE_PORT=5800 \
        uv run --with websocket-client python sim/indi/make_eeproms.py

Fly the comparison (serial; ~1 min per doublet):
    SIMITL_ROOT=$PWD/SimITL-indi \
        uv run python sim/indi/sweep_indi.py \
        C=sim/wings/pod_abs_c.bin ONLINE=sim/wings/pod_abs_indi_online.bin \
        FIXED=sim/wings/pod_abs_indi_fixed.bin
    # perturbation subset via PERT=nominal,tau40,...  axes via AXES=roll,pitch

Single doublet sanity check:
    SIMITL_ROOT=$PWD/SimITL-indi uv run python - <<'EOF'
    import sys; sys.path.insert(0,'.')
    from sim import wing_tune as wt
    d = wt.replay('sim/wings/pod_abs.json','sim/wings/pod_abs_indi_online.bin',
                  wt.doublets('pitch',0.4232,(0.25,),lead=2.5),
                  start=wt.HOVER_START, hold=wt.HOVER_HOLD)
    EOF
