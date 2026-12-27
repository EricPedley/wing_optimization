# Tailsitter LOS simulator

In-process Betaflight SITL (via the SimITL fork) + tailsitter 6-DOF physics +
raylib/SDL2 line-of-sight front end. Implements `FLIGHT_SIM_PLAN.md`.

## Layout

- `as_built.py` — generates `as_built.json`. Airfoil body from the optimizer;
  elevon hinge line/span and prop position from the Onshape `Final Assembly`
  revolute mates (cached with the render meshes in `assets/`; refresh with
  `uv run python -m sim.as_built --fetch`). Mass 80 g measured, not CAD.
  `thrustScale` is the unmeasured static-thrust correction.
- `load_cli.py` + `wing.bin` — builds the SITL eeprom from the aircraft's
  Betaflight CLI dump and verifies it by booting a fresh SITL on the saved
  file and reading back every setting, mixer rule and aux range. Rebuild after
  changing the real config:
  `uv run --with websocket-client python -m sim.load_cli ~/Documents/BTFL_cli_backup_....txt`.
  It reports what it skips (board identity, `resource`, `serial`), what the
  SITL firmware lacks (dynamic notch, bidirectional DShot, battery profiles),
  and one sim override (`motor_pwm_protocol = PWM`: no DShot in the SITL, and
  idle is the same fraction of throttle either way).
- `wing_jax.py` + `test_wing_equiv.py` — the aero model in JAX (the design
  optimizer's; `wing_config.py` reads a config into it); the C++
  `TailsitterPhysics` must match it.
- `test_control_signs.py` — with Betaflight in the loop: every axis is
  negative feedback, and sticks command the right direction. This is what
  pins the gyro frame and the servo/motor output mapping.
- Run both: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest sim/`;
  render transforms: `sim/frontend/build/test_wingmesh sim/as_built.json`.
- `frontend/` — `wingsim`, the playable LOS simulator.
- `SimITL/tools/simitl-wing` — headless runner used for diagnostics
  (`idle`, `forces`, `--probe`, `--frozen --inj`, `--hold`, `--nopulses`).

## Build

From a fresh clone, on Ubuntu/Debian:

```sh
git clone https://github.com/EricPedley/wing_optimization.git
cd wing_optimization
git checkout tailsitter-sim
sim/setup.sh
```

`setup.sh` checks for what it needs and prints the exact install command for
anything missing (`sudo apt install git cmake build-essential pkg-config curl
libsdl2-dev`, and [uv](https://docs.astral.sh/uv/)). Then it fetches the
SimITL/Betaflight submodules over HTTPS (no GitHub SSH key needed), builds
SimITL, generates `scenery.bin` and builds `wingsim`, downloading the
official raylib 5.5 release into the build folder. Rerun it after pulling.
Its build logs are in `sim/frontend/build/setup-logs/`.

It never discards work: if `SimITL/` has uncommitted changes on a commit other
than the one this repo pins, it stops and suggests a separate worktree, built
with `SIMITL_ROOT=<that worktree> sim/setup.sh`.

By hand, the same thing is:

```sh
git submodule update --init --recursive SimITL
cmake -S SimITL -B SimITL/build/linux -DCMAKE_BUILD_TYPE=Release
cmake --build SimITL/build/linux -j
uv run --no-project --with numpy --with pillow python -m sim.scenery
cmake -S sim/frontend -B sim/frontend/build -DCMAKE_BUILD_TYPE=Release   # -DSIMITL_ROOT=..., -DRAYLIB_ROOT=... to override
cmake --build sim/frontend/build -j
```

## Run

```sh
sim/frontend/build/wingsim --wing pod_abs --preset 2   # works from any directory
```

- `--wing` takes a name from `sim/wings/` (`pod_abs`) or a path; with no
  `--wing` it flies `sim/as_built.json`. Betaflight boots on the wing's own
  config when it has one (`sim/wings/pod_abs.bin`), otherwise on
  `sim/wing.bin`; `--eeprom <file>` overrides that. The startup output names
  both files.

- Presets (`--preset` and keys): `1` hand launch, `2` hover start, `3` cruise;
  `R` resets the current preset; `+/-` or wheel zoom; `V` cycles the view
  (line of sight, forward FPV, 45° down FPV, downward FPV; 147° diagonal FOV); `H` help.
- Radio: treated as the receiver. Joystick axis *i* is RC channel *i+1*,
  passed to Betaflight untouched, so the aircraft's own `map`/`aux` config
  decides what each channel does (arming is AUX1 = ch5, 1700-2100). Use the
  radio model you fly the wing with. `calib.json` (optional, `"ch1"`..`"ch8"`:
  axis/inv/lo/hi/center) only exists to patch a radio model that differs.
  `--listaxes` prints live axis values.
- Keyboard (only when no joystick): arrows = roll/pitch (up = stick forward),
  W/S = throttle, A/D = yaw, space = ch5 switch.
- Arming behaves like the real FC: arm switch off and throttle low at boot,
  then flip it. The HUD shows ch1-8 and Betaflight's arming-disable flags.
- Launch hold: after a launch/reset the aircraft is held at the preset pose
  until Betaflight is armed and driving the motors above idle, then let go
  with the preset's launch velocity. The camera re-aims on every launch.
- The sim flies on a copy (`frontend/wing_runtime.bin`), so `wing.bin` and
  the `sim/wings/*.bin` only change when they are rebuilt.
- Wing models: `M` (while disarmed) cycles between the starting wing and every
  `sim/wings/*.json`. Betaflight keeps the config it booted on (it cannot be
  reloaded in-process), so a wing with its own tune (`<name>.bin`) needs
  `--wing <name>` at launch; the HUD says so when you switch to one; the HUD names the one flying and each flight log's
  `truth.bin` header records it. The variants are the built wing with design
  changes applied (`uv run python -m sim.wing_variants` regenerates them from
  `as_built.json`): `redesign` has the levers the lateral-constrained
  optimizer chose (-10 deg washout, 40% chord elevons, tip camber +0.02);
  `sweep20` / `sweep10` are the built airframe at 20 / 10 deg leading-edge
  sweep with the CG moved forward to keep 5% static margin. They keep the
  built mass and inertia. Each is drawn with its own simplified model,
  generated from the same parameters the physics flies (`sim/wing_mesh.py`:
  planform, section, twist and camber blend, elevons split on the physics'
  hinge line; for the as-built config it lands within ~1 mm of the CAD
  hinge).

`uv run --with websocket-client python -m sim.stall_test <wing.json>` flies
hard pulls through Betaflight and reports any roll or yaw departure; `--keep`
repeats them at other values of the flap lift kept through the stall.  Wings
are found with `airfoil/optimize_es.py` (see its docstring for the order).

## Programmatic CAD

`uv run --with build123d python -m sim.wing_cad <wing.json>` builds the
airframe as solids (STEP + STL per part, in `sim/cad_out/<name>/`) from the
same config, in the as-built pieces -- a centre piece out to the motor
nacelles and a wing panel either side, each panel joined by two tongues --
with the hardware built in where the config's `layout` block puts it:

- elevons on the knuckle hinge (a nose arc covering the whole depth, in a
  0.43 mm-clearance socket), turning on two conical pivots on the hinge
  axis, with a tab horn
  where the servo's pushrod meets the hinge;
- battery bay open to the belly, with slots for the clip strap's flanges
  and a pocket above the cell's lead end, channelled along the bay's side
  to the FC pocket;
- FC pocket (the board's 45-degree square), open to the belly and closed
  above, the lid the board hangs from let into its ceiling; it opens into
  the battery bay when the board sits on the cell (as built);
- motor nacelles from the mount's flange to the leading edge, faired into
  the wing behind it: the keyed socket for the mount's spigot, pockets for
  the motor screws' heads, and the radial screws, counterbored;
- servo pockets turned with the stroke square to the hinge line, with room
  beyond the output face for the slider's arm and the rod, which leaves
  through the open belly;
- lead channels: a belly slot from the FC straight toward each motor's
  base, out through the leading edge (not through the nacelle), and one to
  each servo.

The motors are built from their drawing (13.59 mm bell, 8.25 mm long) with
their prop disks, and `fit.json` reports what the bells and disks clear the
airframe by, and the skin over and under the cell, board and servos.

It also writes the printed hardware (motor mounts, FC lid, battery clip)
moved to the design's stations, and the components themselves under
`reference/` for an assembly. All of that comes from `sim/assets/components/`: the as-built
Onshape parts and their assembly placements (`sim.components`; refreshed
with `sim.as_built --fetch`), which also size the optimizer's packaging
(`airfoil_model` BATTERY_*, FC_*, SERVO_*, MOTOR_BODY_LENGTH;
`sim/test_components.py` holds them to the meshes).

The layout is the optimizer's own (`airfoil_model.hardware_layout`, the
placement its CG and packaging constraints use), written by
`sim.wing_variants`; `sim.as_built` writes the assembly's. A config
without one gets the as-built layout. The flight controller's station is a
design variable (`fc_station`): on the cell it stacks 14 mm in the root,
off it each needs its own 7 mm. Not reproduced: chamfers and fillets.

- Site: Black Mountain Ranch Park, pilot at the photo-sphere spot
  (32.99064, -117.12827), launching toward 308.8 deg true. `terrain.py`
  fetches USGS 3DEP elevation (AWS Terrain Tiles, cached in
  `assets/terrain/tiles/`, see `ATTRIBUTION.md`) and writes
  `assets/terrain/local.bin`, a 2.4 km low-poly ground mesh drawn in 3D
  (shadow and crash checks follow it; `--no-terrain` for flat ground), and
  the 8192x4096 placeholder sky: procedural sky over the real skyline,
  ray-cast from the pilot's eye out to 30 km. Change the site/heading at the
  top of `terrain.py` and rerun it.
- On the ground mesh (5 km square, 20 m cells): a 30 m x 6 m dirt runway
  running SW-NE through the centre of the flat area the pilot stands in
  (`features.json`), and OpenStreetMap scenery from `scenery.py`
  (`scenery.bin`): houses extruded from the real building footprints (sand
  walls, brick hip roofs; flat roofs over 900 m^2), the two transmission
  lines on their mapped towers (lattice towers with sagging conductors; 40 m
  for the 230 kV line, 28 m otherwise), and 25 m light poles around the lit
  pitches at 4S Ranch Sports Park. OSM has no heights here, so all heights
  are typical values set at the top of `scenery.py`. `scenery.bin` is not
  committed (10 MB, derived): build it once with
  `uv run python -m sim.scenery` (offline, from the cached `osm.json`).
- Scenery: an equirectangular photo sphere (`--sky <file>`, default the
  placeholder; `--no-sky` for none). The eye never leaves the pilot spot, so
  a sphere shot from where you stand to fly (at eye height) is exactly right.
  `--sky-heading <deg>` = the heading in the image, measured from its centre
  column and increasing clockwise, that you face at launch (sim +x); the
  placeholder's centre column is the launch heading and its ticks and N/E/S/W
  letters are true bearings, to compare a real photo against. Use the highest resolution you can: the 35 deg LOS view shows
  ~55 px/deg on a 1080p screen versus ~23 px/deg in an 8192-wide sphere.

## Other sites

`--site <name>` flies a site from `sim/sites.py`, built into
`sim/assets/sites/<name>/` (committed; rebuild after editing its entry):

```sh
uv run --no-project --with numpy --with pillow python -m sim.site_build cherry_chase
sim/frontend/build/wingsim --site cherry_chase --wing pod_abs
```

- `cherry_chase`: the grass field at Cherry Chase Elementary / Cherry Chase
  Park, Sunnyvale. Only the school grounds are modelled (the fence, tree
  belts and school buildings hide the neighbourhood): the ground is the USGS
  orthophoto draped on 3DEP elevation, school buildings from OpenStreetMap
  (flat roofs, 4.5 m), the chain-link fence round the field (1.8 m), the
  two tee-ball backstops by the courts (3 m), and trees scattered (seeded)
  in the tree belts. The pilot stands in front of the backstops facing 215
  deg (`pilot` in `sim/sites.py`: the sim's origin, metres east/north of the
  site's `lat`/`lon`). Fence lines, backstops and tree belts were traced off
  aerial imagery and are metres east/north of `lat`/`lon` there.
- `sim/qgc_mission.py` puts the latest QGroundControl plan on a site into the
  RNN firmware's config, and writes its course to draw (`--eeprom`, `--course`).
- Trees, fences, backstops and buildings are solid: flying into one is a
  crash, as the ground is (`obstacles.bin`, checked by
  `sim/frontend/build/test_obstacles`).
- `--view N` starts in camera view N (1 LOS, 2 FPV forward, 3 FPV 45 deg,
  4 FPV down); `--screenshot <png>` saves a frame after 6 s and exits.

The aircraft is the Onshape CAD (`assets/*.stl`, right half mirrored), with
each elevon rotated about its mated hinge axis.

## Flight logs (blackbox + sim truth -> Foxglove)

Every armed flight gets a folder `sim/logs/<date_time>/` (`--logs <dir>`,
`--no-log`):

- `fc.bbl`: Betaflight's own blackbox, as the real wing would record it
  (`blackbox_device = SERIAL`; the SITL writes it to the path the front end
  sets in `SIMITL_BLACKBOX_PATH`): PID P/I/D/F terms, setpoints, gyro,
  the FC's attitude quaternion, motors, servos, at 2 kHz.
- `truth.bin`: the sim's ground truth at every 1 ms step, on the FC's clock:
  position, attitude, rates, airspeed, alpha/beta, moments about the CG
  split into elevons / airframe aero / props, elevon angles, thrust, rpm,
  stalled strips per side, sticks.
- `flight.mcap`: both, merged on disarm (or exit) by `sim/bbl2mcap.py`
  (`convert.log` has its output). Needs `blackbox_decode` from
  betaflight/blackbox-tools on PATH.

Open the MCAP in Foxglove and import `sim/foxglove/wing_layout.json`: a 3D
view (true attitude in white, the FC's estimate in faint green, flight path)
and plots of the roll loop (setpoint/gyro, P/I/D/F), the roll moments, flow
angles, stalled strips/elevons, and pitch. Reading a flip or oscillation:
- I-term: `axisI[0]` ramps or saturates before the event while `elevon_mx`
  follows it; elevons near their 18 deg limit.
- Aerodynamics: `airframe_mx` jumps and outweighs `elevon_mx`, usually with
  beta growing or `stalled_l`/`stalled_r` going asymmetric (tip stall).

Convert any blackbox by hand, including the real wing's:

```sh
uv run --with foxglove-sdk python -m sim.bbl2mcap sim/logs/20261019_113548
uv run --with foxglove-sdk python -m sim.bbl2mcap ~/Downloads/LOG00012.BFL
```

The firmware's SITL flights (`sim.rl.puffer.sitl_flight`'s `SITL_FLIGHT_NPZ`,
`sitl_acro --save`) go through the same converter and come out like a real
log: the CAD model on `body_fc` with `elevon_left` / `elevon_right`, the same
topics and units. Open either with `sim/foxglove/wing_flight_layout.json`:

```sh
uv run --with foxglove-sdk python -m sim.bbl2mcap LAP.npz ACRO.f0.csv --out DIR
```

`sim/frontend/build/test_flightlog --logs /tmp/wing_logs` flies a scripted
headless flight through the same path.

## Strip aerodynamics: sweep, sideslip, reversed flow

Each spanwise strip uses simple sweep theory: the section sees the flow
perpendicular to its swept quarter-chord line (36 deg, mirrored left/right),
so sideslip loads the two halves differently -- roll away from the sideslip
and weak weathervaning (`test_aero_signs.py`). Flow along the quarter-chord
line adds skin friction only. The elevon effect is rescaled to its own hinge
sweep (21 deg, from the Onshape mate). With flow from the trailing edge the
section is mirrored: force at 3/4 chord, no camber moment, and the elevon
acts as a weak, reversed leading-edge flap -- so backward flight is
pitch-unstable, as on the real wing.

Finite span (aspect ratio 2.8): a discrete Prandtl lifting line on the unswept
planform (the sections already apply sweep theory) gives each strip an induced
angle from the trailing vortices, solved once per step as a linear system with
each strip's angle clamped to stall (a nonlinear post-stall lifting line has
multiple solutions). Lift then acts perpendicular to the downwashed inflow,
which is the induced drag. Whole-wing lift slope 2.99/rad (DATCOM estimate
2.98; the strips alone gave 5.1), induced drag 0.128 CL^2 (e ~ 0.9), CL_max
~0.76 near 10 deg, flat-plate plateau ~0.58 post-stall.

Two older bugs fixed with it: strip lift pointed along (-sin a, -cos a)
instead of perpendicular to the wind (+sin a, -cos a), adding a bogus drag of
~2 alpha x lift; and the post-stall lift curve (cl_s sin 2a / sin 2a_s) peaked
at ~3x stall lift near 45 deg -- now Viterna-Corrigan. All unvalidated
without flight data.

Twist and elevon drag (none of the twist is on the real wing; defaults keep
it untwisted): `twistTipDeg` turns each section about its own span axis
(washout < 0), distributed as `t^twistExponent` over the taper, and
`camberBlendExponent` shapes the root->tip camber blend the same way.  A
deflected elevon adds profile drag `flapDragK (1 - xHinge) sin^2(delta)`
(0.9, assumed: ~0.025 at 25% chord and 20 deg); this is what yaws the wing
adversely to its elevons.  `sim/wing_jax.py` is the same model in JAX for
the design optimizer (`airfoil/lateral.py`), held to the C++ by
`test_wing_equiv.py`.

## Props: braking and stopped-prop drag

Prop axial force is `T = a rpm^2 - c rpm V` (thrust coefficient linear in
advance ratio; zero thrust at ~609 rpm per m/s, ~99 mm effective pitch).  It
is no longer clamped at zero: above its pitch speed a slow prop brakes, and
its torque reverses so the airflow drives it (windmilling).  Because that
form gives no force at rpm 0, a stopped prop also gets flat-plate drag
`1/2 rho V^2 A_disk propStoppedCd` (0.15, assumed), blended out as
`(1 - rpm/rpm_zero_thrust)^2`.  At Betaflight's armed idle (~3700 rpm) both
props brake at cruise speed.  The rpm step is implicit in back-EMF and prop
load (the old clamp to the no-load rpm blocked windmilling).

## TAILSITTER ANGLE mode (tailsitter-wing Betaflight)

SimITL's Betaflight (`SimITL/extern/betaflight`, branch `tailsitter-wing`;
the same source builds the real board's `BETAFPVG473_WING` firmware) adds a
TAILSITTER ANGLE mode (`USE_WING` builds, aux permanent id 100, OSD `TAIL`).
It is ANGLE mode with self-levelling in a hover frame (the body pitched
90 deg nose-up); its rate setpoints are mapped back onto the body axes. The
rate PIDs, mixer and servo mixing are unchanged, and plain ANGLE is stock:

Sticks keep their 3D-plane (acro hover) meaning:

| stick | hover motion | body axis / actuator | levelled |
|---|---|---|---|
| pitch | nose leans toward belly/back | pitch, elevons together | yes (angle) |
| yaw (rudder) | nose leans left/right | yaw, differential thrust | yes (angle) |
| roll | spin about vertical | roll, elevons opposed | no (rate) |

The branch also limits the simulator build's quad-only `rMat` sign fix
(`imu.c`) to non-fixed-wing mixers, so the tailsitter's attitude reaches
Betaflight as a proper rotation.

In the sim, ch6 (AUX2) is a three-position mode switch, added by `load_cli.py`
(the real config has neither mode): low = PASSTHRU, middle = acro, high =
TAILSITTER ANGLE.

PASSTHRU sends the sticks straight to the actuators, like CRRCSim. Stock
Betaflight only did that for the servos: it zeroes the PIDs in fixed-wing
PASSTHRU and the motor mix reads only PIDs, so rudder (differential thrust)
was dead -- as found on the real wing.
The tailsitter-wing branch feeds the motor
mix the same stick values (in PID units), still capped by `pidsum_limit_yaw`. `test_hover_angle.py` checks that the hover holds and
rejects 4 rad/s kicks on every axis.

Findings (sim only; hover realism is unvalidated):
- Hover authority is ample: ~7200 deg/s^2 pitch, ~4000 yaw (elevons),
  ~1800 roll at +-30 % differential thrust. Trim needs ~1.2 deg of elevon.
- The untrimmed hover pitching moment (~600 deg/s^2) is what makes the
  real config (`i_roll = i_pitch = 0`) feel unstable: hands-off, acro tips
  past 90 deg in 5 s, while ANGLE holds with a ~5.5 deg lean. With
  `i_roll = i_pitch = 40`, acro holds within 4 deg and ANGLE levels to 0.

## Validation against flight log (M5)

`validate_flight.py` decodes a Blackbox CSV, converts the logged
`rcCommand[0..3]` (µs, semantic order ROLL/PITCH/YAW/THROTTLE) back to
normalized sim channels, replays them through `simitl-wing replay`, and
compares gyro rates and control power per axis.

```sh
blackbox_decode --output-dir /tmp/bbl_wing ~/Downloads/wing_gliderport_flights.bbl
uv run python sim/validate_flight.py \
    --csv /tmp/bbl_wing/wing_gliderport_flights.02.csv --t0 70 --t1 90
```

**These findings predate the gyro-frame fix** (the SITL fed Betaflight pitch
and yaw rates with the wrong sign, and the output mapping had been flipped to
compensate, reversing the pitch and yaw sticks) and the as-built geometry
(motors at 60 mm, not 35.8 mm). Re-run before trusting them.

Findings from `wing_gliderport_flights.02` (the 92 s cruise flight,
window 70-90 s):

- The replay runs end-to-end and stays armed (79 % of the window), but the
  aircraft diverges into a ~600 deg/s yaw tumble with elevons saturated at
  the +18 deg limit — the untuned plant does not yet track the closed loop.
- The real wing carries a persistent cruise trim (~-5.8 deg elevon
  equivalent, pidSum_pitch ~= -105 us) with a small continuous pitch drift
  (-5.7 deg/s) that the pilot catches by hand; expected with `i_pitch = 0`.
- Tuning targets, in rough priority: `thrustScale` (unmeasured static
  thrust), elevon neutral/trim offset (`elevonNeutralDeg`-style bias),
  then CG and aero coefficients.

## Known gaps / validation status

- **Hover realism is unvalidated** — no hover-attempt Blackbox log exists.
- Static thrust per motor is assumed, not measured; `thrustScale` in
  `as_built.json` corrects it.
- The FC runs the aircraft's real config plus sim-only changes in
  `load_cli.py` `SIM_EXTRA` that are meant for the real wing too:
  `i_pitch = i_roll = 80` (the real config has no I-term) and max rates
  400 deg/s on every axis (center sensitivity 70 kept).
- Betaflight will not arm with throttle above idle and runs a gyro
  calibration during boot — the sim respects both, so hold the throttle low
  and still until armed (the tools do this automatically).
