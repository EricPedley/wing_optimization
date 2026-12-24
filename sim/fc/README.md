# sim/fc: flashing and configuring the real flight controller

Tools used for the pod_abs wing's BETAFPVG473_WING FC (STM32G474). They replace Betaflight Configurator
for flashing and for config changes, so every change is scripted, read back and reproducible.
Close Configurator (or anything else that holds the serial port) first.

| file | what |
|---|---|
| `dfuse_flash.py` | STM32 DfuSe flasher for a Betaflight `.hex` (system bootloader 0483:df11) |
| `fc_cli.py` | minimal Betaflight CLI over USB serial (`$FC_PORT`, default `/dev/ttyACM0`) |
| `fc_restore.py` | apply CLI lines, read every value back, save only if all match |
| `restore_lines.py` | `diff all` backup (+ extra lines) -> restorable CLI lines; `--sim` adds the SITL-only lines |
| `pod_abs_fc_diff.txt` | the FC config as flown on 2026-11-28 (INDI firmware f70f9da), the reference config |

## Flash firmware, keeping the config

```
# 1. back up
uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; c=CLI(); open('backup.txt','w').write(c.cmd('diff all',15)); c.close()"
# 2. reboot into the bootloader
uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; CLI().reboot_to_dfu()"
# 3. flash; --protect keeps the config pages (G474: 0x08004000-0x08006000) from being erased
uv run --with pyusb python -m sim.fc.dfuse_flash firmware.hex --protect 08004000:08006000
```

The flasher erases only the pages the hex touches and refuses if any of them overlaps `--protect`.
It writes in the bootloader's own transfer size (read from its DFU descriptor: 1024 B on the G474,
not the 2048 B page size), reads everything back and compares, then leaves DFU so the firmware boots.
If the verify fails it stays in DFU; re-run. The bootloader is in ROM, so a failed flash cannot brick
the board. `--dry-run` shows what it would erase.

If the new firmware bumps a parameter-group version (e.g. the INDI build's pidProfile PG 12->13), that
group resets on first boot: restore it from the backup.

## INDI_G_MODEL build (2026-12-04)

`firmware/betaflight_indi-model_pod_abs_trim[_gps]_BETAFPVG473_WING.hex`: the flashed indi-mpc firmware
plus model-based INDI rate control (`indi_g_mode = MODEL`, docs/controllers.md 2c). Built from Betaflight
branch `fc-indi-model` (worktree `~/code/flap_simulation-wt/bf-fc-indi-model`):

- `rate-indi-model` (flap-main + indi-flight + INDI_G_MODEL, bounded lead, `indi_g_scale`),
- plus the TinyMPC flight mode that was uncommitted in the `bf-indi-mpc` working tree, now committed (48f7f63).
- The GPS hex: `src/config` at `matrix-wing-2025.12-gps` (695cdca), the uncommitted GPS/servo-pin
  `config.h` change from `bf-indi-mpc`, now committed there.
- The no-GPS hex: `src/config` at 35b0638.

`make BETAFPVG473_WING TOOLS_DIR=/home/miller/code/betaflight/tools`. The model constants
(`flight/indi_model.h`) are for pod_abs_trim; regenerate with `python -m sim.flat_indi.export_bf <path>` for
another airframe.

Flash it as above (back up first). The PID profiles carry over (same pidProfile PG version, 13). INDI's global
settings reset (PG 0 -> 5). Then apply `indi_model_lines.txt` and the mode switches in `indi_angle_switches.txt`
(they reassign aux slots 0-2 -- arm moves to AUX2 -- so drop the backup's):

```
cat sim/fc/indi_model_lines.txt sim/fc/indi_angle_switches.txt > extra.txt
python -m sim.fc.restore_lines backup.txt --drop "aux 0 " --drop "aux 1 " --drop "aux 2 " --extra extra.txt > lines.txt
uv run --with pyserial python -m sim.fc.fc_restore lines.txt --save --active-profile 3
```

Switches (the order the FC gets over ELRS): AUX2 (ch6) arm; AUX1 (ch5) unused; AUX3 (ch7) low / mid / high = hover angle (TAILSITTER ANGLE) / acro / forward angle
(ANGLE); AUX4 (ch8) low / high = PID / INDI. Under an angle mode, INDI flies the native attitude law
(`indi_att`, docs/controllers.md 2d); with the PID the angle modes are Betaflight's level loop. `angle_limit 45`.
Forward-flight pitch: see 2d before flying 45 deg there (`indi_att_fwd_pitch_max`).

First flights: `indi_g_scale = 50` (the SITL tune is 30; lower is more aggressive), the watchdog off, the takeoff
latch off for now (`indi_engage_stick = 0`, temporary: INDI flies from arming; 30 restores it), `debug_mode = INDI` to check G and the output in the blackbox
(`sim/bbl_analysis.py`).

Accelerometer: Betaflight's IMU ignores the accelerometer outside 0.9-1.1 g (imu.c), then
integrates the gyro alone and drifts -- angle modes level to the wrong attitude and the TPA speed
estimate (which uses that pitch) climbs.  Its calibration is offsets only, taken level; on
2026-12-05 the X offset was taken with the airframe resting ~17 deg nose-down, so X read 0.30 g high
(nose up 1.28, nose down -0.67 g).  Check X nose up and nose down: the two should be +-1 g; the X
offset is fixed by adding (up + down) / 2 * 2048 to acc_calibration's first value.

## Change or restore config

```
python -m sim.fc.restore_lines backup.txt --extra my_changes.txt > lines.txt
uv run --with pyserial python -m sim.fc.fc_restore lines.txt --save [--active-profile 3]
```

`fc_restore` reports CLI errors and every value that does not read back as written, and only saves
when both lists are empty (otherwise it exits the CLI without saving). It selects the last
`profile N` in the lines (or `--active-profile`) before saving; check it is the profile you want
active.

## Sim eeprom from the real config

```
python -m sim.fc.restore_lines sim/fc/pod_abs_fc_diff.txt --sim > lines.txt
# then sim.load_cli.load(eeprom_path, lines) (needs the SITL; see sim/load_cli.py)
```

## Notes

- CLI aux channel indices count from AUX1 = 0, so `aux ... 1 ...` is Configurator "AUX 2".
- `bl` reboots to DFU; on USB without a battery or receiver the FC reports RXLOSS / DSHOT_TELEM arming
  flags, which is expected.
- Blackbox logs from this FC are analysed with `sim/bbl_analysis.py`.

## RNN policy + MAVLink: field guide (flashed 2026-12-09)

The FC runs `firmware/betaflight_rnn-mavlink_wp64w_BETAFPVG473_WING.hex`: Betaflight 2026.12.1 with the
recurrent waypoint policy (flight/rnn_policy.c, `wp64w_gen` int8), its GPS-aided INS, the MAVLink RX /
telemetry / mission protocol and the flight plan (design and SITL results: docs/controllers.md 5k).
**No CRSF in this build**: the radio link is ELRS MAVLink mode (going back to CRSF means flashing a
CRSF build).  Config: `backups/fc_diff_all_20261209_rnn_configured.txt` = the 12-09 backup +
`rnn_mavlink_lines.txt`.

**Flashed 2026-12-24**: `firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex` -- the joint
policy `jF3` (2 x 96 int8: RNN ACRO without GPS, and the waypoints; docs/controllers.md 5m-4).  Config:
`backups/fc_diff_all_20261224_jF3_configured.txt` = the config before it + `aux 5 103 1 1300 1700 0 0` (RNN
ACRO on AUX2's middle; low off, high waypoints).  Its self-test recording is `selftest/joint_lap_acro.bin`:

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_lap_acro.bin

Passed on the FC (`selftest/joint_lap_acro_fc_20261224.txt`): slices p99 136 us, no bursts, 18.7 % of steps
starting late (by <= 12 loops, the limit), stack 1520 of 2048 B (limit 1536).  Little room is left in either.
Not yet run: the props-off checks below, `tasks` with the policy engaged.

- **Do not flash `firmware/betaflight_rnn-joint_jF3_BETAFPVG473_WING.hex`** (2026-12-20): built without the
  `OPTIONS` below, so it has no `rnn_selftest`, no waypoints in the CLI and no RNN flight code, and it resets the
  config.  Before flashing an image, check that it holds the strings `rnn_selftest`, `RNN: engaged` and `waypoint`.
- The network of `jF3` does not fit a 4 ms step's PID loops (up to 24 slices, 12.8 loops).  It runs every
  other step (`RNN_DECIM` 2), so the step between may now start up to 12 loops late (`RNN_DEFER_LOOPS`)
  instead of the network's rest running at once (125 stalls of the PID loop a second, 0.4 ms typical).
- A step that started late added its delay twice to the INS's time step.  SITL with the FC's timing: the
  heading 8-67 deg off, 7 of 8 flights off course, handed back or on the ground.  Now the time between the steps' samples:
  ~1 deg, 16 of 16 flights flown.  The self-test does **not** catch this (it replays the recorded time steps).
- Those SITL flights: `RNN_UNIT_US=sim/fc/selftest/joint_unit_us.txt` (each unit's mean us on the FC, from the
  self-test) makes SITL run the policy's slices on the FC's timing.  Use it for any new network size.
- In 4 m/s of wind a mission starting and finishing at 6 m came down to 0.6-1.7 m: keep to the heights below.

**Flashed 2026-12-16** (self-test passed on the FC: slices p99 137 us, no bursts, stack 1.5 KB): `firmware/betaflight_rnn-mavlink_gate-SW21-ekf2_BETAFPVG473_WING.hex`
-- the gate racer `gate_SW21` (PufferLib5 fast-env sweep, trained from scratch) and a revised INS.
The policy races and, on a mission ending on its start (waypoint 0), stops there and hovers.  Full
sim against C6's successor C9: crashes 0.0049/0.0036 vs 0.0055/0.0068 per 10 s, gate miss 0.61 vs
1.07 m, hold 0.7 m at 0.2 m/s; elevon 4-9 Hz shake ~2x C9's (0.11 vs 0.06).  SITL (11 flights,
wind 0-5 m/s): every gate within 2 m, no sinking on the slow last legs (C6: 3 of 8 sank 5-9 m), the
finish held at 0.1-0.4 m/s (~2 m below the waypoint, SITL's known offset).  The INS now fuses the
side force (body y; only with >= 5 m/s of airflow over the nose: full-sim wind error in forward
flight 2.5-3.0 -> 2.3 m/s rms) and assumes a 0.2 deg/s gyro bias (was 1.1: a calm hover's heading
drifted 50-100 deg in 100 s, now ~12-14).  Same config, no new CLI settings.  The self-test
recording (`selftest/flight_hand_lap.bin`) is this firmware's: run it after flashing.  (Its held finish
is reported, not checked: open loop the hover can settle on another solution from a rounding difference.)
Mission: `missions/eastgate_hover_15m.plan` = the 12-10 Eastgate four waypoints raised 12 m (15 / 18 /
21 / 18 m) plus waypoint 0 again at the end, so it finishes in a hover there.  SITL (wind 0-5 m/s, 4
flights): the lap in ~10 s at up to 21-26 m/s, gates within 1.8-3.5 m, then it brakes onto the finish
-- **it sinks 3-7 m doing so** (lowest 7.9-12.1 m) -- and holds it at 0.1-0.2 m/s.  With the finish at
12 m it bottomed at 4.0 m: keep the finish >= 15 m up.

Previous build (2026-12-14, never flashed): `firmware/betaflight_rnn-mavlink_gate-C6-hover_BETAFPVG473_WING.hex`
-- the gate racer `gate_C6` (in 3 of 8 SITL flights it sank 5-9 m on the slow last legs).

Earlier build (2026-12-12): `firmware/betaflight_rnn-mavlink_gate-proc-v3_BETAFPVG473_WING.hex` -- the
racer without the hover (it swoops ~5 m around a held finish).

Previous build (2026-12-11): `firmware/betaflight_rnn-mavlink_wp64w-sm30_BETAFPVG473_WING.hex`
-- the elevon pulses in the blackbox, a mission that does not end on its start flown as a loop at
its turns' speeds, the smoothed student `wp64w_sm30`.

### Switches (ELRS MAVLink mode forces Hybrid switches: only ch5 goes in every packet)

| channel | function |
|---|---|
| AUX1 (ch5) | ARM |
| AUX2 (ch6) | **RNN** (high = engage) -- the policy's own switch, separate from the modes |
| AUX3 (ch7) | low TAILSITTER ANGLE (hover), mid acro, high ANGLE (forward) |
| AUX4 (ch8) | INDI (high) under any of them |

### The radio link (one-time setup, done 2026-12-09)

- **TX**: ELRS Lua -> Link Mode **MAVLink**.
- **RX** (the board's built-in "BFPV AIO 2G4RX", ELRS 3.5.6): Lua -> Other Devices -> BFPV AIO 2G4RX ->
  Protocol **MAVLink**.  (TX link mode alone leaves the RX sending CRSF: Betaflight then shows no RX.)
- **TX backpack** (ESP, firmware 1.5.9): Lua -> Backpack -> Telemetry **WiFi** (re-select it if in doubt:
  that is what reboots it into MAVLink mode).  **Do not press "Enable Backpack WiFi"**: it switches the
  backpack to its firmware-update service and MAVLink stops (`/mavlink` on its web page then says
  `"enabled": false`) until Telemetry -> WiFi is selected again.
- **Where the backpack is**: at home it joins `MySpectrumWiFi48-2G` (`elrs_txbp.local`, was 192.168.1.54).
  **In the field** (no home WiFi) it gives up after 30 s and starts its own access point
  **`ExpressLRS TX Backpack XXXXXX`**, password **`expresslrs`**, at **10.0.0.1** -- join that with the laptop.
- **QGC**: Application Settings -> Comm Links -> Add, type **UDP**, listening port 14550, target server
  **`<backpack IP>:14555`** (10.0.0.1 in the field), Connect.  The backpack only learns the GCS's address
  from what QGC sends it; its web page's MavLink tab shows the counters and the registered GCS IP.

### At the field

1. Power up the airframe (any attitude is fine), radio, laptop on the backpack's network, QGC connected:
   heartbeat, attitude, GPS on the map, `RNN: AHRS up, fly to find heading` in the messages.
2. **Mission**: QGC Plan view.  Waypoint 0 is the start hover (where you will engage).  Two shapes
   (firmware 830dc9f27 on; docs/controllers.md 5l):
   - **A loop** (the last waypoint is *not* waypoint 0; the firmware closes it): flown lap after lap,
     each gate's nominal speed from its turn with its neighbours around the loop (up to 9 m/s), so it
     flies wing-borne with banked turns.  Any reasonable loop; gates up to ~50 m apart have flown in SITL.
   - **Hover to hover** (the last waypoint is waypoint 0, like the training courses: start, approach,
     loop, approach, start): slow (1-2.5 m/s) off and onto the start.
   **Heights: every gate >= 10 m above home.**  Training puts the ground 10-50 m below the course and
   the policy has no height-above-ground input; flying fast it passes gates up to ~3.5 m low (SITL:
   the 2026-12-10 Eastgate mission at its own 3-9 m flew into the ground before waypoint 0; raised
   7 m it flew 54 s, lowest 6.5 m).  Home is the GPS altitude when it is set, so set it at launch height.
   QGC's relative-altitude items need **home**: arm first (props off / on the ground) or do the
   gyro-calibration stick command, then upload.  An upload while armed stays in RAM (no flash write --
   it would stall the FC); upload disarmed after setting home to keep it over a reboot.  Read it back.
3. **Hand launch** in TAILSITTER ANGLE.  Fly a few brisk manoeuvres (accelerate a few m in changing
   directions): `RNN: heading found, INS running`, then `RNN: INS settled` about 10 s later.
4. Hover within **8 m of waypoint 0**, flip **AUX2**: `RNN: engaged`.  Off again: `RNN: off` -- the
   switch always takes it back.
5. It also hands back by itself: `RNN handback: GPS lost` / `estimate degraded` / `heading lost` /
   `off the course` (> 25 m from it); the PID I-terms are reset and your mode flies.  After an automatic
   hand-back or a refusal it stays off until the switch is cycled.

Messages (STATUSTEXT in QGC):

| message | meaning |
|---|---|
| `RNN: AHRS up, fly to find heading` | INS started (gyro calibrated); the heading is found from manoeuvres |
| `RNN: heading found, INS running` | the velocity-matching fit agreed; the EKF started on it |
| `RNN: INS settled` / `not settled` | position < 1.5 m, heading < 4 deg (1 sigma), checked by the fit; out at twice that |
| `RNN: heading lost, refitting` | the running check found the EKF's heading > 20 deg off: back to the search |
| `RNN refused: INS not aligned / not settled / no mission course / not at the start / disarmed` | the switch was refused |
| `RNN: engaged` / `RNN: off` / `RNN handback: ...` | engaged; switched off; handed back by itself |

Blackbox: `debug_mode = RNN` -- debug 0-2 the INS position (cm, x west, y up, z north), 3 heading
(deg x 10), 4 state (active + 10 settled + 100 phase: 0 waiting, 2 heading search, 3 running), 5 / 6
heading and position sigmas while off (the gate and |wind| while engaged), 7 the right motor's PWM.
`servo[2]` / `servo[3]` are the elevon pulses written (firmware a6e358fa1 on; before it they were
Betaflight's unused ANGLE mix while the policy flew); `motor[]` always was the policy's.

### The self-test (after every firmware flash, before flying)

`rnn_selftest` (CLI) replays a recorded SITL flight -- hand launch, heading fit, EKF, engagement, a
lap -- through the RNN + INS code on the FC itself, step by step over USB, and reports the peak
stack (painted), the time of each PID loop's slice of a step and the slices per step (cycle
counter) and the outputs against SITL's.  It is what would have caught the in-flight reset on the bench.  Disarmed, Configurator closed:

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run

Pass: every step answered (a fault = the FC stops answering, the step is printed), the stack under
75 % of 2 KB, the slices' p99 under 150 us (worst under 375), the loop grid (the steps' slices a PID
loop each at 12.8 loops a step: no step's rest run at once, steps starting at most 3 loops late, 12 for a
network that runs every other step), the
state changes within 0.2 s of SITL's, the INS position within 1 m, the plant input close.  It prints
each unit's worst / mean time.  2026-12-10: passed (slices p99 135 us; 1.9 % of steps start late,
by <= 3 loops; stack 1.3 KB).  ~1 min; the FC's RNN restarts afterwards and the CLI's `exit`
reboots it.  The recording (`selftest/flight_hand_lap.bin`) is redone with `... rnn_selftest record`
(SITL) after a change to the policy or the INS; `run --sitl` checks the harness against SITL itself.

### Before the first engaged flight (props off)

1. **Actuator map**: armed, hand-held, RNN engaged with the props off (it needs a settled INS and the
   start within 8 m -- walk it there): tilt/move the airframe and check each elevon and motor answers
   on the right side.  The map comes from the config: the elevon neutrals are the servos' middles
   (servo 3: 1550 until 2026-12-10, 1500 on 2026-12-24), the right motor the one the yaw PID speeds up for positive yaw (`mmix` yaw with
   `yaw_motors_reversed = ON`: **motor 0** on this board, the opposite of the SITL).  A wrong map is a crash.
2. **Timing**: `tasks` in the CLI after an engaged run: the PID task's max must stay well under 308 us
   (the BMI270's 3.2 kHz, `pid_process_denom = 1`; disarmed with the INS searching it is 77 avg / 120 max).
   The policy step runs in small units (the IMU predict and its covariance in two, the estimate, the
   observation, the encoder in four, each layer's rows in 12 blocks and its update, the decoder; then
   the GPS fix a measurement at a time, the heading check, the force model in seven), one slice of
   them per PID loop: as many as fit 130 us by each unit's mean cost (12.8 loops per 4 ms step).  The
   GPS fix and the force model come after the output (the policy sees them a step later), so their
   steps don't delay it; such a step may finish in the next loops, the next starting up to 3 late (12 with
   `RNN_DECIM` 2).

### Troubleshooting

- **2026-12-09 evening, the FC reset in flight** (flight 2 of `BTFL_BLACKBOX_LOG_20261209_200059`): the
  log stops mid-flight, no disarm, at the very frame the INS went from heading search (debug 4 = 200) to
  running (300).  The EKF's predict kept two 18x18 float work matrices (2.6 KB) on the stack, which is
  2 KB on this FC: the first predict overflowed it.  Fixed (the work space is in the INS struct; the
  deepest RNN call chain now needs ~0.8 KB, `-fstack-usage`).  **The INS runs from power-up whatever
  the RNN switch says**, so a fault in it takes down manual flight too: until it has flown, keep the
  first flights low and over something soft.

- **Betaflight shows no RX** although the RX LED shows a link: the RX is sending CRSF (set its Protocol
  to MAVLink, above).  To look: `serialpassthrough UART3 420000` and read the USB port -- `c8 18 16 ...`
  frames are CRSF RC; MAVLink starts frames with `fd`.  Power-cycle the FC afterwards.
- **QGC won't connect**: the backpack's web page -> `/mavlink`: `enabled` must be true (else Telemetry ->
  WiFi again), `packets_up` > 0 once QGC sends (else check QGC's target server and port 14555).
- **Modes tab missing modes**: the configurator reads only the first 32 boxes; this build drops the
  multirotor ones on a wing so TAILSITTER ANGLE, INDI and RNN fit.
- **Flashing**: `bl` from the CLI leaves this board off USB (the ROM bootloader can lock onto a UART with
  traffic); unplug, hold BOOT while plugging in, then `dfuse_flash --protect 08004000:08006000` keeps the
  config.  Back up first.

### Build

The in-repo `SimITL/extern/betaflight` (SimITL `flap-main`, Betaflight `rate-indi-model`, which has
the RNN policy and the joint firmware merged in), whose `src/config` is pinned at 0f8569d (branch
`rnn-hw-g474`: `matrix-wing-2025.12-gps` (695cdca) with `FC_TARGET_MCU` renamed `STM32G47X` ->
`STM32G474` for 2026).  0f8569d was never pushed; the same `config.h`, recovered 2026-12-24 (it rebuilds
the 12-20 image byte for byte), is on `EricPedley/betaflight_config` `rnn-hw-g474`, where it is pinned now, and in
`firmware/BETAFPVG473_WING_config_0f8569d.h`.  Built in the Betaflight directory:

    make BETAFPVG473_WING TOOLS_DIR=/home/miller/code/betaflight/tools OPTIONS="CLOUD_BUILD USE_DSHOT \
      USE_SERIALRX USE_SERIALRX_MAVLINK USE_TELEMETRY USE_TELEMETRY_MAVLINK USE_GPS USE_GPS_UBLOX USE_BLACKBOX \
      USE_FLIGHT_PLAN USE_RNN_POLICY"

No OSD (none is used; flashing it drops `feature OSD` and `osd_uart = UART4` from the config, nothing
else): 89 % of the 488 KB code region, RAM 84 % (`jF3`: 97 % and 85 %; upstream's G474 linker script said 496 KB, past the chip's 512 KB
end; a build it passed failed to flash at 0x08080000 -- fixed on the branch).  SITL tests of the same
firmware: `python -m sim.fc.mavlink_sitl linktest` (RC and the mission over MAVLink),
`python -m sim.rl.puffer.sitl_flight [--mavlink]` (a whole hand-launched flight).
