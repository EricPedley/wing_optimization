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

## RNN policy + MAVLink build (2026-12-09): bench before flight

`firmware/betaflight_rnn-mavlink_wp64w_BETAFPVG473_WING.hex`: Betaflight 2026.12.1 with the recurrent
waypoint policy (flight/rnn_policy.c, data `wp64w_gen` int8), its GPS-aided INS, the MAVLink RX /
telemetry / mission protocol and the flight plan.  Built from the SimITL worktree's Betaflight branch
`rnn-policy` (detached build worktree `~/code/flap_simulation-wt/bf-rnn-hw`, whose `src/config` is
`matrix-wing-2025.12-gps` (695cdca) with `FC_TARGET_MCU` renamed `STM32G47X` -> `STM32G474` for 2026):

    make BETAFPVG473_WING TOOLS_DIR=/home/miller/code/betaflight/tools OPTIONS="CLOUD_BUILD USE_DSHOT \
      USE_SERIALRX USE_SERIALRX_MAVLINK USE_TELEMETRY USE_TELEMETRY_MAVLINK USE_GPS USE_GPS_UBLOX USE_BLACKBOX \
      USE_FLIGHT_PLAN USE_RNN_POLICY USE_OSD USE_OSD_SD"

99.2 % of the 488 KB code region.  **No CRSF**: the radio must be in ELRS MAVLink mode (to go back to CRSF,
flash a CRSF build).  Upstream's G474 linker script gave the code region 496 KB, past the chip's
512 KB end -- a build it passed failed to flash at 0x08080000; the rnn-policy branch has it at 488 KB.
Flashed 2026-12-09 (backup `backups/fc_diff_all_20261209_pre_rnn.txt` + `fc_dump_all_...`, restored
with `restore_lines --drop "aux 0 " --extra rnn_mavlink_lines.txt`, read back:
`backups/fc_diff_all_20261209_rnn_configured.txt`).  The FC's gyro is a BMI270 at 3.2 kHz
(`pid_process_denom = 1`): 12.8 PID loops per policy step for its 12 chunks; disarmed with the INS
searching, the PID task is 77 us average / 120 us max of 308.

DFU: `bl` from the CLI sometimes leaves the board off USB (the ROM bootloader may lock onto a UART
with traffic -- the GPS); unplug, disconnect the GPS, hold BOOT while plugging in.

The actuator map comes from the config (rnn_policy.c actuatorMap / rnnPolicyServoUs): the elevon
neutrals are the servos' middles (servo 3: 1550), the right motor the one the yaw PID speeds up for
positive yaw (mmix yaw with `yaw_motors_reversed = ON`: motor 0 on this board).  Still check it.

Bench, props off:

1. **Timing.** `tasks` in the CLI, armed with the RNN engaged on a test course (below): the PID
   task's max must stay well under the loop period (308 us at 3.2 kHz).  The policy runs in 12 chunks,
   one per PID loop (12.8 loops per step); a loop too slow for them runs the rest at the step's start.
2. **Actuator map** -- the policy drives the outputs itself: servo outputs 0 = left, 1 = right, sign
   -1 / +1, 0.09 deg/us about each servo's middle; the right motor from the mixer (above).  Check each
   against the airframe before anything else: engage (switch) with the props off and watch which
   elevon / motor answers a hand-moved airframe; a wrong map is a crash.
3. **The link.** ELRS TX/RX in MAVLink mode, QGC on the laptop: heartbeat, attitude, GPS on the map;
   the sticks and switches over MAVLink (Betaflight's receiver tab); STATUSTEXT in QGC's messages.
4. **The mission.** Plan the course in QGC (waypoint 0 the start hover, the loop, back to 0; the
   firmware closes it if the last is not on the first).  QGC uploads relative-altitude items, which
   need home: arm first (props off) or do the gyro-calibration stick command, then upload.  Armed, the
   upload stays in RAM (no flash write); upload disarmed after setting home to keep it.  Read it back.
5. **The INS.** At power-up the AHRS starts at whatever attitude the board is (hand-held is fine), QGC
   shows `RNN: AHRS up, fly to find heading`.  Walk the airframe around briskly (a few metres, changing
   direction) with GPS fixed: `RNN: heading found, INS running`, then `RNN: INS settled` ~10 s later.
   A wrong fit is caught (`RNN: heading lost, refitting`).  Blackbox with `debug_mode = RNN` records it.
6. **The switch** (AUX2, ch6; ARM is on AUX1, ch5, as ELRS MAVLink mode wants). Flip it on the ground: `RNN refused: ...` and nothing moves; it stays off until the
   switch is cycled.  Settled, armed and within 8 m of waypoint 0: `RNN: engaged`; off: `RNN: off`.

In the air: hand launch in TAILSITTER ANGLE, fly a few manoeuvres until `INS settled`, hover near the
start, flip.  It hands back by itself on GPS loss, a degraded estimate, a lost heading or straying
25 m from the course (`RNN handback: ...`), and the switch always takes it back.
