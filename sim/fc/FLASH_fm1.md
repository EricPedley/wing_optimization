# Flash and test: `fm1` (2026-12-26)

> **Superseded by `FLASH_fm3.md`. Don't fly fm1 in waypoint mode**: holding the finish it pulses the motors between
> about 0.1 and full throttle (62 % of the time at full), and 16 ms more control delay than modelled made it crash on
> 34 of 40 simulated laps. RNN ACRO is not affected.

The joint policy retrained on airframes matched to the 12-25 flight log. Same firmware as the plane has
now (`jF3-timing`): only the network weights, the build date and the config label differ. No config change.

Not tested on the real FC or in the air. Everything below "Simulation" is simulated.

## 1. Flash (battery off, props off, Configurator closed)

    PYTHONPATH=. uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; c=CLI(); open('sim/fc/backups/fc_diff_all_20261226_pre_fm1.txt','w').write(c.cmd('diff all',15)); c.close()"

Unplug USB, hold BOOT while plugging it back in, then:

    PYTHONPATH=. uv run --with pyusb python -m sim.fc.dfuse_flash sim/fc/firmware/betaflight_rnn-joint_fm1_BETAFPVG473_WING.hex --protect 08004000:08006000

## 2. Self-test (disarmed)

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_fm1.bin

It must end with `self-test PASSED`. Use this recording, not `joint_lap_acro.bin`: that one is jF3's and will fail.

## 3. Props off

Arm, hold the plane, switch to RNN ACRO (AUX2 middle). Roll, pitch and yaw the plane by hand: each elevon must
push back against the motion. Then check `tasks` in the CLI: the PID task's max well under 308 us.
Both checks were still open for jF3.

## 4. Fly, in this order

1. **RNN ACRO, 50 m or higher, light wind.** Small inputs at cruise, then larger rolls, then faster.
   The roll shake jF3 had at speed should be gone. AUX2 low takes control back.
   **Keep the speed up**: below about 10 m/s, with a large pitch or roll command, the simulated plane sometimes
   stalls and the nose snaps over (up to ~500 deg/s, over in under half a second).
2. **Waypoints (AUX2 high)**, only if acro was good. Every gate and the finish 20 m or higher, light wind.
   This firmware still stores GPS heights at upload, which was 11 m off on 12-25: upload right before flying and
   compare the heights it prints with what you expect.

Save the blackbox log whatever happens; it is the next system-identification data.

**Go back to jF3** if it shakes, or an elevon moves the wrong way: flash
`sim/fc/firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex` the same way
(self-test recording `sim/fc/selftest/joint_lap_acro.bin`).

## Simulation: the real firmware code on the flight-matched airframe

| | jF3 (on the plane) | fm1 |
|---|---|---|
| acro, mean rate error roll / pitch / yaw (deg/s, 8 tests) | 40 / 39 / 6 | 12 / 22 / 1 |
| roll shake 5.5-12 Hz (deg/s) | 58 | 3 |
| 4 m/s wind, 12 laps flown at 12 m: laps that hit the ground | 2 | 0 |
| lowest height over those laps | 0.0 m | 8.1 m |
| laps with all 18 gates | 0 of 12 | 7 of 12 |
| worst gate miss | 12.2 m | 4.0 m |

fm1 also flew without loss with a slower servo, a quicker servo and the pre-flight airframe model.
The least certain part of the simulation is the servo's lag and delay.

The uncommitted home-altitude work in `SimITL` is not in this image.
Policy: `~/code/PufferLib5/ts_logs/joint/policy_fm1.bin` (`final_100pct`, 12 B steps).
