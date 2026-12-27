# Flash and test: `fm2` (2026-12-26)

> **Superseded by `FLASH_fm3.md`**: as smooth in the hover, faster and more accurate through the gates.

`fm1` fine-tuned so that it no longer pulses the motors between low and full throttle in the hover. The motor
action-rate penalty is now charged on the network's raw output; before, the exploration noise made it cheaper to sit
at full throttle. Same firmware as `jF3-timing`: only the network weights, the build date and the config label differ.
No config change.

**The price: slower and less accurate through the gates than `fm1`** (table below).

Not tested on the real FC or in the air. Everything below "Simulation" is simulated.

## 1. Flash (battery off, props off, Configurator closed)

    PYTHONPATH=. uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; c=CLI(); open('sim/fc/backups/fc_diff_all_20261226_pre_fm2.txt','w').write(c.cmd('diff all',15)); c.close()"

Unplug USB, hold BOOT while plugging it back in, then:

    PYTHONPATH=. uv run --with pyusb python -m sim.fc.dfuse_flash sim/fc/firmware/betaflight_rnn-joint_fm2_BETAFPVG473_WING.hex --protect 08004000:08006000

## 2. Self-test (disarmed)

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_fm2.bin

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
2. **Waypoints (AUX2 high)**, only if acro was good. Every gate and the finish 20 m or higher, light wind, and
   nothing within 10 m of the course: in simulation it missed gates by up to 6.8 m.
   At the finish it should hover with smooth throttle, about 2-3 m below the point.
   If it stops and hovers in mid-course, take control back with AUX2 low (6 % of the randomized simulated laps).
   This firmware still stores GPS heights at upload, which was 11 m off on 12-25: upload right before flying and
   compare the heights it prints with what you expect.

Save the blackbox log whatever happens; it is the next system-identification data.

**Go back to jF3** if it shakes, or an elevon moves the wrong way: flash
`sim/fc/firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex` the same way
(self-test recording `sim/fc/selftest/joint_lap_acro.bin`).

## Simulation: the real firmware code on the flight-matched airframe

| | fm1 | fm2 |
|---|---|---|
| acro, mean rate error roll / pitch / yaw (deg/s, 8 tests) | 12 / 22 / 1 | 14 / 23 / 1 |
| holding the finish, 4 m/s wind: time at full throttle | 62 % | 5 % |
| ... throttle movement per motor, per second | 3.5 | 0.44 |
| 12 laps at 12 m in 4 m/s wind: laps that hit the ground | 0 | 0 |
| lowest height over those laps | 8.1 m | 8.0 m |
| laps with all 18 gates | 7 of 12 | 5 of 12 |
| laps with a gate miss over 4.5 m | 0 of 12 | 8 of 12 |
| worst gate miss | 4.0 m | 6.8 m |
| time to fly the course | 8.2 s | 9.8 s |

On the training flight model, the same course from a standing hover:

| | fm1 | fm2 |
|---|---|---|
| 300 laps, randomized airframes, 4 m/s wind: finished / crashed / never finished | 234 / 51 / 15 | 248 / 34 / 18 |
| 40 laps, nominal airframe, 16 ms more control delay: crashed | 34 | 0 |

The least certain part of the simulation is the servo's lag and delay.

The uncommitted home-altitude work in `SimITL` is not in this image.
Policy: `~/code/PufferLib5/ts_logs/joint/policy_fm2.bin` (`r10`: 0.8 B steps from fm1, motor weight 0.1).
