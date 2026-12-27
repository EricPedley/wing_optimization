# Flash and test: `fm3` (2026-12-26)

**Superseded by `fm4`** ([FLASH_fm4.md](FLASH_fm4.md)).

`fm2` trained further on courses like the real one: gates 4-9 m apart and starts from a standing hover, which the
earlier training hardly had. It keeps fm2's smooth hover and gets back nearly all of fm1's speed. Same firmware as
`jF3-timing`: only the network weights, the build date and the config label differ. No config change.

Not tested on the real FC or in the air. Everything below "Simulation" is simulated.

## 1. Flash (battery off, props off, Configurator closed)

    PYTHONPATH=. uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; c=CLI(); open('sim/fc/backups/fc_diff_all_20261226_pre_fm3.txt','w').write(c.cmd('diff all',15)); c.close()"

Unplug USB, hold BOOT while plugging it back in, then:

    PYTHONPATH=. uv run --with pyusb python -m sim.fc.dfuse_flash sim/fc/firmware/betaflight_rnn-joint_fm3_BETAFPVG473_WING.hex --protect 08004000:08006000

## 2. Self-test (disarmed)

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_fm3.bin

It must end with `self-test PASSED`. Use this recording, not `joint_lap_acro.bin`: that one is jF3's and will fail.

## 3. Props off

Arm, hold the plane, switch to RNN ACRO (AUX2 middle). Roll, pitch and yaw the plane by hand: each elevon must
push back against the motion. Then check `tasks` in the CLI: the PID task's max well under 308 us.
Both checks were still open for jF3.

## 4. Fly, in this order

1. **RNN ACRO, 50 m or higher, light wind.** Small inputs at cruise, then larger rolls, then faster.
   The roll shake jF3 had at speed should be gone. AUX2 low takes control back.
   **Keep the speed up**: below about 10 m/s, with a large pitch or roll command, the simulated plane sometimes
   stalls and the nose snaps over (up to ~800 deg/s, over in under half a second).
2. **Waypoints (AUX2 high)**, only if acro was good. Every gate and the finish 20 m or higher, light wind, and
   nothing within 10 m of the course: in simulation it missed gates by up to 6.8 m and once
   sank from 12 m to 4.8 m on the way round.
   At the finish it should hover with smooth throttle, off the point by the GPS's drift.
   If it stops and hovers in mid-course, take control back with AUX2 low (1 % of the randomized simulated laps).
   This firmware still stores GPS heights at upload, which was 11 m off on 12-25: upload right before flying and
   compare the heights it prints with what you expect.

Save the blackbox log whatever happens; it is the next system-identification data.

**Go back to jF3** if it shakes, or an elevon moves the wrong way: flash
`sim/fc/firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex` the same way
(self-test recording `sim/fc/selftest/joint_lap_acro.bin`).

## Simulation: the real firmware code on the flight-matched airframe

(Correction, 12-27: every one of these laps had the same simulated GPS drift, about 2-3 m low at the finish. The
comparison between policies stands; the heights and misses themselves are one drift's, not typical ones.)

23 laps at 12 m in 4 m/s wind. fm3 was picked using 12 of them; the other 11 were flown afterwards and agree.

| | fm1 | fm2 | fm3 |
|---|---|---|---|
| time to fly the course | 8.2 s | 10.4 s | 8.4 s |
| laps with a gate miss over 4.5 m | 1 of 23 | 13 of 23 | 4 of 23 |
| worst gate miss | 5.2 m | 7.5 m | 6.4 m |
| laps with all 18 gates | 15 of 23 | 12 of 23 | 9 of 23 |
| lowest height | 8.1 m | 1.2 m | 5.5 m |
| holding the finish: time at full throttle | 62 % | 6 % | 8 % |
| ... throttle movement per motor, per second | 3.5 | 0.45 | 0.55 |
| acro, mean rate error roll / pitch / yaw (deg/s, 8 tests) | 12 / 22 / 1 | 14 / 23 / 1 | 11 / 21 / 1 |

fm3 also flew 8 laps in other conditions (calm, slow servo, old airframe model, other winds): none hit the ground,
worst miss 6.8 m, lowest 4.8 m. On the old airframe model its acro is worse than fm2's (37 / 38 against 23 / 21 deg/s).

On the training flight model, the same course from a standing hover:

| | fm1 | fm2 | fm3 |
|---|---|---|---|
| 600 laps, randomized airframes, 4 m/s wind: finished / crashed / never finished | 471 / 97 / 32 | 475 / 75 / 50 | 556 / 38 / 6 |
| 200 laps, nominal airframe, 16 ms more control delay: crashed | 163 | 0 | 0 |

Not chosen: `d05`, trained with half the motor penalty. Slightly faster and more accurate on the firmware laps, but it
crashed on 273 of the 600 randomized laps and 87 of the 200 delayed ones.

The least certain part of the simulation is the servo's lag and delay.

The uncommitted home-altitude work in `SimITL` is not in this image.
Policy: `~/code/PufferLib5/ts_logs/joint/policy_fm3.bin` (`d10` run on to its end, motor weight 0.1).
