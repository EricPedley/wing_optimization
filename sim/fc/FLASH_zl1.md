# Flash and test: `zl1` (2026-12-31)

`fm4b`'s firmware with another policy, `ZL1`: the first trained from random weights to beat fm4 on every firmware
score, with a critic of its own for each task (PufferLib branch `joint-scratch`, `ts_cloud/scratch/LAB.md`). One seed.
Outside the network's weights and the build date the two images are the same, byte for byte: the switches, `rnn_rth_alt`,
the slice timing and the stack are `fm4b`'s, and the config stays. **Not flown.** The numbers under "Simulation" are simulated.

**On the real FC since 2027-01-01**: flashed over `fm4b` (the whole chip read back first, and byte for byte `fm4b`'s image),
the config unchanged by the flash. `rnn_rth_alt` is 10 on the FC, and was before the flash (20 on 12-27).
Self-test: 2 of 3 runs passed; the first failed on the stack alone (1552 B, limit 1536; 1528 in the other two, as `fm4b`).
Slices p99 148 us of 150, the worst 370 of 375; the policy's outputs as SITL's in all three (`selftest/joint_zl1_fc_20270101.txt`).

**The stack**: the peak moves with the interrupts that land on the deepest call (the EKF's force model, not the network).
Below the 2048 B the linker reserves, 1560 B more are unused in this image (0x2001f1d8-0x2001f7f0, above the vector table),
so 3.6 KB can be used before anything is overwritten. The worst case from the disassembly, every interrupt level
nested and libm's large-angle branch taken, is about 2.3 KB (indirect calls followed by hand). The limit is as it was.

**Before any policy mode**: the FC's mount repaired, and a manual full-throttle log whose accelerometer agrees with
12-25's (on 12-27 two of the four posts had sheared, and the return home went straight up).

## 1. Flash (battery off, props off, Configurator closed)

Hold BOOT while plugging in USB, then:

    PYTHONPATH=. uv run --with pyusb python -m sim.fc.dfuse_flash sim/fc/firmware/betaflight_rnn-joint_zl1_BETAFPVG473_WING.hex --protect 08004000:08006000

Unplug, plug in without BOOT, and compare a new `diff all` with the one from before: nothing may have changed.

## 2. Self-test (disarmed)

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_zl1.bin

It must end with `self-test PASSED`. Use this recording: it holds this policy's outputs, others fail.
If only the stack fails, and by a few bytes, run it again (above).

## 3. Try it in the simulator

    sim/frontend/fly_rth.sh        (or: wingsim-rth)

This image's code with your radio and the plane's switches: ch8 (AUX4) high returns home, ch6 (AUX2) high flies the lap,
middle is RNN ACRO. The status line says what the policy does, or why it does not engage. Pink: home and the hover point.

## 4. Props off, then fly

As in `FLASH_fm4.md`, sections 4 and 5: props-off check of the elevons, RNN ACRO at 50 m or higher, return home from a slow
hover, waypoints from 20 m. A hover height of 5-10 m leaves little room for GPS drift.

**Go back**: `firmware/betaflight_rnn-joint_fm4b_BETAFPVG473_WING.hex`, the same way; the config stays.

## Simulation (the real firmware code, the FC's timing, 4 m/s wind)

24 laps and 24 acro tests:

| | fm4 | zl1 |
|---|---|---|
| gate miss, typical / worst tenth (m) | 0.80 / 1.83 | 0.72 / 1.54 |
| hold at the finish (m) | 0.44 | 0.27 |
| hover: motors (/s), turning (rad/s) | 0.38, 0.55 | 0.17, 0.27 |
| lap: turning (rad/s), motors (/s) | 2.78, 0.76 | 2.59, 0.62 |
| lap time, slowest lap (s) | 13.4, 24.3 | 11.8, 15.8 |
| acro error: roll, pitch, yaw (deg/s) | 17.2, 28.0, 1.21 | 6.2, 22.1, 1.09 |

Lap by lap, miss, lap time and pitch are ahead but not clearly, and yaw is a tie. No lap was lost here; in the training
simulator 5 of 480 laps hung near the start.

**Return home**: 21 of 21 flights came home, from 1-234 m away, with `rnn_rth_alt` at 5, 10, 20, 60 and 100, six of them out of hard
acro or a lap. The hover was within 5.2 m of the point: nearly all of that is the GPS's error (without it 1.5 m; in its own
frame it holds the height within 0.3 m), and fm4b is as far off with the same errors. **Low dives are the weak spot**: switched on at
7 m in a dive (18 m/s down) it came down to 0.9 m, at 5.5 m (7 m/s down) to 1.3 m; fm4b, from 13 m in the first one, to 3.6 m.
One flight fell from its hover 243 s after the start of the log with the simulated 500 mAh battery flat (throttle at its
stop, rpm falling): it does not land by itself.

**Laps from anywhere**: 8 of 8 reached the first waypoint (6-182 m away) and flew the course.

The self-test's replay passes in SITL. The heights of a mission are still stored at the upload, as on `fm4b` (the
home-altitude work uncommitted in `SimITL` is not in this image).

Policy: `ts_logs/joint/policy_scratch_zl1.bin` on PufferLib's `joint-scratch`.
