# Flash and test: `fm4b` (2026-12-27)

`fm4b` is `fm4` (same policy) with the return height settable: `rnn_rth_alt`. Its self-test recording is its own.

`fm3` trained further with the ground close under low gates, gates scored where the plane thinks it is, and a crash
costing more. The firmware also changes: **return to home on AUX4 (where INDI was)**, and **laps start from anywhere**.

**On the real FC since 12-27**: flashed, configured, self-test passed (stack 1528 of 2048 B, slices p99 141 us of 150, the
worst 365 of 375). Not flown. Everything below "Simulation" is simulated.

## 1. Flash (battery off, props off, Configurator closed)

    PYTHONPATH=. uv run --with pyserial python -c "from sim.fc.fc_cli import CLI; c=CLI(); open('sim/fc/backups/fc_diff_all_20261227_pre_fm4.txt','w').write(c.cmd('diff all',15)); c.close()"

Unplug USB, hold BOOT while plugging it back in, then:

    PYTHONPATH=. uv run --with pyusb python -m sim.fc.dfuse_flash sim/fc/firmware/betaflight_rnn-joint_fm4b_BETAFPVG473_WING.hex --protect 08004000:08006000

## 2. Config (CLI)

**The first boot of this image resets the whole config to defaults** (`config reset: PG_MISSING 601`, from the new
setting), although the flash leaves its pages alone; so does going back to jF3, perhaps. Paste the lines of the `diff all`
from step 1 into the CLI (it starts with `defaults nosave`), with these in place of their old values, then `save`, and
compare a new `diff all` with it:

    aux 3 104 3 1700 2100 0 0
    set gps_set_home_point_once = OFF
    set rnn_rth_alt = 20
    save

- The first line moves AUX4 high from INDI to RNN RTH. **Without it AUX4 still turns INDI on.** First check with `aux`
  that slot 3 is the INDI line (`aux 3 101 3 ...`), as in the 12-24 backup.
- `rnn_rth_alt`: the return height, whole metres above home, 5-100 (20 if never set). If you engage higher, it keeps
  that height. At 5-10 m, drift and home's own error leave little room above the ground.
- The second takes home at every arming. It was ON: home stayed where you FIRST armed after power-up, e.g. the bench.

## 3. Self-test (disarmed)

    PYTHONPATH=. uv run --with pyserial python -m sim.fc.rnn_selftest run --rec sim/fc/selftest/joint_fm4b.bin

It must end with `self-test PASSED`. Use this recording: older ones have another format and fail.
It covers a lap, acro and a return home, and is the first check of the new code's stack and timing on the real chip.

## 4. Props off

Arm, hold the plane, switch to RNN ACRO (AUX2 middle). Roll, pitch and yaw it by hand: each elevon must push back
against the motion. Then `tasks` in the CLI: the PID task's max well under 308 us. Still open since jF3.

## 5. Fly, in this order

1. **RNN ACRO, 50 m or higher, light wind.** Small inputs, then larger, then faster. AUX2 low takes control back.
2. **Return to home**, from a slow hover 20-30 m out and 20 m up, after `RNN: INS settled`. AUX4 high:
   `RNN: returning home`. Then from farther out, then at speed.
3. **Waypoints (AUX2 high)**, gates at 20 m first, from a hover near the first waypoint. Lower them in steps.

| switch | does |
|---|---|
| AUX4 high | return home; overrides AUX2 |
| AUX2 high / middle / low | waypoints / RNN ACRO / your own mode |

**Return to home** climbs at about 45 deg to `rnn_rth_alt` above home (or keeps its height if higher), flies straight there and
hovers. It does not land and does not avoid obstacles: the straight line must be clear. AUX4 low hands over to
whatever AUX2 selects, so have AUX2 low unless you want it to start a lap. It needs the INS settled and a home, else
`RNN refused: ...` and your own mode flies. It is a switch only: losing the radio does not start it.

**Waypoints** now fly straight from wherever you are to the first waypoint, then the course. Refused beyond 500 m.
Coming from far above the course it sinks at only about 2 m/s: be within 20 m of the first waypoint's height.

**It is fast**: 20-26 m/s on a straight longer than about 40 m, in simulation. The real plane has cruised at 8-13 m/s.

GPS heights are still stored at upload (11 m off on 12-25): upload right before flying, compare the heights.
GPS drift moves the whole course, 1.5 m typical in height in simulation: the policy cannot see it.

Save the blackbox log. **Go back to jF3**: `sim/fc/firmware/betaflight_rnn-joint_jF3-timing_BETAFPVG473_WING.hex`, and
restore `aux 3 101 3 1700 2100 0 0`.

## Simulation

The training model with the course 4 m above the ground, 4 m/s wind, randomized airframes (3 x 150 laps: normal, weak
and strong thrust), misses in the plane's own frame:

| | fm3 | fm4 |
|---|---|---|
| typical gate miss | 0.87 m | 0.45 m |
| 1 in 10 gates missed by more than | 2.1-2.4 m | 1.3-1.4 m |
| laps crashed | 93 (21 %) | 46 (10 %); at 30 % less thrust 29 of 150 |

The real firmware code, course 5 m up, 4 m/s wind:

| | fm3 | fm4 |
|---|---|---|
| no GPS drift, 18 laps: hit the ground | 2 | 0 (lowest 3.3 m) |
| GPS drift, laps that hit the ground | 2 of 22 | 1 of 46 |

Acro on 20 tests is like fm3's. With the course at 12 m, 7 laps: lowest 8.9 m (fm3 4.8 m).

Return to home, GPS drift on: 10 of 10 flights ended hovering within 3 m of the point, from 1-134 m away. Out of hard
acro at up to 27 m/s (6 flights, from 32 m up or higher, on the build just before) it lost 10 m of height at most.
Switched on in a 15 m/s dive at 13 m it came within 0.1 m of the ground, and an earlier build hit it.
On `fm4b`, 17 flights with `rnn_rth_alt` at 5, 20, 60, 80 and 100, from up to 407 m away: all got home and hovered within
4 m of the point (10, 40 and 50 too, on the build just before). Tall climbs (100 m) first stopped 8 m short; the climb's
gates are now closer together. The same low dive (15 m/s at 13 m) came down to 0.0 m, then recovered. The 407 m flight
hovered at home until the simulated 500 mAh battery ran flat, about 70 s after the switch, and fell.
Laps from anywhere: 14 of 14 reached the first waypoint (2-182 m away, up to 65 m above it).
On an earlier build one lap started 5 m up, for a course at 8 m, touched the ground; the same start is clean on this one.

Not chosen: `c1`, a crash costing a third as much: 86 crashes against 61 on 600 more laps, and slightly larger misses.

The home-altitude work uncommitted in `SimITL` is not in this image.
Policy: `~/code/PufferLib5/ts_logs/joint/policy_fm4.bin` (`c3` of `ts_cloud/joint/finetune4.py`).
Firmware change: `~/code/PufferLib5/ts_cloud/joint/fc_rth_way.patch`; test: `sim/fc/home_way_sitl.py`.
