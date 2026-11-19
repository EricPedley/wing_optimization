# pod_abs build sheet

pod_direct's layout re-optimized to print in Polymaker PolyLite ABS instead of LW-PLA: the
servos on the hinge driving the elevons directly, a pod into a short swept fairing, outer
panels nearly straight. ABS does not foam, so as printed it is 995 kg/m3 against the LW-PLA's
860 (`airfoil_model.MATERIALS`), and pod_direct printed in it comes to 83 g, 6.6 g over the
TWR 1.3 ceiling. Re-optimized under that ceiling the wing shrank: 285 mm span (pod_direct
297), the motors 19 mm further inboard, the winglets down to a 5.5 mm tip extension. It is
also a better airframe by the model's own score (cost 0.237 against pod_direct's 0.489;
pitch to 30 deg in 53 ms against 95). Sources: `airfoil/pod_abs.json` (design),
`sim/wings/pod_abs.json` (sim config), `sim/wings/pod_abs.bin` (Betaflight eeprom),
`sim/tunes/pod_abs_tune.json` (the tune).

Fly it in the sim:

    cd sim/frontend && ./build/wingsim --wing ../wings/pod_abs.json --eeprom ../wings/pod_abs.bin

Regenerate the CAD into `sim/cad_out/pod_abs/` (gitignored):

    uv run --with build123d python -m sim.wing_cad sim/wings/pod_abs.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_abs.json
    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \
        python -m sim.wing_motion sim/wings/pod_abs.json

`views.png` there shows the assembly.

## Printed parts

All fit the 256 mm bed. Sizes are as the parts stand on the plate.

| Part | Size, mm | Material | Sliced, g |
|---|---|---|---|
| `fuselage.stl` (centre piece, out to the joints 110.6 mm each side) | 39 x 175 x 221 | ABS | 29.2 |
| `elevon_left.stl`, `elevon_right.stl` | 16 x 50 x 88 | ABS | 7.5 the pair |
| `wing_left.stl`, `wing_right.stl` (outer panel and winglet) | 14 x 70 x 42 | ABS | 4.8 the pair |
| `servo_cover_*`, `fc_plate`, `battery_clip`, `motor_mount_*`, `joint_key_*` | | ABS | 5.2 |

Their tree support is another 58 g of ABS. The printed ABS airframe slices to 41.4 g at the spool's 1.04 g/cm3, so about 39.6 g after the
slicer-to-scale ratio the LW-PLA build measured (44/46). The model carries 40.5 g, so it errs
about a gram heavy. Weigh the parts: 1.30 is the design floor, and every gram over is below it.

## OrcaSlicer project

    uv run python -m sim.orca_project sim/wings/pod_abs.json

writes `sim/cad_out/pod_abs/pod_abs.3mf`. The airframe is on two new presets, in
`~/.config/OrcaSlicer/user/default/`:

- **`Polymaker PolyLite ABS @FF C5P`** (filament): Flashforge's `ABS Basic @FF C5P` (the
  chamber heated to 60 C, the exhaust fan, pressure advance) with PolyLite ABS's datasheet (TDS
  V5.6): 255 C (260 first layer; 245 to 265), textured PEI at 100 C, density 1.04, 12 mm3/s.
  The part fan off but for 20% on short layers and 30% on overhangs (the datasheet says off;
  the standing parts' thin tips need a little), off for the first 3 layers. Retraction 1 mm at
  30 mm/s.
- **`0.20mm ABS Airframe @FF C5`** (process): the LW-PLA process's structure (the single
  wall, two top and bottom layers and 2% lateral honeycomb the mass model assumes, brim ears)
  printed layer by layer, at Flashforge's `0.20mm Standard @FF C5` speeds and accelerations
  (walls 200 to 300 mm/s, 5000 to 10000 mm/s2). Flashforge has no ABS process for the C5: its
  material limits are in the filament, and its 12 mm3/s cap holds the walls near 140 mm/s.
  That 12 is Orca's generic ABS figure for a standard direct-drive hotend (its PolyLite ABS
  and Generic ABS presets both carry it), not a measurement on this printer: Polymaker quotes
  50 to 200 mm/s, about 17 mm3/s at this line. Orca's max volumetric speed calibration on
  the first spool would say what this hotend really does. The LW-PLA's 40 mm/s was for its
  foaming. If the single wall comes out weak or
  rough at speed, the old 40 mm/s version is kept in
  `sim/cad_out/pod_abs_opt/abs_process_40mms.json`.

| Plate | Parts | Time | Orientation |
|---|---|---|---|
| 1 (by layer) | everything: centre piece, elevons, wing panels, servo covers, FC plate, battery clip, motor mounts, joint keys | 7 h 05 | centre piece span vertical on a joint face; elevons on their inboard end face (servo side), hinge vertical, outboard pivot cone up; wing panels span vertical on the joint face (winglet up); the hardware on its biggest flat face, gyroid 25%, 3 walls |

One plate, one filament, extruder 1. Layer by layer the elevons and panels no longer wait out
the minimum layer time on their own, and nothing has to clear the toolheads: 7 h 05 for the
whole aircraft, against 8 h 43 for the airframe on three plates one part at a time and the
PETG hardware on a fourth. The hardware is ABS too (PETG on the LW-PLA builds), 1.8 g
lighter. The parts stand both brims and 10 mm apart: at 14 mm OrcaSlicer finds their paths in
conflict and will not slice. The tree support comes to 59 g. It slices in your OrcaSlicer
build's CLI with no warnings (with `machine_start_gcode` stubbed: that build does not know
`{print_time_day}`), heating the chamber to 60 C and waiting for it (`M191`).

For the ABS:

- Dry the spool first: 70 C for 6 h (datasheet).
- Keep the door shut until the parts are cool. The brim ears hold the corners, but a draught
  on a standing single-wall part warps it.
- ABS shrinks more than LW-PLA (roughly 0.5 to 0.7%). Test-fit the press fits before the full
  print: the servo pocket in the centre piece, the elevon's pocket over the servo horn, and the
  joint keys in their slots. If they are tight, set XY hole compensation rather than editing the
  CAD.
- Tree support comes off ABS less cleanly than off LW-PLA. Most of it is under the centre
  piece: go gently round the leading edge and the motor lead channel.
- Ventilate: ABS fumes.

## Shape

| | |
|---|---|
| Centre pod | 34.5 mm wide, root chord 112 mm, 22.2 mm deep (19.8%) |
| Inner panel | 12 mm long, its leading edge swept 74 deg: past the 45 deg the model counts as lifting, so a fairing from the pod into the wing, not wing. The break chord, 134 mm, is longer than the root |
| Outer panel | leading edge swept 3.7 deg, quarter chord swept forward 4.9 deg, chord 134 to 66 mm, 11.7% thick |
| Incidence | root -7.0, break +14.2, tip +3.0 deg |
| Tips | 3.6 mm below the root chord plane |
| Winglets | an 18 mm radius blend turning the tip down 13 deg, then a 5.5 mm fin: 9.5 mm along the curve, ending 152 mm out. Swept back 60 deg, toed out 10.8 deg, the chord to 23% of the tip's (15 mm), 20% thick, camber 0.15. A tip cap, not a fin |
| Elevons | 54 to 132 mm off the centreline, hinge at 58.5% chord, +-45 deg |

## Hardware placement

Stations are aft of the nose.

| Item | Where |
|---|---|
| Battery (1S, 13 g) | 20.1 to 85.1 mm, tilted -7.0 deg with the bay, its underside flush with the open belly |
| FC | centre 30.1 mm, on the cell, plug on the right of the cell; 3.8 mm of skin over it |
| Servos (4.5 g each) | on the hinge, 115.7 mm aft, 38.7 mm off the centreline, press fit, the elevon pressed over the horn |
| Motors (3.5 g each with prop) | 105.1 mm off the centreline, on the centre piece just inboard of the joint; the prop disk 17.5 mm ahead of the leading edge, the bell 10.0 mm clear of the wing |
| Wing joint | 110.6 mm off the centreline, a printed key in a slot across the flush faces |

## Balance

**CG 75.8 mm aft of the nose, 2.6 mm below the root chord plane.** Model all-up mass is
76.9 g, static margin +0.03% (neutral: pitch rests on the FC loop, as on pod_direct), thrust
to weight 1.30, stall 7.3 m/s.

Balance on the real airframe and move the cell to hit this.

## Wiring

| Lead | Length | Channel |
|---|---|---|
| FC to motor | 119 mm along its channel | behind the leading edge, out beside the nacelle |
| FC to servo | from the bay's side channel to the servo, whose lead leaves the body's end face | |
| Battery | from the cell's forward end | the bay's side channel from the board back to the servo channel |

The motor leads are spliced to length.

## Elevon drive

Direct: the servo's output axis is on the hinge line at the elevon's inboard end, and the
elevon is pressed over the servo horn, with the outboard pivot cone in its recess in the wing
panel. No rod. The model gives the elevon the servo's full +-45 deg.

`sim.wing_motion` (direct-drive check: the elevon turned through +-45 deg against the centre
piece, the panel and the servo, both ways) gives a least room of 0.13 mm, at the outboard pivot
cone's clearance in the panel. That is the same as pod_direct.

## Flight controller

Flash the settings in `sim/wings/pod_abs.bin`.

**The board is stacked on the cell as on pod_neutral2 and pod_direct (upside down, turned
90 deg), and the eeprom does not know that:** set `align_board_roll = 180` and the yaw
alignment that matches, and check every axis in the Betaflight sensors tab before any flight.

| | P | I | D |
|---|---|---|---|
| Roll | 145 | 120 | 0 |
| Pitch | 150 | 100 | 25 |

Yaw is unchanged from the base config. `simplified_pids_mode` is OFF. Tuned in SimITL for
peak sensitivity at most 2 both in hover in the prop wash and at 18 m/s, designed at
overshoot caps of 25% (roll) and 50% (pitch). Flown through Betaflight with those gains:

| | Base config rise / overshoot | Tuned |
|---|---|---|
| Roll, hover | 90 ms / 30% | 46 ms / 23% |
| Roll, 18 m/s | 36 ms / 11% | 21 ms / 37% |
| Pitch, hover | 50 ms / 38% | 31 ms / 32% |
| Pitch, 18 m/s | 17 ms / 39% | 13 ms / 51% |

The fast pitch fit is poor (R^2 0.55; pod_direct's was 0.13), so the 51% is the least certain
number here. Tuned without the servo's 50 Hz update: start lower and work up.

Flown through Betaflight in SimITL with this eeprom:

- **Hover in ANGLE** (AUX2 high; the `sim/test_hover_angle.py` check with this config): it
  holds hands-off within 1.5 deg of upright, and kicked about each axis (4 rad/s) it tips at
  most 12 deg and settles back within 0.1 deg. pod_direct, the same way: 8 deg hands-off,
  23 deg kicked.
- **Acro script** (`uv run --with websocket-client python -m sim.wing_testflight pod_abs`:
  hover, pitch over, a full roll each way, a loop, pitch back up): it flies through, rolling at
  310 to 340 deg/s and steady within 15 deg/s once the sticks centre. The throttle is not
  trimmed, so it glides down through the manoeuvres, and the open-loop pitch-up after the loop
  does not put it back upright (it settled steady but falling): recover in ANGLE.

## Checks before flying

Known from the CAD:

- Every STL is closed. The winglet's 15 mm, 20% thick end tessellated with a gap at
  build123d's default, so `wing_cad` re-exports a part that comes out open at 1e-4 mm.
- The only part overlaps are the FC on its plate's standoffs, as in the as-built assembly.
- Thin walls: 5 mm2 under the battery clip's pocket 49 to 60 mm aft, 10 mm off the centreline
  (the clip covers it); 3.2 mm2 by the servo pocket 48 to 56 mm out; under 2 mm2 elsewhere.
- Skin is 0.7 mm over the servos and 3.8 mm over the FC.

Not settled by the sim:

- This is a new basin, not pod_direct in another plastic: fly it in the sim before printing.
- The mass model knows only ABS's density. ABS's stiffness and strength on a 0.4 mm wall,
  and its shrinkage at the press fits, are not modelled.
- The winglets are a 5.5 mm tip cap: the optimizer took them away rather than pay for them in
  ABS. Its last few variables (the cap's thickness and camber) sit on their bounds, and are
  worth little either way.
- The motor thrust is the stand's 50 g at 3.9 V; the sim scales its prop model to that.
- The strip model is an estimate past stall, and the prop wash model is unvalidated.
