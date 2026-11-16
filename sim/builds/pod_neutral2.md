# pod_neutral2 build sheet

pod_neutral with its pod widened (22 to 27 mm) so the FC plate sits inside it with a wall
to spare: on pod_neutral the plate's tab broke out through the fairing's leading edge.
Roll in sideslip near neutral across the flight: the outer panels swept forward, a steep
fairing from the pod into them, and blended winglets curving down at the tips. 371 mm
span. Sources: `airfoil/pod_neutral2.json` (design), `sim/wings/pod_neutral2.json` (sim
config), `sim/wings/pod_neutral2.bin` (Betaflight eeprom).

Regenerate the CAD into `sim/cad_out/pod_neutral2/` (gitignored):

    uv run --with build123d python -m sim.wing_cad sim/wings/pod_neutral2.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_neutral2.json
    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \
        python -m sim.wing_motion sim/wings/pod_neutral2.json

`views.png` there shows the assembly.

## Printed parts

All sizes fit the 256 mm bed.

| Part | Size, mm | Solid volume, cm3 |
|---|---|---|
| `fuselage.stl` | 140 x 250 x 34 | 161 |
| `wing_left.stl`, `wing_right.stl` | 74 x 75 x 24, the winglet hanging below | 27 each |
| `elevon_left.stl`, `elevon_right.stl` | 72 x 151 x 22 | 26 each |
| `servo_cover_left.stl`, `servo_cover_right.stl` | 33 x 37 x 9 | 1.2 each |
| `fc_plate.stl` | 44 x 44 x 9 | |
| `battery_clip.stl` | 10 x 48 x 6 | |
| `motor_mount_left.stl`, `motor_mount_right.stl` | 7 x 11 x 11 | |

The wing panels print standing on their joint face: the hinge's outboard pivot is a cone on
the elevon's outboard end, pointing outboard into a recess in the panel, whose opening faces
down. The elevon also has a cone at its inboard end, into a socket in the centre piece, so in
this linkage build it has cones at both ends. The 3MF stands it on its inboard end, which suits
the direct-drive elevon (`pod_direct`, a flat face there pressed over the servo horn) but
leaves this one on its cone tip. The winglet's blend is a ruled loft through sections 2 mm apart, faceted at that
pitch.

These are solid CAD volumes. The mass budget assumes a 0.4 mm shell at 860 kg/m3 as
printed, plus a 26 mm hex infill.

## OrcaSlicer project

    uv run python -m sim.orca_project sim/wings/pod_neutral2.json

writes `sim/cad_out/pod_neutral2/pod_neutral2.3mf`, ready to slice with your Creator 5 Pro
presets (the LW-PLA process, filaments as in your last wing project, textured PEI plate):

| Plate | Parts | Orientation | Infill |
|---|---|---|---|
| 1 | centre piece | span vertical, on a joint face | lateral honeycomb through the thickness |
| 2 | elevons | on the inboard end face (servo side), hinge axis vertical, outboard pivot cone up | lateral honeycomb through the thickness |
| 3 | wing panels | span vertical, on the joint face (winglet up) | lateral honeycomb through the wing's thickness, the winglet fin a modifier to plain honeycomb (6 deg off its thickness) |
| 4 (by layer) | servo covers, FC plate, battery clip, motor mounts | each on its biggest flat face | PETG on extruder 4, gyroid 25%, 3 walls |

The airframe parts carry plenty of tree support: from the part as well as the plate,
under anything overhanging more than 50 deg from vertical (the process's own 5 deg left
the standing parts' overhangs bare). Sliced, that is about 172 m of support line under the
centre piece, 14 to 15 m under each elevon and 10 m under each wing panel.

Plates 1 to 3 (the LW-PLA) print one part at a time, left to right: the gantry's rod runs
along Y and the toolheads park on the right, so each part is finished before they come
near it. The parts stand in one row along X, narrow side across it, 114 mm apart (the
92 mm toolhead clearance radius and both brims), and the object list, which sets the
order, runs left to right. Checked in your OrcaSlicer build's CLI: every plate slices,
with one object switch per LW-PLA plate, the left part first.

In OrcaSlicer the lateral honeycomb's lines run square to the infill direction (checked in
the sliced G-code), and its prisms lie along them; the generator sets each volume's
direction from its own thickness as the part lies, and takes the plain honeycomb's
vertical prisms where a section's thickness stands nearer vertical than flat.
"Align infill direction to model" is on: turn a part on the plate and its infill turns
with it. All three plates slice in OrcaSlicer's own CLI (with your `file_start_gcode`
stubbed out: that build does not know its `{print_time_day}` placeholder).

## Shape

| | |
|---|---|
| Centre pod | 27 mm wide, root chord 130 mm |
| Inner panel | 14 mm long, swept 61 deg at the quarter chord: past the 45 deg the model counts as lifting, so a fairing from the pod into the wing, not wing |
| Outer panel | swept **forward** 9.3 deg at the quarter chord, chord 98 to 71 mm |
| Incidence | root -5.9, break +15.0, tip -6.1 deg |
| Tips | 2.1 mm below the root chord plane |
| Winglets | a 4 mm radius blend turning the tip down 83 deg, then a 14 mm fin: 20 mm along the curve, ending 20 mm below the root chord plane. Swept back 34 deg, toed in 1.5 deg, the chord to 45% of the tip's (32 mm), 9.5% thick. Hollow, like the wing: 2.1 g the pair |

## Hardware placement

Stations are aft of the nose.

| Item | Where |
|---|---|
| Battery (1S, 13 g) | 19.1 to 84.1 mm, tilted -5.9 deg with the bay; its lead leaves the forward end |
| FC | centre 28.9 mm, on the cell, flipped, plug on the right of the cell; its plate 6.7 mm inside the leading edge at the closest, 3.9 mm of skin over it |
| Servos (4.5 g each) | 72 mm aft, 47 mm off the centreline, press fit |
| Motors (3.5 g each with prop) | 153.7 mm off the centreline, on the wing panels |
| Wing joint | 125 mm off the centreline, inboard of the motors: the centre piece is as wide as the bed allows; the forward tongue sits behind the motor lead channel where it crosses |
| Elevons | 33 to 176 mm off the centreline, hinge at 60% chord |

## Balance

**CG 60.6 mm aft of the nose, 2.2 mm below the root chord plane.** Model all-up mass is
76.8 g, static margin -0.2% (pitch rests on the FC loop, as on pod_sweep), thrust to
weight 1.30.

Balance on the real airframe and move the cell to hit this. 1.30 is the design floor, so
every gram over is below it.

## Wiring

| Lead | Length | Channel |
|---|---|---|
| FC to motor | 169 mm along its channel | behind the leading edge, crossing the wing joint, out beside the nacelle |
| FC to servo | 64 mm | from the bay's side channel aft of the clip |
| Battery | from the cell's forward end, its bay end 20 mm from the board's pads | the bay's side channel from the board back to the servo channel, no further |

The motor leads are spliced to length: 169 mm each, routed.

## Linkage

| | |
|---|---|
| Rod | 0.8 mm wire, 29.1 mm between its bends, both Z-bends to the same side |
| Elevon horn hole | 6.2 mm below the hinge axis, the root flared 45 deg into the elevon aft of the hole, as built |
| Throw | +46.8 deg trailing edge down, -39.6 up, with the rod bent to put the elevon at 0 with the servo centred |

The model credits +-45.4 deg. Moving the servo's centre in Betaflight so the elevon sits
3.6 deg trailing edge up at centre evens the throw to about +-43 deg; or bend the rod
correspondingly short. The hinge tilts along the elevon (the incidence goes from +15 deg at
the break to -6 at the tip), so the horn's hole is set below the axis square to it.

`sim.wing_motion` least room: 0.26 mm, stub to cover. Test-fit the rod before closing up.

## Flight controller

Flash the settings in `sim/wings/pod_neutral2.bin`.

**The board is upside down and turned 90 deg, and the eeprom does not know that:** set
`align_board_roll = 180` and the yaw alignment that matches, and check every axis in the
Betaflight sensors tab before any flight.

| | P | I | D |
|---|---|---|---|
| Roll | 125 | 70 | 0 |
| Pitch | 125 | 80 | 25 |

Yaw is unchanged from the base config. `simplified_pids_mode` is OFF. Pitch gains are
higher than on the earlier wings: the forward-swept tips put the elevons closer to the CG,
so they have less pitch arm. Tuned in the sim without the servo's 50 Hz update: start lower
and work up.

## Checks before flying

Known from the CAD:

- The only part overlaps are the FC on its plate's standoffs, as in the as-built assembly.
- Thin walls: up to 2 mm2 of section under 0.8 mm along the leading edge 120 to 128 mm out
  each side of the joint, where the motor lead channel runs behind it; a 3.9 mm2 spot by the
  servo channel 44 to 54 mm out; smaller ones elsewhere.
- Skin is 0.5 mm over the servos and 3.6 mm over the FC.

Not settled by the sim:

- Roll in sideslip is near neutral in the model (+0.31 to -0.41 mN m per degree from 0 to
  80 deg angle of attack, against pod_neutral's +0.30 to -0.33): it rolls slightly into a
  slide below ~20 deg and slightly away above. The winglets' interaction with the tip flow
  is the least certain part of that.
- Pitch is quicker than pod_neutral's (47 ms to 30 deg against 64 ms in the model): the
  wider pod moved the balance.
- This is a re-optimization of the pod_neutral you flew, not the same airframe: fly it in
  the sim before printing.
- The motor thrust is the stand's 50 g at 3.9 V; the sim scales its prop model to that.
- The strip model is an estimate past stall, and the prop wash model is unvalidated.
