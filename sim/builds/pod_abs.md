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

    sim/setup.sh                                    # once: builds everything
    sim/frontend/build/wingsim --wing pod_abs --preset 2   # boots on pod_abs.bin

Regenerate the CAD into `sim/cad_out/pod_abs/` (gitignored):

    uv run --with build123d --with shapely python -m sim.wing_cad sim/wings/pod_abs.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_abs.json
    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \
        python -m sim.wing_motion sim/wings/pod_abs.json

`views.png` there shows the assembly.

## Printed parts

All fit the 256 mm bed. Sizes are as the parts stand on the plate.

| Part | Size, mm | Material |
|---|---|---|
| `fuselage.stl` (centre piece, out to the joints 62.1 mm each side, where the elevon's inboard end face meets the trailing edge) | 175 x 39 x 124 | ABS |
| `elevon_left.stl`, `elevon_right.stl` | 50 x 16 x 88 | ABS |
| `wing_left.stl`, `wing_right.stl` (the panel ahead of the elevon, 62 to 131 mm out, with the motor nacelle) | 67 x 20 x 69 | ABS |
| `wingtip_left.stl`, `wingtip_right.stl` (beyond the elevon's outboard end, with the winglet and the outboard cone's recess) | 71 x 13 x 25 | ABS |
| `servo_cover_*`, `fc_plate`, `bay_cover`, `motor_mount_*`, `joint_key_*`, `tip_key_*` | | ABS |

The motor mounts are built by `wing_cad.motor_mount`, not moved from the as-built mesh, their
pilots for the three radial screws (1.4 mm, from 1 mm off the axis out) drilled along the
nacelle's own screw axes (`wing_cad.RADIAL_HOLE`). Those are inboard and 60 deg either side of
outboard, so every screw goes into one of the spigot's three arms, as on the as-built mount.
(The nacelle's holes used to be 60 deg round from there, down the Vs between the arms, which
the as-built mount's pilots did not meet.) The motor's three screw holes in the flange are
0.1 mm wider than as built (1.68 mm).

The plate slices to 88.6 g of ABS and 8.1 g of PETG: 24.5 g of ABS tree support with its
interface in the PETG, 1.4 g of brim, 48.3 g of parts, and the prime tower (about 13 g of ABS
and 7.6 g of PETG). The previous cut (the centre piece out to the nacelles, 221 mm
standing) took 58 g of support. Before the extra cut, the printed ABS airframe sliced to 41.4 g
at the spool's 1.04 g/cm3, so about 39.6 g after the slicer-to-scale ratio the LW-PLA build
measured (44/46). The model carries 40.5 g, so it errs about a gram heavy. The cuts add two
keys and a little solid infill at the new faces. Weigh the parts: 1.30 is the design floor,
and every gram over is below it.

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
| 1 (by layer) | everything: centre piece, elevons, wing panels, tips, servo covers, FC plate, bay cover, motor mounts, joint and tip keys, prime tower | 7 h 09 | centre piece span vertical on a joint face; elevons on their inboard end face (servo side), hinge vertical, outboard pivot cone up; wing panels span vertical on the joint face; tips on the face against the elevon's outboard end, square to the hinge, the cone's recess opening on the bed; the servo covers, FC plate and motor mounts on their biggest flat face, gyroid 25%, 3 walls; the bay cover span vertical as the centre piece is; the keys on a long side at the process's own settings, so they are mostly wall. Some parts are turned 90 deg on the plate to fit it |

One plate, the ABS on extruder 4 and the support interface in PETG on extruder 3, as the
toolheads are loaded (`orca_project.AIRFRAME`, `SUPPORT_INTERFACE`): PETG hardly bonds to ABS, so the trees part cleanly from
the airframe. Two interface layers on top of the trees and two under them where they stand on
a part, both with no gap; the trees' body is ABS. In the sliced G-code 99% of the support
touching a part from below is the PETG (on a 0.15 mm grid; the rest is a branch's edge beside
a part line). Orca lays the PETG interface sparser than it laid the ABS one (0.33 cm3
against 1.04). The prime tower (`orca_project.PRIME_TOWER`) primes the PETG after each of
its 143 changes: 28 by 23 mm, its 5 mm brim round it, in a 40 by 36 mm room the packer keeps
clear among the parts (`PRIME_TOWER_ROOM`). Most of its cost is the process's 40 mm3 prime
per change (`prime_volume`). Layer by layer the elevons and panels no longer wait out
the minimum layer time on their own, and nothing has to clear the toolheads: 7 h 09 for the
whole aircraft (6 h 05 without the prime tower, 5 h 33 with the interface in ABS too), against 8 h 43 for the airframe on three plates
one part at a time and the PETG hardware on a fourth. The hardware is ABS too (PETG on the LW-PLA builds), 1.8 g
lighter. The parts stand both brims and 10 mm apart: at 14 mm OrcaSlicer finds their paths in
conflict and will not slice. The tree support comes to 25 g, the tallest 111 mm. It slices in your OrcaSlicer
build's CLI with no warnings (with `machine_start_gcode` stubbed: that build does not know
`{print_time_day}`), heating the chamber to 60 C and waiting for it (`M191`).

No support goes in the cavities: each has a support blocker over it (from
`cavities.json`, which `sim.wing_cad` writes), and in the sliced G-code no support lands in any
of them. They print as overhangs instead:

- the joint and tip key slots, where they open on the bed (a 4.8 mm bridge across the slot),
- the elevon's horn pocket, open on the bed under the elevon's inboard end. Round it, 3 mm
  past it every way, a modifier fills at 8% (`orca_project.HORN_INFILL`): at the airframe's
  2% the honeycomb's webs are ~40 mm apart and none reached the pocket, whose walls and roof
  stood free in the hollow elevon, held only at the bed,
- the motor mount's socket in each nacelle, a horizontal bore,
- the outboard cone's recess in each tip, whose roof is the cone's own 54 deg slope,
- the wire channels: the motor and servo lead slots in the belly (1.8 mm wide, their roofs
  bridged), and the battery lead's channels along the bay's sides and its pocket over the
  cell's end,
- the bay cover's latch slot behind the bay.

The battery clip is gone: the bay cover (`wing_cad.bay_cover`) closes the FC pocket and the
battery bay in one plate flush with the belly, and holds the cell in. Its front edges turn up
inside the FC pocket into lips that reach forward into grooves in the pocket's walls; aft, a
block stands up behind the cell with a tab off its top, along the cover's own slope, 1.2 mm
into a slot in the wall. The plate is the spring. To fit it, hook the front lips in and press
the aft end home: the tab's rounded nose rides the wall and snaps into its slot. To take it
off, push a fingernail into the chamfer behind the block: the block slides forward, the plate
bows, the tab comes out, and the aft end drops. The cell's aft end is lifted about 2 mm (CAD
only, `wing_cad._lift_cell`) so the plate keeps its full thickness under it.
`sim/cad_out/pod_abs/bay_test/` has the bay alone, the centre piece cut down round it, and the
cover, to test the fit. The support left inside the centre piece is in the bays open to the belly: the battery
bay, the FC pocket and the servo pockets.

For the ABS:

- Dry the spool first: 70 C for 6 h (datasheet).
- Keep the door shut until the parts are cool. The brim ears hold the corners, but a draught
  on a standing single-wall part warps it.
- ABS shrinks more than LW-PLA (roughly 0.5 to 0.7%). Test-fit the press fits before the full
  print: the servo pocket in the centre piece, the elevon's pocket over the servo horn, and the
  joint keys in their slots (0.4 mm clear all round, `wing_cad.TONGUE_CLEAR`; the horn's
  disc 0.25 mm clear, `HORN_DISC_CLEAR`, its arm a 0.05 mm press). If they are tight, set XY
  hole compensation rather than editing the
  CAD.
- Tree support comes off ABS less cleanly than off LW-PLA: go gently round the leading edge
  and the motor lead channel.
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
| Servos (4.5 g each) | on the hinge, 115.7 mm aft, 38.7 mm off the centreline, press fit, the elevon pressed over the horn; under each a cover let into a recess in the belly, 4 mm past the servo but outboard, held by four of the motor mounts' radial screws up into the body (`wing_cad.DD_COVER_XY`, `DD_COVER_SCREWS`). The aft one at the output end is in a 1 mm panel: its head stands about 0.5 mm proud |
| Motors (3.5 g each with prop) | 105.1 mm off the centreline, on the wing panels; the prop disk 17.5 mm ahead of the leading edge, the bell 10.0 mm clear of the wing |
| Wing joint | 62.1 mm off the centreline, a printed key in a slot across the flush faces; the motor lead channel crosses it |
| Tip joint | the face the elevon's outboard end turns against, square to the hinge (121 mm out at the leading edge, 140 at the trailing edge); a printed key across it, along the hinge axis, the way the tip slides on |

## Balance

**CG 75.8 mm aft of the nose, 2.6 mm below the root chord plane.** Model all-up mass is
76.9 g, static margin +0.03% (neutral: pitch rests on the FC loop, as on pod_direct), thrust
to weight 1.30, stall 7.3 m/s.

Balance on the real airframe and move the cell to hit this.

## Wiring

| Lead | Length | Channel |
|---|---|---|
| FC to motor | 105 mm along its channel | from the pads on the board's aft arm (over the cell, `airfoil_model.FC_MOTOR_PAD`), straight out to behind the leading edge, along it, out beside the nacelle |
| FC to servo | from the bay's side channel to the servo, whose lead leaves the body's end face | |
| Battery | from the cell's forward end | the bay's side channel from the board back to the servo channel |

The motor leads are spliced to length.

## Elevon drive

Direct: the servo's output axis is on the hinge line at the elevon's inboard end, and the
elevon is pressed over the servo horn, with the outboard pivot cone in its recess in the tip.
No rod. The model gives the elevon the servo's full +-45 deg.

Assembly: the panel on to the centre piece along the span, then the elevon in along the hinge
socket and on to the servo horn, then the tip on along the hinge axis, its recess over the cone.

`sim.wing_motion` (direct-drive check: the elevon turned through +-45 deg against the centre
piece, the panel, the servo and the tip, both ways) gives a least room of 0.13 mm, at the
outboard pivot cone's clearance in the tip. That is the same as pod_direct.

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
- Thin walls: 3.2 mm2 by the servo pocket 48 to 56 mm out; under 2 mm2 elsewhere (checked
  with the battery clip, before the bay cover replaced it).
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
