# pod_build build sheet

The `pod_long_s25` wing you flew: same planform, incidences, camber and motor position,
431 mm span. Only section thickness, internal placement and the linkage changed, to fit
the servo covers and the flipped FC. Sources: `airfoil/pod_build.json` (design),
`sim/wings/pod_build.json` (sim config), `sim/wings/pod_build.bin` (Betaflight eeprom).

Regenerate the CAD into `sim/cad_out/pod_build/` (gitignored):

    uv run --with build123d python -m sim.wing_cad sim/wings/pod_build.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_build.json

## Printed parts

All sizes fit the 256 mm bed.

| Part | Size, mm | Solid volume, cm3 |
|---|---|---|
| `fuselage.stl` | 139 x 211 x 19 | 137 |
| `wing_left.stl`, `wing_right.stl` | 83 x 117 x 10.6 | 43 each |
| `elevon_left.stl`, `elevon_right.stl` | 40 x 163 x 12 | 27 each |
| `servo_cover_left.stl`, `servo_cover_right.stl` | 27 x 32 x 1.2 | 0.8 each |
| `fc_plate.stl` | 44 x 44 x 7 | 0.9 |
| `battery_clip.stl` | 10 x 48 x 6 | 0.8 |
| `motor_mount_left.stl`, `motor_mount_right.stl` | 7 x 11 x 11 | 0.3 each |

`airframe.step` is the assembled airframe. `reference/` has the servos, horns, control
rods, motors, battery and FC in place.

These are solid CAD volumes. The mass budget assumes a 0.4 mm shell at 860 kg/m3 as
printed, plus a 26 mm hex infill. Printed solid, the airframe will be far over mass.

## Hardware placement

Stations are aft of the nose.

| Item | Where |
|---|---|
| Battery (1S, 13 g) | 29.6 to 94.6 mm, tilted -3 deg with the bay |
| Battery bay | 71 mm long, as built: 4.58 mm past the connector end, 1.41 mm past the other |
| FC | centre 46.6 mm, on the cell, flipped and turned so the USB plug hangs down on the left of the cell, facing the open belly |
| FC plate | turned 90 deg with the board, so its opening takes the block on the board's other face |
| Servos (4.5 g each) | 77.4 mm aft, 56.6 mm off the centreline, press fit |
| Motors (3.5 g each with prop) | 100 mm off the centreline, mount face 7.5 mm ahead of the leading edge |
| Wing joint | 105.5 mm off the centreline, two tongues per side |
| Elevons | from 46 mm off the centreline to near the tip, hinge at 60% chord |

## Servo covers

Each servo presses in from the belly and a 1 mm panel closes it. Panels sit in a recess,
outer face following the belly. A slot passes the horn's arm and the rod.

- Screws: 4 per panel, the same screws as the motor mounts' radial ones.
- Holes: 1.8 mm through the panel, 2.6 mm counterbore leaving 0.5 mm under the head.
- Pilots in the wing: 1.1 mm, 3.5 mm deep.

A 0.5 mm counterbore floor is thin. Check the head seats without pulling through.

## Balance

**CG 74.9 mm aft of the nose, 0.5 mm above the root chord plane.** Model all-up mass is
80.0 g, static margin 2.5%, thrust to weight 1.30.

Balance on the real airframe and move the cell to hit this. 1.30 is the design floor, so
every gram over is below it.

## Wiring

| Lead | Modelled straight distance | Channel |
|---|---|---|
| FC to motor | 100 mm, the limit it was designed to | 1.8 wide, 3.6 deep, wires stacked on edge |
| FC to servo | 65 mm | 1.8 wide, 4.0 deep, flat lead on edge |

The channels follow the belly and chamfer up over 12 mm into the bay. The motor channel
leaves through the leading edge 1.5 mm inboard of the nacelle. The servo channel starts
from the bay's side channel, aft of the battery clip.

The real motor lead route is longer than the 100 mm straight distance. Lay a lead along it
before printing.

## Linkage

| | |
|---|---|
| Servo horn | your measured horn, rod in its outer hole, 5.9 mm below the servo's centre |
| Servo stroke | 9 mm |
| Elevon horn hole | 5.77 mm below the hinge axis, root raked aft of it |
| Rod | 0.8 mm wire, 29.9 mm between its two bends |
| Rod's Z-bends | both to the same side: the run lies outboard of both horns, parallel to the stroke |
| Bend offsets | 0.9 mm from the servo horn's mid-plane, 1.5 mm from the elevon tab's |
| Stubs | at most 1.5 mm past the far face of each horn |
| Throw | +53 deg trailing edge down, -50 deg up |

Betaflight's +-450 us maps onto the servo's stroke at 0.114 deg/us. Check the elevons on the
bench, and that nothing binds at full throw.

Three cuts let this move: a notch in the wing round the horn's swept path and the rod's stub,
a groove in the belly along the rod's swept path, 1.6 mm deep at most, and a relief in the
elevon's nose where the rod swings under it at full up.

`sim.wing_motion` steps the rod and both horns through the stroke against the meshes. Least
room: 0.1 mm rod to tab (set on purpose), 0.2 mm servo-end stub to cover, 0.3 mm rod to wing
at full down. Those are tight for printed parts, so test-fit the rod before closing it up.

## Flight controller

Flash the settings in `sim/wings/pod_build.bin`.

**The board is now upside down and turned 90 deg, and the eeprom does not know that:** the
sim has no board mounting, so it was tuned on the old alignment. On the real board, set
`align_board_roll = 180` and the yaw alignment that matches, then check every axis in the
Betaflight sensors tab before any flight. Wrong alignment here flips it on takeoff.

| | P | I | D |
|---|---|---|---|
| Roll | 90 | 60 | 0 |
| Pitch | 25 | 10 | 5 |
| Yaw | 120 | 0 | 60 |

`simplified_pids_mode` is OFF. Feedforward is unchanged from the base config. These gains
were tuned in the sim without the real servo's 50 Hz update, so treat them as a starting
point: start lower and work up.

## Checks before flying

Known from the CAD:

- The only part overlaps left are the FC on its plate's standoffs, which are as in the
  as-built assembly, and the rod's end in the horn, where it Z-bends through the hole.
- FC clears the cell by 0.2 mm and the clip by 7 mm.
- Skin is 0.76 mm over the servos and 0.9 mm over the FC lid. There is a small wall under
  0.8 mm at the lid's outer corner on the plug side.

Not settled by the sim:

- Motor thrust is unmeasured. The 0.51 N per motor limit is a specification, and hover,
  yaw authority and thrust to weight all rest on it. Put a motor on the thrust stand first.
- Departure depends on how much elevon lift survives the stall. It holds at the default
  60%. At 0% (the pessimistic case) a 0.7 stick pull with a roll kick from 18 m/s departs.
  Test elevon roll response near stall at altitude.
- One limit is missed slightly: thickness ratio 12.07% against 12%.
- The strip model is an estimate past stall, and the prop wash model is unvalidated.
