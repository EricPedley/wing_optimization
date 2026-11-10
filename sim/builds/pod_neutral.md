# pod_neutral build sheet

The wing whose roll in sideslip is closest to neutral across the flight: the outer panels
swept forward, a steep fairing from the pod into them, and blended winglets curving down
at the tips. 369 mm span. Sources: `airfoil/pod_neutral.json` (design),
`sim/wings/pod_neutral.json` (sim config), `sim/wings/pod_neutral.bin` (Betaflight eeprom).

Regenerate the CAD into `sim/cad_out/pod_neutral/` (gitignored):

    uv run --with build123d python -m sim.wing_cad sim/wings/pod_neutral.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_neutral.json
    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \
        python -m sim.wing_motion sim/wings/pod_neutral.json

`views.png` there shows the assembly.

## Printed parts

All sizes fit the 256 mm bed.

| Part | Size, mm | Solid volume, cm3 |
|---|---|---|
| `fuselage.stl` | 149 x 250 x 36 | 155 |
| `wing_left.stl`, `wing_right.stl` | 73 x 75 x 28, the winglet hanging below | 27 each |
| `elevon_left.stl`, `elevon_right.stl` | 76 x 152 x 24 | 27 each |
| `servo_cover_left.stl`, `servo_cover_right.stl` | 33 x 38 x 9 | 1.1 each |
| `fc_plate.stl` | 44 x 44 x 9 | |
| `battery_clip.stl` | 10 x 48 x 6 | |
| `motor_mount_left.stl`, `motor_mount_right.stl` | 7 x 11 x 11 | |

The wing panels are tall now (28 mm with the winglet). Print them with the winglet up off
the bed or on supports; the blend is a ruled loft through sections 2 mm apart, so it is
faceted at that pitch.

These are solid CAD volumes. The mass budget assumes a 0.4 mm shell at 860 kg/m3 as
printed, plus a 26 mm hex infill.

## Shape

| | |
|---|---|
| Centre pod | 22 mm wide, root chord 131 mm |
| Inner panel | 22 mm long, swept 67 deg at the quarter chord: past the 45 deg the model counts as lifting, so a fairing from the pod into the wing, not wing |
| Outer panel | swept **forward** 10.5 deg at the quarter chord, chord 99 to 71 mm |
| Incidence | root -5.9, break +14.9, tip -6.7 deg |
| Tips | 0.8 mm below the root chord plane |
| Winglets | a 5 mm radius blend turning the tip down 89 deg, then a 17 mm fin: 25 mm along the curve, ending 22 mm below the root chord plane. Swept back 35 deg, toed in 1.2 deg, the chord to 47% of the tip's (33 mm), 9.5% thick. Hollow, like the wing: 2.6 g the pair |

## Hardware placement

Stations are aft of the nose.

| Item | Where |
|---|---|
| Battery (1S, 13 g) | 17.9 to 82.9 mm, tilted -5.9 deg with the bay |
| FC | centre 28.0 mm, on the cell, flipped, plug on the right of the cell |
| Servos (4.5 g each) | 78 mm aft, 47 mm off the centreline, press fit |
| Motors (3.5 g each with prop) | 152.6 mm off the centreline, on the wing panels |
| Wing joint | 125 mm off the centreline, inboard of the motors: the centre piece is as wide as the bed allows |
| Elevons | 30 to 174 mm off the centreline, hinge at 60% chord |

## Balance

**CG 64.5 mm aft of the nose, 2.7 mm below the root chord plane.** Model all-up mass is
76.9 g, static margin 2.5%, thrust to weight 1.30.

Balance on the real airframe and move the cell to hit this. 1.30 is the design floor, so
every gram over is below it.

## Wiring

| Lead | Length | Channel |
|---|---|---|
| FC to motor | 177 mm along its channel | behind the leading edge, crossing the wing joint, out beside the nacelle |
| FC to servo | 69 mm | as on pod_build |
| Battery | its bay end 20 mm from the board's pads | |

The motor leads are spliced to length: 177 mm each, routed.

## Linkage

| | |
|---|---|
| Rod | 0.8 mm wire, 31.2 mm between its bends, both Z-bends to the same side |
| Elevon horn hole | 6.1 mm below the hinge axis |
| Throw | +45.6 deg trailing edge down, -46.2 up |

The hinge tilts about 9 deg along the elevon (the incidence goes from +14.9 deg at the break
to -6.7 at the tip), so the horn's hole is set below the axis square to it, not straight
down; the rod's clearance to the tab is along the axis.

`sim.wing_motion` least room: 0.22 mm, rod to elevon at full up. Test-fit the rod before
closing up.

## Flight controller

Flash the settings in `sim/wings/pod_neutral.bin`.

**The board is upside down and turned 90 deg, and the eeprom does not know that:** set
`align_board_roll = 180` and the yaw alignment that matches, and check every axis in the
Betaflight sensors tab before any flight.

| | P | I | D |
|---|---|---|---|
| Roll | 115 | 70 | 0 |
| Pitch | 95 | 70 | 20 |

Yaw is unchanged from the base config. `simplified_pids_mode` is OFF. Pitch gains are
higher than on the earlier wings: the forward-swept tips put the elevons closer to the CG,
so they have less pitch arm. Tuned in the sim without the servo's 50 Hz update: start lower
and work up.

## Checks before flying

Known from the CAD:

- The only part overlaps are the FC on its plate's standoffs, as in the as-built assembly.
- Thin walls: ~0.6 mm along the leading edge 113 to 125 mm out, where the motor lead
  channel runs behind it (as on pod_lead); smaller spots under 0.8 mm round the FC pocket
  and the servo pockets.
- Skin is 0.6 mm over the servos and 1.2 mm over the FC.

Not settled by the sim:

- Roll in sideslip is near neutral in the model (within +-0.3 mN m per degree from 0 to
  80 deg angle of attack): it rolls slightly into a slide below ~25 deg and slightly away
  above. That is the strip model with the winglets in its vortex lattice; the winglets'
  interaction with the tip flow is the least certain part of it.
- Pitch is slower than pod_sweep's (64 ms to 30 deg against 42 ms in the model).
- The motor thrust is the stand's 50 g at 3.9 V; the sim scales its prop model to that.
- The strip model is an estimate past stall, and the prop wash model is unvalidated.
