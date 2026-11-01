# pod_long_s25 build sheet

Long-wing tailsitter, 431 mm span. Sources: `airfoil/pod_long_s25.json` (design),
`sim/wings/pod_long_s25.json` (sim config), `sim/wings/pod_long_s25.bin` (Betaflight eeprom).

Regenerate the CAD into `sim/cad_out/pod_long_s25/` (gitignored):

    uv run --with build123d python -m sim.wing_cad sim/wings/pod_long_s25.json

Check it, with sections written to `sections/` there:

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \
        python -m sim.wing_sections sim/wings/pod_long_s25.json

## Printed parts

All sizes fit the 256 mm bed.

| Part | Size, mm | Solid volume, cm3 |
|---|---|---|
| `fuselage.stl` | 139 x 211 x 19 | 134 |
| `wing_left.stl`, `wing_right.stl` | 83 x 117 x 10.5 | 43 each |
| `elevon_left.stl`, `elevon_right.stl` | 40 x 163 x 12 | 27 each |
| `fc_plate.stl` | 44 x 44 x 7 | 0.9 |
| `battery_clip.stl` | 10 x 48 x 6 | 0.8 |
| `motor_mount_left.stl`, `motor_mount_right.stl` | 7 x 11 x 11 | 0.3 each |

`airframe.step` is the assembled airframe.

These are solid CAD volumes. The mass budget assumes a 0.4 mm shell at 860 kg/m3 as
printed, plus a 26 mm hex infill. Printed solid, the airframe will be far over mass.

## Hardware placement

Stations are aft of the nose.

| Item | Where |
|---|---|
| Battery (1S, 13 g) | 24.1 to 89.1 mm, tilted -3 deg with the bay |
| FC | centre 45.9 mm, on the cell, hung from its lid |
| Servos (4.5 g each) | 85.1 mm aft, 84.3 mm off the centreline |
| Motors (3.5 g each with prop) | 100 mm off the centreline, mount face 7.5 mm ahead of the leading edge |
| Wing joint | 105.5 mm off the centreline, two tongues per side |
| Elevons | from 46 mm off the centreline to near the tip, hinge at 60% chord |

## Balance

**CG 74.8 mm aft of the nose, 0.2 mm above the root chord plane.** Model all-up mass is
80.0 g, static margin 2.6%, thrust to weight 1.30.

Balance on the real airframe and move the cell to hit this. A heavier build loses thrust
margin quickly: 1.30 is the design floor, so every gram over 80 g is below it.

## Wiring

| Lead | Length |
|---|---|
| FC to motor | 100 mm, the limit it was designed to |
| FC to servo | 93 mm |

Both are straight FC-to-part distances as modelled. Add what the routing and terminations need.

## Linkage

| | |
|---|---|
| Elevon travel | +-51.3 deg |
| Servo stroke | 9 mm |
| Horn radius | 5.77 mm, straight above the hinge |
| Servo pickup | 3.04 mm off the hinge axis |
| Pushrod run | 18.3 mm between hinge and servo, 22.9 mm rod |
| Worst mechanical advantage | 3.5 mm of hinge arm |

Betaflight's +-450 us maps onto the whole travel, 0.114 deg/us. Check the elevons reach
the same angle on the bench, and that nothing binds at full throw.

## Flight controller

Flash the settings in `sim/wings/pod_long_s25.bin`. The FC is mounted yawed 180 deg.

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

- The only overlaps left are the FC on its plate's standoffs, which are as in the as-built
  assembly.
- Skin is 0.8 mm over the FC window and over the servos. Check these print sound.
- The nacelle has small walls under 0.8 mm beside the radial screw counterbores.

Not settled by the sim:

- Motor thrust is unmeasured. The 0.51 N per motor limit is a specification, and hover,
  yaw authority and thrust to weight all rest on it. Put a motor on the thrust stand first.
- Departure depends on how much elevon lift survives the stall. It holds at the default
  60%. At 0% (the old pessimistic model) a 0.7 stick pull with a roll kick from 18 m/s
  departs. Test elevon roll response near stall at altitude.
- The 2.6% static margin is low, and the FC is what stabilises pitch. Do not fly with the
  CG behind the mark.
- The strip model is an estimate past stall, and the prop wash model is unvalidated.
