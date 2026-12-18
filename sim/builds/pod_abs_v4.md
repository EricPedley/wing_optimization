# pod_abs_v4 build sheet

pod_abs_v3's airframe (same design, `airfoil/pod_abs_v3.json`; same print split, the nose off at
the nacelles' front) with two changes to the motor nacelles:

1. **Motor leads held without glue.** v3's leads lay flat, three across, in one 2.5 mm slot
   behind a 1.9 mm mouth. That mouth is wider than a 30 AWG lead (0.85 mm), so only the
   outer two were held at all. The slot also left the nacelle by a notch through its leading
   edge, and the leads met the edge head-on at mid-height. In v4 each lead has its own
   channel, 1.0 mm wide on a 1.85 mm pitch. A 0.6 mm lip on one wall narrows each mouth to
   0.55 mm, and each channel is 0.4 mm deeper than the lead, so a lead pressed in past the lip
   is held.
2. **Nacelles printed stronger.** The nacelles' first 16 mm behind the leading edge print
   with 2 walls and 15% infill (an OrcaSlicer modifier; the airframe is 1 wall and 2%
   elsewhere). The prop's loads go in there.

Sources: `sim/wings/pod_abs_v4.json` (sim config: mass, CG, inertia and hinge redone for the
reinforcement), `sim/wing_cad.py`, `sim/orca_project.py`, `sim/wire_views.py`.

## Routing

The motor is turned 90 deg on its spigot (`wing_cad.MOTOR_CLOCK_DEG`), so its pads face down.
The leads leave the mount's cup through a notch at its bottom, run over the bottom radial
screw (counterbored flush) under the sleeve, and each goes into its own channel. The channels
run 2 mm along the nacelle's keel, turn inboard on an 8 mm radius across the nacelle's flank,
and run straight to the FC pocket, tangent to the turn (`wing_cad.motor_route`). There they
come up a notch in the pocket's wall. The routed lead is 128 mm from pad to the top of the
notch (103 mm of channel); v3's was 105 mm.

The first v4 ran the channels 15.5 mm aft along the keel to where it merged into the belly,
turned there and came forward again to the board: 141 mm. The turn is now as far forward as
keeps every channel on the nacelle's underside (within 0.8 of its radius of the keel) or 4 mm
behind the leading edge (`MOTOR_FLANK`, `MOTOR_LE_SETBACK`), where the wing is 5 mm deep.

Each channel is cut square to the skin it runs in (`_skin_channel`), not straight up. Cut
straight up, the lips on the pod's steep flank came out as slanted ledges that a lead slides
past.

The servo's lead, a flat 2.5 x 0.7 mm ribbon, runs from the board along its own channel in the
bay's roof beside the cell, down a notch in the bay's side wall, and along a slot in the belly to
the corner of the servo's end face. From there a 5 mm run-out climbs to the lead's exit at the
servo's mid-depth. Every channel is the ribbon's own size: 2.5 mm wide, 0.7 mm behind 0.3 mm
lips that narrow the mouth to 1.9 mm.

- The battery lead takes no channel (`wing_cad.BATTERY_SIDE_CHANNEL = False`). The first v4
  shared a 4 mm channel down the side with the servo's lead, too wide to hold the ribbon.
  Only the pocket over the cell's end, for its tab, is left.
- A flat ribbon can't bend within its own plane, so wherever its route turns in plan it is
  folded flat and lies double. It folds three times: from along the bay's roof into the notch
  (90 deg), and at the belly slot's two corners (66 and 82 deg). At each fold the channel is
  one ribbon deeper over the doubled length plus 0.5 mm, with the lips kept
  (`servo_folds`, `SERVO_FOLD_MARGIN`). The pockets go no further than that: a single ribbon
  in a slot that deep can turn and slip out past a lip, as an earlier, longer pocket showed.
- The slot's long leg crosses the pod's flank. That leg was cut straight up, like the motor
  channels in v3, and the ribbon there lay in a slanted slot with nothing in front of it: a
  way out 3.7 mm wide against its 2.5. That leg is now cut square to the skin too, with a lip
  on each wall (`_skin_channel(split=True)`).
- To keep skin over the fold into the notch, the notch is 2.5 mm further forward.

`sim.wire_views` models the three motor leads as 0.85 mm tubes along their channels and the
servo's ribbon as three 0.7 mm strands side by side (`wing_cad.servo_wires`), with each fold's
second layer one ribbon further in. It writes `sim/cad_out/pod_abs_v4/wires/`:

- `sections.png`: cuts square to the motor leads at eight stations.
- `servo_sections.png`: cuts square to the servo's ribbon at thirteen, three of them through
  folds (second layer hatched), the cell and the servo outlined.
- `oblique.png`: off-axis renders of the nacelle, the turn, the run and the FC end, and of the
  servo's lead at the servo, at the bay's wall and along the bay's side.
- `report.json`: the narrowest way out each lead has at each cut, and the closest the servo's
  lead comes to the motor's (1.6 mm).

A round motor lead is held where its way out is narrower than it is. The ribbon is held where
every way it could be pushed out, turned only as far as the slot lets it turn, passes a gap
narrower than its width.

Every motor lead is held at every station from the nacelle to the pocket wall: each one's way
out is 0.60 to 0.62 mm against its 0.85 mm. Inside the pocket they are under the bay cover.

The servo's ribbon is held from the bay's roof to the servo: its way out is 1.89 to 1.92 mm
against its 2.5 mm width, including over both belly folds and up the run-out. Both layers of
every fold fit with no overlap. It is loose only inside the FC pocket, where it reaches the
board. Two of the cuts, the fold into the notch and the fold at the second corner, run along
the next channel (the notch, the run-out), which reads as open in a flat cut. The stations a
millimetre or two either side hold it.

## Print these first

`sim/cad_out/pod_abs_v4/test_prints/motor_channels/`:

- `motor_comb_upright.stl`, `motor_comb_level.stl`: strips with the comb at three mouths,
  0.35 / 0.45 / 0.55 mm narrower than the channel (1 / 2 / 3 tally lines). One strip prints
  with the channels up through the layers, the other with them level. The body prints
  nose-down, so the spanwise run prints level in it and the keel nearly upright.
  - Pick the narrowest mouth a lead can be pressed into with a fingernail and not pulled out
    sideways.
  - Set `wing_cad.MOTOR_MOUTH` to it (0.45 now).
- `nacelle.stl`, `run.stl`: the right nacelle from its front to past the turn, and 15 mm of
  the belly run, cut out of the body as it prints. Seat the motor and press its leads in end
  to end.

## Mass

| | v3 | v4 |
|---|---|---|
| model (`airfoil_model.evaluate`, ABS, direct drive) | 76.92 g | 78.17 g |
| TWR | 1.560 | 1.535 |
| static margin | 0.0063 | 0.0110 |

The model's reinforcement is `airfoil_model.nacelle_reinforce_mass` (+1.25 g). OrcaSlicer puts
the modifiers at +1.31 g of ABS on the plate (49.89 g against 48.58 g without them).
`airfoil/conftest.py` pins the reinforcement off, so the tests' design numbers are unchanged.
The eeprom is the v3 tune (`eepromName` "pod_abs_v4 wing.bin"); 1.6% more mass and a CG
0.47 mm forward need no retune.

## Regenerate

    uv run --with build123d --with shapely python -m sim.wing_cad sim/wings/pod_abs_v4.json
    uv run python -m sim.orca_project sim/wings/pod_abs_v4.json

The 3mf puts everything on one plate. The body carries two "body nacelle" modifiers.
