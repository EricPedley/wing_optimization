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
run along the nacelle's keel to where it merges into the belly, turn inboard on a 6 mm
radius, and run straight to the FC pocket. There they come up a notch in the pocket's wall.
The routed lead is 141 mm from pad to the top of the notch; v3's was 105 mm, so the leads need
splicing longer.

Each channel is cut square to the skin it runs in (`_skin_channel`), not straight up. Cut
straight up, the lips on the pod's steep flank came out as slanted ledges that a lead slides
past.

`sim.wire_views` models the three leads as 0.85 mm tubes along their channels. It writes
`sim/cad_out/pod_abs_v4/wires/`:

- `sections.png`: cuts square to the leads at eight stations.
- `oblique.png`: off-axis renders of the nacelle, the turn, the run and the FC end.
- `report.json`: the narrowest way out each lead has at each cut.

Every lead is held at every station from the nacelle to the pocket wall: each one's way
out is 0.60 to 0.62 mm against its 0.85 mm. Inside the pocket they are under the bay cover.

    uv run --with build123d --with trimesh --with pyvista --with matplotlib --with shapely \
        --with rtree --with networkx python -m sim.wire_views sim/wings/pod_abs_v4.json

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
