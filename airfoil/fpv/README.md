# FPV cruiser: 10 km as fast as possible

The tailsitter re-optimized to carry the built wing's avionics plus a 10 g VTX and camera
and a 5 g GPS over 10 km in the least time. Model, objective and constraints:
`airfoil/fpv_cruiser.py` (docstring). Powertrain: `sim/powertrain.py`.

## Results

All four designs satisfy every constraint. Times are for 10 km of level cruise at the
fastest speed where the energy fits and full-throttle thrust at the end-of-flight cell
voltage still covers drag.

| design file | cell | motor / prop | 10 km | cruise | mass | TWR | span | limit |
|---|---|---|---|---|---|---|---|---|
| `lipo680_hq65.json` | 680 mAh 1S LiPo | Specter 1202.5 11000 kV, HQ 65 mm x2 | 11.5 min | 14.4 m/s | 96 g | 2.36 | 363 mm | energy |
| `18650_hq65.json` | 3000 mAh 18650, 50 g | Specter 1202.5 11000 kV, HQ 65 mm x2 | 9.5 min | 17.6 m/s | 132 g | 1.60 | 347 mm | thrust |
| `18650_hq51_15k.json` | 3000 mAh 18650 | 1202.5 15000 kV, HQ 51 mm x2 (38 mm pitch) | 6.3 min | 26.6 m/s | 129 g | 2.06 | 284 mm | thrust, at the 12 A cap |
| `18650_gf2023_12k.json` | 3000 mAh 18650 | 1202.5 12000 kV, Gemfan 2023-3 | 5.9 min | 28.2 m/s | 125 g | 1.96 | 266 mm | thrust, at the 12 A cap |

- **680 mAh**: only feasible with 93% of the cell drawn and no reserve for launch, climb-out and
  landing (8.4 kJ). With 85% and a 5% reserve (7.3 kJ), every design searched from four
  starting planforms came out ~10% short: best range ~9.1 km. The FPV avionics alone are
  ~3.6 W, nearly half the cruise power.
- **18650 with the same props** carries 4x the energy but the 65 mm x 25.4 mm props run out of
  thrust near 18 m/s: their pitch speed is the limit, not the cell.
- **18650 with more pitch** is ~1.6x faster still. The props are thrust-limited at the
  18650's end-of-flight 3.1 V, with the throttle capped (Betaflight `motor_output_limit`
  ~95%) so the static full-throttle current on a charged cell stays at the ESC's 12 A
  per channel. A higher kV with a lower cap was slower (`18650_screen.json`), so the
  12 A ESC is what stops further gains. At 26.6 m/s the HQ 51 design draws ~28 W and uses
  ~10.7 kJ of the cell's ~34 kJ: the energy margin is 3x.
- I'd build the **HQ 51 mm x2 / 15000 kV** one: a 2-blade, P/D 0.75 prop is where the prop
  model is least extrapolated. The Gemfan 2023-3 (3-blade, P/D 1.12) gains 0.4 min only on
  the model's word.

## What the numbers rest on

- **Motor and prop**: fitted to HGLRC's bench table for the Specter 1202.5 11000 kV with the HQ
  T65 (3.7 V: 5.9 A / 118 g full, 1.7 A / 44 g half); the model reproduces 6.2 A / 113 g.
  Other windings scale R as 1/kV^2 and I0 as kV; other props are the blade-element fit with
  the same bench correction. **How thrust falls with airspeed is the model's alone**, and every
  18650 design is thrust-limited, so its speed is the least certain number here. A thrust run
  at 10-25 m/s (car roof, or a stand in a wind tunnel) settles it. Motor I0 (0.52 A) is the
  T-Motor M1103-11000's; HGLRC publishes none.
- **Avionics**: built wing 0.47 A + VTX 0.30 A + camera 0.12 A + GPS 0.08 A, at the cell.
  Measure it; 0.2 A less is about what the 680 mAh design needed to keep a reserve.
- **Cells**: the 680 mAh is ASSUMED 18 g, 61 x 18 x 8.5 mm; the 18650 is packaged as an
  18 mm square box (65 mm long). Weigh and measure, and set `BATTERIES` in `fpv_cruiser.py`.
- **Payload placement**: 4 g of camera at the nose, the VTX and GPS on the FC. Their volume
  is not packaged.
- **Slow flight**: these wings trim level only above ~12.5 m/s (680 mAh, 18650 + HQ 65) or
  ~14 m/s (18650 + 51 mm): below that the transition from hover is prop-borne. The analytic
  stall speed is held at 8 m/s.
- **Relaxed from the acro designs**: no envelope, agility, logged-departure or
  departure-growth terms; hover pitch/roll authority 17 rad/s^2, not 47. All packaging,
  linkage, wiring, clearance and thickness constraints stay, as do the cruise closed-loop
  pole checks, which are also run at the chosen cruise speed.
- **Motor leads** are still held to the existing 100 mm. The 1202.5's mount pattern and the
  sim's eeprom tune are the old motor's: the CAD mounts and the PIDs need redoing.

## Reproduce

```sh
uv run python -m airfoil.fpv_cruiser repair --battery 18650 --prop 51 38.1 2 0.36 --kv 15000 \
    --warm airfoil/fpv/18650_hq65.json --out a.json
uv run python -m airfoil.fpv_cruiser es --battery 18650 --prop 51 38.1 2 0.36 --kv 15000 \
    --warm a.json --out b.json --minutes 8
uv run python -m airfoil.fpv_cruiser report --battery 18650 --prop 51 38.1 2 0.36 --kv 15000 \
    --warm airfoil/fpv/18650_hq51_15k.json
uv run python -m airfoil.fpv_cruiser screen --battery 18650 --warm airfoil/fpv/18650_hq65.json
```

Each design file's `config` records the options it was made with. Run one optimizer
process at a time (`XLA_PYTHON_CLIENT_PREALLOCATE=false`).

## Fly it

`lipo680_hq65.json` is in the simulator as `sim/wings/fpv_lipo680.json`, with its own powertrain,
680 mAh cell, 0.97 A avionics, payload mass and mesh, and a rate-loop tune for its airframe
(`sim.wing_tune`: roll P185 I80, pitch P200 I70 D15, yaw as the base config;
`sim/tunes/fpv_lipo680_tune.json`). It hovers at ~+0.12 throttle stick and holds the
`sim.stall_test` pulls from 18 m/s, with and without a roll kick.

```sh
cd sim/frontend && ./build/wingsim --wing ../wings/fpv_lipo680.json --eeprom ../wings/fpv_lipo680.bin
```

Regenerate the config with
`uv run python -m airfoil.fpv_cruiser sim --battery lipo680 --warm airfoil/fpv/lipo680_hq65.json --name fpv_lipo680`,
then `uv run --with websocket-client python -m sim.wing_tune sim/wings/fpv_lipo680.json`.
The tuner's pitch fit in fast flight was poor (R^2 < 0), so the pitch gains rest on the hover
fit and the flown check: if it porpoises at speed, start pitch lower.

## The build: `lipo680_hq65_abs.json`

The 680 mAh design re-optimized for the hardware on hand: Specter 1202.5 11000 kV with HQ 65 mm
props, printed in ABS (`--material abs`), carrying the payload as weighed. **10 km in 11.86 min at
14.05 m/s, 105.7 g, TWR 2.14.** Sim config `sim/wings/fpv_lipo680_abs.json` (no tune or eeprom yet);
CAD with `uv run --with build123d python -m sim.wing_cad sim/wings/fpv_lipo680_abs.json`.

- **Payload** (`fpv_cruiser.CAMERA_MASS` ... `DIPOLE_MASS`): camera 3.5 g at the nose, VTX 6 g,
  GPS 3 g, lollipop 2 g, the 60 mm T dipole ASSUMED 1 g.
- **VTX in its own pocket**, ahead of the cell and the FC (`vtx_station`, packaged by
  `airfoil_model.vtx_slack`), not stacked on the board: the FC still sits on the cell.
- **Dipole** across the span in a belly groove in the wall between the VTX's pocket and the cell's
  bay, the only place on the centre piece ahead of the elevons; that wall is 4 mm
  (`VTX_CELL_GAP`). Groove 1.2 x 1.6 mm (`wing_cad.DIPOLE_SLOT`): tune it to press fit on prints.
- **Camera** on a two-screw pivot in a printed cradle that goes in from the belly, level to
  straight down; a hood over the top where its aft end swings up. Its screws' axis is ASSUMED
  5 mm behind the lens face at mid height (`wing_cad.CAMERA_PIVOT`): measure it.
- **GPS** in the belly right of the centreline, **lollipop** left beside the VTX (its coax straight
  into the pocket). Not at the 2:3 that would balance them (servo cover behind, leading edge ahead):
  0.2 mm of CG across the span.
- **Motor mount** for the 1202.5: 4 x M2 on a 9 mm circle, the heads in pockets through the spigot,
  in a 15 mm nacelle (`fpv_cruiser.MOTOR_MOUNT`, `BOOM_DIAMETER`).
- **Elevons** start 48 mm out. Their inboard ends are square to the aft-swept hinge, so they run
  inboard as they go aft, and have to leave through the trailing edge before the centreline
  (`airfoil_model.elevon_end_slack`; the earlier FPV designs took a wedge of the centre piece
  each and overlapped). A straight-hinged design that needs no such thing came out at 13.62 min
  (`lipo680_hq65_abs_straight.json`).
- **VTX cover** is a placeholder plate in the pocket's mouth until the bay cover's design settles.

Test prints of each mount, the airframe cut down round it with its part, are in
`sim/cad_out/fpv_lipo680_abs/test_prints/{motor,camera,vtx,belly}/`.

## Wiring: every lead routed through the CAD (`sim.harness`)

`lipo680_hq65_abs_v4` (sim config `sim/wings/fpv_lipo680_abs_v4.json`) with every lead in it:

    uv run --with build123d --with shapely python -m sim.wing_cad sim/wings/fpv_lipo680_abs_v4.json
    uv run --with build123d --with trimesh --with pyvista --with shapely --with rtree --with networkx \
        --with scikit-image --with embreex --with matplotlib python -m sim.harness sim/wings/fpv_lipo680_abs_v4.json

`sim.harness` voxelizes what the CAD leaves free inside the skin, outside every printed part and
component. Each lead is routed through it in turn as a shortest path that keeps its own radius
clear, including of the leads routed before it. It writes the following to
`sim/cad_out/fpv_lipo680_abs_v4/harness/`:

- `harness.png`: the airframe ghosted, with the components and every lead drawn.
- `voxels.png`: cuts through the free space.
- `report.json`: each lead's length, the room round it and its tight spots, plus any two leads
  that run into each other.

The motor leads are `wing_cad`'s own, in their channels. Where a lead leaves the board or the
VTX is ASSUMED: anywhere on the part, since only the motor and battery pads are on the board's
sketch. The lead diameters are also ASSUMED (`harness.LEADS`).

What it found on v4, and what changed:

- **No way from the front of the cavity to the board.** The bay is cut tight round the cell, and
  the VTX sits on the cell's front with the board on its back. The camera's and the VTX's leads
  and the receiver's coax could reach the board only by going under the cell and up its side,
  through the bay's 0.3 mm clearance. Fixed:
  - `wing_cad.HARNESS_CHANNEL`, a 5.6 x 2.5 mm channel in the bay's roof over the cell, on the
    centreline from the VTX's pocket to the board's. The roof has 14 mm of material to spare.
  - With the cell in, the channel is a tunnel. The VTX's lead takes it, 17.5 mm.
  - The camera's lead (78 mm) and the coax (47 mm) run under the cell instead, then come up
    into the board's pocket where it is wide. Between the VTX and the board, the layout puts
    the cell about 5 mm above the bay cover's floor. Check that on the cover test print: if the
    cell actually rests on the floor, those two need the roof channel too, and the VTX's
    pocket needs a way into it past the VTX.
- **Each servo lead crossed all three motor-lead channels** in the belly, at (-108, ±13) mm.
  - Both are cut at the skin, so the leads would have stacked about 0.6 mm proud, with each
    channel cutting the other's lips.
  - A straight servo lead can't avoid the comb, so the motor channels now dip one servo slot
    deeper where they cross (`wing_cad.motor_dips`). The servo's ribbon lies flat over the
    motor leads and holds them in.
  - pod_abs_v4 has no such crossing, and since `motor_route` (v5, below) neither has the FPV wing:
    its leads now pass ahead of the servo.
- Every other lead routes with room. The only tight spots are in the channels meant to grip:
  the GPS lead's groove, the battery lead's end pocket and side channel, and the servo slots.
- The prop disks clear the inboard leading edge by 0.72 mm. That is inside the model's 1 mm
  `PROP_DISK_MARGIN`, which was set from the as-built wing and its similar graze, but the blade
  flexes, so check it on the first spin-up.

The motors are turned 90 deg on their spigots and their leads lie one per lipped channel, as on
pod_abs_v4 (`sim/builds/pod_abs_v4.md`): 163 mm routed, board to motor, on v5's route. Test prints
of the comb are in `test_prints/motor_channels/`.

## Why the search keeps coming back swept (2026-12-17)

These are a dozen single evaluations of `fpv_cruiser.describe` on variants of `lipo680_hq65_abs_v4`,
with no search run. The table first, then the reading.

| variant of v4 | range on 8.4 kJ | 10 km time | static margin | what breaks |
|---|---|---|---|---|
| v4 as designed | 10.23 km | 12.26 min | -0.008 | nothing |
| v4 + its nacelles reinforced (+1.6 g) | <10 km | infeasible | -0.007 | no speed covers 10 km |
| outer panel's c/4 sweep x0.75 | 10.24 km | 12.44 min | -0.024 | trim 0.19, hover trim 0.11 |
| ... x0.5 | 10.02 km | 13.24 min | -0.039 | trim, throw, hover trim, stall break 0.08 |
| ... unswept | 9.23 km | infeasible | -0.065 | stall break 1.0, trim, throw |
| unswept, tip incidence -8 -> 0 deg | 9.9 km | infeasible | -0.065 | hover trim 4.6, stall break 1.0 |
| unswept, wing 4 / 8 mm aft | 9.4 / 0 km | infeasible | +0.014 / +0.135 | stall break 1.5-2, trim |

- **The objective is a cliff.**
  - The 680 mAh cell barely covers 10 km: v4's best range is 10.23 km, at 13.07 m/s, and it
    "cruises" at 13.6 m/s, just above that.
  - Anything that costs more than ~2% of range has no feasible speed and scores the penalty
    value (20.83 min). Its own nacelle reinforcement (1.6 g) is enough.
  - So the time is almost flat near the optimum and falls off a cliff a step away. A local
    search (repair, ES) from any swept seed can't cross to an unswept basin: every path there
    goes over the cliff first.
- **Range itself barely cares about the outer panel's sweep.** Taking a quarter of it off
  costs nothing (10.24 km), and half costs 2%, before anything is retrimmed. What moves is trim
  and stability:
  - The static margin swings from -0.008 to -0.065 as the panel unsweeps.
  - Moving the wing aft to recover the margin swings it to +0.135 within 8 mm, because
    `break_le` also sets the inner panel's sweep.
  - `stall_break` goes from 0 to 1-2: v4's tip chord (73 mm) is longer than its break chord
    (51 mm), which stalls the tip first once sweep no longer washes it out.
  - An unswept wing needs a different planform (tapered the usual way, retrimmed, the CG
    moved), several variables at once. No one-variable step from v4 gets there feasibly.
- **The packaging pushes toward a long root.**
  - The cell (84.4 mm) is always chordwise on the centreline (`battery_station` is a chord
    fraction; there is no spanwise option). With the camera ahead of it and the board and GPS
    behind, the payload line is ~135 mm long, and its CG has to sit at the neutral point.
  - A swept planform does that with a 171 mm root chord. An unswept one needs a pod reaching
    ~50 mm ahead of the wing, or the cell lying spanwise in a ~12% thick centre section. The
    model can't represent the second.

## Unswept, searched (2026-12-17)

The runs suggested above, done. New `fpv_cruiser` options:
- `--goal range`: the farthest flight on the cell at its own best speed. It is smooth where the
  10 km time is a cliff, so the searches run on it and the results are scored on time after.
- `--max-sweep 10`: the outer panel's quarter chord swept at most 10 deg, and the swept centre
  at most 30% of the semi-span. Both are constraints (`outer_sweep`, `pod_width`), not bounds.
- `--cell-across`: the cell lies across the span, its 84.4 mm along y. The model's cell is a box
  by its extent along and across the chord, so this swaps the two. ASSUMED good enough to find
  the platform: the lead-reach checks still think the leads leave the cell's end on the
  centreline, and `wing_cad`'s bay can't build it.
- `--friction`: the share of cd0 that is skin friction (below).

Each row: repair, then a 30 min range ES, then a 30 min speed ES. All with the nacelles
reinforced, in ABS, on the 680 mAh cell.

| platform | servos | cell | 10 km | cruise | range | mass | stall | file |
|---|---|---|---|---|---|---|---|---|
| swept | pushrod | along | **11.37 min** | 14.7 m/s | 10.27 km | 102 g | 10.0 m/s | `lipo680_hq65_abs_linkage.json` (*) |
| swept | direct drive | along | 11.77 min | 14.2 m/s | 10.52 km | 107 g | 8.9 m/s | `lipo680_hq65_abs_v5.json` (*) |
| swept | pushrod | across | 11.88 min | 14.0 m/s | 10.66 km | 101 g | 8.8 m/s | |
| unswept | pushrod | across | 12.72 min | 13.1 m/s | 10.49 km | 105 g | 8.0 m/s | `lipo680_hq65_abs_unswept_across.json` (*, no belly GPS) |
| unswept | pushrod | along | 13.18 min | 12.6 m/s | 10.13 km | 105 g | 8.5 m/s | |
| unswept | direct drive | along | none: 9.69 km at best | | | 116 g | | |

(*) re-searched on the corrected model (below: the loft, the direct-drive servo, the belly
GPS). The rest are from before those fixes.

(Range is at each design's own best-range speed. The range ES alone reached more, 10.71 km
swept and 10.74 km swept with the cell across, at slower cruise.)

- **v5** is v4 re-searched to carry the reinforced nacelles: 11.77 min against v4's 12.26.
  v4 doesn't cover 10 km with them. It is built in CAD and routed (below).
- **Pushrods are worth ~5% of range on either platform.** Direct drive pins each servo, with
  its mass, at its elevon's inboard end on the hinge line.
- **Unswept loses on the payload row, not the wing.** The model packs camera, VTX, cell bay
  and FC in one row on the centreline, which wants a ~100-160 mm root.
  - A swept planform gets that root from its inner panel and tapers to 59 mm at the tip.
  - An unswept one has to carry the long chord outboard, or grow a pod. Carrying it outboard
    means 50% more wing area (shell 36 g against 24 g). A pod puts the CG aft: static margin
    -0.06, and an elevon trim that swings from +20 deg to -12 deg across the speeds, with the
    drag that goes with it.
  - The cell across the span takes it out of the row. From the same start, the range ES
    then reaches 10.47 km unswept against 10.74 km swept, 2.5% apart.
  - What's left is the board stack. Shrinking that design's chords 10% gains range (10.63 km)
    but fails `vtx_fit`, `packaging`, `servo_width` and `hover_trim`.

### Building v5: where the model and the CAD disagreed

Taking v5 through `fpv_cruiser sim` and `sim.wing_cad` showed the optimizer had passed it on
geometry the CAD doesn't build. The searches above were then re-run on the corrected model, for
the rows marked so.

1. **The loft.** `airfoil_model.pf_at` interpolated absolute thickness linearly across each
   panel. `wing_mesh` (the CAD) and the strips interpolate the thickness *ratio*, times the
   chord. On v5's 155 -> 67 mm inner panel the model's section was up to ~3 mm thicker
   mid-panel than the printed one. Now the ratio is linear; the surfaces match the CAD to
   0.02 mm.
2. **The direct-drive servo.** `direct_drive_slack` sampled a streamwise box across
   SERVO_WIDTH of span. The CAD (`dd_servo_T`) puts the output on the hinge axis, so the body
   lies square to the hinge, turned 40 deg on v5's. Now placed as the CAD places it, body and
   gearbox.
   - With 1 and 2 together, the first v5 had its servo 1.3 mm out of the belly (CAD fit
     -0.2 / -1.3 mm) where the model gave +0.05 mm. The corrected model reads -2.31 mm (the
     CAD's -1.30 less the 1 mm cover), and v4 -0.84 mm (CAD -0.81).
3. **The belly GPS** (the user's spot, behind the bay) wasn't packaged at all: the model's
   `GPS_ON_FC` is pod_abs's GPS over the board, off for the FPV. v4 had depth to spare there,
   but v5's 148 mm root didn't. `gps_belly_fit` (`airfoil_model.GPS_BELLY`, set by
   fpv_cruiser) mirrors `wing_cad._gps_spot`:
   - the recess's pad opening behind the bay cover's latch (3.4 mm behind the bay) and the
     board's pocket (22.2 mm aft of its centre: the pocket follows the board's and plate's
     hulls, wider than FC_ARM_SPAN);
   - plus the search's 1 mm step;
   - and the module, its patch and a skin of depth over the recess (7.9 mm).

Unchanged by these: the time and range of every row. The aero already used the ratio. What
changed is which designs are feasible, and the swept ones had been using the extra inner-panel
depth. The unswept design with the cell across fails the belly GPS outright: with the cell
across, the board's pocket and the recess run off its 108 mm root. Its GPS would go beside the
cell, which neither the model nor the CAD offers.

#### v5 as built in CAD (`sim/wings/fpv_lipo680_abs_v5.json`)

    uv run python -m airfoil.fpv_cruiser sim --battery lipo680 --material abs --direct-drive \
        --warm airfoil/fpv/lipo680_hq65_abs_v5.json --name fpv_lipo680_abs_v5
    uv run --with build123d --with shapely python -m sim.wing_cad sim/wings/fpv_lipo680_abs_v5.json

- `fit.json`: battery skin +8.4 / +2.1 mm, board +2.7 / +8.6 mm (on the cell), servo
  +1.5 / +1.0 mm (the cover's 1 mm under it), GPS on the centreline at x -122.9 mm. Every
  STL is closed.
- Motors: bell 11.6 mm off the wing; the prop disk clears the leading edge by 0.70 mm (inside
  the model's 1 mm PROP_DISK_MARGIN, as v4's 0.72); motor leads 138.6 mm of channel (rerouted,
  below).
- `sim.harness` routes every lead: camera 72.8 mm, VTX 10.5, receiver coax 41.7, GPS 14.9,
  battery 23.5, servos 56.6 / 57.0.
  - At first each servo lead touched the nearest motor lead by 0.3 mm. That was where it
    climbs from its belly slot into the bay wall's notch, just past `motor_dips`' dip round
    their crossing.
  - The motor channel now also dips wherever it runs within the dip's reach of the servo's
    slot (pod_abs_v4's channels are unchanged). One touch is left, 0.05 mm, under the
    router's 0.35 mm voxel.
- **Rerouted (`wing_cad.motor_route`).** The keel-merge route above, like the straight short
  route, ran through the elevon's inboard end. `motor_keepout` (the servo, its horn swept
  through the elevon's whole throw, and the elevon's footprint, each with 2 mm of wall) now
  rules that out. With no straight way past, the leads go one waypoint round the front of the
  servo: 6 mm of keel, a 130 deg turn, 138.6 mm of channel to the board. They no longer cross
  the servo's slot, so there are no dips.
  - `sim.wire_views` cuts square to the leads: each lead is held (0.60-0.62 mm mouth) from the
    keel to the bay wall. Past it they lie loose in the bay, under the cover.
  - `sim.harness` still finds a way for every lead with no crossings (servos 55.8 / 55.2 mm,
    room +0.14; the battery lead, now in no channel, 23.6 mm, +0.13). The servo and motor leads
    come within 0.03 mm only on the board, at their pads.
- **Servo ribbon (as pod_abs_v4's: `sim/builds/pod_abs_v4.md`).** The battery lead takes no
  channel (`wing_cad.BATTERY_SIDE_CHANNEL = False`). A flat ribbon turning in plan is folded and
  lies double, so each fold has a pocket one ribbon deeper, lips kept. v5's turns are 90 deg
  into the notch, then 52 and 90 deg in the belly; the 52 deg fold lies double over all but
  0.4 mm of the 3 mm leg out of the notch. The ribbon is held from the notch to the servo, run-out
  included (1.90 mm way out against its 2.5 mm width), and both layers fit at every fold. From
  the notch to the board, v5's ribbon runs through the board's own pocket over the cell, in no
  channel.
- Not printed or flown. The sim config is written; its eeprom name is the default `wing.bin`.

### The strip model's sweep law favours sweep

`sim/wing_jax` (and `TailsitterPhysics`, which it mirrors) applies each strip's whole cd0 to
the flow normal to the quarter chord (simple sweep theory). The spanwise flow gets half of
cd0 as friction of its own. So a panel swept by lam has cd0 (cos^3 lam + sin^3 lam / 2) of an
unswept panel's profile drag: 0.85 at 20 deg, 0.71 at 30, 0.58 at 40. Friction doesn't work
that way: a yawed flat plate drags the same as an unyawed one. Only the pressure drag follows
the normal flow, and even that drag rises, since the normal section is thicker
(t/c / cos lam) and at a lower Reynolds number (Re cos lam). Neither of those is modelled.

`cd0_friction` (`airfoil_model.CD0_FRICTION_SHARE`, `fpv_cruiser --friction`) puts that share
of cd0 on the whole surface velocity, chordwise and spanwise. The remaining share stays on the
section plane, with its own spanwise term. 0 is the default and is the simulator's model
exactly (`sim/test_wing_equiv.py`). The C++ model hasn't changed, so the sim still flies
share 0. cd0 = 0.02 is itself assumed, not fitted.
- Flat-plate friction at Re 1e5 is cf ~0.008-0.015 over both faces, so ~0.5 of the 0.02.
- The bubble and the thicker normal section push the effective share higher.

The same searches (range ES, scored on time) at the two ends:

| friction share | swept, pushrod | unswept, cell across | unswept, cell along |
|---|---|---|---|
| 0 (the sim) | 11.39 min / 10.27 km | 12.74 min / 10.47 km | 13.18 min / 10.13 km |
| 0.5 | 11.86 min / 10.54 km | 12.95 min / 10.43 km | 13.53 min / 10.24 km |
| 1.0 | 12.87 min / 10.18 km | 13.26 min / 10.34 km | 13.88 min / 10.19 km |

(The share 0 row's range is at its time-optimal design, the others' at their range-optimal
designs. All of this table predates the loft, servo and GPS fixes.)

- At share 1 the unswept wing with the cell across has the most range. Swept still covers
  10 km sooner: its best-range speed is 13.0 m/s against 11.6.
- The unswept designs carry the payload row's chord, so they are lightly loaded (stall 8.0 m/s
  against 9.5), and that makes them slow.
- The swept design kept its 41.5 deg outer sweep at share 0.5. At share 1 its ES didn't move
  from the share 0.5 seed, so 12.87 min is an upper bound for swept there.

So I don't think there is an unswept platform that wins under this objective and this
payload, unless the payload row changes. If it does exist, I'd look here:
1. **Pack across, not along.** VTX beside the FC, or both beside the cell, in the inner panel.
   That needs a 2D bay layout in `airfoil_model` (`bay_layout`, `vtx_slack`) and in
   `wing_cad`. It is the one change that shortens the root a straight wing has to carry.
2. **Measure the sweep law** before trusting either answer. A swept and an unswept flat test
   panel, or the sysid fits of a swept and an unswept airframe, would set `cd0_friction`.
3. If the share comes out high, decide whether `TailsitterPhysics` should take the same term.
   That is a C++ change and a re-run of `sim/test_wing_equiv.py`.

## Ordinary-looking wings, shaped by hand (2026-12-26)

`airfoil/fpv_shape.py`: the looks are constraints (`TASTE`: chords shrink outward, the tip the
shortest; the elevon wholly outboard of the break; the motors' panel swept at most 20 deg at the
leading edge; the break's trailing edge no further aft than the root's; limits on nose, step,
twist and dihedral), a person picks layout and start, and a local solver trims. No gradient is
compiled: a step is finite differences on 6 cores, 2-3 s, a design 1-2 min in ~2 GB.

10 km time by the share of cd0 taken as skin friction (`CD0_FRICTION_SHARE`, above), each design
fixed, not re-solved for it:

| design | servos | looks | 0 (the sim) | 0.5 | 1.0 |
|---|---|---|---|---|---|
| `saved/clean_hinge_servos` | hinge | kept | 12.43 | 12.61 | 12.88 |
| `lipo680_hq65_abs_v5` | hinge | odd | 11.74 | 12.32 | 13.59 |
| `saved/clean_pushrods` | pushrod | kept | 12.20 | 12.39 | 12.67 |
| `lipo680_hq65_abs_linkage` | pushrod | odd | 11.36 | 11.84 | under 10 km |

- **Lift can make thrust in the strip model.** With a long nose off the wing's plane its drag of
  lift summed to -0.1 N, and the first solves went straight there (11.0 min, false).
  `fpv_shape.wake_drag` takes it from the wake (Trefftz plane) as a floor; on v5 and the other
  designs here the two agree to ~0.005 N. `fpv_cruiser` and the explorer do NOT have the floor.
- **Limits loosened** (`RELAX`): tips stall no earlier than the rest (was 1 deg later); thickness
  15% (12%); hover trim 4 deg (2), with a new check that hover's recovery deflection plus trim
  fits the travel; elevon travel after trim 30 deg (45, which a hinge servo's 45 met only with no
  trim at all); slow-cruise trim 15 deg (10, not used in the end).
- **Thickness is the one that matters**: under all the old limits the hinge-servo search never
  got the wing under 14%, because the servo has to fit between the skins. It is also the least covered
  by the other checks: the model has Cl_max rising with thickness, where the data it cites has it
  falling past ~12% at this Reynolds number.
- Local solves from a few starts: better ones may exist.

- In the CAD's layout every component of both wings is inside the skins (servo +0.8 / +1.6 mm on the
  hinge-servo wing), and the props clear the wing by 9 mm (v5: 0.7). `sim.wing_cad` needs
  `--fillet 1`: the shoulders are too narrow for its 10 mm rounding. The full solids are not built
  (over 4 GB), nor flown in the simulator.

## The build in detail: `sim/wings/fpv_clean_hinge.json` (2026-12-26)

`saved/clean_hinge_servos` with its antennas, GPS and cables as they are (`sim/antenna_cad.py`,
switched on by the config's `components.antennas`; off in the older wings). 7 min, ~6 GB:

    uv run --with build123d==0.15.0 --with shapely python -m sim.wing_cad sim/wings/fpv_clean_hinge.json \
        sim/cad_out/fpv_clean_hinge --fillet 1

- **VTX antenna** (TrueRC stub, 11.8 mm across): inside the left wing root where it is deepest, its
  axis across the span and 8 deg forward; its cover stands 0.6 mm proud of the belly. The coax is
  straight to 2 mm past the heat-shrink and turns 98 deg at 7.5 mm in the bare part, 3 mm to spare
  (it was 118 deg at 5.5 mm, the cover 2.3 mm proud). For that the VTX sits 4 mm further forward and
  3.5 mm right of centre, and the left motor's leads go round ahead of the head (23 mm longer than
  the right's) and cross the neck of its cover: lift them out to take it off. One screw.
- **Receiver T**: across the span behind the board, 8 mm right of centre. The coax leaves the board's
  right end (plug to the right, or the VTX's cables do not reach) straight out to starboard into a pocket beside the board at the height of its ventral face,
  open to the FC bay, floor closed; ~20 mm of slack lies there. The way from the bay into the T's
  slot is open to the skin, so nothing is threaded; one plug closes both. The arms' slot is 1.9 mm
  wide with a 1.1 mm neck (1.4 and 0.8 did not take the 1.2 mm arms).
- **GPS**: right wing root, under the skin on its own cover (one screw, ahead of it), wires straight
  into the VTX's room. 6.6 mm from the VTX: check its fix with the VTX transmitting.
- **VTX**: antenna edge aft, power to the right. The camera's cable has the 8 mm between them.
- **Servo leads**: at the height they leave the servo, straight into the FC bay, over the servo's
  cover, whose tongue closes the slot; no channel along the skin or the cell. **Motor leads**: 1.2 mm channels with 0.75 mm mouths
  (1.0 and 0.55 were too narrow to press the 0.85 mm wires into), on every wing built from now on.
- **Sizes**: the T, the coaxes and the head's diameter are measured, the rest of the VTX antenna
  scaled off a photo. ASSUMED in `antenna_cad.py`: the camera's cable.
- **Balance**: the optimizer has GPS and antennas on the board. Where they are, the CG is 1.6 mm
  further forward (68.3 mm) and the static margin ~3.0%, not 1.3%. The sim config has the CG as built. Change it
  with `antenna_cad.move_cg`: the hinge is stored from the CG, so editing `cgX` alone moves the hinge.
- `wing_cad` now splits the wing before cutting it, cuts the plainest shapes first and keeps one ray
  intersector: the build used to run out of memory. `Solid.volume` is wrong on these lofts (205
  against 273 cm3 from the mesh, watertight): measure the STL.
