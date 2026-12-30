"""The airframe as real CAD, generated from a wing config (sim/as_built.json
or a sim/wings/*.json variant): solids you can print or import into Onshape,
with the hardware it carries placed in it and checked for fit.

    uv run --with build123d --with shapely python -m sim.wing_cad sim/as_built.json [out_dir] [--fillet mm]

(default out_dir: sim/cad_out/<config name>/, not committed)

Writes, CAD frame (mm, x forward, y left, z up, origin at the root leading
edge -- the frame the Onshape model uses):

  airframe.step  every printed part, placed
  fuselage.stl, wing_left.stl, wing_right.stl, elevon_left.stl, elevon_right.stl
                 the printed airframe in the as-built pieces: a centre piece
                 out to the motor nacelles, and a wing panel either side
                 joined to it by two tongues
  motor_mount_left/right.stl, motor_spigot_left/right.stl, fc_plate.stl,
  bay_cover.stl  the printed hardware: the FC plate as built (sim.components),
                 moved to this design's stations; the motor mounts rebuilt
                 as a sleeve with the keyed socket the spigot goes in, its
                 radial screws' holes on the spigot's pilots (motor_mount);
                 the spigots, glued on the nacelles' fronts (motor_spigot);
                 the cover over the FC pocket and the
                 battery bay (bay_cover)
  servo_cover_left/right.stl
                 the panels over the servos
  joint_key_left/right.stl
                 the keys that line each wing panel up with the centre piece
  nose.stl, body.stl, nose_pin_left/right.stl
                 (a config's "printSplit": "nose") in place of the centre
                 piece and the panels: the nose ahead of the nacelles' front,
                 the rest in one piece, and the dowels that line them up
  wingtip_left/right.stl, tip_key_left/right.stl
                 (direct drive) each panel's tip beyond the elevon, and the
                 keys that line it up with the panel
  cavities.json  oriented boxes round the cavities that print bridged, by
                 part (sim.orca_project blocks support in them)
  reference/     what goes in it, where the layout puts it: battery, fc,
                 servo_*, servo_horn_*, the control rods, and the motors
                 (built from their drawing) with their prop disks;
                 reference.step has the lot
  fit.json       how much room each component has (skin over it and under
                 it), and what the motors and props clear the wing by

Where the hardware goes comes from the config's "layout" block (CAD frame,
m), which sim.wing_variants writes from the optimizer's own placement
(airfoil_model.hardware_layout -- the numbers the CG and the packaging
constraints use) and sim.as_built from the Onshape assembly.  A config
without one gets the as-built layout.

Features, after the Onshape "Flying Wing" part studio:
  wing loft        through the root/break/tip stations so twist and the
                   camber blend carry over; the section is the optimizer's
                   own (airfoil_model.thickness_at / camber_line)
  pieces           split at |y| = motor station + nacelle radius (as built:
                   65.5 mm), the joint faces flush so each part prints on
                   its own; one slot across each joint, half in either part,
                   where the section is deepest, and joint_key_*.stl, a
                   separate key that fills it, to line the two up for gluing.
                   With direct drive the centre piece ends where the elevon
                   does, at the corner its inboard end's face makes with the
                   trailing edge (the nacelles on the panels), and each panel
                   is cut again on the face the elevon's outboard end turns
                   against, square to the hinge: the tip, with the outboard
                   cone's recess, prints on that face and slides on along the
                   hinge axis, with its own key.  With "printSplit": "nose"
                   the centre and the panels are one piece, cut across the
                   chord from the nose at the nacelles' front: it prints
                   standing on that face and the nacelles' fronts, lined up
                   with the nose by a dowel through each of the FC pocket's
                   side walls (nose_pins); the tips as above
  hinge            the elevon split off along the physics' hinge line: its
                   nose an arc about the hinge axis covering the whole depth
                   (5.25 mm as built), in a socket 0.43 mm clear; it turns on
                   two conical pivots on the axis, both on the elevon: the
                   inboard one into the centre piece, the outboard one into
                   the wing panel (so the panel, standing on its joint face,
                   has only a recess facing down, not a cone)
  horn             a 2 mm tab under the elevon where the rod meets it, its hole
                   along the hinge at the linkage's horn point and its root
                   raked aft of the hole; the wing is notched round the tab's
                   swept path across the whole throw
  rod              Z-bent through both horns, so its run lies outboard of them;
                   the belly is grooved along its swept path and the elevon's
                   nose relieved along that path in the elevon's own frame.
                   sim.wing_motion steps all of it through the stroke
  battery bay      a slot from the belly for the cell, the as-built length,
                   open underneath, and a pocket across the cell's lead end
                   with a channel down each side of it to the FC pocket.  The
                   cell's aft end is lifted for the cover under it
                   (_lift_cell)
  bay cover        one plate over the FC pocket and the bay, flush with the
                   belly: a lip along each of the pocket's forward edges
                   reaches into a groove in the wall, and aft a block stands
                   up behind the cell with a tab off its top into a slot in
                   the wall, a nail's chamfer behind it to push it forward,
                   the plate bowing, and free the tab (latch_profile)
  FC pocket        the board's 45-degree square, open to the belly and closed
                   above, with the recess for the lid it hangs from in its
                   ceiling; on the cell it opens into the battery bay.  The
                   board is flipped and turned so its USB plug hangs down
                   beside the cell, and the plate turns with it, its opening
                   taking the block on the board's other face
  GPS over the FC  (a layout "gps" with "onFc": pod_abs_v3) the GPS in a
                   recess in the roof over the FC pocket, open into it, patch
                   up under SKIN_MIN_MM of skin; it goes up into it from the
                   belly through a hole in the FC plate (fc_plate_part), its
                   wires down past its aft edge (gps_over_fc)
  motor nacelles   the mount's diameter from the back of its sleeve, faired
                   into the wing over 30 mm behind the leading edge, a
                   recess in its front for the key of the spigot glued on
                   it.  The spigot (its own part) goes into the mount's
                   socket, pockets in its end for the motor screws' heads
                   behind the flange, and pilots for the three radial
                   screws through the mount's sleeve, whose holes are
                   counterbored so their heads sit flush; the spigot's arms
                   reach out under them to leave RADIAL_GRIP of sleeve for
                   the short screws to pass
  servo pockets    from the belly, turned with the stroke square to the
                   hinge: a press fit for the body, gearbox end and flange,
                   and room beyond the output face for the horn on its slider
                   across its travel.  The servo sits a panel's thickness up
                   from the belly, and servo_cover_*.stl screws into a recess
                   over it, its slot passing the horn's arm
  direct drive     (a layout whose servo says "directDrive": airfoil_model.
                   DIRECT_DRIVE) no rod, horn or groove: the servo lies
                   flat with its output's square slider on the hinge axis,
                   just inboard of the elevon, in a press-fit pocket open to
                   the belly under a panel cut from the belly, let into a
                   recess past the servo and screwed up into the body at
                   its corners (DD_COVER_XY, DD_COVER_SCREWS); the elevon
                   runs inboard to just short of the servo's output face and
                   presses on over the horn (its arm turned aft, into the
                   elevon), so the servo is the elevon's inboard bearing, in
                   place of the pivot cone.
                   The pocket's floor is on the horn's plate (HORN_POCKET_FLOOR),
                   the screw's head in its own recess, so the horn, not the
                   servo's body, sets where the elevon sits along the hinge;
                   and the pocket turned HORN_SPLINE_DEG for the spline
  motor leads      the motor turned MOTOR_CLOCK_DEG on its spigot so its
                   pads face down: the leads leave the mount's sleeve
                   through a notch at the bottom of its cup, over the flush
                   bottom radial screw, and each goes into its own channel
                   (MOTOR_WIRES of them, MOTOR_CHANNEL wide on its pitch):
                   a little way along the nacelle's keel, round a
                   MOTOR_TURN_R turn inboard across its flank, and the
                   short way, straight, to the FC pocket, up a notch in its
                   wall (motor_route).  Each is cut
                   square to the skin (_skin_channel: a ruled loft of its
                   section along the path), MOTOR_WIRE + MOTOR_HOLD deep,
                   a MOTOR_LIP lip on its upper wall narrowing the mouth by
                   MOTOR_MOUTH, so a wire pressed past the lip is held
                   without glue.  test_prints/motor_channels/ has coupons of
                   the comb at three mouths, printed both ways, and the
                   real nacelle and run cut out of the body to try first;
                   sim.wire_views renders the wires in them
  nacelle walls    cavities.json "nacelle" boxes round each nacelle's first
                   NACELLE_REINFORCE mm, which sim.orca_project makes
                   modifiers printing them with two walls and denser infill
                   (NACELLE_SETTINGS): the prop's loads go in there
  wire channels    narrow slots in the belly the wires stack in on edge,
                   shallow along the belly and chamfered up into the bays at
                   their inboard ends: the servo leads, each in its own
                   channel in the bay's roof beside the cell, down a notch in
                   the bay's wall (SERVO_LEAD_JOIN aft of the cell's forward
                   end at most), along the belly to the servo; its long leg,
                   across the pod's flank, cut square to the skin with a lip
                   on each wall, as the motor leads' are; one ribbon deeper
                   where the flat ribbon is folded at each turn
                   (servo_folds; servo_wires models it for sim.wire_views).
                   The battery lead takes no channel (BATTERY_SIDE_CHANNEL)
Not reproduced: chamfers and fillets.
"""

import json
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- feature dimensions, mm (as-built Onshape parts, sim/assets/components) ------
KNUCKLE_R = 5.25          # elevon nose radius as built; generated wings size theirs
HINGE_GAP = 0.43          # socket clearance (STL)
SPAN_GAP = 0.4            # elevon end gaps
PIVOT = (2.5, 0.5, 2.2)   # hinge cone: base radius, tip radius, length past the gap
PIVOT_CLEAR = 0.15
TE_THICKNESS = 0.15       # printable trailing edge
# The fillet where the wing's lofts meet at an angle: the centre section's
# flank into the panel at rootHalfWidth, and the break.  0: the sharp crease
# (pod_abs cracked along it in crashes).  main's --fillet sets it.
LOFT_FILLET = 10.0        # radius
FILLET_STEPS = 8          # sections across a fillet
LOFT_STEP = 3.0           # spanwise between the ruled sections elsewhere, with a fillet
CLEAR = 0.3               # pocket clearance round each component
# The FC plate's diamond, centre to corner at its underside, as its pocket is cut
# (its edge slopes in to 20.9 on top), and how far its centre is to the plug's
# side of the board's.  airfoil_model packages the plate trimmed to the board's
# plus (fc_plus), which this is not yet.
FC_LID_HALF = 22.0
FC_LID_OFFSET = 1.2
BOOM_D = 11.0             # airfoil_model.BOOM_DIAMETER
SPIGOT_CLEAR = 0.15       # round the nacelle's keyed spigot, in the mount's socket
SOCKET_DEPTH_CLEAR = 0.3  # the socket's depth past the spigot's end
SPIGOT_SHORT = 1.3        # the glued-on spigot's end short of the mount's flange: at
                          # 0.3 (SOCKET_DEPTH_CLEAR) the pod_abs_v3 mount would not slide
                          # all the way on; a millimetre off it fit
# The spigot is its own part, glued on the nacelle's front: a key on its back,
# its lobed core inset, goes into a recess there, to line it up while it sets
SPIGOT_KEY = (0.8, 1.5)   # the key: inset from the core's outline, length
SPIGOT_KEY_CLEAR = (0.1, 0.2)  # round it in the recess (the glue's gap), past its end
SEAT_FWD = 6.0            # the mount's seat: cut this far ahead of the flange, clear of the bell
SCREW_HEAD = (1.45, 1.2)  # motor screw head pockets behind the flange: radius, depth
# A config's own motor (its "components": "motorMount", from the FPV cruiser):
# its screw pattern in place of the as-built motor's, the heads' pockets for
# its screws, and BOOM_D from its "constants" (main sets these).
MOTOR_MOUNT = None
M2_HEAD = (2.0, 2.1)      # pockets for M2 heads (3.8 mm, 2 mm tall): radius, depth
# The keyed spigot for such a motor, in place of the as-built's three lobes:
# four, matching the motor's 4 screws (between them) and four radial screws
# (one into each lobe), so the mount goes in any of four ways round.
SPIGOT_4 = (1.95, 3.35)   # its radius between the lobes and at them (the as-built's)
RADIAL_4 = (0.0, 90.0, 180.0, 270.0)  # deg about the boom from outboard toward up
# The FPV payload, for a layout with a "vtx" (payload()), mm.  The camera, the
# VTX, the cell and the board share one cavity open to the belly, no walls
# between them: everything is wired up before it goes in.
# The camera (Onshape "Protos": Camera, 14 across, 15.5 long, 12 tall) sits in
# the nose where the layout puts it (airfoil_model.CAMERA_*), goes in from the
# belly and turns, level to straight down, on two M2 screws driven in through
# deep counterbores in the nose's sides.
CAMERA_VIEW = 3.0         # the barrel's cut carried this far past the lens face (it sits
                          # flush with the skin, camera_pose)
CAMERA_SNUG = 0.1         # the body's pocket this much narrower each side than its
                          # clearance gives: a snug fit (the first print was 0.2 loose)
M2_CLEAR_R = 1.1          # M2 clearance hole, radius
CAMERA_SCREW_WALL = 2.2   # the wall the screw's head bears on, beside the camera (1.2
                          # let the short screws bottom out in the camera)
CAMERA_CBORE_R = 2.2      # the counterbore down to it, radius (M2 head 3.8 mm)
VTX_CLEAR = 0.3           # round the VTX in its pocket
VTX_COVER_GAP = 0.15      # round the (placeholder) cover in the pocket's mouth
GPS = (15.0, 15.0, 4.0)
GPS_WALL = 1.5            # between the GPS's recess (and its lead) and any other channel
# Its ceramic patch, on the module's top: the GPS goes in from the belly patch up,
# the patch in its own pocket let into the roof, SKIN_MIN_MM under the top skin.
GPS_PATCH = (11.7, 11.7, 2.5)
# Its wires leave its pads (on the edge toward the bay, on the patch's side of
# the board) this far apart: the recess opens that wide there, up to the
# patch's roof, then tapers into the lead's groove, ramping down to its depth.
GPS_PAD_GAP = 9.0
GPS_PAD_SLOT = 2.0        # the full-height opening's length out from the recess
GPS_LEAD_TAPER = 8.0      # ...and the taper's, down to LEAD_SLOT
LOLLIPOP = (13.0, 3.62)   # the lollipop's head in its sleeve: diameter, thick; it stands
                          # in an alcove off the cavity's left side, its axis across the span
BELLY_CLEAR = 0.3         # round the GPS and the lollipop
HARNESS_CHANNEL = (5.6, 2.5)  # over the cell from the VTX to the board: width, height (the
                          # camera's 3 leads, the VTX's 4 and a 1.13 mm coax, two deep;
                          # 1 mm of wall to the side channels, LEAD_CHANNEL_W in from BAY_W)
DIPOLE_HALF = 30.0        # the T's arms, out from its centre
DIPOLE_AFT = 3.0          # its line ahead of the VTX pocket's aft end
DIPOLE_SLOT = (1.2, 1.6)  # the groove the arms press into: width, the arm's depth in it
                          # (cut SLOT_HOLD deeper, its mouth narrowed: SLOT_MOUTH; tune on prints)
LEAD_SLOT = (1.8, 2.0)    # the GPS's lead: width, depth (likewise)
RADIAL_HOLE = (0.9, 2.9, (60.0, 180.0, 300.0))  # radius, behind the flange, and
                          # angles about the boom from outboard toward up (right motor;
                          # the left mirrors it): inboard and 60 deg either side of
                          # outboard, on the spigot's three arms, as the as-built
                          # mount's pilots were (0, 120, 240 put them down its Vs)
RADIAL_CBORE = (1.3, 1.0) # counterbore for the radial screws' heads: radius, depth
RADIAL_GRIP = 1.5         # the most sleeve a radial screw passes, counterbore floor
                          # to socket: they are tinywhoop motor screws, so short that
                          # past this too little thread is left in the spigot
SPIGOT_ARM = 1.5          # the spigot's arms out to RADIAL_GRIP's reach, under the
                          # radial screws: their half width (square ended, so the
                          # screw meets it across its whole width at once)
# The printed motor mount, built here rather than moved from the as-built
# mesh.  Inverted from the as-built, whose spigot went into a socket in the
# nacelle: the keyed spigot (the as-built's profile), its own part, is glued
# on the nacelle's front, and the mount's flange carries a sleeve behind it, the nacelle's
# diameter, with the socket in it, which seats on the nacelle's front.  The
# radial screws go in through the sleeve into pilots in the spigot, both
# drilled along the same axes (RADIAL_HOLE), so the two cannot disagree.  As
# built otherwise: the flange with its centre hole and the motor's screw
# holes (MOTOR_SCREW_GROW wider in radius than as built).
MOUNT_PILOT = (0.7, 1.0)  # the radial screws' pilots in the spigot: radius, from this radius out
MOUNT_BORE = 1.75         # the flange's centre hole, radius
MOUNT_FLANGE_TRIM = 0.5   # the flange this much thinner than as built (2.03 mm): the
                          # motor where the design puts it, the nacelle's front forward
# The flange is a cup round the motor's back, the bell's diameter: its floor
# a rounded triangle pocket the motor's base plate drops into (its corners
# about the screws), so it lines up before the screws go in, and its wall
# round the stator up to just short of the spinning bell, with a notch where
# the leads leave the pads
BASE_PLATE = (1.5, 1.0)   # the base plate: its corners' radius about the screws, thickness
BASE_CLEAR = 0.1          # round it in the pocket
CUP_WALL = 1.0            # the cup's wall round the stator
CUP_GAP = 0.5             # between the cup's rim and the bell's rear edge
PADS = ((2.7, 6.3), (-2.25, 2.25))   # the leads' pads, motor y, z: mid-edge on the base
                          # plate, opposite a screw (the drawing) -- inboard, before
                          # MOTOR_CLOCK_DEG turns them
# The motor, its mount and spigot (the screws, the lobes, the radial screws,
# the pads and the leads' notch: everything about the shaft) turned about the
# shaft this far from where the drawing has them, outboard toward up
# (pod_abs_v4): the pads from inboard to straight down, so the leads leave
# the cup under the nacelle and run aft along its keel (motor_lead_path)
# before they turn inboard.
# Inboard, at the leading edge's height, they met the leading edge head on
# and had to wrap round its nose to the belly.  One radial screw is then
# straight down, under the leads: its head is flush, the leads lie over it.
MOTOR_CLOCK_DEG = 90.0
PAD_CLEAR = 0.3
MOTOR_SCREW_GROW = 0.05   # the motor's screw holes in the flange, 0.1 mm more across
NACELLE_FILLET = 9.5      # where the nacelle meets the wing's surfaces: no more, or
                          # the round runs off the nacelle's front (5.9 mm ahead
                          # of pod_abs's leading edge) on to the mount's seat
FAIRING = 30.0            # nacelle fairing: how far aft of the leading edge it
                          # tapers into the wing
# The nacelle prints stronger than the rest of the airframe (pod_abs_v4): a
# box round each, from its front to this far aft of the leading edge and this
# much past its radius every way, goes to sim.orca_project as a modifier
# (cavities.json "kind": "nacelle") with two walls and denser infill
# (orca_project.NACELLE_SETTINGS).  The airframe's single wall and 2%
# honeycomb left the nacelle a hollow shell with the motor on its end.
NACELLE_REINFORCE = (16.0, 1.5)
# Lead channels are narrow slots the wires stack in on edge: width, the wires' depth
# (cut SLOT_HOLD deeper, below)
MOTOR_SLOT = (2.5, 0.7)   # three motor wires, side by side, lying flat: measured as
                          # the servo's lead (2026-12-06); now only the joint keys'
                          # clearance from the motor channels (MOTOR_CHANNEL)
# The motor's leads (pod_abs_v4), each in its own channel: three 30 AWG
# silicone wires, separate, not a bonded ribbon like the servo's.  v3 laid
# them side by side in one 2.5 mm slot behind a 1.9 mm mouth, wider than a
# wire, so nothing held the middle one and the others slid out after it.
# Each wire now has a channel a little wider than itself with a mouth
# narrower than it, the channels side by side on a pitch that leaves a
# printable rib between them (a comb), so each wire is pressed in on its own
# and held on its own.  The mouth's narrowing is all on one wall (a lip a
# whole line wide, MOTOR_MOUTH, rather than two half lines): on a channel
# running level as the piece prints that is its lower wall, where the lip
# stands on the layers under it (_lip_sides).
MOTOR_WIRE = 0.85         # one lead, mm across (three measured 2.5 side by side)
MOTOR_WIRES = 3
MOTOR_CHANNEL = (1.2, 2.05)   # each wire's channel: width, and the channels' pitch
                          # (1.0 wide with a 0.55 mouth was too narrow to press the
                          # wires into, 2026-12-29)
                          # (a 0.85 mm rib between them: two lines)
MOTOR_MOUTH = 0.45        # the mouth this much narrower than the channel: 0.75 mm
                          # against the 0.85 mm wire; tune on the coupons
                          # (channel_coupons "motor_comb_*")
MOTOR_LIP = 0.6           # the lip's height up from the skin (SLOT_LIP)
MOTOR_HOLD = 0.4          # the channel this much deeper than the wire (SLOT_HOLD):
                          # the wire's far side presses on the lip
MOTOR_TURN_R = 8.0        # the middle channel's radius where it turns off the keel
MOTOR_TURN_STEP = 10.0    # ...in straight legs turning this many deg each
MOTOR_KEEL_MERGE = 0.3    # the keel run ends at the latest where the nacelle's keel
                          # is within this of the belly (motor_keel_turn)
# The leads take the short way (motor_route): off the keel as soon as the
# turn can leave it, straight at the board.  pod_abs_v4 first ran them back
# along the keel until it had merged into the belly and turned there, then
# forward again to the board: 117 mm of channel where ~95 do.  The turn may
# cross the nacelle's flank, cut square to it like the rest.
MOTOR_KEEL_MIN = 2.0      # the keel leg at least this long: the channel runs straight
                          # out through the nacelle's front
MOTOR_FLANK = 0.8         # a channel on the nacelle no further off its keel than this
                          # of its radius (53 deg up its side) ...
MOTOR_LE_SETBACK = 4.0    # ...or this far behind the leading edge (the wing 5 mm deep
                          # there on pod_abs, the channel ~2.1 with its skin)
MOTOR_SERVO_WALL = 2.0    # and this clear of the servo, its horn's swept path and the
                          # elevon (motor_keepout): FPV v5's straight run went through
                          # the direct-drive horn's notch, and its first route, turning
                          # where the keel merges, across the elevon's inboard end
MOTOR_VIA_STEP = 2.0      # mm, the grid a waypoint round the keep-out is sought on
SERVO_SLOT = (2.5, 0.7)   # the servo's flat lead, lying flat: the bundle measured 2.5 x
                          # 0.7 (2026-12-06), the slot that wide inside, its own lips
                          # (SERVO_LIP) and the lead wholly behind them
SERVO_LEAD_RUNOUT = 5.0   # straight out of the servo's end face before it turns
# A flat ribbon can't bend within its own plane: where its slot turns in plan it
# is folded flat, on a crease at half the turn to it, and lies double (two
# SERVO_SLOT[1]) for sw / (2 tan(turn/2)) either side of the corner.  There the
# slot is one ribbon deeper, its lips kept (servo_folds); so is the corner where
# it leaves the bay's side channel for the notch in the wall (body_cuts_and_adds).
# With sim.antenna_cad's payload the lead instead stays at the height it leaves
# the servo at, straight out into the FC pocket (servo_deep): its slot's
# width, how far into the pocket it is carried, and the thickness of the
# servo cover's tongue that closes it from below (servo_tongue).
SERVO_DEEP = (3.2, 1.5, 1.5)
SERVO_FOLD_MARGIN = 0.5   # the deeper slot this much past where it lies double, no
                          # more: a single ribbon in a slot that deep can turn and
                          # slip out past a lip (sim.wire_views)
SLOT_SKIN = 1.2           # skin left over a lead slot
SLOT_LE_WALL = 2.0        # and between the motor slot and the leading edge, which it
                          # runs nearly along
SLOT_NACELLE_WALL = 1.5   # wall left between the slot's exit and the nacelle
SLOT_RAMP = 12.0          # the chamfer up from the shallow slot into the FC bay
SLOT_STEP = 1.0           # how often the slot's roof is sampled along it
LEAD_CHANNEL_W = 4.0      # battery lead channel along the bay's side
BATTERY_SIDE_CHANNEL = False  # the battery lead takes no channel (2026-12-17: it isn't
                          # routed through any); True cuts LEAD_CHANNEL_W down the side
                          # to the board, as pod_abs_v4's first build had, shared there
                          # with the servo's lead
SERVO_LEAD_JOIN = 41.7    # the furthest forward the servo's lead joins it, aft of the
                          # cell's forward end (where it left aft of the battery clip,
                          # now gone); as far aft as there is room (_servo_lead_join)
# Every channel's mouth is narrower than the slot behind it, so a wire is
# squeezed in through it and held (they fell out of the plain slots): a lip
# along each wall at the mouth, SLOT_LIP up from the belly, and the slot
# SLOT_HOLD deeper than the wire (the *_SLOT depths above are the wires'
# own), so the wire sits wholly behind the lips.  The lips print in the
# layers only where a wall stands within 45 deg of vertical as the part
# prints, or faces up (_lip_sides); on a wall facing down, as a chordwise
# channel's upper wall does in a span-vertical piece, a lip would start in
# mid air, so the other wall takes all the narrowing.
SLOT_MOUTH = {"motor": 0.6, "servo": 0.6, "battery": 0.6, "gps": 0.6, "dipole": 0.6}
                          # how much narrower each type's mouth is than its slot, mm
                          # across: the coupons' tightest held every type best
                          # (2026-12-05), the edge of the range tried
                          # (pod_abs_v3: the motor and servo slots lie flat now, 3.6
                          # and 4 mm wide, and want more lip: 0.6 a side, untested)
SLOT_LIP = 0.6            # the lips' height up from the belly (1.5 nozzle widths, ABS 0.4)
SLOT_HOLD = 0.4           # the slot this much deeper than its wire: the coupons' shallowest
                          # held best (2026-12-05), for every type but the GPS's lead:
SLOT_HOLD_GPS = 1.2       # ...whose deepest did
SERVO_LIP = 0.3           # the servo and motor slots' lips: as tall as they are proud
                          # (their mouths 1.9 of 2.5: SLOT_MOUTH), the slot this much
                          # deeper than the wires, so 1 mm deep in all
SLOT_SKIN_MIN = 0.8       # where the wing is too thin for the full depth under SLOT_SKIN,
                          # the skin over a slot thins to this (two perimeters) first
# The bay is 67.5 mm for the 65 mm cell (71 as first built had ~4 mm of
# play fore and aft): room for its connector
BAY_FWD = 1.08            # past the cell's forward end
BAY_AFT = 1.41            # past its aft end
BAY_W = 15.6              # across, round the cell, 15.5 mm as measured (its nominal
                          # 17, airfoil_model.BATTERY_WIDTH, is the bag's); prints
                          # ~0.1 mm narrower in ABS (16.5 printed 16.4)
# A ridge along each of the bay's side walls, fore and aft, aft of the FC
# pocket, so the cell press-fits on its own: a cos^2 bump across the wall,
# its crest level with the cell's underside, so it bears on the cell's
# bottom corners; the cover is cut clear of it.
CELL_RIDGE = (0.55, 2.4)  # proud of the wall (14.5 mm between the crests: 14.9
                          # did not quite hold the 15.5 mm cell), tall
# The bay cover (bay_cover), in place of the clip: one plate over the FC
# pocket and the battery bay, flush with the lower surface, which holds the
# cell in.  At the front a lip along each of the pocket's forward edges turns
# up inside it and reaches forward into a groove in the wall; at the back a
# block stands up from the plate behind the cell, a tab off its top into a
# slot in the wall behind it.  The plate is the spring: a fingernail in the
# chamfer behind the block pushes it forward (the plate bows), the tab comes
# out of its slot; pressed home, the tab's chamfer rides the wall and it
# snaps back in.  The cell's aft end is lifted for the plate under it
# (_lift_cell).
COVER_T = 1.1             # the plate, up from the lower surface, its full
                          # thickness everywhere (the cell is lifted clear of it)
COVER_AFT = (1.8, 10.0)   # ...and this thick over its aft end, this far forward of
                          # the bay's aft end: the root the latch's block stands on
COVER_RAMP = 2.0          # ...ramped up to over this, forward of that, not stepped
COVER_GAP = 0.15          # round its outline in the opening
HOOK = (0.9, 3.5, 1.5, 0.9)   # the front lip: the upright's thickness, the tip's top
                          # over the plate, its reach into the wall, its thickness
HOOK_END = (3.0, 5.0)     # the lip stops short of its edge's forward and aft ends
GROOVE_CLEAR = (0.2, 0.4) # round the lip's tip in its groove: below and out, over it
LATCH_W = 8.0             # the block and its tab, across y; the bay's aft wall
                          # stays either side, the cell's landing stop
LATCH_TRAVEL = 1.5        # the block's room forward, the cell's CLEAR past that
BLOCK_T = 1.3             # the block, along the skin
TAB = (2.2, 1.3, 1.2)     # the tab: its underside over the skin, thick, into the wall
LATCH_ROUND = (1.2, 0.3, 0.6)  # the latch's corners rounded: where the block
                          # stands up off the plate, under the tab, and outside
                          # ones (the tab's nose cams it in)
LATCH_GAP = 0.2           # round the block and the tab in the body
NAIL = 0.7                # the chamfer on the wall's corner behind the block
PRESS = 0.05              # the servo's press fit in its pocket
FLANGE_SLOT = 0.6         # servo flange slot, for the 0.5 mm flange
# The panel over a servo: its outline in the servo's frame, and the screws,
# the motor mounts' radial ones, in holes in its corners
COVER_XY = ((-13.5, 13.5), (-23.5, 8.5))
COVER_CLEAR = 0.08        # round the panel in its recess
COVER_SCREWS = ((-10.5, -20.0), (-10.5, 6.2), (10.5, -20.0), (10.5, 6.2))
COVER_CBORE_LEFT = 0.5    # panel left under a screw head's counterbore
PILOT = (0.55, 3.5)       # the screw's hole in the wing: radius, depth
COVER_SOCKET_WALL = 0.8   # wall between the panel's recess and the hinge socket
# Direct drive: the panel under the servo, in the servo's own frame (x along
# the chord, y along the hinge, the output face at 0), past its body and
# gearbox all round but outboard, where the elevon's socket is, and screwed
# up into the body beside the servo at its corners, as the linkage's is
DD_COVER_XY = ((-12.5, 12.5), (-25.0, 0.0))
DD_COVER_SCREWS = ((-10.5, -23.0), (10.5, -19.5), (-10.5, -2.5), (10.5, -2.5))
# ...the first of them the other side of the lead's slot with servo_deep: the
# receiver's coax turns where it was (sim.antenna_cad)
DD_DEEP_SCREW = (-1.6, -23.4)
HORN_SLOT_CLEAR = 0.4     # round the horn's arm in the panel's slot
ROD_R = 0.4               # the control rod
ROD_FACE_CLEAR = 0.3      # between its run and the face of a horn it passes
ELEVON_RELIEF_CLEAR = 0.3 # round it, where it swings under the elevon's nose
ROD_STUB = 1.5            # its Z-bend's end, past the far face of the horn
ROD_GROOVE = (2.2, 0.3)   # the belly's relief along its swept path: width, room over it
# The elevon horn, after the as-built one: its root rakes aft of the hole, so
# as the rod pulls it forward the root swings up clear of the wing's lower lip
HORN = {"plate": 2.0, "tip_r": 2.0, "hole_r": 0.7,
        "root_fwd": 1.0,  # the root's forward end, aft of the hinge axis
        "root_aft": 7.8,  # its aft end, aft of the hole
        "embed": 1.5,
        # the root's 45 deg flare into the elevon each side, as built, kept
        # this far aft of the hole: the rod's Z-bend passes beside the plate
        # there, and its stub the far side
        "chamfer": 1.5, "chamfer_from": 2.5}
NOTCH_CLEAR = 0.6         # the notch in the wing round the horn's swept path
NOTCH_STEP = 8.0          # deg between the swept path's copies
# Room beyond the servo's output face for the arm on its slider and the rod's
# Z-bend, in the servo's frame (mm): across the slider's whole travel and
# toward the elevon, where the rod leaves through the open belly.  As built
# it was 28 x 7 mm, more than needed.
SERVO_OUTPUT_SPACE = ((-12.0, 12.0), (0.0, 4.3))
# Direct drive: the elevon presses on over the servo horn (sim.components'
# servo_horn, as modelled in Onshape), the horn turned on its spline so its
# arm points aft, into the elevon
DD_FACE_GAP = 0.3         # between the elevon's inboard end and the servo's output face
HORN_PRESS = 0.05         # round the horn in the elevon's pocket: the servo pocket's press
HORN_DISC_CLEAR = 0.2     # ...and this more round its disc, about the output: the arm
                          # alone holds the elevon on the horn, and in ABS the disc
                          # bound in its pocket
HORN_TURN = 90.0          # deg about the output from the servo's own pose: arm aft
HORN_SPLINE_DEG = 1.5     # ...and this much more, trailing edge down: its spline has
                          # no tooth square to the servo.  Set from the left elevon's
                          # test pieces at the servo's 1500 us centre (2026-12-07): 0
                          # and 3 deg were off by as much either way (the FC trims,
                          # mids 1600 and 1475, had suggested 9)
HORN_POCKET_FLOOR = 0.65  # the pocket's floor past the horn's plate: the horn is the
                          # elevon's stop along the axis.  pod_abs_trim's floor was
                          # 0.85 past it (the screw's head and 0.55 of slack), the
                          # elevon rode on to the servo's body and sat out at the tip;
                          # 0.05 was 0.6 too shallow on the test fit (2026-12-07)
HORN_HEAD_RECESS = (1.75, 0.45)  # the screw's head (3 mm across, HORN_SCREW_HEAD
                          # proud) in its own recess in the floor: radius, depth
                          # past the floor
# The wing joint: flush faces, one slot across it, half in either part, and a
# separately printed key that fills it (it used to be two tongues on the panel,
# one for a spar that is gone, which printed poorly in their slots)
TONGUE = (13.4, 6.5, 4.3) # the key: along x, into each part, tall
KEY_GROW = 0.1            # the printed key this much larger all round than its
                          # nominal box: 0.4 left it loose, so the key grows and the
                          # slots stay as they are (0.3 mm clear all round)
TONGUE_CLEAR = 0.4        # round the key's nominal box in each slot: ABS, which
                          # shrinks more than the LW-PLA the 0.25 it had was for
TONGUE_SOCKET_WALL = 1.5  # material between the slot and the motor socket or lead channel
TONGUE_POCKET_WALL = 1.0  # and between the slot and the servo pocket
TONGUE_MIN = 2.5          # the least the key reaches into the centre piece
TONGUE_WALL = 1.0         # skin left over and under the slot


def _seat_servo(d, L):
    """Lift the servo so its whole floor is inside the wing: it stands on the
    layout's height at its middle, and the belly falls away under it where
    the section tapers."""
    from sim import components as comp
    s = L["servo"]
    (x0, x1), (y0, y1) = comp.SERVO_BOXES["body"]
    centre = np.array([0.5 * (x0 + x1), -10.9])                 # as placements()
    R = _rz(s["yawDeg"])[:2, :2]
    g = np.linspace(0.0, 1.0, 7)
    local = np.array([(x0 + u * (x1 - x0), y0 + v * (y1 - y0)) for u in g for v in g]) - centre
    xy = (R @ local.T).T + (s["x"], s["y"])
    rise = (xy[:, 0] - s["x"]) * np.tan(np.radians(s["pitchDeg"]))
    lo, _ = surface_z(d, xy[:, 0], xy[:, 1])
    import airfoil.airfoil_model as am
    cover = am.SERVO_COVER * 1e3
    s["zFloor"] += max(float(np.max(lo + cover - s["zFloor"] - rise)), 0.0)


def _bd():
    import build123d as bd
    return bd


def _section_points(d, ay, n=40):
    """Closed section outline at |y| = ay on the right wing, CAD frame, mm:
    trailing edge upper -> leading edge -> trailing edge lower."""
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    beta = np.linspace(0.0, np.pi, n)
    xs = 0.5 * (1.0 - np.cos(beta))
    up, lo = wing_mesh.station(d, ay, xs, th, cb)
    up, lo = up * 1e3, lo * 1e3
    # open the trailing edge to a printable thickness, symmetric about the camber
    mid = 0.5 * (up[-1] + lo[-1])
    up[-1] = mid + np.array([0.0, 0.0, TE_THICKNESS / 2])
    lo[-1] = mid - np.array([0.0, 0.0, TE_THICKNESS / 2])
    return up[::-1], lo[1:]


def _winglet_points(d, u, n=40):
    """The right winglet's section at u (wing_mesh.winglet_station), as
    _section_points: TE upper -> LE -> TE lower, CAD mm, the trailing edge
    opened to TE_THICKNESS across the section."""
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    beta = np.linspace(0.0, np.pi, n)
    xs = 0.5 * (1.0 - np.cos(beta))
    up, lo = wing_mesh.winglet_station(d, u, xs, th, cb)
    up, lo = up * 1e3, lo * 1e3
    mid, gap = 0.5 * (up[-1] + lo[-1]), up[-2] - lo[-2]
    gap = gap / max(np.linalg.norm(gap), 1e-9)
    up[-1] = mid + gap * TE_THICKNESS / 2
    lo[-1] = mid - gap * TE_THICKNESS / 2
    return up[::-1], lo[1:]


def _section_wire(d, ay, u=None):
    """The section at |y| = ay, or the winglet's at u."""
    bd = _bd()
    up, lo = _section_points(d, ay) if u is None else _winglet_points(d, u)
    pts = [tuple(p) for p in np.vstack([up, lo])]
    spline = bd.Spline(*pts)
    return bd.Wire([spline, bd.Line(pts[-1], pts[0])])


def _outline_grid(n=40):
    """The outline parameter u of _section_points' points: TE upper (-1) ->
    LE (0) -> TE lower (+1), |u| the root of the chord fraction (finite
    derivatives round the nose and at the trailing edge)."""
    xs = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    return np.concatenate([-np.sqrt(xs[::-1]), np.sqrt(xs[1:])])


def _surface(d, ay, u):
    """Outline points (CAD mm) at |y| = ay[i] (m) and outline parameter u[i]
    on the right wing, the trailing edge opened as _section_points does.
    Inboard of rootHalfWidth the centre section is the ruled loft between
    the root's section and that one."""
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    rhw = d["rootHalfWidth"]
    ay, u = np.broadcast_arrays(np.asarray(ay, float), np.asarray(u, float))

    def at(a, uu):
        up, lo = wing_mesh.station(d, a, np.array([min(uu * uu, 1.0)]), th, cb)
        p = (up if uu < 0 else lo)[0] * 1e3
        if abs(uu) >= 1.0:                         # the trailing edge, opened
            mid = 0.5 * (up[0] + lo[0]) * 1e3
            p = mid + np.array([0.0, 0.0, -np.sign(uu) * TE_THICKNESS / 2])
        return p

    out = np.empty(ay.shape + (3,))
    for i in np.ndindex(ay.shape):
        a, uu = float(ay[i]), float(u[i])
        if a < rhw:
            w = a / rhw
            out[i] = (1 - w) * at(0.0, uu) + w * at(rhw, uu)
            out[i][1] = -a * 1e3
        else:
            out[i] = at(a, uu)
    return out


def _fillet_rows(d, yk, r, n):
    """The fillet across the kink at |y| = yk (m), radius r (mm): rows of
    (points, or None) and their (ay, u) on the surface at each end.  At each
    point B of the kink's section the two surfaces leave square to it (in
    each one's tangent plane) at an angle theta: the fillet's ends are
    r tan(theta / 2) from B along them (A inboard, C outboard), and between
    them the quadratic Bezier on A, B, C, n - 1 rows, as near a round as a
    conic is.  Over the aft half r is no more than the section's thickness.  Toward the trailing edge the ends' shift along the outline
    fades out, so the rows keep their order there."""
    u = _outline_grid()
    h, du = 1e-5, 1e-3
    B = _surface(d, yk, u)
    T = _surface(d, yk, np.clip(u + du, -1, 1)) - _surface(d, yk, np.clip(u - du, -1, 1))
    span = np.clip(u + du, -1, 1) - np.clip(u - du, -1, 1)
    Pu = T / span[:, None]                                       # mm per u
    That = T / np.linalg.norm(T, axis=1, keepdims=True)
    sides = []
    for sgn in (-1.0, 1.0):                                       # inboard, outboard
        Py = sgn * (_surface(d, yk + sgn * h, u) - B) / h           # mm per m, outboard
        perp = Py - np.sum(Py * That, 1, keepdims=True) * That
        sides.append((Py, perp, np.linalg.norm(perp, axis=1)))
    (_, p1, n1), (_, p2, n2) = sides
    cos_t = np.clip(np.sum(p1 * p2, 1) / (n1 * n2), -1.0, 1.0)
    # over the aft half no larger than the section is thick there: toward the
    # trailing edge the upper surface's round would cross the lower's (round
    # the nose, where it is thin too, the round is the planform's corner)
    thick = np.where(u * u > 0.5, np.linalg.norm(B - B[::-1], axis=1), np.inf)
    want = np.minimum(r, thick) * np.tan(0.5 * np.arccos(cos_t))   # mm, each side
    t = np.maximum(want, 0.05 * r)                                 # rows never touch
    fade = np.clip((1.0 - np.abs(u)) / 0.1, 0.0, 1.0)
    ends = []
    for sgn, (Py, perp, nrm) in zip((-1.0, 1.0), sides):
        # P_y dy + P_u du = sgn t perp / |perp|: dy = sgn t / |perp|, du the
        # part of P_y dy along the outline, taken back off
        dy = sgn * t / nrm
        duu = -dy * np.sum(Py * That, 1) / np.linalg.norm(Pu, axis=1) * fade
        # smoothed along the outline: round a swept nose each millimetre
        # along the span is several along x, and an end that jinks there
        # folds the section through itself
        dy, duu = _smoothed(dy), _smoothed(duu) * fade
        # and the trailing edge's two corners as far along the span as each
        # other, or its short face skews and the surfaces cross there
        dy = fade * dy + (1.0 - fade) * 0.5 * (dy[0] + dy[-1])
        ends.append((yk + dy, _in_order(u, np.clip(u + duu, -1.0, 1.0))))
    A, C = _surface(d, *ends[0]), _surface(d, *ends[1])
    # where the ends stand off further than the round wants (the floor), the
    # control point drawn in toward their chord: no more round than wanted
    M = 0.5 * (A + C)
    K = M + (B - M) * (want / t)[:, None]
    rows = []
    for lam in np.linspace(0.0, 1.0, n + 1)[1:-1]:
        rows.append((1 - lam) ** 2 * A + 2 * lam * (1 - lam) * K + lam ** 2 * C)
    return ends[0], rows, ends[1]


def _smoothed(v, half=4, passes=2):
    """v averaged over a triangular window of 2 half + 1 points along the
    outline, ``passes`` times, its ends held."""
    w = np.concatenate([np.arange(1, half + 2), np.arange(half, 0, -1)]).astype(float)
    w /= w.sum()
    for _ in range(passes):
        v = np.convolve(np.pad(v, half, mode="edge"), w, mode="valid")
    return v


def _in_order(u, v, keep=0.25):
    """Outline parameters v (u's points, shifted) kept in u's order, each
    step at least ``keep`` of u's: a step back folds the section's spline
    into a loop."""
    v = v.copy()
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + keep * (u[i] - u[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], v[i + 1] - keep * (u[i + 1] - u[i]))
    return v


def _filleted_half(bd, d, r):
    """The right half (without its winglet) as one ruled loft through
    sections on the wing's own surface, each kink (rootHalfWidth, and the
    break) rounded to radius r by _fillet_rows.  Between the fillets the
    sections step LOFT_STEP along the span, their outline parameters moving
    from one fillet's end to the next's: every point is on the surface."""
    semi, rhw = 0.5 * d["span"], d["rootHalfWidth"]
    kinks = [rhw] if rhw > 0 else []
    if "break" in d:
        kinks.append(rhw + d["break"]["t"] * (semi - rhw))
    u = _outline_grid()
    rows = []
    start = (np.zeros_like(u), u)
    for yk in kinks + [None]:
        if yk is None:
            a, rows_k, c = (np.full_like(u, semi), u), [], None
        else:
            a, rows_k, c = _fillet_rows(d, yk, r, FILLET_STEPS)
        y0, y1 = float(np.max(start[0])), float(np.min(a[0]))
        if y1 <= y0:
            raise ValueError(f"fillet {r} mm: the fillets overlap at |y| {1e3 * y0:.1f} mm")
        k = max(int(np.ceil(1e3 * (y1 - y0) / LOFT_STEP)), 1)
        for w in np.linspace(0.0, 1.0, k + 1):
            rows.append(_surface(d, (1 - w) * start[0] + w * a[0], (1 - w) * start[1] + w * a[1]))
        rows += rows_k
        start = c
    # the end sections exactly _section_wire's: the halves and the winglet
    # fuse on them
    rows[0], rows[-1] = (np.vstack(_section_points(d, ay)) for ay in (0.0, semi))
    wires = []
    for pts in rows:
        pts = [tuple(p) for p in pts]
        wires.append(bd.Wire([bd.Spline(*pts), bd.Line(pts[-1], pts[0])]))
    return bd.Solid.make_loft(wires, ruled=True)


def wing_solid(d, fillet=None):
    """Both halves, lofted through stations (root section, root-section edge,
    then along the taper -- each panel on its own when there is a break, so
    the loft keeps the kink), and mirrored.  With a ``fillet`` (default
    LOFT_FILLET) each kink is rounded to that radius (_filleted_half)."""
    bd = _bd()
    semi, rhw = 0.5 * d["span"], d["rootHalfWidth"]
    wire = lambda ays: [_section_wire(d, ay) for ay in ays]
    fillet = LOFT_FILLET if fillet is None else fillet
    if fillet > 0:
        right = _filleted_half(bd, d, fillet)
    else:
        right = bd.Solid.make_loft(wire([0.0, rhw]), ruled=True)
        if "break" in d:
            yb = rhw + d["break"]["t"] * (semi - rhw)
            right = (right + bd.Solid.make_loft(wire(np.linspace(rhw, yb, 4)))
                     + bd.Solid.make_loft(wire(np.linspace(yb, semi, 5))))
        else:
            ays = [rhw] + list(rhw + (semi - rhw) * np.linspace(0.12, 1.0, 7))
            right = right + bd.Solid.make_loft(wire(ays))
    # the winglet, lofted on from the tip through sections square to its
    # curve, ~2 mm apart and ruled between them: a smooth loft through them
    # bulges past the sections (25% over in volume) and will not fuse
    from sim import wing_mesh
    if wing_mesh.winglet_stations(d) is None:
        return _mirrored(bd, right)
    return _with_winglets(bd, d, right, semi)


def _mirrored(bd, right):
    out = right + right.mirror(bd.Plane.XZ)
    # a fuse OCC cannot do comes back as one of its operands, silently
    if len(out.solids()) != 1:
        raise RuntimeError(f"wing solid fused into {len(out.solids())} solids, {out.volume / 1e3:.1f} cm3")
    return out


def _with_winglets(bd, d, right, semi):
    """Both halves with their winglets fused on, mirrored.  OCC will not
    always fuse the ruled loft through every station: a short blend
    (pod_abs's turns 15 deg in 0.9 mm) puts them a tenth of a millimetre
    apart, and the fuse comes back as the winglet alone.  So fewer stations
    are tried in turn, the blend's last: those at least WINGLET_MIN_GAP
    apart, then only those past the blend, then the fin's end.  The first
    that makes one solid reaching as far as the bare wing and the winglets
    both is kept (not its volume against the bare wing's: OCC's volume of
    these lofts is off by several percent, and by more with a fillet's
    many faces)."""
    from sim import wing_mesh
    us = list(wing_mesh.winglet_us(d))
    blend = float(wing_mesh.winglet_stations(d)["u"][-2])     # the blend's end
    tries = (us, _spaced(us), [u for u in us if u > blend + WINGLET_MIN_GAP] or us[-1:], us[-1:])
    tip = _section_wire(d, semi)
    bare = _mirrored(bd, right).bounding_box()
    for t in tries:
        fin = bd.Solid.make_loft([tip] + [_section_wire(d, None, u) for u in t], ruled=True)
        half = right + fin
        out = half + half.mirror(bd.Plane.XZ)
        if len(out.solids()) == 1 and all(_reaches(out.bounding_box(), b)
                                          for b in (bare, fin.bounding_box())):
            return out
    raise RuntimeError("the winglet will not fuse on to the wing")


WINGLET_MIN_GAP = 0.0005    # m along the curve between ruled sections


def _reaches(box, inner, tol=0.05):
    """Whether bounding box ``box`` takes in ``inner`` (mm)."""
    return all(tuple(box.min)[i] <= tuple(inner.min)[i] + tol and
               tuple(box.max)[i] >= tuple(inner.max)[i] - tol for i in range(3))


def _spaced(us, gap=WINGLET_MIN_GAP):
    """The winglet's stations at least ``gap`` apart, the last kept."""
    out = []
    for u in us[:-1]:
        if u - (out[-1] if out else 0.0) >= gap and us[-1] - u >= gap:
            out.append(u)
    return out + [us[-1]]


def _aero_to_cad_mm(v, cgX, cgZ=0.0):
    """as_built.json hinge (aero, m: x fwd from CG, y right, z down from the
    CG) -> CAD mm."""
    return np.array([(v["x"] - cgX), -v["y"], cgZ - v["z"]]) * 1e3


def _halfspace_box(bd, origin, along, across, up, size=600.0):
    """A big box on the +across side of the plane through origin spanned by
    along and up (a half-space, clipped to the model's neighbourhood)."""
    loc = bd.Location(bd.Plane(origin=tuple(origin), x_dir=tuple(along), z_dir=tuple(up)))
    # the plane's own y is up x along; put the box on whichever side `across` is
    side = bd.Align.MIN if np.dot(np.cross(up, along), across) > 0 else bd.Align.MAX
    box = bd.Box(size, size, size, align=(bd.Align.CENTER, side, bd.Align.CENTER))
    return loc * box


def hinge_frame(d, side):
    """The hinge line on one side, CAD mm: a point on it, its axis (pointing
    outboard), the in-plan direction square to it pointing aft, and the
    stations along the axis of the elevon's inboard and outboard ends.  Right
    is side=+1 (y < 0)."""
    p, a = _hinge_cad(d)
    if side < 0:                                        # left: mirror in y
        p = p * np.array([1, -1, 1]); a = a * np.array([1, -1, 1])
    aft = np.cross([0.0, 0.0, 1.0], a)
    if aft[0] > 0:
        aft = -aft
    sgn = -1.0 if side > 0 else 1.0
    s_at = lambda e: (sgn * e - p[1]) / a[1]
    return p, a, aft, s_at(d["elevonInboardY"] * 1e3), s_at(d["elevonOutboardY"] * 1e3)


def hinge_down(a, aft):
    """Down, square to the hinge axis: the tab's outline is drawn in the plane
    square to the axis, so its hole is below the axis along this, not along
    world z -- which a hinge that tilts (the incidence changing along the
    elevon) would carry along the axis, into the tab's own thickness."""
    up = np.cross(a, aft)
    up = up / np.linalg.norm(up)
    return -up if up[2] > 0 else up


def knuckle_radius(d):
    """The elevon nose's radius about the hinge axis: enough to reach both
    surfaces everywhere along the elevon, so the rounded nose covers its
    whole depth (as built: 5.25 mm on a ~10 mm section)."""
    p, a, _, s0, s1 = hinge_frame(d, 1)
    pts = p + np.outer(np.linspace(s0, s1, 25), a)
    lo, up = surface_z(d, pts[:, 0], pts[:, 1])
    return float(max(np.max(up - pts[:, 2]), np.max(pts[:, 2] - lo))) + 0.25


def elevon_end_exit(d):
    """Where the right elevon's inboard end (the plane square to the hinge
    through its inboard end, elevon_tools) leaves the wing, followed aft in
    plan: ("trailing edge" or "centreline", (x, y) mm).  Through the
    centreline, the elevons each take a wedge of the centre piece's trailing
    edge and overlap there (airfoil_model.elevon_end_slack)."""
    from sim import wing_mesh
    p, a, aft, s0, _ = hinge_frame(d, 1)
    e0 = p + a * s0
    for t in np.linspace(0.0, 300.0, 1201):
        q = e0 + aft * t
        if q[1] >= 0.0:
            return "centreline", (round(float(q[0]), 1), 0.0)
        chord, *_, le, _ = wing_mesh.section_geom(d, abs(q[1]) / 1e3)
        if -q[0] / 1e3 > le + chord:
            return "trailing edge", (round(float(q[0]), 1), round(float(q[1]), 1))
    return "trailing edge", None


def elevon_tools(d, side, R=None, s_in=None):
    """(elevon region, socket region) for the right (side=+1 -> y<0 in CAD)
    or left elevon: aft of the hinge plane or within the knuckle, between the
    elevon's span ends."""
    bd = _bd()
    R = knuckle_radius(d) if R is None else R
    p, a, aft, e0, e1 = hinge_frame(d, side)
    e0 = e0 if s_in is None else s_in               # (direct drive: on to the servo)
    up = np.array([0.0, 0.0, 1.0])

    def region(r, gap):
        # infinite-ish cylinder along the hinge axis, and the aft half-space,
        # between the elevon's end planes, square to the hinge line (Onshape
        # "elevon inboard/outboard plane"); the axis points outboard, so s
        # grows from the inboard end to the outboard end
        cyl = bd.Location(bd.Plane(origin=tuple(p), z_dir=tuple(a))) * bd.Cylinder(r, 600.0)
        half = _halfspace_box(bd, p, a, aft, up)
        s0, s1 = e0 - gap, e1 + gap
        slab = bd.Box(600.0, 600.0, s1 - s0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        slab = bd.Location(bd.Plane(origin=tuple(p + a * s0), z_dir=tuple(a))) * slab
        return (cyl + half) & slab

    # behind an aft-swept hinge the end plane runs inboard as it goes aft:
    # the elevon stops where it leaves through the trailing edge
    # (elevon_end_exit), not wherever else further in the plane meets the
    # wing (a pod's tail).  Clear of the knuckle round its inboard end.
    exit_, at = elevon_end_exit(d)
    y_clip = d["elevonInboardY"] * 1e3
    if exit_ == "trailing edge" and at is not None:
        y_clip = min(y_clip, abs(at[1]))
    y_clip -= R + HINGE_GAP + 1.0
    keep = bd.Pos(0, -np.sign(side) * (y_clip + 500.0), 0) * bd.Box(1000.0, 1000.0, 1000.0)
    return region(R, 0.0) & keep, region(R + HINGE_GAP, SPAN_GAP) & keep


def _cone(bd, base, axis, r0, r1, h):
    cone = bd.Cone(r0, r1, h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    return bd.Location(bd.Plane(origin=tuple(base), z_dir=tuple(axis))) * cone


def pivots(d, side):
    """The hinge's two conical pivots on the axis, both standing off the
    elevon's ends: inboard into a recess in the centre piece, outboard into
    one in the wing panel.  Each reaches across the end gap and PIVOT[2] into
    the other part.  (The outboard one used to stand on the panel, pointing
    inboard; on the elevon it lets the panel print standing on its joint face
    -- the recess's opening facing down -- and the elevon on its inboard end,
    the cone pointing up.  The panel still slides on along y: the hinge is
    off y by less than the cone's half angle.)"""
    bd = _bd()
    p, a, _, e0, e1 = hinge_frame(d, side)
    r0, r1, h = PIVOT
    c = PIVOT_CLEAR
    base_in = p + a * e0                                # the elevon's inboard end face
    base_out = p + a * e1                               # its outboard end face
    return {
        "elevon_add": _cone(bd, base_in, -a, r0, r1, SPAN_GAP + h),
        "body_cut": _cone(bd, base_in, -a, r0 + c, r1 + c, SPAN_GAP + h + c),
        "elevon_add_out": _cone(bd, base_out, a, r0, r1, SPAN_GAP + h),
        "body_cut_out": _cone(bd, base_out, a, r0 + c, r1 + c, SPAN_GAP + h + c),
    }


def _hull(pts):
    """Convex hull of 2-D points, counter-clockwise (monotone chain)."""
    pts = sorted(map(tuple, pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], q) <= 0:
            hi.pop()
        hi.append(q)
    return lo[:-1] + hi[:-1]


def horn(d, side, s_h, hole_aft, hole_down):
    """The control horn: one tab under the elevon at station s_h along the
    hinge, its hole hole_aft behind and hole_down below the hinge axis (the
    linkage's horn point) and along the hinge for the rod's Z-bend, a
    rounded tip round the hole, and a stem rooted in the elevon above its
    lower surface.  Returns (horn solid, hole centre)."""
    bd = _bd()
    p, a, aft, *_ = hinge_frame(d, side)
    o = p + a * s_h
    half = 0.5 * HORN["plate"]
    solid = _plane_prism(bd, o - a * half, a, aft, _horn_profile(d, o, aft, hole_aft, hole_down),
                         2 * half)
    # the root flared each side: a 45 deg fillet of HORN["chamfer"] where the
    # stem meets the elevon's lower surface, along the root aft of the hole
    c = HORN["chamfer"]
    x0, x1 = hole_aft + HORN["chamfer_from"], hole_aft + HORN["root_aft"]
    if x1 > x0:
        lo, _ = surface_z(d, [(o + aft * x0)[0], (o + aft * x1)[0]], [(o + aft * x0)[1], (o + aft * x1)[1]])
        down = hinge_down(a, aft)
        skin = float(np.min(lo)) - o[2]               # the skin's lowest under the root, from the axis
        top = float(np.max(lo)) - o[2] + HORN["embed"]
        for sgn in (1.0, -1.0):
            # in (along a, up): from the plate's face out c at the skin, and
            # down c on the face; up through the skin into the elevon
            tri = [(sgn * half, top), (sgn * (half + c + (top - skin)), top), (sgn * half, skin - c)]
            pl = bd.Plane(origin=tuple(o + aft * x0), x_dir=tuple(a), z_dir=tuple(aft))
            sy = 1.0 if np.dot(np.cross(aft, a), -down) > 0 else -1.0
            solid = solid + _prism(bd, pl, [(u, sy * v) for u, v in tri], x1 - x0)
    hole = o + aft * hole_aft + hinge_down(a, aft) * hole_down
    solid = solid - _between(bd, hole - a * (half + 1), hole + a * (half + 1), HORN["hole_r"])
    return solid, hole


def _horn_profile(d, o, aft, hole_aft, hole_down):
    """The horn's outline square to the hinge, (aft, up) of the axis at o: the
    tip round the hole, and the root in the elevon, raked aft of the hole."""
    root = hole_aft + HORN["root_aft"]
    lo, _ = surface_z(d, [(o + aft * HORN["root_fwd"])[0], (o + aft * root)[0]],
                      [(o + aft * HORN["root_fwd"])[1], (o + aft * root)[1]])
    top = float(np.max(lo)) - o[2] + HORN["embed"]
    t = np.linspace(0, 2 * np.pi, 33)[:-1]
    prof = [(HORN["root_fwd"], top), (root, top)]
    prof += [(hole_aft + HORN["tip_r"] * np.cos(q), -hole_down + HORN["tip_r"] * np.sin(q)) for q in t]
    return _hull(prof)


def _plane_prism(bd, origin, a, aft, prof, width, grow=0.0):
    """A prism ``width`` along a from the plane through origin square to it,
    on an outline given as (aft, up)."""
    plane = bd.Plane(origin=tuple(origin), x_dir=tuple(aft), z_dir=tuple(a))
    sy = 1.0 if np.cross(a, aft)[2] > 0 else -1.0       # the plane's own y
    return _prism(bd, plane, [(u, sy * v) for u, v in prof], width, grow=grow)


def horn_notch(d, side, s_h, hole_aft, hole_down, throw, stub=0.0):
    """What the wing gives up to the horn: the tab's outline at each angle of
    the throw, with clearance.  Below the axis it sweeps up into the lower
    lip of the socket as the elevon drops."""
    bd = _bd()
    p, a, aft, *_ = hinge_frame(d, side)
    o = p + a * s_h
    prof = np.array(_horn_profile(d, o, aft, hole_aft, hole_down))
    # (wide enough for the root's flare as well)
    half = 0.5 * HORN["plate"] + HORN["chamfer"] + NOTCH_CLEAR
    # stub: the rod's end past the tab, signed along the hinge
    w0, w1 = -half + min(stub, 0.0), half + max(stub, 0.0)
    out = []
    n = int(np.ceil(throw / NOTCH_STEP))
    for deg in np.linspace(-throw, throw, 2 * n + 1):
        c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        q = np.c_[prof[:, 0] * c + prof[:, 1] * s_, -prof[:, 0] * s_ + prof[:, 1] * c]
        out.append(_plane_prism(bd, o + a * w0, a, aft, q, w1 - w0, grow=NOTCH_CLEAR))
    return out


# --- where things are -------------------------------------------------------------


def surface_z(d, x, y):
    """(lower, upper) surface heights, mm, at CAD points (x, y) in mm; zero
    thickness off the wing.  The section at |y|, at the chord fraction the
    point is aft of its leading edge (the incidence's few-tenths-of-a-mm
    chordwise shift is ignored)."""
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)),
                               np.atleast_1d(np.asarray(y, float)))
    lo, up = np.empty(x.shape), np.empty(x.shape)
    for i, (xi, yi) in enumerate(zip(x.ravel(), y.ravel())):
        ay = min(abs(yi) / 1e3, 0.5 * d["span"])
        chord, *_, le, _ = wing_mesh.section_geom(d, ay)
        u = float(np.clip((-xi / 1e3 - le) / chord, 0.0, 1.0))
        su, sl = wing_mesh.station(d, ay, np.array([u]), th, cb)
        lo.flat[i], up.flat[i] = sl[0, 2] * 1e3, su[0, 2] * 1e3
    return lo, up


def _belly_z(d):
    """Just below the lowest point of the centreline section, mm: where cuts
    that open to the belly start."""
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    lows = [wing_mesh.station(d, ay, np.linspace(0, 1, 200), th, cb)[1][:, 2].min()
            for ay in np.linspace(0.0, 0.5 * d["span"], 9)]
    return float(min(lows) * 1e3) - 1.0


def _hinge_cad(d):
    """Right hinge line, CAD mm: a point on it and its axis (outboard) -- the
    config's (the physics' hinge).  For an optimizer design that is the line
    through the middle of the section's depth at the elevon's two ends
    (sim.wing_mesh), which gives the pivots there the most room a straight
    axis can, and airfoil_model.hinge_cover holds it inside the wing between
    them; for the as-built wing it is the Onshape hinge mate."""
    p = _aero_to_cad_mm(d["hinge"]["pointR"], d["cgX"], d.get("cgZ", 0.0))
    a = _aero_to_cad_mm(d["hinge"]["axisR"], 0.0)
    return p, a / np.linalg.norm(a)


def layout(d):
    """The config's hardware layout in mm (the as-built one if it has none),
    with the servo's stroke heading filled in where the config leaves it to
    the hinge: square to the hinge line, aft, in plan."""
    from sim import components as comp
    lay = d.get("layout") or comp.as_built_layout()
    mm = lambda v: {k: (x * 1e3 if k in ("x", "y", "z", "xFwd", "xAft", "zFloor", "mountX")
                        and x is not None else x) for k, x in v.items()}
    L = {k: mm(v) for k, v in lay.items() if isinstance(v, dict)}
    for k in ("battery", "fc", "servo"):          # level unless the config says
        L[k].setdefault("pitchDeg", 0.0)
    # the horn's hole behind and below the hinge axis (as built: 1.2, 10 mm)
    L.setdefault("horn", {"x": 1.2, "y": 10.0})
    if L["servo"].get("yawDeg") is None:
        _, a = _hinge_cad(d)
        aft = np.cross([0.0, 0.0, 1.0], a)
        if aft[0] > 0:
            aft = -aft
        L["servo"]["yawDeg"] = float(np.degrees(np.arctan2(aft[1], aft[0])))
    L["source"] = lay.get("source", "")
    if d.get("layout") and not direct_drive(L):
        _seat_servo(d, L)
    if d:                                         # a wing, not the as-built reference
        _lift_cell(d, L)
    return L


def direct_drive(L):
    """Whether the layout's servos drive the elevons directly."""
    return bool(L["servo"].get("directDrive"))


def dd_servo_T(d, L):
    """4x4 taking the servo's own mesh (m) to the right-hand direct-drive
    servo (CAD mm): turned 180 deg about its output axis from its linkage
    pose, so the long side of the body is ahead of the hinge, its +y (the
    output) outboard along the hinge axis, the axis on the hinge line with
    the output face airfoil_model.DD_OUTPUT inboard of the elevon, and the
    body along its section's chord (the layout's pitchDeg)."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    p, a, aft, e0, _ = hinge_frame(d, 1)
    up = np.cross(aft, a)
    up = up / np.linalg.norm(up) * (1.0 if up[2] > 0 else -1.0)
    ph = np.radians(L["servo"]["pitchDeg"])
    ex = np.cos(ph) * -aft + np.sin(ph) * up
    R = np.column_stack([ex, a, np.cross(ex, a)])
    axis = np.array([comp.HORN_AXIS[0], 0.0, comp.HORN_AXIS[1]])
    t = np.eye(4)
    t[:3, :3] = R * 1e3
    t[:3, 3] = p + a * (e0 - am.DD_OUTPUT * 1e3) - R @ axis
    return t


def _dd_box(bd, T, x, y, z0, z1, down, depth, grow=0.0):
    """A prism in the servo's frame (T, mm): the outline x by y at the
    servo-frame height z0..z1 nearer ``down``'s side, carried ``depth``
    toward it from the far side."""
    o = _servo_point(T, (0.0, 0.0, 0.0))
    ex = _servo_point(T, (1.0, 0.0, 0.0)) - o
    ey = _servo_point(T, (0.0, 1.0, 0.0)) - o
    ez = _servo_point(T, (0.0, 0.0, 1.0)) - o
    z_far = z1 if np.dot(ez, down) < 0 else z0     # the face away from `down`
    origin = _servo_point(T, (0.0, 0.0, z_far))
    plane = bd.Plane(origin=tuple(origin), x_dir=tuple(ex), z_dir=tuple(down))
    yd = np.array(tuple(plane.y_dir))
    pts = [(u, v * float(np.dot(ey, yd))) for u, v in
           ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))]
    return _prism(bd, plane, pts, depth, grow=grow)


def dd_parts(d, L, T, side):
    """One side's direct-drive features (side=+1: y < 0): {"pocket": the
    servo's press fit, open to the belly; "cover": the panel's region below
    the servo (DD_COVER_XY), "recess": its room in the body, "holes": its
    screws' through it, "pilots": theirs in the body; "horn": the horn's
    pocket in the elevon, "horn_box" that as an oriented box}."""
    from sim import components as comp
    bd = _bd()
    sgn = 1.0 if side > 0 else -1.0
    Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo"]
    p, a, aft, e0, _ = hinge_frame(d, side)
    hd = comp.SERVO_HALF_DEPTH
    o = _servo_point(Ts, (0.0, 0.0, 0.0))
    ez = _servo_point(Ts, (0.0, 0.0, 1.0)) - o
    down = -ez if ez[2] > 0 else ez                  # the servo's own down
    reach = hd + 30.0                                 # top face to well below the belly
    pocket = []
    for name, ((x0, x1), (y0, y1)) in comp.SERVO_BOXES.items():
        if name == "slider":
            continue
        if name == "flange":
            y0, y1 = 0.5 * (y0 + y1) - 0.5 * FLANGE_SLOT, 0.5 * (y0 + y1) + 0.5 * FLANGE_SLOT
        pocket.append(_dd_box(bd, Ts, (x0 - PRESS, x1 + PRESS), (y0 - PRESS, y1 + PRESS),
                              -hd - PRESS, hd + PRESS, down, 2 * hd + 2 * PRESS + 30.0))
    # the panel: the belly below the servo's bottom face, over DD_COVER_XY, in
    # a recess COVER_CLEAR round it; its screws through it (counterbored from
    # the belly) into pilots in the body above
    zb = -hd if np.dot(ez, down) < 0 else hd          # its bottom face
    (cx0, cx1), (cy0, cy1) = DD_COVER_XY
    g = COVER_CLEAR
    cover = [_dd_box(bd, Ts, (cx0, cx1), (cy0, cy1), zb, zb, down, 40.0)]
    recess = _dd_box(bd, Ts, (cx0 - g, cx1 + g), (cy0 - g, cy1 + g), zb, zb, down, 40.0)
    if sgn < 0 and servo_deep(d, L):
        # its front edge trimmed clear of the VTX antenna's cover
        from sim import antenna_cad as ac
        cover = [cover[0] - ac._plan(bd, ac.cover_outline(d, L, 3 * ac.GAP), _belly_z(d) - 10.0, 30.0)]
    sz = 1.0 if np.dot(ez, down) > 0 else -1.0        # servo z toward the belly
    holes, pilots = [], []
    for sx, sy in ((DD_DEEP_SCREW,) + DD_COVER_SCREWS[1:] if servo_deep(d, L) else DD_COVER_SCREWS):
        at = lambda z0_, z1_, r: _between(bd, _servo_point(Ts, (sx, sy, zb + sz * z0_)),
                                          _servo_point(Ts, (sx, sy, zb + sz * z1_)), r)
        holes.append(at(30.0, -0.1, RADIAL_HOLE[0]))
        holes.append(at(30.0, COVER_CBORE_LEFT, RADIAL_CBORE[0]))
        pilots.append(at(0.1, -PILOT[1], PILOT[0]))
    # the horn's pocket in the elevon: its outline square to the output (hub,
    # disc and arm), turned with it, from past the elevon's inboard face (it
    # slides on along the axis) past the horn's outer face (HORN_PLATE, measured:
    # the mesh's outline, not its faces) and its screw's head
    Th = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo_horn"]
    hv = comp.read_stl(os.path.join(comp.DIR, "servo_horn.stl")).reshape(-1, 3) * 1e3
    xz = _horn_outline(hv)
    o = _servo_point(Th, (0.0, 0.0, 0.0))
    ex, ey = _servo_point(Th, (1.0, 0.0, 0.0)) - o, _servo_point(Th, (0.0, 1.0, 0.0)) - o
    y0, y1 = -1.0, comp.HORN_PLATE[1] + HORN_POCKET_FLOOR
    plane = bd.Plane(origin=tuple(_servo_point(Th, (0.0, y0, 0.0))), x_dir=tuple(ex), z_dir=tuple(ey))
    ez = _servo_point(Th, (0.0, 0.0, 1.0)) - o
    sz = float(np.dot(ez, np.array(tuple(plane.y_dir))))
    horn = _prism(bd, plane, [(u, sz * v) for u, v in xz], y1 - y0, grow=HORN_PRESS)
    # the screw's head, in its own recess on the axis, HORN_HEAD_RECESS past
    # the floor
    hx, hz = comp.HORN_AXIS
    horn = horn + _between(bd, _servo_point(Th, (hx, y1 - 0.05, hz)),
                           _servo_point(Th, (hx, y1 + HORN_HEAD_RECESS[1], hz)),
                           HORN_HEAD_RECESS[0])
    px, py, pz = (np.array(tuple(v)) for v in (plane.x_dir, plane.y_dir, plane.z_dir))
    uw = np.array([(u, sz * v) for u, v in xz])
    mid_uw = 0.5 * (uw.min(0) + uw.max(0))
    horn_box = _obb(np.array(tuple(plane.origin)) + px * mid_uw[0] + py * mid_uw[1] + pz * 0.5 * (y1 - y0),
                    (px, py, pz), (*(0.5 * (uw.max(0) - uw.min(0)) + HORN_PRESS), 0.5 * (y1 - y0)))
    horn_box["kind"] = "horn"           # sim.orca_project fills round it denser
    return {"pocket": pocket, "cover": cover, "recess": recess, "holes": holes, "pilots": pilots,
            "horn": horn, "horn_box": horn_box,
            "elevon_from": e0 - _dd_output_mm() + DD_FACE_GAP}


def _horn_outline(hv, n=48, disc_clear=HORN_DISC_CLEAR):
    """The servo horn's outline square to the output (servo x, z; mm) from
    its mesh hv: the disc round the axis and the round-ended arm down to its
    tip, waist and all.  Not their hull, whose tangents bridge the waist and
    leave the arm's flanks loose in the pocket, so the elevon slips on it.
    The disc ``disc_clear`` larger in radius, the arm as it is."""
    from sim import components as comp
    cx, cz = comp.HORN_AXIS
    arm = hv[hv[:, 2] < cz - comp.HORN_DISC_R]         # below the disc
    r = comp.HORN_DISC_R + disc_clear
    x0, x1 = float(arm[:, 0].min()), float(arm[:, 0].max())
    w = 0.5 * (x1 - x0)
    ax_ = 0.5 * (x0 + x1)
    tip = float(hv[:, 2].min()) + w                    # the arm's end's centre
    # where the arm's flanks meet the disc, then round the disc's top
    q0 = np.arctan2(-np.sqrt(r * r - (x1 - cx) ** 2), x1 - cx)
    q1 = np.arctan2(-np.sqrt(r * r - (x0 - cx) ** 2), x0 - cx) + 2 * np.pi
    pts = [(cx + r * np.cos(q), cz + r * np.sin(q)) for q in np.linspace(q0, q1, n)]
    pts += [(ax_ + w * np.cos(q), tip + w * np.sin(q)) for q in np.linspace(np.pi, 2 * np.pi, n // 2)]
    return np.array(pts)


def _dd_output_mm():
    import airfoil.airfoil_model as am
    return am.DD_OUTPUT * 1e3


def _pitch(pivot, deg):
    """4x4 (mm) turning nose-up by ``deg`` about the y axis through pivot:
    a box lying along its section's chord line, at that section's
    incidence."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    t = np.eye(4)
    t[:3, :3] = R
    t[:3, 3] = np.asarray(pivot, float) - R @ np.asarray(pivot, float)
    return t


def _pivots(L):
    """Bottom middles the battery, board and (right) servo pitch about."""
    b, fc, s = L["battery"], L["fc"], L["servo"]
    return {"battery": (0.5 * (b["xFwd"] + b["xAft"]), 0.0, b["zFloor"]),
            "fc": (fc["x"], 0.0, fc["zFloor"]),
            "servo": (s["x"], s["y"], s["zFloor"])}


def _pitched(bd, solid, pivot, deg):
    """A cutter turned like _pitch (build123d, mm)."""
    if abs(deg) < 1e-9:
        return solid
    p = tuple(float(v) for v in pivot)
    return bd.Pos(*p) * bd.Rot(0, -deg, 0) * bd.Pos(*(-v for v in p)) * solid


def _rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def placements(d, L):
    """4x4 transforms (mm) taking each part's own mesh to where this design
    puts it -- the as-built placement, moved to this layout's stations.  The
    servo and motor ones are the right-hand side's."""
    from sim import components as comp
    P = comp.load()
    ab = layout({})                                    # as-built, mm
    T = {}
    def moved(name, dx, dy, dz):
        t = P[name]["T"].copy()
        t[:3, 3] = t[:3, 3] * 1e3 + (dx, dy, dz)
        return t
    b, fc, m = L["battery"], L["fc"], L["motor"]
    dbx, dbz = b["xFwd"] - ab["battery"]["xFwd"], b["zFloor"] - ab["battery"]["zFloor"]
    T["battery"] = moved("battery", dbx, 0.0, dbz)
    dm = (m["mountX"] - ab["motor"]["mountX"], m["y"] - ab["motor"]["y"], m["z"] - ab["motor"]["z"])
    T["motor"] = moved("motor", *dm)
    T["motor_mount"] = moved("motor_mount", *dm)
    # the servo turns with the hinge: its body centre at the layout's station
    s = L["servo"]
    body = comp.SERVO_BOXES["body"]
    centre = np.array([0.5 * sum(body[0]), -10.9, 0.0])
    R = _rz(s["yawDeg"])
    t = np.eye(4)
    t[:3, :3] = R
    t[:3, 3] = np.array([s["x"], s["y"], s["zFloor"] + comp.SERVO_HALF_DEPTH]) - R @ centre
    # the mesh is in metres
    t[:3, :3] = t[:3, :3] * 1e3
    T["servo"] = t
    for k in T:
        if k != "servo":
            T[k][:3, :3] = T[k][:3, :3] * 1e3
    # the board, flipped and turned so the plug hangs down beside the cell, and
    # the plate turned with it: both about the board's centre
    lo_, hi_ = comp.bounds("fc", True)
    c0 = np.array([*(0.5 * (lo_[:2] + hi_[:2]) * 1e3), ab["fc"]["zFloor"] + comp.FC_BOARD_MID])
    p1 = np.array([fc["x"], 0.0, fc["zFloor"] + comp.FC_GROMMET_BELOW])
    # -90 about z puts the plug on the left, +90 on the right
    ps = float(fc.get("plugSide", 1))
    turn = np.array([[0.0, ps, 0.0], [-ps, 0.0, 0.0], [0.0, 0.0, 1.0]])
    flip = np.diag([1.0, -1.0, -1.0])
    for name, R_ in (("fc", turn @ flip), ("fc_plate", turn)):
        t = P[name]["T"].copy()
        t[:3, :3] = R_ @ t[:3, :3] * 1e3
        t[:3, 3] = R_ @ (t[:3, 3] * 1e3 - c0) + p1
        T[name] = t
    # each lies along its own section's chord line
    pv = _pivots(L)
    T["servo_level"] = T["servo"].copy()
    for k, item in (("battery", "battery"), ("fc", "fc"), ("fc_plate", "fc"),
                    ("servo", "servo")):
        T[k] = _pitch(pv[item], L[item]["pitchDeg"]) @ T[k]
    T["servo_horn"] = T["servo"]
    if direct_drive(L):
        T["servo"] = dd_servo_T(d, L)
        T["servo_level"] = T["servo"].copy()
        # the horn on the output, turned HORN_TURN about it (servo frame, m),
        # and HORN_SPLINE_DEG more the way that puts the elevon's trailing
        # edge down: where its spline lets it sit at the servo's centre pulse
        ax = np.array([comp.HORN_AXIS[0], 0.0, comp.HORN_AXIS[1]]) / 1e3
        tip = np.array([comp.HORN_AXIS[0], 0.0, comp.HORN_ARM_TIP]) / 1e3

        def turned(deg):
            c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            Ry = np.eye(4)
            Ry[:3, :3] = [[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]]
            Ry[:3, 3] = ax - Ry[:3, :3] @ ax
            return T["servo"] @ Ry
        down = 1.0 if (_servo_point(turned(HORN_TURN + 1.0), tip * 1e3)[2]
                       < _servo_point(turned(HORN_TURN - 1.0), tip * 1e3)[2]) else -1.0
        T["servo_horn"] = turned(HORN_TURN + down * HORN_SPLINE_DEG)
    return T


def _servo_point(T, local):
    """Servo-frame point (mm) -> CAD mm."""
    return T[:3, :3] @ (np.asarray(local, float) / 1e3) + T[:3, 3]


# --- cuts ---------------------------------------------------------------------------


def _between(bd, p0, p1, r):
    """A cylinder of radius r from p0 to p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = p1 - p0
    cyl = bd.Cylinder(r, float(np.linalg.norm(v)),
                      align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    return bd.Location(bd.Plane(origin=tuple(p0), z_dir=tuple(v))) * cyl


def _prism(bd, plane, pts, amount, grow=0.0):
    """A prism standing ``amount`` along ``plane``'s normal on the outline
    ``pts`` (the plane's own x, y), grown by ``grow`` all round.  Wound
    counter-clockwise first: a face's normal, and so the way it extrudes,
    follows its winding, and a mirrored outline winds the other way."""
    pts = np.asarray(pts, float)
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    face = bd.Polygon(*map(tuple, pts), align=None)
    if grow:
        face = bd.offset(face, amount=grow)
    return plane * bd.extrude(face, amount=amount)


def print_up(d, L):
    """The way up as each piece prints (sim.orca_project's PARTS), as a
    function of a plan point (x, y), mm, to a CAD direction: span-vertical,
    the centre piece left up and each panel (and tip) outboard up; with the
    nose split the nose forward up and the rest nose down."""
    if nose_split(d):
        x0 = nose_x(L)
        return lambda p: np.array([1.0, 0.0, 0.0]) * (1.0 if p[0] > x0 else -1.0)
    yj = joint_y(d, L)
    return lambda p: np.array([0.0, -1.0 if p[1] < -yj else 1.0, 0.0])


def _lip_sides(mouth, n3, up=None):
    """(the lip on the wall at -n3, the one at +n3), mm proud of the wall, for
    a slot whose mouth is ``mouth`` narrower than it: half each, unless one
    wall faces down more than 45 deg as the part prints (``up``, a CAD
    direction), where a lip would start in mid air: the other takes it all."""
    if up is None or mouth <= 0.0:
        return 0.5 * mouth, 0.5 * mouth
    f = float(np.dot(n3, up))                 # the -n3 wall faces +n3 into the slot
    s45 = np.sin(np.radians(45.0)) + 1e-6
    if f < -s45:
        return 0.0, mouth
    if f > s45:
        return mouth, 0.0
    return 0.5 * mouth, 0.5 * mouth


_SURF = None              # (config, wing solid) for _surfaces, set by build()


_RAYS = (None, None)      # _ray_hits' intersector and the solid it is of


def _ray_hits(solid, p, v):
    """Where the line through p along v meets ``solid``, (n, 3) mm.  One
    intersector is loaded per solid and kept: a channel asks for thousands of
    rays, and find_intersection_points starts from nothing at each."""
    global _RAYS
    try:
        from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
        from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
    except ModuleNotFoundError:                    # build123d's newer kernel bindings
        from nanocct.gp import gp_Dir, gp_Lin, gp_Pnt
        from nanocct.IntCurvesFace import IntCurvesFace_ShapeIntersector
    if _RAYS[0] is not solid:
        it = IntCurvesFace_ShapeIntersector()
        it.Load(solid.wrapped, 1e-6)
        _RAYS = (solid, it)
    it = _RAYS[1]
    it.Perform(gp_Lin(gp_Pnt(*map(float, p)), gp_Dir(*map(float, v))), -1e4, 1e4)
    q = [it.Pnt(i) for i in range(1, it.NbPnt() + 1)] if it.IsDone() else []
    return np.array([(a.X(), a.Y(), a.Z()) for a in q]).reshape(-1, 3)


def _surfaces(d, x, y):
    """(lower, upper) surface heights, mm, at CAD points (x, y): the wing
    solid's own, filleted where the lofts meet, when build() has made it for
    this config (surface_z's sections leave the fillets out: beside the pod
    the belly is up to 1.4 mm lower than they say, and a lip set from them
    hangs inside the slot); else surface_z's."""
    x, y = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)),
                               np.atleast_1d(np.asarray(y, float)))
    lo, up = surface_z(d, x, y)
    if _SURF is None or _SURF[0] is not d:
        return lo, up
    for i, (xi, yi) in enumerate(zip(x.ravel(), y.ravel())):
        zs = _ray_hits(_SURF[1], (xi, yi, -200.0), (0, 0, 1))[:, 2]
        if len(zs):
            lo.flat[i], up.flat[i] = min(zs), max(zs)
    return lo, up


def _slot_roof(lo, up, depth, hold=SLOT_HOLD, lip=SLOT_LIP):
    """A slot's roof over the lower surface ``lo`` under the upper one ``up``
    for a wire ``depth`` deep: SLOT_HOLD past the wire under SLOT_SKIN, and
    where the wing is too thin for that, at least SLOT_LIP past it (the wire
    behind the lips) under SLOT_SKIN_MIN."""
    top = np.minimum(lo + depth + hold, up - SLOT_SKIN)
    return np.maximum(top, np.minimum(lo + depth + lip, up - SLOT_SKIN_MIN))


def _wire(bd, d, pts, zb, width, depth, start_top, exits=False, boxes=None, mouth=0.0, up=None,
          hold=0.0, ramp_len=SLOT_RAMP, end_top=None, end_hold=0.0, lip_h=SLOT_LIP,
          deeper=SLOT_HOLD, one_sided=False, query_max_x=None, dips=()):
    """A lead channel along the plan polyline pts, inboard end first, ``width``
    wide and open to the belly, for a wire ``depth`` deep.  Its roof is
    _slot_roof's over the lower surface under each of its edges, so it
    follows the skin, along it and across it (a slot across a sloping belly
    leans with it, rather than going deep on the low side); over the first
    ``ramp_len`` it chamfers down from ``start_top``, the height it leaves
    the bay at, after ``hold`` at that height (0: it drops straight down).
    ``lip_h``, ``deeper``: the lips' height and how much deeper than the
    wire the slot is (SLOT_LIP, SLOT_HOLD unless the type has its own).
    ``end_top``: over its last ``end_hold`` its roof is at least that high
    (the wire's height where it leaves the servo), straight down from it.  Its mouth is ``mouth`` narrower,
    lips SLOT_LIP up from the lower surface at each edge (_lip_sides, with
    ``up``, print_up's function, for the way each leg prints).  ``exits``:
    the last leg runs out through the leading edge, where the surfaces meet.
    ``boxes``, a list, gets each leg as an oriented box, from the belly to
    its roof.  ``one_sided``: the mouth's narrowing all on one wall (the
    motor leads' channels).  ``query_max_x``: the last leg runs forward out
    through a face at about that x, and its skin is taken from just short of
    it beyond there.  ``dips``: where the wire lies deeper by that much
    (_dip: a servo ribbon's folds, servo_folds)."""
    pts = [np.asarray(q, float) for q in pts]
    pts = [q for k, q in enumerate(pts) if k == 0 or np.linalg.norm(q - pts[k - 1]) > 0.1]
    out, gone = [], 0.0
    total = sum(float(np.linalg.norm(q - p)) for p, q in zip(pts[:-1], pts[1:]))
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        run = float(np.linalg.norm(b - a))
        u3 = np.array([*((b - a) / run), 0.0])
        n3 = np.array([-u3[1], u3[0], 0.0])
        ss = np.linspace(-0.5 * width, run + 0.5 * width,
                         max(2, int(np.ceil((run + width) / SLOT_STEP)) + 1))
        xy = a + np.outer(ss, u3[:2])
        ramp = np.clip((gone + ss - hold) / max(ramp_len, 1e-6), 0.0, 1.0)
        # each edge's roof and lip over the skin at that edge, their heights
        # square to the skin where it slopes, across the slot or along it
        # (measured upright they would leave the slot thinner than the wire)
        qs = [xy + f * 0.5 * width * n3[:2] for f in (-1.0, 1.0)]
        if query_max_x is not None and k == len(pts) - 2:
            # (the last leg, past the face it runs out through: the skin just
            # short of that face)
            for q_ in qs:
                q_[:, 0] = np.minimum(q_[:, 0], query_max_x)
        edges = [_surfaces(d, *q_.T) for q_ in qs]
        # the skin's slope across the slot and along it
        mid = 0.5 * (edges[0][0] + edges[1][0])
        along = np.gradient(mid, ss) if len(ss) > 2 else np.zeros_like(mid)
        k_ = np.sqrt(1.0 + ((edges[1][0] - edges[0][0]) / width) ** 2 + along ** 2)
        tops = []
        dep = depth + _dip(xy, dips)
        for lo, upper in edges:
            if exits and k == len(pts) - 2:
                top = lo + (dep + deeper) * k_
            else:
                top = _slot_roof(lo, upper, dep * k_, deeper * k_, lip_h * k_)
            top = np.maximum(top, top * ramp + start_top * (1.0 - ramp))
            if end_top is not None:
                top = np.where(total - (gone + ss) <= end_hold, np.maximum(top, end_top), top)
            tops.append(top)
        # a lip's top at either of its faces, over the skin there (between the
        # edges', the skin taken as straight across the slot)
        lo_at = lambda f: edges[0][0] + (edges[1][0] - edges[0][0]) * f / width
        top_at = lambda f: tops[0] + (tops[1] - tops[0]) * f / width
        lip_at = lambda f: np.minimum(lo_at(f) + lip_h * k_, top_at(f) - 0.1)
        origin = np.array([*a, 0.0]) - n3 * 0.5 * width
        # the plane's y is -z here (n x u)
        plane = bd.Plane(origin=tuple(origin), x_dir=tuple(u3), z_dir=tuple(n3))
        sy = 1.0 if np.cross(n3, u3)[2] > 0 else -1.0

        def prof(roof):
            return ([(float(ss[0]), zb), (float(ss[-1]), zb)]
                    + [(float(q), float(z)) for q, z in zip(ss[::-1], roof[::-1])])

        def section(pl, roof):
            return bd.Wire.make_polygon([tuple(pl.from_local_coords((q, sy * z, 0.0)))
                                         for q, z in prof(roof)], close=True)

        def ruled(f0, roof0, f1, roof1):
            return bd.Solid.make_loft([section(plane.offset(f0), roof0),
                                       section(plane.offset(f1), roof1)], ruled=True)

        # ruled between the two edges' sections
        cut = ruled(0.0, tops[0], width, tops[1])
        # the narrowing split evenly: on a wall that faces down as the piece
        # prints the lip only bridges, as the slot's own roof does.  Or
        # (one_sided) all on one wall: the lower as the leg prints, if it
        # runs level enough to have one (_lip_sides), else the -n3 wall
        n_lo = n_hi = 0.5 * mouth
        if one_sided and mouth > 0.0:
            n_lo, n_hi = (_lip_sides(mouth, n3, up(tuple(a + u3[:2] * 0.5 * run)))
                          if up is not None else (mouth, 0.0))
            if n_lo == n_hi:
                n_lo, n_hi = mouth, 0.0
        for f0, f1 in ((0.0, n_lo), (width - n_hi, width)):
            if f1 > f0:
                cut = cut - ruled(f0, lip_at(f0), f1, lip_at(f1))
        out.append(cut)
        if boxes is not None:
            z0 = float(min(np.min(edges[0][0]), np.min(edges[1][0])))
            z1 = float(max(np.max(tops[0]), np.max(tops[1])))
            mid = a + u3[:2] * 0.5 * run
            boxes.append(_obb((*mid, 0.5 * (z0 + z1)), (u3, n3, (0.0, 0.0, 1.0)),
                              (0.5 * (run + width), 0.5 * width, 0.5 * (z1 - z0))))
        gone += run
    return out


SKIN_STEP = 0.8           # mm along a skin channel between its sections
SKIN_OUT = 1.5            # mm a skin channel's cut reaches outside the skin


def _resample(xy, step):
    """A plan polyline resampled every ``step`` (its corners kept)."""
    xy = np.asarray(xy, float)
    out = [xy[0]]
    for a, b in zip(xy[:-1], xy[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * f for f in np.linspace(0.0, 1.0, n + 1)[1:]]
    return np.array(out)


def _skin_frames(d, xy, step=SKIN_STEP, max_x=None, near=None):
    """Points on the lower skin along the plan polyline ``xy`` (resampled
    every ``step``), and at each a frame square to the skin: (P (N, 3), t
    the way along it, n into the part, a = n x t across it).  ``max_x``: the
    skin is taken no further forward than that (where the channel runs out
    through a face), within ``near`` = (y, half width) of that face only, if
    given (a route may pass forward of a nacelle's front elsewhere)."""
    q = _resample(xy, step)
    qq = q.copy()
    face = np.ones(len(q), bool) if near is None else np.abs(q[:, 1] - near[0]) <= near[1]
    if max_x is not None:
        qq[:, 0] = np.where(face, np.minimum(qq[:, 0], max_x), qq[:, 0])
    h = 0.4
    lo = _surfaces(d, qq[:, 0], qq[:, 1])[0]
    lx = (_surfaces(d, qq[:, 0] + h, qq[:, 1])[0] - _surfaces(d, qq[:, 0] - h, qq[:, 1])[0]) / (2 * h)
    ly = (_surfaces(d, qq[:, 0], qq[:, 1] + h)[0] - _surfaces(d, qq[:, 0], qq[:, 1] - h)[0]) / (2 * h)
    if max_x is not None:
        # past the face: the frame of the last section short of it, carried
        # straight on (a frame turning through the face fails the booleans)
        past = (q[:, 0] > max_x - 0.5) & face
        if past.any() and (~past).any():
            j = np.nonzero(~past)[0][-1]
            lo[past], lx[past], ly[past] = lo[j], lx[j], ly[j]
    P = np.c_[q, lo]
    n = -np.c_[lx, ly, -np.ones(len(q))]                    # into the part (up through the belly)
    n /= np.linalg.norm(n, axis=1)[:, None]
    tp = np.gradient(q, axis=0)
    t = np.c_[tp, lx * tp[:, 0] + ly * tp[:, 1]]
    t -= np.einsum("ij,ij->i", t, n)[:, None] * n
    t /= np.linalg.norm(t, axis=1)[:, None]
    a = np.cross(n, t)
    return P, t, n, a


def _through(d, P, n):
    """How far the part goes from each skin point P along n (into it), mm:
    to the next surface the ray meets (build()'s solid, else the sections'
    vertical depth)."""
    out = np.empty(len(P))
    if _SURF is None or _SURF[0] is not d:
        lo, up = surface_z(d, P[:, 0], P[:, 1])
        return (up - lo) / np.maximum(np.abs(n[:, 2]), 0.2)
    for i, (p, v) in enumerate(zip(P, n)):
        ds = sorted((_ray_hits(_SURF[1], p - 0.3 * v, v) - p) @ v)
        ds = [x for x in ds if x > 0.3]
        out[i] = ds[0] if ds else 50.0
    return out


def _skin_channel(bd, d, xy, width, depth, mouth, lip_h, up=None, max_x=None, boxes=None,
                  skip=0.0, dips=(), split=False, near=None):
    """A channel cut square to the lower skin along the plan polyline xy
    (pod_abs_v4's motor leads): its cross-section, in the plane square to
    the way it runs, ``width`` across, ``depth`` into the part from the
    skin (less where the part is thinner, SLOT_SKIN_MIN left), open to the
    skin through a mouth ``mouth`` narrower, the narrowing a lip ``lip_h``
    tall on one wall: the one lower as the piece prints (``up``, print_up's
    function), by the channel's length the way it lies, so it stands on the
    layers under it where it runs level.  One ruled loft through sections
    SKIN_STEP apart, so there are no overlapping legs whose slivers fail the
    booleans.  ``skip``: it starts that far along xy.  ``dips``: where it
    goes that much deeper (motor_dips).  ``split``: the narrowing shared
    between the walls as _lip_sides shares it for the channel as it prints
    (the servo's flat lead, held by both its edges), not all on one.
    ``boxes`` gets it as oriented boxes ~8 mm long.  Returns the solid."""
    P, t, n, a = _skin_frames(d, xy, max_x=max_x, near=near)
    s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    keep = s_ >= skip - 1e-9
    P, t, n, a, s_ = P[keep], t[keep], n[keep], a[keep], s_[keep]
    room = _through(d, P, n) - SLOT_SKIN_MIN
    D = np.clip(room, lip_h + 0.2, depth + _dip(P, dips))
    side = 1.0
    if up is not None:
        lean = sum(float(np.dot(a_, up(tuple(p_[:2])))) for a_, p_ in zip(a, P))
        side = -1.0 if lean > 0 else 1.0          # the lip on the wall lower as it prints
    w, m, O = 0.5 * width, mouth, SKIN_OUT
    n_lo, n_hi = 0.0, m
    if split and up is not None:
        # one choice for the whole channel (the sections' outlines must match
        # for the loft): by its mean across direction, the way it prints
        a_mean = np.mean(a, axis=0) * side
        n_lo, n_hi = _lip_sides(m, a_mean / np.linalg.norm(a_mean), up(tuple(np.mean(P[:, :2], axis=0))))
    elif split:
        n_lo = n_hi = 0.5 * m
    wires = []
    for P_, n_, a_, D_ in zip(P, n, a, D):
        if n_lo > 0.0 and n_hi > 0.0:
            prof = [(-w + n_lo, -O), (w - n_hi, -O), (w - n_hi, lip_h), (w, lip_h), (w, D_), (-w, D_),
                    (-w, lip_h), (-w + n_lo, lip_h)]
        elif n_lo > 0.0:
            prof = [(-w + n_lo, -O), (w, -O), (w, D_), (-w, D_), (-w, lip_h), (-w + n_lo, lip_h)]
        else:
            prof = [(-w, -O), (w - n_hi, -O), (w - n_hi, lip_h), (w, lip_h), (w, D_), (-w, D_)]
        pts = [P_ + side * u * a_ + v * n_ for u, v in prof]
        wires.append(bd.Wire.make_polygon([tuple(map(float, q)) for q in pts], close=True))
    cut = bd.Solid.make_loft(wires, ruled=True)
    if boxes is not None:
        for i0 in range(0, len(P) - 1, 10):
            i1 = min(i0 + 10, len(P) - 1)
            mid = 0.5 * (P[i0] + P[i1]) + n[i0] * 0.5 * (depth - O)
            tt = P[i1] - P[i0]
            tt /= max(np.linalg.norm(tt), 1e-9)
            nn = n[i0] - np.dot(n[i0], tt) * tt
            nn /= np.linalg.norm(nn)
            boxes.append(_obb(mid, (tt, np.cross(nn, tt), nn),
                              (0.5 * np.linalg.norm(P[i1] - P[i0]) + w, w, 0.5 * (depth + O))))
    return cut


def with_nacelles(d, L, wing, r=None):
    """The wing with both motor nacelles fused on, and the crease where each
    meets the wing's surfaces filleted to ``r`` (default NACELLE_FILLET),
    before anything is cut from it (the motor leads' slot among them)."""
    bd = _bd()
    r = NACELLE_FILLET if r is None else r
    m = L["motor"]
    front = nacelle_front(L)
    le = -surface_le(d, abs(m["y"]))
    body = wing
    for sgn in (1.0, -1.0):
        body = body + _nacelle(bd, d, front, le, sgn * m["y"], m["z"])
    if r <= 0:
        return body
    # the junction: what the fuse made round each nacelle, short of its front
    # (a circle at one x) and its loft's seam (a line at one y), as the wing's
    # own section edges are
    reach = nacelle_max_radius() + 1.0

    def junction(e):
        b = e.bounding_box()
        return (b.max.X - b.min.X > 0.01 and b.max.Y - b.min.Y > 0.01
                and le - FAIRING - 1.0 < b.min.X and b.max.X < front - 0.01
                and abs(abs(0.5 * (b.min.Y + b.max.Y)) - abs(m["y"])) < reach)

    edges = [e for e in body.edges() if junction(e)]
    # a boom sloping off the leading edge (motor_dz) meets the skin at a
    # sharper angle on one side, where the full radius may not fit: the
    # largest of a few steps down that does
    for rr in (r, 0.75 * r, 0.5 * r, 0.3 * r):
        try:
            out = body.fillet(rr, edges)
        except ValueError:
            continue
        if rr < r:
            print(f"nacelle fillet {rr:.1f} mm (the {r:.1f} mm one did not fit)")
        return out
    print("nacelle fillet: none fit, left sharp")
    return body


def nacelle_face(L, sgn):
    """(y, half width) of one nacelle's front face (sgn = 1: y < 0), for
    _skin_frames' ``near``."""
    return (-sgn * abs(L["motor"]["y"]), nacelle_max_radius() + 1.0)


def nacelle_front(L):
    """x of the nacelle's front, mm, where the mount's sleeve seats: its
    socket's depth behind the flange, the spigot standing ahead of it."""
    sp = spigot()
    return L["motor"]["mountX"] - sp["flange"] - sp["depth"]


def nacelle_radius(x, x_front, x_le):
    """The nacelle's radius at x: the mount's cup's (the bell's diameter) at
    its front, the mount sleeve's seat, falling smoothly all the way back,
    past the leading edge, to nothing FAIRING behind it."""
    t = np.clip((x_front - np.asarray(x, float)) / max(x_front - (x_le - FAIRING), 1e-9), 0.0, 1.0)
    return nacelle_max_radius() * (1.0 - t ** 2) ** 1.5


def nacelle_max_radius():
    """The nacelle's radius at its front: the mount's cup's, or BOOM_D's."""
    import airfoil.airfoil_model as am
    return max(0.5 * BOOM_D, 0.5 * am.MOTOR_BELL_DIAMETER * 1e3)


def _nacelle(bd, d, x_front, x_le, y, z):
    """A motor nacelle: from its front (the mount sleeve's seat), the mount's
    diameter, narrowing smoothly (nacelle_radius) past the leading edge into
    the wing to nothing FAIRING behind it -- instead of a cylinder stopping
    dead in the wing's surface.  Its axis stays on the motor's just behind
    its front, then tapers toward the section's
    vertical centre (the leading edge point ahead of the wing, the mid depth
    behind it), so a motor carried above or below the leading edge
    (airfoil_model's motor_dz) is met by a boom sloping into the section's
    middle, not one running straight back into a surface."""
    x_hold = x_front - (SOCKET_DEPTH_CLEAR + 1.0)
    x_end = x_le - FAIRING
    lo, up = surface_z(d, [x_le - 0.05], [y])
    z_le_mid = 0.5 * (lo[0] + up[0])
    xs = np.unique(np.r_[np.linspace(x_front, x_end, 14), min(x_hold, x_front)])[::-1]
    wires = []
    for x in xs:
        if x < x_le:
            lo, up = surface_z(d, [x], [y])
            z_mid = 0.5 * (lo[0] + up[0])
        else:
            z_mid = z_le_mid
        t = np.clip((x_hold - x) / max(x_hold - x_end, 1e-9), 0.0, 1.0)
        zc = z + (z_mid - z) * t * t * (3.0 - 2.0 * t)     # smoothstep: no kink at either end
        rr = max(float(nacelle_radius(x, x_front, x_le)), 0.4)
        wires.append(bd.Wire(bd.Edge.make_circle(rr, bd.Plane(origin=(x, y, zc), z_dir=(-1, 0, 0)))))
    return bd.Solid.make_loft(wires)


def linkage(d, L, T, side):
    """One side's rod, as it is bent: it passes through each horn's hole with
    a Z-bend, so its run lies beside the horns, not in their plane.  The run
    goes along the stroke on the outboard side of both, so it stays square
    to the hinge and does not swing sideways.  Returns (the run's servo end,
    the station along the hinge where the run meets it, the stroke direction,
    the elevon tab's station, the servo horn's hole).  Each end's hole is
    offset from the run by the plate's half thickness, ROD_FACE_CLEAR and the
    rod's radius."""
    from sim import components as comp
    sgn = 1.0 if side > 0 else -1.0
    mirror = np.diag([1.0, sgn, 1.0, 1.0])
    Ts = mirror @ T["servo"]
    plate = comp.HORN_PLATE
    hole = _servo_point(Ts, (comp.HORN_AXIS[0], 0.5 * sum(plate), comp.HORN_HOLES[1]))
    # the output face's normal, in plan
    out = _servo_point(Ts, (0.0, 1.0, 0.0)) - _servo_point(Ts, (0.0, 0.0, 0.0))
    out[2] = 0.0
    out /= np.linalg.norm(out)
    start = hole + out * (0.5 * (plate[1] - plate[0]) + ROD_FACE_CLEAR + ROD_R)
    stroke = _servo_point(Ts, (1.0, 0.0, 0.0)) - _servo_point(Ts, (0.0, 0.0, 0.0))
    stroke[2] = 0.0
    stroke /= np.linalg.norm(stroke)
    p, a, *_ = hinge_frame(d, side)
    A = np.array([[stroke[0], -a[0]], [stroke[1], -a[1]]])
    t, _ = np.linalg.solve(A, (p - start)[:2])
    # where the run crosses the hinge in plan, measured along the hinge in 3D:
    # the run is below the hinge, and a hinge that tilts (the incidence
    # changing along the elevon) puts the run's station along it a little
    # off the plan crossing's -- the tab's clearance is along the hinge
    s_h = float(np.dot(start + stroke * t - p, a))
    # the tab is on the run's servo side, so the Z-bends match
    toward = -1.0 if float(np.dot(out, a)) > 0 else 1.0
    s_tab = float(s_h) + toward * (0.5 * HORN["plate"] + ROD_FACE_CLEAR + ROD_R)
    return start, float(s_h), stroke, s_tab, hole


def _pitched_box(center, half, pivot, deg):
    """An axis-aligned box (centre, half sizes) turned like _pitch, as an
    oriented box."""
    P = _pitch(pivot, deg)
    return _obb(P[:3, :3] @ np.asarray(center, float) + P[:3, 3], P[:3, :3].T, half)


def fc_pocket_outline(L, T):
    """The FC pocket in plan, in the board's own (unpitched) frame: the
    outline of the board and of the lid below its flat (the arms end in
    wider tips than the square through their corners, and the lid's stand
    past its flat), counter-clockwise; the lid's bottom and top; and the
    lid's own outline."""
    from sim import components as comp
    fc = L["fc"]
    pv = _pivots(L)
    prof = comp.profiles()
    unpitch = np.linalg.inv(_pitch(pv["fc"], fc["pitchDeg"]))
    tp = unpitch @ T["fc_plate"]
    lid_top = prof["lid"]["top_z"] + tp[2, 3]
    lid_bottom = lid_top - prof["lid"]["thickness"]
    verts = lambda name, t: comp.transform(
        comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), t).reshape(-1, 3)
    board, plate = verts("fc", unpitch @ T["fc"]), verts("fc_plate", tp)
    hull = lambda v: v[ConvexHull(v[:, :2]).vertices, :2]
    return hull(np.vstack([board, plate[plate[:, 2] < lid_bottom]])), lid_bottom, lid_top, hull(plate)


def cover_thickness(b, x):
    """The bay cover's plate at x (mm): COVER_AFT's over the aft end of the
    bay (layout battery ``b``), COVER_T elsewhere."""
    x0 = b["xAft"] - BAY_AFT + COVER_AFT[1]
    return np.where(np.asarray(x, float) < x0, COVER_AFT[0], COVER_T)


def _lift_cell(d, L):
    """Turn the cell nose-down about its forward bottom edge until the bay
    cover has its full thickness under it (COVER_T, COVER_AFT at the aft
    end), and CLEAR over that, everywhere along it:
    as laid out its aft end can all but touch the skin.  The CAD's alone: a
    degree's turn moves the cell's centre of mass a fraction of a mm."""
    import airfoil.airfoil_model as am
    b = L["battery"]
    xm = 0.5 * (b["xFwd"] + b["xAft"])
    s0 = np.sin(np.radians(b["pitchDeg"]))
    z_front = b["zFloor"] + s0 * (b["xFwd"] - xm)
    bw = 0.5 * am.BATTERY_WIDTH * 1e3
    xy = np.array([(x, y) for x in np.linspace(b["xAft"], b["xFwd"] - 5.0, 13) for y in (-bw, 0.0, bw)])
    lo, _ = surface_z(d, xy[:, 0], xy[:, 1])
    t = cover_thickness(b, xy[:, 0])
    s = min(s0, float(np.min((z_front - (lo + t + CLEAR)) / (b["xFwd"] - xy[:, 0]))))
    # ...unless that tilts its aft end up through the roof (the cell rests
    # where the belly is high near its front, and the turn to clear it there
    # is steep): then lift it level instead, at the layout's own pitch
    _, up = surface_z(d, xy[:, 0], xy[:, 1])
    top = lambda zf, s_: zf + s_ * (xy[:, 0] - b["xFwd"]) + am.BATTERY_THICKNESS * 1e3
    roof = lambda zf, s_: float(np.min(up - top(zf, s_) - CLEAR))
    lift = max(0.0, float(np.max(lo + t + CLEAR - (z_front + s0 * (xy[:, 0] - b["xFwd"])))))
    if roof(z_front, s) < 0.0 and roof(z_front + lift, s0) > roof(z_front, s):
        s, z_front = s0, z_front + lift
    b["pitchDeg"] = float(np.degrees(np.arcsin(s)))
    b["zFloor"] = z_front - s * (b["xFwd"] - xm)


def _xz_prism(bd, poly, half):
    """A shapely polygon (or several) in the XZ plane, across y = -half..half."""
    out = None
    for p in getattr(poly, "geoms", [poly]):
        s = _prism(bd, bd.Plane.XZ.offset(-half), np.asarray(p.exterior.coords)[:-1], 2 * half)
        out = s if out is None else out + s
    return out


def _cell_aft_face(L):
    """The cell's aft face at y = 0, CAD mm (x, z): its bottom and top."""
    import airfoil.airfoil_model as am
    b = L["battery"]
    P = _pitch(_pivots(L)["battery"], b["pitchDeg"])
    return [(P @ [b["xAft"], 0.0, z, 1.0])[[0, 2]] for z in (b["zFloor"], b["zFloor"] + am.BATTERY_THICKNESS * 1e3)]


def latch_profile(d, L):
    """The bay cover's latch in its section (x, z, mm; shapely), drawn along
    the skin's tangent at the block's heel (aft, s; up off the skin, h), the
    way the cover's aft end slides: {"block": the block, the tab off its top
    into the wall and the plate's aft thickness carried back under it, its
    corners rounded (LATCH_ROUND); "cavity": its room in the body, the block
    swept LATCH_TRAVEL forward and LATCH_GAP round, with the nail's chamfer
    on the wall's corner behind it; "heel": the block's aft face at the
    skin}.  The heel goes as far forward as leaves the cell CLEAR from the
    block at the end of its travel."""
    from shapely import affinity
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    Pb, Pt = _cell_aft_face(L)
    lo = lambda x: float(surface_z(d, x, 0.0)[0][0])
    zb, th, reach = TAB
    rroot, rtab, rout = LATCH_ROUND
    g = LATCH_GAP
    block = box(-BLOCK_T, -2.0, 0.0, zb + th)
    tab = box(-BLOCK_T, zb, reach + g, zb + th)
    sharp = unary_union([block, tab])
    floor = box(-BLOCK_T - 4.0, -2.0, 0.0, COVER_AFT[0])                # the plate under it
    nail = Polygon([(g, -3.0), (g + NAIL, -3.0), (g + NAIL, 0.0), (g, NAIL)])
    cell = Polygon([Pb, Pt, Pt + (60.0, 0.0), Pb + (60.0, 0.0)])

    def frame(xh):
        sl = (lo(xh - 0.5) - lo(xh + 0.5))                             # rise per mm aft
        t = np.array([-1.0, sl]) / np.hypot(1.0, sl)                   # aft along the skin
        n = np.array([-t[1], -t[0]])                                    # up off it
        n = n if n[1] > 0 else -n
        return t, n, lambda geom: affinity.affine_transform(geom, [t[0], n[0], t[1], n[1], xh, lo(xh)])
    xh = float(Pb[0]) - BLOCK_T
    while True:
        t, n, put = frame(xh)
        fwd = affinity.translate(put(sharp), *(-t * LATCH_TRAVEL))
        if not fwd.intersects(cell.buffer(CLEAR)):
            break
        xh -= 0.05
    close = lambda geom, r: geom.buffer(r, 16).buffer(-r, 16)
    shape = close(unary_union([close(unary_union([block, floor]), rroot), tab]), rtab)
    shape = shape.buffer(-rout, 16).buffer(rout, 16)
    swept = unary_union([affinity.translate(shape, -k, 0.0) for k in np.linspace(0.0, LATCH_TRAVEL, 7)])
    return {"block": put(shape), "cavity": unary_union([put(swept.buffer(g, 16)), put(nail)]),
            "heel": (xh, lo(xh))}


def _clear_of_leads(d, L, T, seg, s0, s1):
    """The longest stretch of s0..s1, a front lip of the bay cover along the
    plan segment ``seg``, that no lead comes through the pocket's wall in."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    leads = [LineString(motor_lead_path(d, L, sg)).buffer(0.5 * motor_comb_width() + 0.5) for sg in (1.0, -1.0)]
    leads += [LineString(servo_deep_plan(d, L, sg, T)[:2]).buffer(0.5 * SERVO_DEEP[0] + 0.5, cap_style=2)
              for sg in (1.0, -1.0)]
    line = LineString(seg)
    free = line.difference(unary_union(leads))
    free = [g for g in getattr(free, "geoms", [free]) if not g.is_empty]
    if not free:
        return s0, s0
    g = max(free, key=lambda g_: g_.length)
    k = (s1 - s0) / line.length
    return tuple(s0 + k * line.project(q) for q in (g.interpolate(0.0), g.interpolate(g.length)))


def bay_cover_tools(d, L, T, boxes=None):
    """The bay cover's pieces, CAD mm: {"region": the opening it fills (the
    bay's box and the FC pocket's outline, COVER_GAP in), "adds": its front
    lips and its V, "cell": the cell grown CLEAR (cut from it), "body_cuts":
    the lips' grooves and the latch's cavity}.  ``boxes``, a list, gets the
    latch's cavity as an oriented box (it prints bridged across y)."""
    import airfoil.airfoil_model as am
    from shapely.geometry import Polygon
    bd = _bd()
    b, fc = L["battery"], L["fc"]
    pv = _pivots(L)
    deep = _belly_z(d) - 3.0
    bw = 0.5 * BAY_W
    top_b = b["zFloor"] + am.BATTERY_THICKNESS * 1e3 + CLEAR
    bay_fwd, bay_aft = b["xFwd"] + BAY_FWD, b["xAft"] - BAY_AFT
    g = COVER_GAP
    region = _pitched(bd, bd.Pos(0.5 * (bay_fwd + bay_aft), 0.0, deep) * bd.Box(
        bay_fwd - bay_aft - 2 * g, 2 * (bw - g), top_b - deep,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)), pv["battery"], b["pitchDeg"])
    outline, lid_bottom, _, _ = fc_pocket_outline(L, T)
    region = region + _pitched(bd, _prism(bd, bd.Plane.XY.offset(deep), outline, lid_bottom - deep,
                                          grow=CLEAR - g), pv["fc"], fc["pitchDeg"])
    # widened over the VTX and the room round it
    from sim import antenna_cad as ac
    for x0, x1, y0, y1 in (ac.bay_room(d, L) if ac.config(d) else ()):
        region = region + bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (deep + L["vtx"]["zFloor"])) * bd.Box(
            x1 - x0 - 2 * g, y1 - y0 - 2 * g, L["vtx"]["zFloor"] - deep)
    cell = _pitched(bd, bd.Pos(0.5 * (b["xFwd"] + b["xAft"]), 0.0, b["zFloor"] - CLEAR) * bd.Box(
        b["xFwd"] - b["xAft"] + 2 * CLEAR, 2 * bw, am.BATTERY_THICKNESS * 1e3 + 2 * CLEAR,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)), pv["battery"], b["pitchDeg"])
    adds, cuts = [], []
    # the lips: along each forward-facing edge of the pocket (its wall
    # CLEAR out from the outline), in the board's frame, pitched with it
    P = _pitch(pv["fc"], fc["pitchDeg"])
    wall = np.asarray(Polygon(outline).buffer(CLEAR, 16).exterior.coords)[:-1]
    wall = wall if Polygon(wall).exterior.is_ccw else wall[::-1]
    hw, rise, reach, ht = HOOK
    for p0, p1 in zip(wall, np.roll(wall, -1, axis=0)):
        e = p1 - p0
        le = float(np.linalg.norm(e))
        t = e / le
        nrm = np.array([t[1], -t[0]])                   # outward, ccw
        if nrm[0] < 0.3 or le < sum(HOOK_END) + 4.0:
            continue
        s0, s1 = (HOOK_END[1], le - HOOK_END[0]) if p1[0] > p0[0] else (HOOK_END[0], le - HOOK_END[1])
        if servo_deep(d, L):
            s0, s1 = _clear_of_leads(d, L, T, [(P @ [*(p0 + t * s_), 0.0, 1.0])[:2] for s_ in (s0, s1)], s0, s1)
            if s1 - s0 < 4.0:
                continue
        ss = np.linspace(s0, s1, 7)
        world = np.array([(P @ [*(p0 + t * s_ - nrm * (g + hw)), 0.0, 1.0])[:3] for s_ in ss])
        lo, _ = surface_z(d, world[:, 0], world[:, 1])
        unp = np.linalg.inv(P)
        zlo = max(float((unp @ [x, y, z, 1.0])[2]) for (x, y, _), z in zip(world, lo))
        top = zlo + COVER_T + rise
        mid = p0 + t * 0.5 * (s0 + s1)
        ang = float(np.degrees(np.arctan2(t[1], t[0])))
        def box(r0, r1, z0, z1, ext=0.0):
            c = mid + nrm * 0.5 * (r0 + r1)
            return bd.Location((float(c[0]), float(c[1]), 0.5 * (z0 + z1)), (0, 0, ang)) * bd.Box(
                s1 - s0 + 2 * ext, r1 - r0, z1 - z0)
        lip = box(-g - hw, -g, zlo - 2.0, top) + box(-g - hw, reach, top - ht, top)
        groove = box(-0.5, reach + GROOVE_CLEAR[1], top - ht - GROOVE_CLEAR[0], top + GROOVE_CLEAR[1], 0.3)
        adds.append(_pitched(bd, lip, pv["fc"], fc["pitchDeg"]))
        cuts.append(_pitched(bd, groove, pv["fc"], fc["pitchDeg"]))
    # the latch, across the middle of the bay's aft wall
    lp = latch_profile(d, L)
    adds.append(_xz_prism(bd, lp["block"], 0.5 * LATCH_W))
    cuts.append(_xz_prism(bd, lp["cavity"], 0.5 * LATCH_W + LATCH_GAP))
    if boxes is not None:
        x0, z0, x1, z1 = lp["cavity"].bounds
        z0 = max(z0, float(lp["heel"][1]) - 1.0)
        boxes.append(_obb((0.5 * (x0 + x1), 0.0, 0.5 * (z0 + z1)), np.eye(3),
                          (0.5 * (x1 - x0), 0.5 * LATCH_W + LATCH_GAP, 0.5 * (z1 - z0))))
    return {"region": region, "adds": adds, "cell": cell, "body_cuts": cuts}


def cell_ridges(L, T, bw, grow=0.0):
    """The bay's side ridges (CELL_RIDGE), in the cell's own (unpitched)
    frame: material left in the bay's cut, its walls at |y| = bw, from where
    the FC pocket's walls give way to the bay's own to its aft end; ``grow``
    proud of that (the cover's room round them)."""
    bd = _bd()
    b, fc = L["battery"], L["fc"]
    pv = _pivots(L)
    h, t = CELL_RIDGE
    P = np.linalg.inv(_pitch(pv["battery"], b["pitchDeg"])) @ _pitch(pv["fc"], fc["pitchDeg"])
    x0 = min((P @ [x, y, 0.0, 1.0])[0] for x, y in fc_pocket_outline(L, T)[0]) - CLEAR
    x1 = b["xAft"] - BAY_AFT - 0.5
    t += 2 * grow
    z0 = b["zFloor"] - 0.5 * t                          # its crest at the cell's underside
    zs = np.linspace(z0, z0 + t, 33)
    out = []
    for sg in (1.0, -1.0):
        yz = [(sg * (bw - (h + grow) * np.sin(np.pi * (z - z0) / t) ** 2), z) for z in zs]
        yz += [(sg * (bw + 0.5), zs[-1]), (sg * (bw + 0.5), zs[0])]
        out.append(_prism(bd, bd.Plane.YZ.offset(x1), yz, x0 - x1))
    return out


def bay_cover(d, L, T, wing):
    """The printed bay cover: the wing's lowest COVER_T over the opening
    (COVER_AFT's over its aft end), with its lips and its V, inside the wing
    (so flush with it, the foot too), clear of the cell."""
    bd = _bd()
    t = bay_cover_tools(d, L, T)
    bb = t["region"].bounding_box()
    w = wing & bd.Pos(0.5 * (bb.min.X + bb.max.X), 0.5 * (bb.min.Y + bb.max.Y), 0.0) * bd.Box(
        bb.max.X - bb.min.X + 20.0, bb.max.Y - bb.min.Y + 20.0, 200.0)
    part = (w & t["region"]) - bd.Pos(0, 0, COVER_T) * w
    b = L["battery"]
    x0 = b["xAft"] - BAY_AFT + COVER_AFT[1]
    ramp = COVER_RAMP
    aft = t["region"] & bd.Pos(x0 + ramp - 50.0, 0.0, 0.0) * bd.Box(100.0, 200.0, 200.0)
    lo = lambda x: float(surface_z(d, x, 0.0)[0][0])
    from shapely.geometry import Polygon
    # its forward end 0.2 mm into the plate's top, which the loft puts a
    # tenth under surface_z's
    over = Polygon([(x0, lo(x0) + COVER_AFT[0]), (x0 + ramp, lo(x0 + ramp) + COVER_T - 0.2),
                    (x0 + ramp, 60.0), (x0, 60.0)])
    part = part + ((w & aft) - bd.Pos(0, 0, COVER_AFT[0]) * w - _xz_prism(bd, over, 100.0))
    for a in t["adds"]:
        part = part + a
    part = (part & w) - t["cell"]
    pv = _pivots(L)
    for r in cell_ridges(L, T, 0.5 * BAY_W, grow=COVER_GAP):    # clear of the bay's ridges
        part = part - _pitched(bd, r, pv["battery"], L["battery"]["pitchDeg"])
    return part


def spigot():
    """The motor mount's profile (sim.components' "spigot": the keyed spigot,
    the flange, the motor's screws in it, mm), with MOTOR_MOUNT's screw
    pattern in place of the as-built motor's if a config set one, and
    ``head``, the pockets behind the flange for the screws' heads, and
    ``key``, the spigot's glue key: its core (the lobes, no arms) inset
    SPIGOT_KEY[0]."""
    from sim import components as comp
    sp = dict(comp.profiles()["spigot"], head=SCREW_HEAD, radial=RADIAL_HOLE[2])
    sp["flange"] -= MOUNT_FLANGE_TRIM
    if MOTOR_MOUNT is not None:
        r = 0.5e3 * MOTOR_MOUNT["circle"]
        a0 = MOTOR_MOUNT["angleDeg"]
        n = MOTOR_MOUNT["holes"]
        sp["screws"] = [(r * np.cos(np.radians(a0 + 360.0 * i / n)),
                         r * np.sin(np.radians(a0 + 360.0 * i / n))) for i in range(n)]
        sp["screw_r"] = 0.5e3 * MOTOR_MOUNT["screwDiameter"]
        sp["head"] = M2_HEAD
        # four lobes on the screws' bisectors, between the motor's screws
        r0, r1 = SPIGOT_4
        q = np.radians(np.arange(0.0, 360.0, 5.0))
        r = r0 + (r1 - r0) * np.abs(np.cos(2.0 * (q - np.radians(a0 + 45.0)))) ** 3
        sp["yz"] = [(sp["shaft"][0] + ri * np.cos(qi), sp["shaft"][1] + ri * np.sin(qi))
                    for ri, qi in zip(r, q)]
        sp["radial"] = tuple(a0 + 45.0 + 90.0 * i for i in range(4))
    from shapely.geometry import Polygon
    # turned on the shaft (MOTOR_CLOCK_DEG): the lobes, the motor's screws and
    # the radial screws together, so they keep their relation
    sh = np.asarray(sp["shaft"], float)
    sp["yz"] = [tuple(sh + q) for q in _clock(np.asarray(sp["yz"], float) - sh)]
    sp["screws"] = [tuple(q) for q in _clock(sp["screws"])]
    sp["radial"] = tuple(a + MOTOR_CLOCK_DEG for a in sp["radial"])
    key = Polygon(sp["yz"]).buffer(-SPIGOT_KEY[0])
    sp["key"] = [tuple(p) for p in np.array(key.simplify(1e-3).exterior.coords)[:-1]]
    sp["yz"] = _armed(sp["yz"], sp["shaft"], sp["radial"])
    return sp


def _clock(yz, deg=None):
    """Points (the right motor's y, z about its shaft, mm: +y inboard) turned
    ``deg`` (default MOTOR_CLOCK_DEG) about the shaft, outboard toward up --
    the radial screws' angle convention (RADIAL_HOLE)."""
    q = np.radians(MOTOR_CLOCK_DEG if deg is None else deg)
    yz = np.atleast_2d(np.asarray(yz, float))
    return np.c_[yz[:, 0] * np.cos(q) + yz[:, 1] * np.sin(q),
                 yz[:, 1] * np.cos(q) - yz[:, 0] * np.sin(q)]


def pad_outline(out_to=None, grow=0.0):
    """The leads' pads (PADS) as an outline in the right motor's y, z about
    its shaft, turned with it (MOTOR_CLOCK_DEG); ``out_to``: carried out
    radially, the way they face, to that radius (the leads' notch through
    the mount's cup), grown ``grow`` across."""
    (py0, py1), (pz0, pz1) = PADS
    if out_to is not None:
        py1 = max(py1, out_to)
    box = [(py0 - grow, pz0 - grow), (py1 + grow, pz0 - grow), (py1 + grow, pz1 + grow), (py0 - grow, pz1 + grow)]
    return [tuple(q) for q in _clock(box)]


def _armed(yz, shaft, radial):
    """The spigot's profile with an arm out along each radial screw's axis,
    as far as leaves RADIAL_GRIP of the mount's sleeve (the nacelle's
    radius at its front) between the counterbore's floor and the socket."""
    from shapely.geometry import LineString, Polygon
    reach = nacelle_max_radius() - RADIAL_CBORE[1] - RADIAL_GRIP - SPIGOT_CLEAR
    sh = np.asarray(shaft, float)
    prof = Polygon(yz)
    for ang in radial:
        # the right motor's profile, as the socket's: inboard is +y
        u = np.array([-np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        prof = prof.union(LineString([tuple(sh), tuple(sh + u * reach)])
                          .buffer(SPIGOT_ARM, cap_style="flat"))
    # without the doubled and in-line points the union leaves where an arm
    # runs into the profile's own flat (they make degenerate edges)
    return [tuple(p) for p in np.array(prof.simplify(1e-3).exterior.coords)[:-1]]


def base_outline(screws, r, n=24):
    """The motor's base plate in plan (motor y, z about the shaft, mm): the
    rounded triangle (or square, for four screws) round circles of radius r
    on its screws."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    hull = unary_union([Point(sy, sz).buffer(r, n) for sy, sz in screws]).convex_hull
    return [tuple(p) for p in np.array(hull.exterior.coords)[:-1]]


def cup_rim(m):
    """x of the mount cup's rim: CUP_GAP short of the bell's rear edge."""
    import airfoil.airfoil_model as am
    return m["mountX"] + am.MOTOR_BELL_REAR * 1e3 - CUP_GAP


def motor_mount(d, L, side):
    """The printed motor mount for one side (1: right, y < 0), placed: the
    flange a cup round the motor's back, and behind it a sleeve, the
    nacelle's diameter, with the keyed socket the nacelle's spigot goes
    into, seating on the nacelle's front, and the radial screws' holes
    through it on the spigot's pilots (body_cuts_and_adds)."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    bd = _bd()
    sp = spigot()
    m = L["motor"]
    sgn = 1.0 if side > 0 else -1.0
    y, z = sgn * m["y"], m["z"]
    boom_front = m["mountX"] - sp["flange"]
    back_x = nacelle_front(L)                          # the sleeve's back
    sh = sp["shaft"]
    yz = [(y + sgn * (yy - sh[0]), z + (zz - sh[1])) for yy, zz in sp["yz"]]
    face = m["mountX"]                                 # the base plate's back
    floor, rim = face + BASE_PLATE[1], cup_rim(m)
    r_cup = 0.5 * am.MOTOR_BELL_DIAMETER * 1e3
    r_sleeve = nacelle_max_radius()
    mount = (_between(bd, (boom_front, y, z), (rim, y, z), r_cup)
             + _between(bd, (back_x, y, z), (boom_front + 0.01, y, z), r_sleeve))
    # the socket, up to the flange's back
    mount = mount - _prism(bd, bd.Plane.YZ.offset(back_x - 0.01), yz, boom_front - back_x + 0.01,
                           grow=SPIGOT_CLEAR)
    # the cup round the stator, the base plate's pocket in its floor, and the
    # notch the leads leave by, through the wall from the pads
    mount = mount - _between(bd, (floor, y, z), (rim + 0.01, y, z), r_cup - CUP_WALL)
    tri = [(y + sgn * py, z + pz) for py, pz in base_outline(sp["screws"], BASE_PLATE[0] + BASE_CLEAR)]
    mount = mount - _prism(bd, bd.Plane.YZ.offset(face), tri, floor - face + 0.01)
    # out through the wall from the pads, the way they face
    notch = [(y + sgn * py, z + pz) for py, pz in pad_outline(out_to=r_cup + 1.0, grow=PAD_CLEAR)]
    mount = mount - _prism(bd, bd.Plane.YZ.offset(face), notch, rim + 0.01 - face)
    mount = mount - _between(bd, (boom_front - 0.01, y, z), (rim + 0.01, y, z), MOUNT_BORE)
    for dy, dz in sp["screws"]:
        c = (y + sgn * dy, z + dz)
        mount = mount - _between(bd, (boom_front - 0.01, *c), (rim + 0.01, *c),
                                 sp["screw_r"] + MOTOR_SCREW_GROW)
        # the head and the driver in through the sleeve to the flange's back:
        # the socket covers little of it (the spigot's pockets take the head)
        mount = mount - _between(bd, (back_x - 0.01, *c), (boom_front + 0.01, *c), sp["head"][0])
    # the radial screws through the sleeve, counterbored so their heads sit flush
    r_h, back, _ = RADIAL_HOLE
    rc, dc = RADIAL_CBORE
    for ang in sp["radial"]:
        # inboard is +y on the right, -y on the left
        u = np.array([0.0, -sgn * np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        c = np.array([boom_front - back, y, z])
        mount = mount - _between(bd, c + u * 1.0, c + u * (r_sleeve + 1.0), r_h)
        mount = mount - _between(bd, c + u * (r_sleeve - dc), c + u * (r_sleeve + 2.0), rc)
    return mount


def _spigot_yz(prof, y, z, sgn):
    """A spigot profile (the right motor's, about the as-built shaft) placed
    on the motor at (y, z), mirrored for the left (sgn = -1)."""
    sh = spigot()["shaft"]
    return [(y + sgn * (yy - sh[0]), z + (zz - sh[1])) for yy, zz in prof]


def motor_spigot(L, side):
    """The keyed spigot for one side (1: right, y < 0), placed: printed on
    its own and glued to the nacelle's front, a key on its back (the core
    profile, SPIGOT_KEY[0] in from it) into the recess there lining it up.
    It reaches SPIGOT_SHORT short of the mount's flange, with pockets
    in its end for the motor screws' heads, and pilots in its arms for the
    radial screws through the mount's sleeve."""
    bd = _bd()
    sp = spigot()
    m = L["motor"]
    sgn = 1.0 if side > 0 else -1.0
    y, z = sgn * m["y"], m["z"]
    boom_front = m["mountX"] - sp["flange"]
    x_front = nacelle_front(L)
    end = boom_front - SPIGOT_SHORT
    part = (_prism(bd, bd.Plane.YZ.offset(x_front), _spigot_yz(sp["yz"], y, z, sgn), end - x_front)
            + _prism(bd, bd.Plane.YZ.offset(x_front - SPIGOT_KEY[1]), _spigot_yz(sp["key"], y, z, sgn),
                     SPIGOT_KEY[1] + 0.01))
    for dy, dz in sp["screws"]:
        c = (boom_front + 0.01, y + sgn * dy, z + dz)
        part = part - _between(bd, c, (c[0] - sp["head"][1], c[1], c[2]), sp["head"][0])
    r_p, r_in = MOUNT_PILOT
    _, back, _ = RADIAL_HOLE
    sh = sp["shaft"]
    reach = max(np.hypot(yy - sh[0], zz - sh[1]) for yy, zz in sp["yz"]) + 1.0
    for ang in sp["radial"]:
        # inboard is +y on the right, -y on the left
        u = np.array([0.0, -sgn * np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        c = np.array([boom_front - back, y, z])
        part = part - _between(bd, c + u * r_in, c + u * reach, r_p)
    return part


def body_cuts_and_adds(d, L, T, boxes=None):
    """(cuts, adds) for the airframe before it is split, CAD mm.  ``boxes``, a
    list, gets the wire channels and the cover latch's cavity as oriented boxes."""
    boxes = [] if boxes is None else boxes
    import airfoil.airfoil_model as am
    from sim import components as comp
    bd = _bd()
    zb = _belly_z(d)
    prof = comp.profiles()
    cuts, adds = [], []
    b, fc, s, m = L["battery"], L["fc"], L["servo"], L["motor"]
    pv = _pivots(L)
    deep = zb - 3.0                                # below the belly, room for a pitch

    # battery bay, open to the belly
    bw = 0.5 * BAY_W
    top_b = b["zFloor"] + am.BATTERY_THICKNESS * 1e3 + CLEAR
    bay_fwd, bay_aft = b["xFwd"] + BAY_FWD, b["xAft"] - BAY_AFT
    bay = bd.Pos(0.5 * (bay_fwd + bay_aft), 0.0, deep) * bd.Box(
        bay_fwd - bay_aft, 2 * bw, top_b - deep,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    for r in cell_ridges(L, T, bw):                 # left standing in the cut
        bay = bay - r
    # the lead leaves the end nearer the board, up into a pocket over the
    # cell, and along the bay's side to the board's pocket (as built: aft);
    # a channel down each side, so the board can face either way
    lead_h = am.BATTERY_LEAD_HEIGHT * 1e3
    lead_l = am.BATTERY_LEAD_LENGTH * 1e3
    fwd = abs(fc["x"] - b["xFwd"]) < abs(fc["x"] - b["xAft"])
    x_end = b["xFwd"] if fwd else b["xAft"]
    x_in = x_end - lead_l if fwd else x_end + lead_l
    end_pocket = bd.Pos(0.5 * (x_end + x_in), 0.0, top_b) * bd.Box(
        lead_l + CLEAR, 2 * bw, lead_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    # ...and (BATTERY_SIDE_CHANNEL) on along the side to the board,
    # SLOT_HOLD deeper than the lead, its mouth over the cell
    # SLOT_MOUTH["battery"] narrower.  The servos' leads run along the side in
    # a slot of their own (SERVO_SLOT, its mouth and lips), from where they
    # join it (_servo_lead_join, as far aft as that fits) to the board
    x_servo = _servo_lead_join(d, L) - 0.5 * SERVO_SLOT[0]  # past it: the two overlap
    up_at = print_up(d, L)
    runs = (((min(x_in, fc["x"]), max(x_in, fc["x"]), LEAD_CHANNEL_W, lead_h + SLOT_HOLD,
              SLOT_MOUTH["battery"], SLOT_LIP),) if BATTERY_SIDE_CHANNEL else ()) + (
            (min(x_servo, fc["x"]), max(x_servo, fc["x"]), SERVO_SLOT[0], SERVO_SLOT[1] + SERVO_LIP,
             SLOT_MOUTH["servo"], SERVO_LIP),)
    ch_h = lead_h + SLOT_HOLD
    for sgn_ in () if servo_deep(d, L) else (1.0, -1.0):
        for x0, x1, cw, chh, mouth, lip_h in runs:
            yc = sgn_ * (bw - 0.5 * cw)
            ch = bd.Pos(0.5 * (x0 + x1), yc, top_b) * bd.Box(
                x1 - x0, cw, chh, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
            n_lo, n_hi = _lip_sides(mouth, np.array([0.0, 1.0, 0.0]), up_at((0.5 * (x0 + x1), yc)))
            for yw, n in ((yc - 0.5 * cw + 0.5 * n_lo, n_lo), (yc + 0.5 * cw - 0.5 * n_hi, n_hi)):
                if n > 0.0:
                    ch = ch - bd.Pos(0.5 * (x0 + x1), yw, top_b - 0.01) * bd.Box(
                        x1 - x0 + 0.02, n, lip_h + 0.01, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
            bay = bay + ch
            boxes.append(_pitched_box((0.5 * (x0 + x1), yc, top_b + 0.5 * chh),
                                      (0.5 * (x1 - x0), 0.5 * cw, 0.5 * chh),
                                      pv["battery"], b["pitchDeg"]))
        # where the servo's lead leaves its side channel: straight down the
        # bay's side wall to the belly, in a notch with the servo slot's
        # section (SERVO_SLOT across x, SERVO_LIP deeper into the wall), its
        # mouth on the bay narrowed by lips, so the cell's side clears it
        xj = _servo_lead_join(d, L)
        sw, sd = SERVO_SLOT[0], SERVO_SLOT[1] + SERVO_LIP
        z1 = top_b + sd
        yo = sgn_ * (bw + 0.5 * sd - 0.01)
        notch = bd.Pos(xj, yo, deep) * bd.Box(
            sw, sd + 0.02, z1 - deep, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        # ...through the cell's ridge on that wall, which would close its mouth
        rh = CELL_RIDGE[0] + 0.1
        notch = notch + bd.Pos(xj, sgn_ * (bw - 0.5 * rh), deep) * bd.Box(
            sw, rh + 0.02, z1 - deep, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        n_lo = n_hi = 0.5 * SLOT_MOUTH["servo"]
        for xw, n in ((xj - 0.5 * sw + 0.5 * n_lo, n_lo), (xj + 0.5 * sw - 0.5 * n_hi, n_hi)):
            if n > 0.0:
                notch = notch - bd.Pos(xw, sgn_ * (bw + 0.5 * SERVO_LIP - 0.02), deep - 0.01) * bd.Box(
                    n, SERVO_LIP + 0.02, z1 - deep + 0.02, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        # ...and the side channel's lip on that wall, over the notch, which
        # would be left hanging
        lip_in = SLOT_MOUTH["servo"] + 0.1
        notch = notch + bd.Pos(xj, sgn_ * (bw - 0.5 * lip_in), top_b - 0.01) * bd.Box(
            sw, lip_in + 0.02, z1 - top_b + 0.01, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        # ...and over the corner, where the ribbon is folded from along the
        # side channel to out across it and down the notch, lying double: one
        # ribbon deeper, from over the lips to the notch's back
        notch = notch + bd.Pos(xj, sgn_ * (bw + 0.5 * (sd - sw)), top_b + SERVO_LIP) * bd.Box(
            sw, sw + sd, sd + SERVO_SLOT[1] - SERVO_LIP, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        bay = bay + notch
    bay = bay + end_pocket
    boxes.append(_pitched_box((0.5 * (x_end + x_in), 0.0, top_b + 0.5 * lead_h),
                              (0.5 * (lead_l + CLEAR), bw, 0.5 * lead_h), pv["battery"], b["pitchDeg"]))
    cuts.append(_pitched(bd, bay, pv["battery"], b["pitchDeg"]))

    # FC pocket: the board's square at 45 degrees, open to the belly (the board
    # goes in from below) up to the lid it hangs from, the lid's recess over
    # it -- closed under the top skin everywhere
    # (the outlines are the parts' own: the arms end in wider tips than the
    # square through their corners, and the lid's stand past its flat)
    outline, lid_bottom, lid_top, lid = fc_pocket_outline(L, T)
    pocket = _prism(bd, bd.Plane.XY.offset(deep), outline, lid_bottom - deep + 0.01, grow=CLEAR)
    pocket = pocket + _prism(bd, bd.Plane.XY.offset(lid_bottom - 0.1), lid,
                             lid_top + CLEAR - lid_bottom + 0.1, grow=0.2)
    cuts.append(_pitched(bd, pocket, pv["fc"], fc["pitchDeg"]))
    # the GPS's recess over it
    if L.get("gps", {}).get("onFc"):
        cuts.append(gps_over_fc(bd, d, L)["cut"])
    # the bay cover's grooves at the pocket's front, and its latch's cavity
    # behind the bay
    cuts += bay_cover_tools(d, L, T, boxes)["body_cuts"]

    sp = spigot()
    for sgn in (1.0, -1.0):                        # 1 = right (y < 0), -1 = left
        side_ = 1 if sgn > 0 else -1
        flip = np.array([1.0, sgn, 1.0])
        # the recess in the nacelle's front for the spigot's key (the spigot
        # is printed apart, motor_spigot, and glued on)
        y = sgn * m["y"]
        boom_front = m["mountX"] - sp["flange"]
        x_front = nacelle_front(L)
        cuts.append(_prism(bd, bd.Plane.YZ.offset(x_front - SPIGOT_KEY[1] - SPIGOT_KEY_CLEAR[1]),
                           _spigot_yz(sp["key"], y, m["z"], sgn), SPIGOT_KEY[1] + SPIGOT_KEY_CLEAR[1] + 0.01,
                           grow=SPIGOT_KEY_CLEAR[0]))
        # the mount's seat: the wing's nose stands ahead of the nacelle's
        # front wherever the standoff is shorter than the mount, so face it
        # off, wider than the sleeve so no lip is left round it
        cuts.append(_between(bd, (x_front, y, m["z"]), (boom_front + SEAT_FWD, y, m["z"]),
                             nacelle_max_radius() + CLEAR))

        mirror = np.diag([1.0, sgn, 1.0, 1.0])
        Ts, Tl = mirror @ T["servo"], mirror @ T["servo_level"]
        if direct_drive(L):
            dd = dd_parts(d, L, T, side_)
            cuts += dd["pocket"] + [dd["recess"]] + dd["pilots"]
            cuts += lead_channels(bd, d, L, T, sgn, deep, lid_bottom, top_b + ch_h, bw, Ts, boxes)
            continue
        # servo pocket: body, gearbox end, flange slot and the slider's travel
        pivot = np.array(pv["servo"]) * flip
        top_s = s["zFloor"] + 2 * comp.SERVO_HALF_DEPTH + PRESS
        for name, ((lx0, lx1), (ly0, ly1)) in {**comp.SERVO_BOXES,
                                                "output": SERVO_OUTPUT_SPACE}.items():
            if name == "flange":
                ly0, ly1 = 0.5 * (ly0 + ly1) - 0.5 * FLANGE_SLOT, 0.5 * (ly0 + ly1) + 0.5 * FLANGE_SLOT
            if name == "slider":
                lx0, lx1 = lx0 - 0.5 * comp.SERVO_STROKE, lx1 + 0.5 * comp.SERVO_STROKE
            c_ = PRESS if name in ("body", "gearbox", "flange") else CLEAR
            corners = np.array([[lx0 - c_, ly0 - c_, 0.0], [lx1 + c_, ly0 - c_, 0.0],
                                [lx1 + c_, ly1 + c_, 0.0], [lx0 - c_, ly1 + c_, 0.0]])
            w = np.array([_servo_point(Tl, c) for c in corners])
            cuts.append(_pitched(bd, _prism(bd, bd.Plane.XY.offset(deep), w[:, :2],
                                            top_s - deep), pivot, s["pitchDeg"]))
        # the recess the cover panel sits in, and its screws' holes
        recess, screws = cover_tools(d, L, T, side_, grow=COVER_CLEAR)
        cuts.append(recess)
        cuts += screws["pilots"]

        cuts += lead_channels(bd, d, L, T, sgn, deep, lid_bottom, top_b + ch_h, bw, Ts)
        cuts.append(rod_groove(d, L, T, side_)[0])
    return cuts, adds


def servo_lead_plan(d, L, sgn, bw=None, Ts=None):
    """The servo lead's slot in plan, CAD mm (sgn = 1: y < 0), as
    lead_channels cuts it: from the foot of its notch in the bay's side wall,
    out square to the wall, to the corner of the servo's end face, the last
    SERVO_LEAD_RUNOUT square to that face."""
    from sim import components as comp
    bw = 0.5 * BAY_W if bw is None else bw
    if Ts is None:
        Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ placements(d, L)["servo"]
    wing_y = lambda ay: -sgn * ay
    P = _pitch(_pivots(L)["battery"], L["battery"]["pitchDeg"])
    xj = _servo_lead_join(d, L)
    sd = SERVO_SLOT[1] + SERVO_LIP
    a = (P @ [xj, wing_y(bw + 0.5 * sd), L["battery"]["zFloor"], 1.0])[:2]
    ex, ey = comp.SERVO_WIRE_EXIT
    b = _servo_point(Ts, (ex, ey, 0.0))[:2]
    out_ = _servo_point(Ts, (ex, ey - SERVO_LEAD_RUNOUT, 0.0))[:2]
    side = np.array([a[0], wing_y(bw + sd + SERVO_SLOT[0])])
    return [a, side, out_, b]


def servo_deep(d, L):
    """Whether the servo's lead runs deep, straight into the FC pocket."""
    from sim import antenna_cad as ac
    return bool(direct_drive(L) and ac.config(d))


def fc_pocket_plan(L, T):
    """The FC pocket's outline in plan as it sits (shapely), without CLEAR."""
    from shapely.geometry import Polygon
    P = _pitch(_pivots(L)["fc"], L["fc"]["pitchDeg"])
    return Polygon([tuple((P @ [x, y, L["fc"]["zFloor"], 1.0])[:2]) for x, y in fc_pocket_outline(L, T)[0]])


def servo_deep_plan(d, L, sgn, T=None):
    """The deep slot in plan: (its end in the FC pocket, the servo's exit),
    square to the servo's end face all the way; and the lead's height."""
    from shapely.geometry import LineString
    from sim import components as comp
    T = placements(d, L) if T is None else T
    Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo"]
    ex, ey = comp.SERVO_WIRE_EXIT
    b = _servo_point(Ts, (ex, ey, 0.0))
    u = _servo_point(Ts, (ex, ey - 1.0, 0.0)) - b
    u = u[:2] / np.linalg.norm(u[:2])
    hit = LineString([b[:2], b[:2] + 60.0 * u]).intersection(fc_pocket_plan(L, T).buffer(CLEAR))
    reach = min(float(np.linalg.norm(np.asarray(q) - b[:2])) for q in hit.coords)
    return b[:2] + u * (reach + SERVO_DEEP[1]), b[:2], float(b[2])


def servo_tongue(d, L, sgn, T=None):
    """The servo cover's tongue in plan (shapely): the deep slot from 2 mm
    inside the panel to short of the bay's cover and of the motor leads."""
    from shapely.geometry import LineString
    T = placements(d, L) if T is None else T
    a, b, _ = servo_deep_plan(d, L, sgn, T)
    Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo"]
    y_edge = DD_COVER_XY[1][0]                        # the panel's inboard edge, servo frame
    s = float(np.linalg.norm(_servo_point(Ts, (0.0, y_edge, 0.0)) - _servo_point(Ts, (0.0, 0.0, 0.0))))
    ey = _comp_exit_y()
    u = (a - b) / np.linalg.norm(a - b)
    start = b + u * (s - abs(ey) - 2.0)
    g = LineString([start, a]).buffer(0.5 * SERVO_DEEP[0] - COVER_GAP, cap_style=2)
    g = g.difference(fc_pocket_plan(L, T).buffer(CLEAR + COVER_GAP))
    for path in motor_channel_paths(d, L, sgn):
        g = g.difference(LineString(path).buffer(0.5 * MOTOR_CHANNEL[0] + 0.3))
    parts = list(getattr(g, "geoms", [g]))
    return min(parts, key=lambda q: np.linalg.norm(np.asarray(q.centroid.coords[0]) - start))


def _comp_exit_y():
    from sim import components as comp
    return comp.SERVO_WIRE_EXIT[1]


def servo_folds(d, L, sgn, bw=None, Ts=None):
    """Where the servo's ribbon is folded flat in its slot, at each corner of
    servo_lead_plan: [(corner, half reach, extra depth)] for _dip.  A crease
    at half the turn to the ribbon, the turn theta, leaves it double for
    SERVO_SLOT[0] / (2 tan(theta / 2)) along either leg; the slot there is one
    ribbon (SERVO_SLOT[1]) deeper, over that and SERVO_FOLD_MARGIN more."""
    p = [np.asarray(q, float) for q in servo_lead_plan(d, L, sgn, bw, Ts)]
    out = []
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        u, v = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        turn = float(np.arccos(np.clip(u @ v, -1.0, 1.0)))
        # (one per corner; a corner it runs straight on through, none)
        half = 0.5 * SERVO_SLOT[0] / np.tan(0.5 * max(turn, np.radians(5.0))) + SERVO_FOLD_MARGIN
        out.append((b, float(half), SERVO_SLOT[1] if turn >= np.radians(5.0) else 0.0))
    return out


def motor_dips(d, L, sgn, path, bw=None, Ts=None):
    """Where a motor lead's channel (plan polyline ``path``) crosses the
    servo lead's slot (servo_lead_plan): [(point, half length, extra depth)].
    The two are cut at the skin to their own depths, so crossing they would
    take each other's lips and stack the leads proud of the belly: the motor
    channel dips there under the servo's slot, and the servo's ribbon lies
    flat over the motor leads, holding them in."""
    from shapely.geometry import LineString
    if servo_deep(d, L):
        return []
    hit = LineString([tuple(map(float, q)) for q in path]).intersection(
        LineString([tuple(map(float, q)) for q in servo_lead_plan(d, L, sgn, bw, Ts)]))
    pts = [] if hit.is_empty else [hit] if hit.geom_type == "Point" else list(getattr(hit, "geoms", []))
    half = 0.5 * SERVO_SLOT[0] + MOTOR_CHANNEL[0] + 0.5
    dips = [(np.array([q.x, q.y]), half, SERVO_SLOT[1] + SERVO_LIP) for q in pts
            if q.geom_type == "Point"]
    if dips:
        # ...and wherever else the two run that close: near the bay wall the
        # servo's slot turns along the motor channel into the notch, and a dip
        # round the crossing alone came back up under it (FPV v5: the leads
        # 0.3 mm into each other, sim.harness)
        plan = LineString([tuple(map(float, q)) for q in servo_lead_plan(d, L, sgn, bw, Ts)])
        dips += [(np.array(plan.interpolate(s).coords[0]), half, SERVO_SLOT[1] + SERVO_LIP)
                 for s in np.arange(0.0, plan.length, 0.5)]
    return dips


def _dip(P, dips):
    """The extra depth at each of the points P (plan, first two columns)."""
    extra = np.zeros(len(P))
    for c, half, e in dips:
        extra = np.where(np.linalg.norm(P[:, :2] - c, axis=1) <= half, np.maximum(extra, e), extra)
    return extra


def motor_channels(bd, d, L, T, sgn, deep, fc_top, bw, Ts, boxes=None):
    """One side's motor leads' channels (sgn = 1: y < 0): lead_channels'."""
    up = print_up(d, L)
    # each wire in its own channel (MOTOR_CHANNEL), at the board's height
    # until it is out through the FC pocket's wall, then straight down to the
    # channel's depth along the skin, across the belly and along the
    # nacelle's keel out through its front
    from shapely.geometry import LineString, Polygon
    fc = L["fc"]
    Pf = _pitch(_pivots(L)["fc"], fc["pitchDeg"])
    outline = [tuple((Pf @ [x, y, fc["zFloor"], 1.0])[:2]) for x, y in fc_pocket_outline(L, T)[0]]
    pocket = Polygon(outline).buffer(CLEAR)
    out = []
    for path in motor_channel_paths(d, L, sgn):
        # down the pocket's wall from the board, straight, to the skin
        leg = LineString(path[:2])
        inside = leg.intersection(pocket)
        hold = (inside.length if not inside.is_empty else 0.0) + 0.5 * MOTOR_CHANNEL[0]
        out += _wire(bd, d, [path[0], np.asarray(path[0]) + (np.asarray(path[1]) - path[0])
                             * hold / np.linalg.norm(np.asarray(path[1]) - path[0])],
                     deep, MOTOR_CHANNEL[0], MOTOR_WIRE, fc_top, boxes=boxes, hold=hold, ramp_len=0.0,
                     lip_h=MOTOR_LIP, deeper=MOTOR_HOLD)
        # ...and along it, square to it
        out.append(_skin_channel(bd, d, path, MOTOR_CHANNEL[0], MOTOR_WIRE + MOTOR_HOLD,
                                 MOTOR_MOUTH, MOTOR_LIP, up=up, max_x=nacelle_front(L) - 0.2,
                                 near=nacelle_face(L, sgn), boxes=boxes, skip=hold - 0.5 * MOTOR_CHANNEL[0],
                                 dips=motor_dips(d, L, sgn, path, bw, Ts)))
    return out


def lead_channels(bd, d, L, T, sgn, deep, fc_top, lead_top, bw, Ts, boxes=None):
    """One side's lead channels (sgn = 1: y < 0).  The motor's leaves the FC
    pocket and runs straight to the nacelle's base, out through the leading
    edge just inboard of it.  The servo's starts
    from the bay's lead channel (_servo_lead_join) and runs to the corner of
    the body's end face the lead leaves from, the last SERVO_LEAD_RUNOUT
    square to that face, at the servo's mid-depth, where the lead leaves it,
    along that run-out.  Otherwise it follows the skin at the slot's own depth all
    the way, from the foot of the notch in the bay's side wall the lead
    comes straight down from its side channel in (body_cuts_and_adds).
    ``lead_top`` is unused."""
    from sim import components as comp
    up = print_up(d, L)
    out = motor_channels(bd, d, L, T, sgn, deep, fc_top, bw, Ts, boxes)
    if servo_deep(d, L):
        a, b, z = servo_deep_plan(d, L, sgn, T)
        top = z + 0.5 * SERVO_SLOT[1] + SERVO_LIP
        return out + _wire(bd, d, [a, b], deep, SERVO_DEEP[0], SERVO_SLOT[1], top, boxes=boxes,
                           hold=1e3, ramp_len=0.0)
    # from the foot of the notch the lead comes down the bay's wall in
    # (body_cuts_and_adds), square out from the wall, then for the servo, at
    # the slot's own depth along the skin
    # the lead leaves the end face square to it: straight out before it turns
    a, side, out_, b = servo_lead_plan(d, L, sgn, bw, Ts)
    ex, ey = comp.SERVO_WIRE_EXIT
    # where it leaves the servo it is at the body's mid-depth: the slot reaches
    # up to it along the run-out from the end face
    end_top = _servo_point(Ts, (ex, ey, 0.0))[2] + 0.5 * SERVO_SLOT[1] + SERVO_LIP
    # the leg out to the run-out crosses the pod's flank: cut square to the
    # skin, as the motor leads' are (cut straight up, its lips there were
    # ledges the ribbon slid past: sim.wire_views); the short leg out of the
    # bay's wall and the run-out up to the servo's end face, upright
    # where it turns, it is folded: one ribbon deeper there (servo_folds)
    folds = servo_folds(d, L, sgn, bw, Ts)
    kw = dict(boxes=boxes, mouth=SLOT_MOUTH["servo"], up=up, lip_h=SERVO_LIP, deeper=SERVO_LIP,
              dips=folds)
    return (out + _wire(bd, d, [a, side], deep, *SERVO_SLOT, -1e6, **kw)
            + [_skin_channel(bd, d, [side, out_], SERVO_SLOT[0], SERVO_SLOT[1] + SERVO_LIP,
                             SLOT_MOUTH["servo"], SERVO_LIP, up=up, boxes=boxes, split=True,
                             dips=folds)]
            + _wire(bd, d, [out_, b], deep, *SERVO_SLOT, -1e6, end_top=end_top,
                    end_hold=SERVO_LEAD_RUNOUT + 0.5 * SERVO_SLOT[0], **kw))


def _cell_roof(L):
    """The bay's roof over the cell, in the cell's own (unpitched) frame, mm."""
    import airfoil.airfoil_model as am
    return L["battery"]["zFloor"] + am.BATTERY_THICKNESS * 1e3 + CLEAR


def _servo_lead_join(d, L):
    """x (in the cell's own frame, mm) where the servo's lead joins the bay's
    side channel: as far aft as the servo's slot over the cell (SERVO_SLOT,
    SERVO_LIP deeper, and one ribbon deeper again where it is folded into
    the notch) keeps SLOT_SKIN under the upper surface, across the
    slot's width, the cell's aft end rising into the thinning pod; at most
    SERVO_LEAD_JOIN aft of the cell's forward end."""
    b = L["battery"]
    P = _pitch(_pivots(L)["battery"], b["pitchDeg"])
    roof = _cell_roof(L) + 2.0 * SERVO_SLOT[1] + SERVO_LIP + SLOT_SKIN   # the fold, double
    bw = 0.5 * BAY_W
    x_fwd = b["xFwd"] - SERVO_LEAD_JOIN
    x_aft = b["xAft"] - BAY_AFT + 0.5 * SERVO_SLOT[0]
    for x in np.arange(x_aft, x_fwd, 0.5):
        pts = [P @ [x_, y, roof, 1.0] for y in (-bw, -(bw - SERVO_SLOT[0]))
               for x_ in (x, x - 0.5 * SERVO_SLOT[0])]
        _, up = _surfaces(d, [q[0] for q in pts], [q[1] for q in pts])
        if all(q[2] <= u for q, u in zip(pts, up)):
            return float(x)
    return float(x_fwd)


def nacelle_reinforce_box(d, L, side):
    """The box round one nacelle (1: right) that prints with more walls and
    infill (NACELLE_REINFORCE), as an oriented box with "kind": "nacelle"."""
    m = L["motor"]
    aft, grow = NACELLE_REINFORCE
    x0, x1 = -surface_le(d, abs(m["y"])) - aft, nacelle_front(L)
    xs = np.linspace(x0, x1, 12)
    zc, r = nacelle_axis(d, L, xs)
    lo, up = surface_z(d, xs, [-abs(m["y"])] * len(xs))
    z0 = float(min(np.min(zc - r), np.min(lo))) - grow
    z1 = float(max(np.max(zc + r), np.max(up))) + grow
    half_y = nacelle_max_radius() + grow
    y = (-1.0 if side > 0 else 1.0) * abs(m["y"])
    return dict(_obb((0.5 * (x0 + x1), y, 0.5 * (z0 + z1)), np.eye(3),
                     (0.5 * (x1 - x0), half_y, 0.5 * (z1 - z0))), kind="nacelle")


def nacelle_axis(d, L, x):
    """The nacelle's axis height and radius at x (the right one's; the left
    mirrors it), mm: as _nacelle lofts it."""
    m = L["motor"]
    x_front, x_le = nacelle_front(L), -surface_le(d, abs(m["y"]))
    x_hold, x_end = x_front - (SOCKET_DEPTH_CLEAR + 1.0), x_le - FAIRING
    xs = np.atleast_1d(np.asarray(x, float))
    lo, up = surface_z(d, np.minimum(xs, x_le - 0.05), [-abs(m["y"])] * len(xs))
    t = np.clip((x_hold - xs) / max(x_hold - x_end, 1e-9), 0.0, 1.0)
    zc = m["z"] + (0.5 * (lo + up) - m["z"]) * t * t * (3.0 - 2.0 * t)
    return zc, np.maximum(nacelle_radius(xs, x_front, x_le), 0.4)


def motor_keel_turn(d, L):
    """x, mm, where the motor leads' channel leaves the nacelle's keel and
    turns inboard: where the keel has faired into the belly to within
    MOTOR_KEEL_MERGE, so the turn and the run inboard lie on the belly, not
    across the nacelle's flank."""
    m = L["motor"]
    x_front = nacelle_front(L)
    xs = np.arange(x_front - 2.0, -surface_le(d, abs(m["y"])) - FAIRING, -0.5)
    zc, r = nacelle_axis(d, L, xs)
    lo, _ = surface_z(d, xs, [-abs(m["y"])] * len(xs))
    merged = np.nonzero(zc - r >= lo - MOTOR_KEEL_MERGE)[0]
    return float(xs[merged[0]] if len(merged) else xs[-1])


def _fillet(a, w, b, r, step_deg):
    """The corner a-w-b of a plan polyline rounded to radius r (legs
    permitting): the points that replace w."""
    u0, u1 = (w - a) / np.linalg.norm(w - a), (b - w) / np.linalg.norm(b - w)
    turn = np.arccos(np.clip(u0 @ u1, -1.0, 1.0))
    if turn < 1e-3:
        return [w]
    t = min(r * np.tan(0.5 * turn), 0.45 * np.linalg.norm(w - a), 0.45 * np.linalg.norm(b - w))
    rr = t / np.tan(0.5 * turn)
    p0, p1 = w - u0 * t, w + u1 * t
    left = u0[0] * u1[1] - u0[1] * u1[0] > 0
    n0 = np.array([-u0[1], u0[0]]) * (1.0 if left else -1.0)
    c = p0 + n0 * rr
    a0, a1 = np.arctan2(*(p0 - c)[::-1]), np.arctan2(*(p1 - c)[::-1])
    da = (a1 - a0 + np.pi) % (2.0 * np.pi) - np.pi
    n = max(2, int(np.ceil(np.degrees(abs(da)) / step_deg)) + 1)
    return [c + rr * np.array([np.cos(a0 + da * f), np.sin(a0 + da * f)]) for f in np.linspace(0.0, 1.0, n)]


def _motor_route(d, L, k, via=None):
    """The route with a keel leg ``k`` long: (plan points, |y| positive,
    inboard end first; the arc's centre; the angle it turns through, rad).
    From the pad, straight (by way of ``via``, the corner there rounded to
    MOTOR_TURN_R, if given) to where it meets the turn tangentially, round
    MOTOR_TURN_R on to the keel, along it to just past the nacelle's
    front."""
    import airfoil.airfoil_model as am
    fc, m = L["fc"], L["motor"]
    ps = float(fc.get("plugSide", 1))
    pad = np.array([fc["x"] - ps * am.FC_MOTOR_PAD[1] * 1e3, am.FC_MOTOR_PAD[0] * 1e3])
    xf, ym, R = nacelle_front(L), abs(m["y"]), MOTOR_TURN_R
    C = np.array([xf - k, ym - R])
    vias = [] if via is None else [np.asarray(q, float) for q in np.atleast_2d(np.asarray(via, float))]
    aim = vias[-1] if vias else pad
    v = aim - C
    D = float(np.linalg.norm(v))
    # leaving the keel aft, it turns anticlockwise (x, |y|) about C, inboard,
    # until it heads straight at the pad (or the waypoint)
    th = np.arctan2(v[1], v[0]) - np.arccos(min(R / max(D, 1e-9), 1.0))
    while th < 0.5 * np.pi:
        th += 2.0 * np.pi
    turn = th - 0.5 * np.pi
    qs = np.linspace(0.5 * np.pi, th, max(2, int(np.ceil(np.degrees(turn) / MOTOR_TURN_STEP)) + 1))
    arc = [C + R * np.array([np.cos(q), np.sin(q)]) for q in qs]
    mid, last = [], pad
    for w, nxt in zip(vias, vias[1:] + [arc[-1]]):
        mid += _fillet(last, w, nxt, R, MOTOR_TURN_STEP)
        last = w
    pts = [pad] + mid + arc[::-1] + [np.array([xf + 1.0, ym])]
    return pts, C, turn


def motor_keepout(d, L):
    """Where the motor leads' channels may not go, in plan, |y| positive (a
    shapely polygon): the servo and its horn, the horn swept through the
    elevon's throw about the hinge, and the elevon (from its inboard end's
    gap, aft of the hinge's knuckle), MOTOR_SERVO_WALL round them all."""
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import unary_union
    from sim import components as comp
    T = placements(d, L)
    hp, ha, aft, e0, e1 = hinge_frame(d, 1)
    ha = ha / np.linalg.norm(ha)
    pts = []
    for name in ("servo", "servo_horn"):
        v = comp.transform(comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), T[name]).reshape(-1, 3)
        if name == "servo":
            pts.append(v)
            continue
        for deg in np.linspace(-d.get("elevonMaxDeg", 30.0), d.get("elevonMaxDeg", 30.0), 7):
            q = np.radians(deg)
            r = v - hp
            # Rodrigues about the hinge axis
            pts.append(hp + r * np.cos(q) + np.cross(ha, r) * np.sin(q)
                       + np.outer(r @ ha, ha) * (1.0 - np.cos(q)))
    v = np.vstack(pts)
    servo = MultiPoint([(float(x), float(-y)) for x, y in v[:, :2]]).convex_hull
    fwd = knuckle_radius(d) + HINGE_GAP
    a2 = np.array([ha[0], ha[1]])
    a2 /= np.linalg.norm(a2)
    af2 = np.array([aft[0], aft[1]])
    af2 /= np.linalg.norm(af2)
    p2 = np.array([hp[0], hp[1]])
    corners = [p2 + a2 * s + af2 * t for s, t in ((e0 - SPAN_GAP, -fwd), (e1 + SPAN_GAP, -fwd),
                                                    (e1 + SPAN_GAP, 400.0), (e0 - SPAN_GAP, 400.0))]
    elevon = Polygon([(float(x), float(-y)) for x, y in corners])
    return unary_union([servo, elevon]).buffer(MOTOR_SERVO_WALL)


def _le_line(d, L):
    """The leading edge, x at |y| (mm), as an interpolating function."""
    ys = np.arange(0.0, abs(L["motor"]["y"]) + 60.0, 1.0)
    xs = np.array([-surface_le(d, y) for y in ys])
    return lambda y: np.interp(np.abs(y), ys, xs)


def _motor_route_ok(d, L, pts, keepout=None, le=None):
    """Whether each of the motor leads' channels along the route (|y|
    positive) lies on the nacelle's underside (within MOTOR_FLANK of its
    radius of the keel) or MOTOR_LE_SETBACK behind the leading edge, and
    clear of ``keepout`` (motor_keepout)."""
    from shapely.geometry import LineString
    m = L["motor"]
    xf, ym = nacelle_front(L), abs(m["y"])
    le = _le_line(d, L) if le is None else le
    x_le = float(le(ym))
    q = _resample(np.asarray(pts, float), 0.5)
    t = np.gradient(q, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    for off in (np.arange(MOTOR_WIRES) - 0.5 * (MOTOR_WIRES - 1)) * MOTOR_CHANNEL[1]:
        c = q + off * nrm
        x, s = c[:, 0], c[:, 1]
        r = nacelle_radius(x, xf, x_le)
        ok = (((x > xf - 0.5) & (np.abs(s - ym) <= nacelle_max_radius()))
              | (np.abs(s - ym) + 0.5 * MOTOR_CHANNEL[0] <= MOTOR_FLANK * r)
              | (x <= le(s) - MOTOR_LE_SETBACK))
        if not ok.all():
            return False
        if keepout is not None and LineString(c).distance(keepout) < 0.5 * MOTOR_CHANNEL[0]:
            return False
    return True


_ROUTES = {}


def motor_route(d, L, sgn=1.0):
    """The motor leads' route, |y| positive: (plan points, inboard end first;
    the turn's centre; the keel leg's length; the angle it turns through):
    the shortest whose channels all lie on the nacelle's underside or far
    enough behind the leading edge, clear of the servo, its horn and the
    elevon (_motor_route_ok).  A straight run from the board with the
    shortest keel leg that does (from MOTOR_KEEL_MIN, 0.5 mm steps, up to
    twice the way to where the keel merges into the belly, motor_keel_turn);
    else by way of one waypoint (a MOTOR_VIA_STEP grid round the keep-out);
    else turning where the keel merges, as pod_abs_v4 first did, and saying
    so.  On the left (sgn < 0) by way of the waypoints a config's antennas
    give, "motorViaLeft": round its VTX antenna."""
    from sim import antenna_cad as ac
    via = (ac.config(d) or {}).get("motorViaLeft") if sgn < 0 else None
    key = (id(d), json.dumps(via), json.dumps(L["motor"], sort_keys=True, default=float),
           json.dumps(L["fc"], sort_keys=True, default=float))
    if key in _ROUTES:
        return _ROUTES[key]
    xf = nacelle_front(L)
    k_merge = max(MOTOR_KEEL_MIN, xf - motor_keel_turn(d, L))
    keep = motor_keepout(d, L)
    le = _le_line(d, L)
    ks = np.arange(MOTOR_KEEL_MIN, 2.0 * k_merge + 1e-9, 0.5)
    out = None
    for k in ks:
        pts, C, turn = _motor_route(d, L, k, via=via)
        if _motor_route_ok(d, L, pts, keep, le):
            out = (pts, C, float(k), turn)
            break
    assert via is None or out is not None, "the motor leads' waypoints on the left do not clear the wing"
    if out is None:
        from shapely.geometry import Point
        length = lambda p: float(np.sum(np.linalg.norm(np.diff(np.asarray(p), axis=0), axis=1)))
        pad = _motor_route(d, L, MOTOR_KEEL_MIN)[0][0]
        ym = abs(L["motor"]["y"])
        # waypoints between the board and the nacelle, ahead of the keep-out
        # or behind it, the shortest way round first
        front = np.array([xf, ym])
        best = None
        cands = []
        for vx in np.arange(min(pad[0], xf) - 40.0, max(pad[0], xf) + 40.0, MOTOR_VIA_STEP):
            for vs in np.arange(pad[1] + 10.0, ym - MOTOR_TURN_R, MOTOR_VIA_STEP):
                if vx > le(vs) - MOTOR_LE_SETBACK or keep.contains(Point(vx, vs)):
                    continue
                w = np.array([vx, vs])
                cands.append((float(np.linalg.norm(w - pad) + np.linalg.norm(front - w)), w))
        cands.sort(key=lambda c: c[0])
        for bound, w in cands:
            if best is not None and bound >= best[0]:
                break
            for k in np.arange(MOTOR_KEEL_MIN, k_merge + 1e-9, 2.0):
                pts, C, turn = _motor_route(d, L, k, via=w)
                ln = length(pts)
                if best is not None and ln >= best[0]:
                    continue
                if _motor_route_ok(d, L, pts, keep, le):
                    best = (ln, (pts, C, float(k), turn))
                    break
        if best is not None:
            out = best[1]
    if out is None:
        print("motor_route: no route clear of the servo and elevon; turning where the keel merges")
        pts, C, turn = _motor_route(d, L, k_merge)
        out = (pts, C, float(k_merge), turn)
    _ROUTES[key] = out
    return out


def motor_lead_path(d, L, sgn):
    """The motor leads' path in plan (sgn = 1: y < 0), CAD mm, the middle
    wire's channel (MOTOR_CHANNEL): from the pad on the motor's side of the
    board's motor arm, inboard end first, out through the FC pocket's wall
    and straight across the belly, the shortest way to the turn
    (MOTOR_TURN_R, tangent to it) on to the nacelle's keel, then along the
    keel to just past the nacelle's front, where the leads come down out of
    the motor mount's cup (MOTOR_CLOCK_DEG: the pads face down).  The turn
    is as far forward as leaves the channels on the nacelle's underside or
    behind the leading edge (motor_route).  (airfoil_model.motor_lead_route
    still goes by the leading edge.)"""
    pts = motor_route(d, L, sgn)[0]
    return [(float(x), float(-sgn * s)) for x, s in pts]


def motor_comb_width():
    """The motor leads' channels side by side, mm across (MOTOR_CHANNEL)."""
    return (MOTOR_WIRES - 1) * MOTOR_CHANNEL[1] + MOTOR_CHANNEL[0]


def motor_channel_paths(d, L, sgn):
    """Each motor lead's own channel in plan, the middle one motor_lead_path
    and the others MOTOR_CHANNEL[1] either side of it (parallel), inboard
    end first."""
    mid = np.asarray(motor_lead_path(d, L, sgn), float)
    # mitred: a point for each of the middle's, so no short legs (the
    # channel's cuts overlap at every joint, and slivers there fail the
    # booleans)
    t = np.diff(mid, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]                       # left of the way it runs
    at = np.vstack([nrm[:1], nrm[:-1] + nrm[1:], nrm[-1:]])
    at /= np.einsum("ij,ij->i", at, np.vstack([nrm[:1], nrm[1:], nrm[-1:]]))[:, None]
    out = []
    for k in range(MOTOR_WIRES):
        off = (k - 0.5 * (MOTOR_WIRES - 1)) * MOTOR_CHANNEL[1]
        out.append([tuple(q) for q in mid + off * at])
    return out


def motor_wires(d, L, sgn):
    """The motor's leads as they lie (for the wire views: sim.wire_views),
    one polyline each, CAD mm: from the motor's pad, straight out of the
    cup through its notch, aft under the mount's sleeve, into its channel
    at the nacelle's front and along it, against the channel's roof
    (MOTOR_HOLD past the wire, so the lips hold it), square to the skin as
    _skin_channel cuts it, to the FC pocket's wall, and up it to the board.
    Needs build()'s solid (_SURF) for the nacelles' skin.  Returns [(N, 3)
    array]."""
    m, fc = L["motor"], L["fc"]
    y_m, z_m = -sgn * abs(m["y"]), m["z"]
    r_sleeve = nacelle_max_radius()
    r_w = 0.5 * MOTOR_WIRE
    x_pad = m["mountX"] + 0.5 * BASE_PLATE[1]
    pads = _clock([(0.5 * (PADS[0][0] + PADS[0][1]), dz) for dz in
                   np.linspace(PADS[1][0] + 0.75, PADS[1][1] - 0.75, MOTOR_WIRES)])
    pads = sorted((y_m + sgn * py, z_m + pz) for py, pz in pads)
    paths = motor_channel_paths(d, L, sgn)
    order = np.argsort([p_[-1][1] for p_ in paths])
    x_front = nacelle_front(L)
    out = [None] * len(paths)
    for k, j in enumerate(order):
        P, t, n, a = _skin_frames(d, paths[j], max_x=x_front - 0.2, near=nacelle_face(L, sgn))
        dips = motor_dips(d, L, sgn, paths[j])
        D = np.clip(_through(d, P, n) - SLOT_SKIN_MIN, MOTOR_LIP + 0.2,
                    MOTOR_WIRE + MOTOR_HOLD + _dip(P, dips))
        chan = P + n * (D - r_w)[:, None]
        # the pocket's end: up its wall to the board
        top = np.array([[*chan[0, :2], fc["zFloor"] + 1.0]])
        # the motor end: out of the channel at the nacelle's front, under the
        # sleeve, then up through the cup's notch to its pad
        yk = chan[-1, 1]
        py, pz = pads[k]
        under = np.array([[x_front, yk, z_m - r_sleeve - r_w],
                          [x_pad - 1.5, yk, z_m - r_sleeve - r_w],
                          [x_pad, py, pz]])
        out[j] = np.vstack([top, chan, under])
    return out


SERVO_STRANDS = 3         # the servo's lead: a flat ribbon of three, SERVO_SLOT across


def servo_wires(d, L, sgn):
    """The servo's lead as it lies (for the wire views: sim.wire_views), its
    MOTOR_WIRES strands side by side, SERVO_SLOT[0] across them and
    SERVO_SLOT[1] thick: from the board's end of the bay's side channel,
    pressed flat against the channel's roof (the battery lead's channel's,
    where the two share it: body_cuts_and_adds), aft to where it joins
    (_servo_lead_join), out into the notch in the bay's side wall, flat
    against its back, down it to the belly, then flat against the roof of
    its slot (lead_channels: the slot's own depth over the skin) to the
    corner of the servo's end face, straight up the run-out to the exit at
    the servo's mid-depth, and into it.  Returns ([(N, 3) array] the strands, the
    centreline (N, 3), its arc length at each landmark {"join", "foot",
    "side", "out", "exit"}, with "into": (N, 3) the unit normal at each
    centreline point into the part (toward the roof it lies against), and
    "folds": [(arc length, half its double length)] where it lies folded:
    over the corner into the notch and at the slot's corners (servo_folds),
    the second layer one ribbon (SERVO_SLOT[1]) into the part from it)."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    assert not servo_deep(d, L), "servo_wires models the lead along the bay, not the deep slot"
    b, fc = L["battery"], L["fc"]
    P = _pitch(_pivots(L)["battery"], b["pitchDeg"])
    to_wing = lambda q: (P @ [q[0], q[1], q[2], 1.0])[:3]
    wing_y = lambda ay: -sgn * ay
    bw = 0.5 * BAY_W
    sw, st = SERVO_SLOT
    sd = st + SERVO_LIP
    top_b = _cell_roof(L)
    half = 0.5 * st
    xj = _servo_lead_join(d, L)
    # the battery lead's run along the side, which the servo's shares
    lead_l = am.BATTERY_LEAD_LENGTH * 1e3
    fwd = abs(fc["x"] - b["xFwd"]) < abs(fc["x"] - b["xAft"])
    x_end = b["xFwd"] if fwd else b["xAft"]
    x_in = x_end - lead_l if fwd else x_end + lead_l
    bat_lo, bat_hi = min(x_in, fc["x"]), max(x_in, fc["x"])
    bat_h = am.BATTERY_LEAD_HEIGHT * 1e3 + SLOT_HOLD if BATTERY_SIDE_CHANNEL else 0.0
    centre, across, into = [], [], []
    # the side channel, from the board's end back to the join
    ay = bw - 0.5 * sw
    for x in np.linspace(fc["x"], xj, max(2, int(abs(fc["x"] - xj) / 0.5) + 1)):
        roof = top_b + (max(sd, bat_h) if bat_lo <= x <= bat_hi else sd)
        centre.append(to_wing((x, wing_y(ay), roof - half)))
        across.append(P[:3, :3] @ [0.0, 1.0, 0.0])
        into.append(P[:3, :3] @ [0.0, 0.0, 1.0])
    s_join = len(centre) - 1
    # into the notch, flat against its back, and down it to the belly
    yn = bw + sd - half
    z_top = top_b + sd - half
    a, side, out_, bexit = [np.asarray(q, float) for q in servo_lead_plan(d, L, sgn)]
    lo_a = float(_surfaces(d, [a[0]], [a[1]])[0][0])
    foot_z = lo_a + sd - half
    for z in np.linspace(z_top, foot_z, 8):
        p = to_wing((xj, wing_y(yn), 0.0))
        centre.append(np.array([p[0], p[1], z]))
        across.append(np.array([1.0, 0.0, 0.0]))
        into.append(np.array([0.0, -sgn, 0.0]))
    s_foot = len(centre) - 1
    # along the slot, flat against its roof
    Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ placements(d, L)["servo"]
    ex, ey = comp.SERVO_WIRE_EXIT
    end_top = _servo_point(Ts, (ex, ey, 0.0))[2] + 0.5 * st + SERVO_LIP
    end_hold = SERVO_LEAD_RUNOUT + 0.5 * sw
    legs = [a, side, out_, bexit]
    total = sum(float(np.linalg.norm(q - p)) for p, q in zip(legs[:-1], legs[1:]))
    gone, marks = 0.0, []
    for k, (p0, p1) in enumerate(zip(legs[:-1], legs[1:])):
        run = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / max(run, 1e-9)
        w = np.array([-u[1], u[0], 0.0])
        if k == 1:
            # square to the skin (lead_channels' _skin_channel): against the
            # roof, the channel's own depth or what the part leaves
            Pk, tk, nk, ak = _skin_frames(d, [p0, p1])
            Dk = np.clip(_through(d, Pk, nk) - SLOT_SKIN_MIN, SERVO_LIP + 0.2, sd)
            for P_, n_, a_, D_ in list(zip(Pk, nk, ak, Dk))[1:]:
                centre.append(P_ + n_ * (D_ - half))
                across.append(a_)
                into.append(n_)
            gone += run
            marks.append(len(centre) - 1)
            continue
        if k == 2:
            # the run-out: the slot reaches up to the lead's exit at the
            # servo's mid-depth, and the ribbon runs straight up to it from
            # where it was folded, level across (not against the roof, which
            # on a steep flank leans across the slot)
            p_ex = _servo_point(Ts, (ex, ey, 0.0))
            c0 = centre[-1]
            for f in np.linspace(0.0, 1.0, max(2, int(run / 0.5) + 1))[1:]:
                centre.append(c0 + f * (p_ex - c0))
                across.append(w)
                into.append(np.array([0.0, 0.0, 1.0]))
            gone += run
            marks.append(len(centre) - 1)
            continue
        ss = np.linspace(0.0, run, max(2, int(run / 0.5) + 1))[(1 if k == 0 else 1):]
        xy = p0 + np.outer(ss, u)
        # the roof at either edge (lead_channels follows the skin across the
        # slot): the ribbon lies flat against it, leaning with it
        roofs = []
        for f in (-0.5, 0.5):
            q_ = xy + f * sw * w[:2]
            lo, upz = _surfaces(d, q_[:, 0], q_[:, 1])
            r_ = _slot_roof(lo, upz, st, SERVO_LIP, SERVO_LIP)
            roofs.append(np.where(total - (gone + ss) <= end_hold, np.maximum(r_, end_top), r_))
        for q, z0, z1 in zip(xy, *roofs):
            lean = np.array([sw * w[0], sw * w[1], z1 - z0])
            lean /= np.linalg.norm(lean)
            down = np.cross(lean, np.array([u[0], u[1], 0.0]))
            down = down if down[2] < 0 else -down
            centre.append(np.array([q[0], q[1], 0.5 * (z0 + z1)]) + half * down / np.linalg.norm(down))
            across.append(lean)
            into.append(-down / np.linalg.norm(down))
        gone += run
        marks.append(len(centre) - 1)
    # ...and into the servo
    centre.append(_servo_point(Ts, (ex, ey + 2.0, 0.0)))
    across.append(across[-1])
    into.append(into[-1])
    C = np.array(centre)
    W = np.array(across)
    W /= np.linalg.norm(W, axis=1)[:, None]
    pitch = (sw - st) / max(SERVO_STRANDS - 1, 1)
    strands = [C + (k - 0.5 * (SERVO_STRANDS - 1)) * pitch * W for k in range(SERVO_STRANDS)]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    at = {"join": s[s_join], "foot": s[s_foot], "side": s[marks[0]], "out": s[marks[1]],
          "exit": s[marks[2]], "into": np.array(into)}
    # folded: from along the side channel to across it, 90 deg, then down the
    # notch; and at the slot's corners, as servo_folds deepens them
    folds = [(s[s_join], 0.5 * sw)]
    for (c, reach, _), k in zip(servo_folds(d, L, sgn, bw, Ts), (marks[0], marks[1])):
        folds.append((s[k], reach - SERVO_FOLD_MARGIN))
    at["folds"] = folds
    return strands, C, at


def lead_report(d, L):
    """The motor leads' routed length, mm, against what they reach."""
    import airfoil.airfoil_model as am
    pts = np.array(motor_lead_path(d, L, 1))
    run = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    return {"motor_lead": round(run, 1),
            "reach": None if am.MOTOR_LEAD is None else round(am.MOTOR_LEAD * 1e3, 1)}


def cover_tools(d, L, T, side, grow=0.0):
    """The cover over one side's servo: (the region it fills from the belly
    up to the servo's bottom face, its screws' {"holes": through the panel
    with their counterbores, "pilots": into the wing}).  The region's aft edge
    stops short of the hinge socket."""
    bd = _bd()
    from sim import components as comp
    s = L["servo"]
    sgn = 1.0 if side > 0 else -1.0
    Tl = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo_level"]
    pivot = np.array(_pivots(L)["servo"]) * np.array([1.0, sgn, 1.0])
    p, a, aft, *_ = hinge_frame(d, side)
    centre = _servo_point(Tl, (0.0, -8.0, 0.0))
    stroke = _servo_point(Tl, (1.0, 0.0, 0.0)) - _servo_point(Tl, (0.0, 0.0, 0.0))
    stroke /= np.linalg.norm(stroke)
    # distance along the stroke to the socket's forward reach
    room = (float(np.dot(p - centre, aft)) - knuckle_radius(d) - HINGE_GAP) / float(np.dot(stroke, aft))
    (x0, x1), (y0, y1) = COVER_XY
    x1 = min(x1, room - COVER_SOCKET_WALL)
    z0 = _belly_z(d) - 3.0
    corners = [[x0 - grow, y0 - grow, 0.0], [x1 + grow, y0 - grow, 0.0],
               [x1 + grow, y1 + grow, 0.0], [x0 - grow, y1 + grow, 0.0]]
    w = np.array([_servo_point(Tl, c) for c in corners])
    region = _pitched(bd, _prism(bd, bd.Plane.XY.offset(z0), w[:, :2], s["zFloor"] - z0),
                      pivot, s["pitchDeg"])
    holes, pilots = [], []
    for sx, sy in COVER_SCREWS:
        c = _servo_point(Tl, (min(sx, x1 - 2.5), sy, 0.0))
        at = lambda z0_, z1_, r: _pitched(bd, _between(bd, (c[0], c[1], z0_), (c[0], c[1], z1_), r),
                                          pivot, s["pitchDeg"])
        holes.append(at(z0, s["zFloor"] + 0.1, RADIAL_HOLE[0]))
        holes.append(at(z0, s["zFloor"] - COVER_CBORE_LEFT, RADIAL_CBORE[0]))
        pilots.append(at(s["zFloor"] - 0.1, s["zFloor"] + PILOT[1], PILOT[0]))
    return region, {"holes": holes, "pilots": pilots}


def servo_cover(d, L, T, side, wing, slots):
    """The panel: the wing's own belly under the servo, flat on the servo's
    bottom face, with a slot for the horn's arm across its travel."""
    bd = _bd()
    from sim import components as comp
    region, sc = cover_tools(d, L, T, side)
    panel = wing & region
    s = L["servo"]
    sgn = 1.0 if side > 0 else -1.0
    Tl = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo_level"]
    pivot = np.array(_pivots(L)["servo"]) * np.array([1.0, sgn, 1.0])
    reach = 0.5 * comp.SERVO_STROKE + comp.HORN_DISC_R + HORN_SLOT_CLEAR
    hx, (hy0, hy1) = comp.HORN_AXIS[0], comp.HORN_PLATE
    # (inboard of the arm, the rod's stub through it as well)
    y_in = hy0 - ROD_STUB - ROD_R - HORN_SLOT_CLEAR
    corners = [[hx - reach, y_in, 0.0], [hx + reach, y_in, 0.0],
               [hx + reach, hy1 + HORN_SLOT_CLEAR, 0.0], [hx - reach, hy1 + HORN_SLOT_CLEAR, 0.0]]
    w = np.array([_servo_point(Tl, c) for c in corners])
    z0 = _belly_z(d) - 3.0
    panel = panel - _pitched(bd, _prism(bd, bd.Plane.XY.offset(z0), w[:, :2], s["zFloor"] + 1.0 - z0),
                             pivot, s["pitchDeg"])
    for c in sc["holes"] + slots:
        panel = panel - c
    return panel


def elevon_turn(d, side):
    """Turning the elevon about its hinge, positive trailing edge down:
    (point, deg) -> point, and deg -> 4x4.  One rotation about the axis for
    everything that moves with the elevon (Rodrigues), so the rod's
    kinematics, the elevon's relief and the motion check all agree."""
    p, a, aft, *_ = hinge_frame(d, side)
    a = a / np.linalg.norm(a)
    # the sense that takes the trailing edge (aft) down
    sense = -1.0 if np.cross(a, aft)[2] > 0 else 1.0
    def R(deg):
        th = np.radians(sense * deg)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
        M = np.eye(4)
        M[:3, :3] = Rm
        M[:3, 3] = p - Rm @ p
        return M
    return (lambda x, deg: R(deg)[:3, :3] @ (np.asarray(x, float) - p) + p), R


def rod_positions(d, L, T, side, n=5):
    """The rod across the servo's stroke: [(servo end, horn end, elevon deg)],
    CAD mm, the elevon's deflection positive trailing edge down."""
    from sim import components as comp
    start, s_h, stroke, *_ = linkage(d, L, T, side)
    p, a, aft, *_ = hinge_frame(d, side)
    turn, _ = elevon_turn(d, side)
    # the rod's end at the run's station, where the horn puts its hole
    hole0 = p + a * s_h + aft * L["horn"]["x"] + hinge_down(a, aft) * L["horn"]["y"]
    length = float(np.linalg.norm(hole0 - start))
    ths = np.linspace(-85.0, 85.0, 3401)
    holes = np.array([turn(hole0, th) for th in ths])
    out = []
    for t in np.linspace(-0.5, 0.5, n) * comp.SERVO_STROKE:
        q = start + stroke * t
        k = int(np.argmin(np.abs(np.linalg.norm(holes - q, axis=1) - length)))
        out.append((q, holes[k], float(ths[k])))
    return out


def rod_groove(d, L, T, side):
    """The relief along the rod's run, from under the servo's horn past the
    hinge: a wedge following the top of its swept path, so it clears the wing
    and the elevon's nose at every point of the stroke.  Returns the prism,
    and how deep it is and what is left over it."""
    bd = _bd()
    start, _, stroke, *_ = linkage(d, L, T, side)
    pos = rod_positions(d, L, T, side, n=9)
    p, a, aft, *_ = hinge_frame(d, side)
    u = stroke / np.linalg.norm(stroke)
    ss = np.linspace(-6.0, max(float(np.dot(h - start, u)) for _, h, _ in pos) + 1.0, 60)
    top = np.full(ss.shape, -1e9)
    for q, h, _ in pos:
        a0, a1 = float(np.dot(q - start, u)), float(np.dot(h - start, u))
        z = np.interp(ss, [a0, a1], [q[2], h[2]])
        top = np.where((ss >= a0 - 1.0) & (ss <= a1 + 1.0), np.maximum(top, z), top)
    top = top + ROD_R + ROD_GROOVE[1]
    top = np.maximum(top, np.nanmax(top) - 50.0)
    xy = start[:2] + np.outer(ss, u[:2])
    lo, up_ = surface_z(d, xy[:, 0], xy[:, 1])
    top = np.maximum(top, lo - 0.5)                    # no deeper than it has to be
    z0 = _belly_z(d) - 3.0
    n3 = np.array([-u[1], u[0], 0.0])
    w = ROD_GROOVE[0]
    origin = np.array([start[0], start[1], 0.0]) - n3 * 0.5 * w
    plane = bd.Plane(origin=tuple(origin), x_dir=tuple(u), z_dir=tuple(n3))
    sy = 1.0 if np.cross(n3, u)[2] > 0 else -1.0
    prof = [(float(ss[0]), z0), (float(ss[-1]), z0)] + [(float(q), float(z)) for q, z in zip(ss[::-1], top[::-1])]
    return _prism(bd, plane, [(q, sy * z) for q, z in prof], w), {
        "depth": round(float(np.max(top - lo)), 2), "skin": round(float(np.min(up_ - top)), 2)}


def elevon_relief(d, L, T, side):
    """The rod's run as the elevon sees it: at each point of the stroke, turned
    back through the elevon's own angle about the hinge.  A cut in the wing's
    frame would not do: the elevon has moved by the time the rod gets there."""
    bd = _bd()
    turn, _ = elevon_turn(d, side)
    back = lambda q, deg: turn(q, -deg)
    out = []
    for q, h, deg in rod_positions(d, L, T, side, n=13):
        if deg > 0.0:                                  # dropping, it swings away
            continue
        out.append(_between(bd, back(q, deg), back(h, deg), ROD_R + ELEVON_RELIEF_CLEAR))
    return out


def linkage_report(d, L, T):
    """The right side's linkage as it will move, mm and deg: the rod's length,
    the throw each way across the servo's stroke, and the groove its path
    needs in the belly and the wing left over it."""
    pos = rod_positions(d, L, T, 1, n=3)
    _, groove = rod_groove(d, L, T, 1)
    q, h, _ = pos[1]
    return {"rod_length": round(float(np.linalg.norm(h - q)), 2), "throw_down": round(pos[0][2], 1),
            "throw_up": round(pos[2][2], 1), "groove_depth": groove["depth"], "groove_skin": groove["skin"]}


def surface_le(d, ay_mm):
    """Leading edge at |y| = ay_mm, mm aft of the root's."""
    from sim import wing_mesh
    *_, le, _ = wing_mesh.section_geom(d, ay_mm / 1e3)
    return le * 1e3


BED = 256.0           # mm, the printer bed's side
BED_MARGIN = 3.0      # mm, left each side of the centre piece


def _plane_meets_te(d, o, a):
    """|y|, mm, where the plane through o square to a (the right side's: y <
    0) crosses the trailing edge, in plan."""
    from sim import wing_mesh

    def f(ay):
        g = wing_mesh.section_geom(d, ay / 1e3)
        x_te = -(g[-2] + g[0]) * 1e3
        return (x_te - o[0]) * a[0] + (-ay - o[1]) * a[1]
    lo, hi = 0.0, 0.5 * d["span"] * 1e3
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def joint_y(d, L):
    """|y| of the joint between the centre piece and the wing panels, mm.
    With direct drive, where the face the elevon's inboard end turns against
    (square to the hinge) meets the trailing edge: the centre piece ends just
    past the servo and the elevon, which keeps it short standing on its joint
    face, and the nacelle goes on the panel, the motor lead channel crossing
    the joint.  Otherwise the outboard side of the motor nacelle, as built
    (60 + 5.5).  Either way no further out than the bed leaves the centre
    piece printable."""
    y = abs(L["motor"]["y"]) + 0.5 * BOOM_D
    if direct_drive(L):
        p, a, _, e0, _ = hinge_frame(d, 1)
        s_face = e0 - _dd_output_mm() + DD_FACE_GAP - SPAN_GAP
        y = _plane_meets_te(d, p + a * s_face, a) or y
        # ...but never through the cell's bay: behind a steeply swept hinge
        # that face meets the trailing edge close to the centreline
        y = max(y, bay_joint_min())
    return min(y, 0.5 * BED - BED_MARGIN)


def bay_joint_min():
    """The least |y| of the centre piece's joint, mm: outboard of the cell's
    bay and its wall, with room for the joint key's slot in the centre piece."""
    import airfoil.airfoil_model as am
    return (0.5 * am.BATTERY_WIDTH + am.BATTERY_SIDE_CLEARANCE) * 1e3 + TONGUE_MIN + TONGUE_WALL + CLEAR


def tip_split(d, L):
    """Whether each wing panel is cut again at the elevon's outboard end, into
    the panel ahead of the elevon and a tip (the winglet, and the recess for
    the elevon's outboard cone): the tip prints on that face, the recess
    opening on the bed, and slides on along the hinge axis, the cone's own.
    With direct drive."""
    return direct_drive(L)


def tip_plane(d, side):
    """(a point on it, its normal outboard along the hinge axis, the in-plane
    aft and up) for the cut between a panel and its tip: the face the
    elevon's outboard end turns against."""
    p, a, aft, _, e1 = hinge_frame(d, side)
    up = np.cross(a, aft)
    up = up / np.linalg.norm(up) * (1.0 if up[2] > 0 else -1.0)
    return p + a * (e1 + SPAN_GAP), a, aft, up


def _obb(center, axes, half):
    """An oriented box as cavities.json keeps it (mm): its centre, its
    three axes as rows, its half sizes along them."""
    return {"center": [float(v) for v in center],
            "axes": [[float(v) for v in ax] for ax in axes],
            "half": [float(v) for v in half]}


def tip_key(bd, d, L, side, R):
    """The key across the cut between a panel and its tip, and its slot, and
    the slot as an oriented box: (key, slot, obb) or (None, None, None).  As
    joint_key's, square to the cut (along the hinge axis, the way the tip
    slides on), ahead of the hinge socket and behind the leading edge,
    where the section across it is deepest."""
    o, a, aft, up = tip_plane(d, side)
    fwd = -aft
    ln, dp, ht = TONGUE
    c = TONGUE_CLEAR
    q = lambda t: o + fwd * t
    t_aft = R + HINGE_GAP + TONGUE_SOCKET_WALL + c + 0.5 * ln
    # where the cut's chord line leaves the leading edge
    ahead = lambda t: q(t)[0] + surface_le(d, abs(q(t)[1]))
    lo_, hi_ = 0.0, 300.0
    for _ in range(50):
        mid = 0.5 * (lo_ + hi_)
        lo_, hi_ = (lo_, mid) if ahead(mid) > 0 else (mid, hi_)
    t_fwd = lo_ - TONGUE_SOCKET_WALL - c - 0.5 * ln
    if t_fwd < t_aft:
        return None, None, None
    best = None
    for t in np.linspace(t_aft, t_fwd, 25):
        pts = [q(t + k * (0.5 * ln + c)) + a * s * dp for k in (-1, 0, 1) for s in (-1, 1)]
        lo, upz = surface_z(d, [p_[0] for p_ in pts], [p_[1] for p_ in pts])
        depth = float(np.min(upz - lo))
        if best is None or depth > best[0]:
            best = (depth, t, float(np.mean(0.5 * (lo + upz))))
    depth, t, zc = best
    h = min(ht, depth - 2 * (TONGUE_WALL + c))
    if h < 1.0:
        return None, None, None
    ctr = q(t)
    ctr = np.array([ctr[0], ctr[1], zc])
    yd = np.cross(a, fwd)
    plane = bd.Plane(origin=tuple(ctr), x_dir=tuple(fwd), z_dir=tuple(a))
    box = lambda g: bd.Location(plane) * bd.Box(ln + 2 * g, h + 2 * g, 2 * dp + 2 * g)
    return box(KEY_GROW), box(c), _obb(ctr, (fwd, yd, a), (0.5 * ln + c, 0.5 * h + c, dp + c))


def joint_key(bd, d, L, side, R):
    """One joint's key and its slot, (key, slot) or (None, None): a box
    TONGUE[1] into either part, centred on the joint, at the station along
    the joint's chord where the section is deepest -- behind the motor
    mount's socket and the motor lead channel where it crosses, ahead of the
    hinge socket -- as tall as that leaves TONGUE_WALL of skin over and under
    the slot, up to TONGUE[2].  The slot has TONGUE_CLEAR all round.  Also
    the slot as an oriented box (cavities.json): (key, slot, obb)."""
    from sim import components as comp
    yj = joint_y(d, L)
    sgn = 1.0 if side > 0 else -1.0
    y = -sgn * yj
    x_le = -surface_le(d, yj)
    p, a, aft, *_ = hinge_frame(d, side)
    s = (y - p[1]) / a[1]
    x_socket = (p + a * s)[0] + (R + HINGE_GAP)       # the socket's forward reach
    ln, dp, ht = TONGUE
    c = TONGUE_CLEAR
    sp = spigot()
    x_mount = L["motor"]["mountX"] - sp["flange"] - sp["depth"] - SOCKET_DEPTH_CLEAR
    if abs(abs(L["motor"]["y"]) - yj) > nacelle_max_radius() + dp + TONGUE_SOCKET_WALL + c:
        x_mount = x_le                                # the nacelle is not at the joint
    x_fwd = min(x_mount, x_le) - TONGUE_SOCKET_WALL - c - 0.5 * ln
    path = np.array(motor_lead_path(d, L, 1.0))     # (the left's may go round: the keys stay alike)
    for (xa, ya), (xb, yb) in zip(path[:-1], path[1:]):
        if min(abs(ya), abs(yb)) <= yj <= max(abs(ya), abs(yb)) and abs(yb - ya) > 1e-9:
            x_ch = xa + (xb - xa) * (yj - abs(ya)) / (abs(yb) - abs(ya))
            x_fwd = min(x_fwd, x_ch - 0.5 * motor_comb_width() - TONGUE_SOCKET_WALL - c - 0.5 * ln)
    x_aft = x_socket + TONGUE_SOCKET_WALL + c + 0.5 * ln
    if x_fwd < x_aft:
        return None, None, None
    # how far into the centre piece the servo's pocket leaves room for
    Tl = placements(d, L)["servo_level"]
    (px0, px1), (py0, py1) = comp.SERVO_BOXES["body"]
    near = np.array([_servo_point(Tl, (u, v, 0.0)) for u in (px0, px1) for v in (py0, py1)])
    room = yj - float(np.max(np.abs(near[:, 1]))) - TONGUE_POCKET_WALL - c
    best = None
    for xc in np.linspace(x_aft, x_fwd, 25):
        xs = [xc - 0.5 * ln - c, xc, xc + 0.5 * ln + c]
        lo, up = surface_z(d, xs * 2, [y - sgn * dp] * 3 + [y + sgn * dp] * 3)
        depth = float(np.min(up - lo))
        if best is None or depth > best[0]:
            best = (depth, xc, float(np.mean(0.5 * (lo + up))))
    depth, xc, zc = best
    h = min(ht, depth - 2 * (TONGUE_WALL + c))
    if h < 1.0:
        return None, None, None
    alongside = near[:, 0].min() - 0.5 * ln - c < xc < near[:, 0].max() + 0.5 * ln + c
    dp_in = max(min(dp, room), TONGUE_MIN) if alongside else dp
    # into the panel dp, into the centre piece dp_in; the joint at y
    y_mid = y + sgn * 0.5 * (dp_in - dp)
    box = lambda g: bd.Pos(xc, y_mid, zc) * bd.Box(ln + 2 * g, dp + dp_in + 2 * g, h + 2 * g)
    return box(KEY_GROW), box(c), _obb((xc, y_mid, zc), np.eye(3), (0.5 * ln + c, 0.5 * (dp + dp_in) + c, 0.5 * h + c))


# The nose split (a config's "printSplit": "nose"): the airframe is cut
# across the chord at the nacelles' fronts, the motor mounts' seat, into
# the nose ahead of it and the rest -- the centre and both panels in one
# piece, which prints standing on that face and on both nacelles' fronts
# (the spigots are glued on after) -- and the
# tips beyond the elevons as ever.  The cut face is mostly the FC pocket and
# the bay's mouth, the walls either side of them too thin to take a key's
# slot, so the two are lined up by a round dowel through each of the
# pocket's side walls: a hole in either part opening on its face (on the bed
# as both print), and a separate dowel.
NOSE_PIN = (2.0, 6.0)     # the dowel: radius, and how far into either part
NOSE_PIN_CLEAR = 0.15     # round the dowel in its holes, and past its ends
NOSE_PIN_WALL = 1.5       # the least material round a hole and past its end
NOSE_PIN_CHAMFER = 0.4    # on the dowel's ends and the holes' mouths


def nose_split(d):
    """Whether the airframe splits into the nose and the rest (the config's
    "printSplit": "nose") rather than into the centre piece and the panels."""
    return d.get("printSplit") == "nose"


def nose_x(L):
    """x of the cut between the nose and the rest, mm: the nacelles' front,
    where the motor mount's sleeve seats."""
    return nacelle_front(L)


def _x_section(bd, solid, x):
    """The solid's section at x as a shapely (multi)polygon in (y, z)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    sec = solid & (bd.Pos(x, 0, 0) * bd.Box(0.01, 2000.0, 2000.0))
    ring = lambda w: [(p.Y, p.Z) for e in w.edges()
                      for p in (e.position_at(t) for t in np.linspace(0.0, 1.0, 13)[:-1])]
    out = [Polygon(ring(f.outer_wire()), [ring(w) for w in f.inner_wires()]).buffer(0)
           for f in sec.faces() if abs(f.normal_at().X) > 0.9]
    return unary_union(out)


def nose_pins(bd, d, L, body):
    """The dowels across the nose cut and their holes: [(dowel, hole, the
    hole's oriented box in the rest, in the nose)], the right one then the
    left (its mirror), or [] where no spot leaves NOSE_PIN_WALL round them.
    Each where the material through both holes' depth, either side of the
    cut, is deepest round it: in the FC pocket's side wall, clear of the
    bay's mouth aft of the cut, which the bay cover's outline widens."""
    from shapely.geometry import box as sbox
    from shapely.ops import polylabel
    x0 = nose_x(L)
    r, dp = NOSE_PIN
    c = NOSE_PIN_CLEAR
    reach = dp + c + NOSE_PIN_WALL
    slab = body & (bd.Pos(x0, 0, 0) * bd.Box(2 * reach + 1.0, 2000.0, 2000.0))
    region = None
    for t in np.linspace(0.2, reach, 8):
        for sg in (-1.0, 1.0):
            s_ = _x_section(bd, slab, x0 + sg * t)
            region = s_ if region is None else region.intersection(s_)
    room = region.intersection(sbox(-1000.0, -1000.0, 0.0, 1000.0)).buffer(-(r + c + NOSE_PIN_WALL))
    if room.is_empty:
        print("nose split: no room for the dowels, none made")
        return []
    room = max(getattr(room, "geoms", [room]), key=lambda g: g.area)
    p = polylabel(room, 0.05)
    out = []
    for sgn in (1.0, -1.0):
        y, z = sgn * p.x, p.y
        ch = NOSE_PIN_CHAMFER
        rh = r + c
        # the hole, either way from the cut, with a chamfer at each mouth
        hole = _between(bd, (x0 - dp - c, y, z), (x0 + dp + c, y, z), rh)
        for sg in (-1.0, 1.0):
            hole = hole + _cone(bd, (x0 - sg * 0.01, y, z), (sg, 0.0, 0.0), rh + ch + 0.01, rh - 0.01, ch + 0.02)
        ln = dp - c
        dowel = _between(bd, (x0 - ln + ch, y, z), (x0 + ln - ch, y, z), r)
        for sg in (-1.0, 1.0):
            dowel = dowel + _cone(bd, (x0 + sg * (ln - ch), y, z), (sg, 0.0, 0.0), r, r - ch, ch)
        h = (0.5 * (dp + c), rh, rh)
        out.append((dowel, hole, _obb((x0 - 0.5 * (dp + c), y, z), np.eye(3), h),
                    _obb((x0 + 0.5 * (dp + c), y, z), np.eye(3), h)))
    return out


def _belly_box(bd, d, x0, x1, y0, y1, depth, below=2.0):
    """A pocket open to the belly over x0..x1, y0..y1 (mm), ``depth`` up
    from the highest point of the lower surface over it, and from ``below``
    under its lowest point."""
    xs, ys = np.meshgrid(np.linspace(x0, x1, 4), np.linspace(y0, y1, 4))
    lo, _ = surface_z(d, xs.ravel(), ys.ravel())
    z0, z1 = float(lo.min()) - below, float(lo.max()) + depth
    return bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0)


def _belly_groove(bd, d, pts, width, depth, step=2.0, mouth=0.0, up=None):
    """A groove ``width`` wide and ``depth`` deep into the belly along the
    plan polyline ``pts`` (mm), following the lower surface in steps, its
    mouth ``mouth`` narrower: lips SLOT_LIP up from the belly (_lip_sides,
    ``up`` print_up's function for the way it prints)."""
    out, lips = None, None
    for p0, p1 in zip(pts[:-1], pts[1:]):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
        v = p1 - p0
        n3 = np.array([-v[1], v[0], 0.0]) / np.linalg.norm(v)
        sides = _lip_sides(mouth, n3, None if up is None else up(0.5 * (p0 + p1)))
        for t0, t1 in zip(np.linspace(0, 1, n + 1)[:-1], np.linspace(0, 1, n + 1)[1:]):
            a, b = p0 + t0 * (p1 - p0), p0 + t1 * (p1 - p0)
            lo, _ = surface_z(d, [a[0], b[0]], [a[1], b[1]])
            z0, z1 = float(lo.min()) - 2.0, float(lo.max()) + depth
            ln = float(np.linalg.norm(b - a)) + 0.5 * width     # overlap the next step
            at = lambda c, h0, h1: (bd.Pos(*(0.5 * (a + b) + c * n3[:2]), 0.5 * (h0 + h1))
                                    * bd.Rot(0, 0, float(np.degrees(np.arctan2(v[1], v[0])))))
            seg = at(0.0, z0, z1) * bd.Box(ln, width, z1 - z0)
            out = seg if out is None else out + seg
            zl = min(float(lo.max()) + SLOT_LIP, z1 - 0.1)
            for sgn, w in zip((-1.0, 1.0), sides):
                if w > 0.0:
                    lp = at(sgn * 0.5 * (width - w), z0 - 0.01, zl) * bd.Box(ln + 0.02, w, zl - z0 + 0.01)
                    lips = lp if lips is None else lips + lp
    return out if lips is None else out - lips


def camera_pose(d):
    """Where the camera's pivot goes (CAD mm, (x, z) on the centreline): the
    lens face's centre on the nose's front contour when level, and on the
    lower skin at its lowest tilt (CAMERA_TILT[1]), so it sits flush with the
    outer skin at both ends of its travel."""
    import airfoil.airfoil_model as am
    fp = am.CAMERA_PIVOT * 1e3
    a = np.radians(am.CAMERA_TILT[1])
    xg = np.arange(3.0, -40.0, -0.05)
    lo, up = surface_z(d, xg, 0.0)

    def front(z):
        inside = np.nonzero((lo <= z) & (up >= z))[0]
        return float(xg[inside[0]]) if len(inside) else None

    def resid(z):
        xf = front(z)
        if xf is None:
            return None
        px = xf - fp
        xb, zb = px + fp * np.cos(a), z + fp * np.sin(a)
        return zb - float(surface_z(d, xb, 0.0)[0][0]), px

    zs = np.linspace(float(lo.min()) + 1.0, float(up.max()) - 1.0, 120)
    prev = None
    for z in zs:
        r = resid(z)
        if r is None:
            continue
        if prev is not None and np.sign(r[0]) != np.sign(prev[1][0]):
            # refine between prev and here
            za, zb_ = prev[0], z
            for _ in range(30):
                zm = 0.5 * (za + zb_)
                rm = resid(zm)
                if rm is None or np.sign(rm[0]) == np.sign(prev[1][0]):
                    za = zm
                else:
                    zb_ = zm
            zm = 0.5 * (za + zb_)
            return resid(zm)[1], zm
        prev = (z, r)
    return None


def camera_frame(L, d=None):
    """The camera's pose (CAD mm): {"pivot": (x, z), "sweep": its whole swept
    outline in the XZ plane over CAMERA_TILT with its clearance
    (airfoil_model.camera_sweep), "body_sweep": the body's alone, "barrel":
    the lens barrel's axis at each tilt (from the body's face to just past
    the lens), "barrel_r", "level": its outline level, "half": the body's
    pocket's half width}.  With the wing ``d``, placed by camera_pose (flush
    level and at its lowest tilt); else where the layout says."""
    import airfoil.airfoil_model as am
    pose = camera_pose(d) if d is not None else None
    if pose is not None:
        px, pz = pose
    else:
        px, pz = (1e3 * v for v in L["camera"]["pivot"])
    sw = am.camera_sweep() * 1e3
    pts = [(px - a, pz + u) for a, u in sw]
    w, c = am.CAMERA_SIZE[0] * 1e3, am.CAMERA_CLEAR * 1e3
    fp = am.CAMERA_PIVOT * 1e3
    outline = np.array(am.camera_outline()) * 1e3
    level = [(px + u, pz + z) for u, z in outline]
    # the body alone (behind the barrel) swept across the tilts: cut across
    # its width
    bl, br = (1e3 * v for v in am.CAMERA_BARREL)
    sx = fp - bl                                            # the body's front face
    hb = 0.5 * am.CAMERA_SIZE[1] * 1e3 + c
    body = np.array([(sx + 0.01, -hb), (sx + 0.01, hb), (fp - am.CAMERA_LENGTH * 1e3 - c, hb),
                     (fp - am.CAMERA_LENGTH * 1e3 - c, -hb)])
    # the barrel: round, and only its own swept path, so the nose closes on
    # the lens all round -- a half circle over it level, another under it at
    # its lowest tilt, and right up to its sides
    bodies, barrel = [], []
    for deg in np.linspace(*am.CAMERA_TILT, 10):
        a = np.radians(deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        bodies += [tuple(R @ q + (px, pz)) for q in body]
        barrel.append((tuple(R @ (sx, 0.0) + (px, pz)), tuple(R @ (fp + c + CAMERA_VIEW, 0.0) + (px, pz))))
    return {"pivot": (px, pz), "sweep": _hull(pts), "body_sweep": _hull(bodies),
            "barrel": barrel, "barrel_r": br + c, "level": level,
            "level_body": [(px + u, pz + z) for u, z in body],
            "half": 0.5 * w + c - CAMERA_SNUG, "width": w}


def _gps_spot(bd, d, L, cuts, bay_aft):
    """Where the GPS goes: behind the cell's bay, on or near the centreline,
    its recess and its lead's groove missing every other cut by GPS_WALL (the
    bay cover's latch behind the bay on the centreline, the motors' and
    servos' channels and pockets); the lead runs forward beside the latch
    into the bay.  The spot nearest the bay, then the centreline: ((x, y),
    lead path in plan), mm, or None."""
    gx, gy, gz = GPS
    c, w = BELLY_CLEAR, GPS_WALL
    y_lead = 0.5 * LATCH_W + 2 * w + 0.5 * LEAD_SLOT[0]   # a wall clear of the latch's cavity
    hinge_p, hinge_a, _, s_in, _ = hinge_frame(d, 1)
    x_first = bay_aft - 0.5 * gx - c - w
    for dx in np.arange(0.0, 60.0, 1.0):
        x = x_first - dx
        for y in (0.0, 3.0, -3.0, 6.0, -6.0):
            xs, ys = np.meshgrid([x - 0.5 * gx - c - w, x + 0.5 * gx + c + w],
                                 [y - 0.5 * gy - c - w, y + 0.5 * gy + c + w])
            lo, up = surface_z(d, xs.ravel(), ys.ravel())
            if float(np.min(up - lo)) < gps_height() + SKIN_MIN_MM:
                continue
            # clear of the elevon's socket, either side: aft of the hinge line
            # and on the elevon's side of its inboard end (square to the hinge)
            pts = np.column_stack([xs.ravel(), np.abs(ys.ravel()) * np.sign(hinge_p[1]),
                                   np.full(xs.size, hinge_p[2])])
            along = (pts - hinge_p) @ hinge_a
            hx = hinge_p[0] + (pts[:, 1] - hinge_p[1]) / hinge_a[1] * hinge_a[0]
            if np.any((pts[:, 0] < hx + 8.0) & (along > s_in - 8.0)):
                continue
            lead = [(x + 0.5 * gx + c + GPS_PAD_SLOT + GPS_LEAD_TAPER - 0.5, y_lead),
                    (bay_aft + 1.0, y_lead)]
            probe = (_belly_box(bd, d, x - 0.5 * gx - c - w, x + 0.5 * gx + c + w + GPS_PAD_SLOT,
                                y - 0.5 * gy - c - w, y + 0.5 * gy + c + w, gps_height() + w)
                     # the lead's groove up to the bay, not into it (the
                     # groove's steps overlap by half its width)
                     + _belly_groove(bd, d, [(x + 0.5 * gx + c + w + 0.5, y_lead),
                                             (bay_aft - 0.5 * (LEAD_SLOT[0] + 2 * w) - 0.5, y_lead)],
                                     LEAD_SLOT[0] + 2 * w, LEAD_SLOT[1] + SLOT_HOLD_GPS + w))
            pb = probe.bounding_box()
            hit = False
            for k in cuts:
                kb = k.bounding_box()
                if (kb.max.X < pb.min.X or kb.min.X > pb.max.X or kb.max.Y < pb.min.Y
                        or kb.min.Y > pb.max.Y or kb.max.Z < pb.min.Z or kb.min.Z > pb.max.Z):
                    continue
                if (probe & k).volume > 1e-3:
                    hit = True
                    break
            if not hit:
                return (float(x), float(y)), lead
    return None


SKIN_MIN_MM = 0.8


def gps_height():
    """The GPS module and its patch stacked, with their clearances, mm."""
    return GPS[2] + GPS_PATCH[2] + 2 * BELLY_CLEAR


def gps_cuts(bd, d, xg, yg, y_lead):
    """The GPS's recess at (xg, yg), mm: the patch's pocket let into the roof
    SKIN_MIN_MM under the upper surface over it, the module's under it open
    down to the belly, and at its forward edge (the pads') a GPS_PAD_GAP wide
    opening, full height, tapering over GPS_LEAD_TAPER at the belly into the
    lead's groove at y_lead.  ([cuts], the module's and patch's reference
    solids, the module's top z)."""
    from shapely.geometry import Polygon
    gx, gy, gz = GPS
    px_, py_, ph = GPS_PATCH
    c = BELLY_CLEAR
    xs, ys = np.meshgrid(np.linspace(xg - 0.5 * px_, xg + 0.5 * px_, 4),
                         np.linspace(yg - 0.5 * py_, yg + 0.5 * py_, 4))
    _, up = surface_z(d, xs.ravel(), ys.ravel())
    roof = float(up.min()) - SKIN_MIN_MM
    top = roof - ph - c                       # the module's top face (the patch's seat)
    xs, ys = np.meshgrid(np.linspace(xg - 0.5 * gx, xg + 0.5 * gx, 4),
                         np.linspace(yg - 0.5 * gy, yg + 0.5 * gy, 4))
    lo, _ = surface_z(d, xs.ravel(), ys.ravel())
    z0 = float(lo.min()) - 2.0
    box = lambda x0, x1, y0, y1, za, zb: bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (za + zb)) * bd.Box(
        x1 - x0, y1 - y0, zb - za)
    cuts = [box(xg - 0.5 * px_ - c, xg + 0.5 * px_ + c, yg - 0.5 * py_ - c, yg + 0.5 * py_ + c, top - 0.01, roof),
            box(xg - 0.5 * gx - c, xg + 0.5 * gx + c, yg - 0.5 * gy - c, yg + 0.5 * gy + c, z0, top)]
    # the pads' opening, then the taper into the lead's groove
    xe = xg + 0.5 * gx + c
    g2 = 0.5 * GPS_PAD_GAP
    # from the patch's pocket out: the pads are in the board's margin beside the patch
    cuts.append(box(xg + 0.5 * px_ + c - 0.5, xe + GPS_PAD_SLOT, yg - g2, yg + g2, z0, roof))
    x1 = xe + GPS_PAD_SLOT + GPS_LEAD_TAPER
    w2 = 0.5 * LEAD_SLOT[0]
    lo_t, _ = surface_z(d, [xe, x1], [yg, y_lead])
    zt = float(lo_t.max()) + LEAD_SLOT[1] + SLOT_HOLD_GPS
    xs0 = xe + GPS_PAD_SLOT - 0.5
    pts = [(xs0, yg - g2), (xs0, yg + g2), (x1, y_lead + w2), (x1, y_lead - w2)]
    taper = _prism(bd, bd.Plane.XY.offset(z0), pts, roof - z0)
    # ramping from the pads' height down to the groove's
    ramp = _xz_prism(bd, Polygon([(xs0, z0), (xs0, roof), (x1, zt), (x1, z0)]), 200.0)
    cuts.append(taper & ramp)
    ref = [bd.Pos(xg, yg, top - c - 0.5 * gz) * bd.Box(gx, gy, gz),
           bd.Pos(xg, yg, top + 0.5 * ph) * bd.Box(px_, py_, ph)]
    return cuts, ref, top
GPS_PLATE_HOLE = 0.3      # round the module in the FC plate's hole


def gps_over_fc(bd, d, L):
    """The GPS over the board (a layout "gps" with "onFc", pod_abs_v3:
    airfoil_model.GPS_ON_FC), on the centreline at its x: lying along the
    board's chord line, patch up, its patch in a pocket SKIN_MIN_MM under the
    upper surface and the module in a recess under that, open down into the
    FC pocket; it goes up into it from the belly through a hole in the lid
    (fc_plate_part).  Its pads' wires come down past its aft edge, through a
    GPS_PAD_GAP wide opening there.  {"cut": the recess (CAD mm), "hole": the
    lid's, "ref": [module, patch], "bottom": the module's underside in the
    board's frame (unpitched, mm)}."""
    fc = L["fc"]
    pv = _pivots(L)["fc"]
    deg = fc["pitchDeg"]
    P = _pitch(pv, deg)
    Pinv = np.linalg.inv(P)
    xg = L["gps"]["x"]
    gx, gy, gz = GPS
    px_, py_, ph = GPS_PATCH
    c = BELLY_CLEAR

    def roof(half_x, half_y):
        """The least height of the upper surface over a footprint about the
        GPS's centre, in the board's frame, less SKIN_MIN_MM."""
        u, v = np.meshgrid(np.linspace(-half_x, half_x, 5), np.linspace(-half_y, half_y, 5))
        z = []
        for du, dv in zip(u.ravel(), v.ravel()):
            # the world column through the point, back into the board's frame
            w = P @ np.array([xg + du, dv, pv[2], 1.0])
            _, up = surface_z(d, w[0], w[1])
            z.append((Pinv @ np.array([w[0], w[1], float(up[0]), 1.0]))[2])
        return min(z) - SKIN_MIN_MM
    patch_top = roof(0.5 * px_ + c, 0.5 * py_ + c)
    top = min(patch_top - ph - c, roof(0.5 * gx + c, 0.5 * gy + c))
    deep = _belly_z(d) - 3.0 - pv[2]
    box = lambda x0, x1, y0, y1, za, zb: bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (za + zb)) * bd.Box(
        x1 - x0, y1 - y0, zb - za)
    cut = (box(xg - 0.5 * px_ - c, xg + 0.5 * px_ + c, -0.5 * py_ - c, 0.5 * py_ + c, top - 0.01, top + ph + c)
           + box(xg - 0.5 * gx - c, xg + 0.5 * gx + c, -0.5 * gy - c, 0.5 * gy + c, pv[2] + deep, top)
           # the pads' wires, past its aft edge (the patch's side of the board) and down
           + box(xg - 0.5 * gx - c - GPS_PAD_SLOT, xg - 0.5 * px_ - c + 0.5,
                 -0.5 * GPS_PAD_GAP, 0.5 * GPS_PAD_GAP, pv[2] + deep, top + ph + c))
    h = 0.5 * gx + GPS_PLATE_HOLE
    hole = box(xg - h, xg + h, -h, h, pv[2] - 20.0, pv[2] + 40.0)
    bottom = top - c - gz
    ref = [bd.Pos(xg, 0.0, top - c - 0.5 * gz) * bd.Box(gx, gy, gz),
           bd.Pos(xg, 0.0, top + 0.5 * ph) * bd.Box(px_, py_, ph)]
    return {"cut": _pitched(bd, cut, pv, deg), "hole": _pitched(bd, hole, pv, deg),
            "ref": [_pitched(bd, r, pv, deg) for r in ref], "bottom": bottom}


def fc_plate_part(d, L, T):
    """The FC plate as printed, where the layout puts it: its mesh as a solid,
    with GPS_PLATE_HOLE's hole for a GPS over the board (gps_over_fc)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopoDS import TopoDS
    from sim import components as comp
    bd = _bd()
    tris = comp.transform(comp.read_stl(os.path.join(comp.DIR, "fc_plate.stl")), T["fc_plate"])
    sew = BRepBuilderAPI_Sewing(1e-4)
    for t in tris.reshape(-1, 3, 3):
        sew.Add(bd.Face(bd.Wire.make_polygon([tuple(map(float, q)) for q in t], close=True)).wrapped)
    sew.Perform()
    plate = bd.Solid(BRepBuilderAPI_MakeSolid(TopoDS.Shell(sew.SewedShape())).Solid())
    return plate - gps_over_fc(bd, d, L)["hole"]


LAST_PAYLOAD = None       # build()'s payload(), for main's report


def payload(d, L, wing, others=()):
    """The FPV payload's pockets, for a layout with a "vtx": {"cuts",
    "adds", "parts", "report", "reference"}.  ``others``: the body's other
    cuts, which the GPS keeps clear of.

      cavity   the camera's, the VTX's and the cell's pockets as one, open to
               the belly: no walls between them.
      camera   placed by camera_pose (the lens flush with the skin level and
               at its lowest tilt): its body's swept path across its width,
               its lens barrel's round, so the nose closes round the lens; a
               passage the body's section back into the VTX's pocket, which it
               goes in through; and on the pivot either side an M2 clearance
               hole through CAMERA_SCREW_WALL and a counterbore out through
               the side of the nose for the screw's head.
      VTX      a pocket in the cavity, the layout's box with VTX_CLEAR, a
               plate in its mouth flush with the belly (vtx_cover: a
               placeholder until the bay cover takes it in).
      lollipop an alcove off the cavity's left side beside the VTX, the head
               standing with its axis across the span.
      harness  a channel in the bay's roof over the cell, on the centreline,
               from the VTX's pocket to the board's (HARNESS_CHANNEL): the
               camera's and VTX's leads and the receiver's coax to the board
      dipole   a groove either side across the span, from the cavity's sides
               out to the arms' ends, DIPOLE_AFT ahead of the VTX pocket's aft
               end: the T's middle crosses the cavity.
      GPS      a recess in the belly behind the cell's bay, on or near the
               centreline, and its lead's groove forward beside the cover's
               latch into the bay, where they miss every other cut by
               GPS_WALL (_gps_spot)."""
    from shapely.geometry import Polygon
    import airfoil.airfoil_model as am
    bd = _bd()
    v, b = L["vtx"], L["battery"]
    cuts, adds, parts, ref = [], [], {}, {}
    belly = _belly_z(d)
    # --- camera
    cf = camera_frame(L, d)
    px, pz = cf["pivot"]
    half = cf["half"]
    cuts.append(_xz_prism(bd, Polygon(cf["body_sweep"]), half))
    for (xa, za), (xb, zb) in cf["barrel"]:
        cuts.append(_between(bd, (xa, 0.0, za), (xb, 0.0, zb), cf["barrel_r"]))
    # it goes in from behind, out of the cavity: level, lens first, through a
    # passage the body's own section straight back into the VTX's pocket
    # (no slot from the belly, so the nose closes round it underneath too)
    lb = np.array(cf["level_body"])
    zb0, zb1 = float(lb[:, 1].min()), float(lb[:, 1].max())
    x_body = float(lb[:, 0].max())
    x_cav = v["xFwd"] + VTX_CLEAR - 1.0
    if x_body > x_cav:
        cuts.append(bd.Pos(0.5 * (x_body + x_cav), 0, 0.5 * (zb0 + zb1))
                    * bd.Box(x_body - x_cav, 2 * half, zb1 - zb0))
    cam_back = min(p[0] for p in cf["sweep"])
    for s_ in (1.0, -1.0):
        wall = half + CAMERA_SCREW_WALL
        cuts.append(_between(bd, (px, s_ * (half - 0.5), pz), (px, s_ * (wall + 0.5), pz), M2_CLEAR_R))
        cuts.append(_between(bd, (px, s_ * wall, pz), (px, s_ * 200.0, pz), CAMERA_CBORE_R))
    # --- VTX, and the cavity joined up from the camera to the cell's bay
    vs = vtx_size_mm()
    vx0, vx1 = v["xAft"] - VTX_CLEAR, v["xFwd"] + VTX_CLEAR
    vy = 0.5 * vs[1] + VTX_CLEAR
    vtop = v["zFloor"] + vs[2] + VTX_CLEAR
    from sim import antenna_cad as ac
    y_v = ac.vtx_y(d)
    cuts.append(bd.Pos(0.5 * (vx0 + vx1), y_v, 0.5 * (belly + vtop))
                * bd.Box(vx1 - vx0, 2 * vy, vtop - belly))
    bay_fwd = b["xFwd"] + BAY_FWD
    for x0_, x1_, hw in ((bay_fwd - 1.0, vx0 + 1.0, min(vy, 0.5 * am.BATTERY_WIDTH * 1e3 + CLEAR)),
                         (vx1 - 1.0, cam_back + 1.0, half)):
        if x1_ > x0_:
            cuts.append(bd.Pos(0.5 * (x0_ + x1_), 0, 0.5 * (belly + vtop))
                        * bd.Box(x1_ - x0_, 2 * hw, vtop - belly))
    # --- the harness's way back to the board: a channel in the bay's roof
    # over the cell, on the centreline between the side channels, from the
    # VTX's pocket to the board's.  With the cell in it is a tunnel: the
    # camera's and the VTX's leads and the receiver's coax lie in it, held by
    # the cell.  Without it they could reach the board only under the cell
    # and up its side, in the bay's CLEAR (sim.harness found them there).
    hw_, hh_ = HARNESS_CHANNEL
    x0_, x1_ = L["fc"]["x"], vx0 + 1.0
    if x1_ > x0_:
        top_b = _cell_roof(L)
        ch = bd.Pos(0.5 * (x0_ + x1_), 0.0, top_b - 0.01) * bd.Box(
            x1_ - x0_, hw_, hh_ + 0.01, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        cuts.append(_pitched(bd, ch, _pivots(L)["battery"], b["pitchDeg"]))
    ant = ac.mounts(bd, d, L, wing, up=print_up(d, L)) if ac.config(d) else None
    if ant is not None:
        cuts += ant["cuts"]
        parts.update(ant["parts"])
        ref.update(ant["reference"])
        ref.update(_payload_ref(bd, d, L, cf))
        report = {"camera_pivot": [round(px, 2), round(pz, 2)], **ant["report"]}
        return {"cuts": cuts, "adds": adds, "parts": parts, "report": report, "reference": ref}
    g = VTX_COVER_GAP
    if v.get("onCell", 0.0) < 0.5:        # on the cell, the bay's cover is under it
        parts["vtx_cover"] = wing & (bd.Pos(0.5 * (vx0 + vx1), 0, 0.5 * (belly + v["zFloor"]))
                                     * bd.Box(vx1 - vx0 - 2 * g, 2 * (vy - g), v["zFloor"] - belly))
    # --- lollipop: an alcove off the cavity's left side, the head standing
    ld, lt = LOLLIPOP
    c = BELLY_CLEAR
    xl = 0.5 * (vx0 + vx1)
    yl = vy + 0.5 * lt + c
    lo, _ = surface_z(d, [xl - 0.5 * ld, xl, xl + 0.5 * ld], [yl] * 3)
    zl = float(lo.max())
    cuts.append(bd.Pos(xl, yl, 0.5 * (belly + zl + ld + 2 * c))
                * bd.Box(ld + 2 * c, lt + 2 * c + 1.0, zl + ld + 2 * c - belly))
    ref["lollipop"] = (bd.Pos(xl, yl, zl + c + 0.5 * ld) * bd.Rot(90, 0, 0)
                       * bd.Cylinder(0.5 * ld, lt))
    # --- dipole: grooves out from the cavity's sides
    up = print_up(d, L)
    xd = vx0 + DIPOLE_AFT
    w_, dp = DIPOLE_SLOT
    for s_ in (1.0, -1.0):
        cuts.append(_belly_groove(bd, d, [(xd, s_ * (vy - 0.5)), (xd, s_ * (DIPOLE_HALF + 1.0))],
                                  w_, dp + SLOT_HOLD, mouth=SLOT_MOUTH["dipole"], up=up))
    # --- GPS
    found = _gps_spot(bd, d, L, list(others) + cuts, b["xAft"] - BAY_AFT)
    spot = None if found is None else found[0]
    gx, gy, gz = GPS
    if spot is not None:
        xg, yg = spot
        gcuts, gref, _ = gps_cuts(bd, d, xg, yg, found[1][0][1])
        cuts += gcuts
        cuts.append(_belly_groove(bd, d, found[1], LEAD_SLOT[0],
                                  LEAD_SLOT[1] + SLOT_HOLD_GPS, mouth=SLOT_MOUTH["gps"], up=up))
        ref["gps"] = gref[0] + gref[1]
    # --- what goes in, for the sections
    ref.update(_payload_ref(bd, d, L, cf))
    _, up = surface_z(d, [p[0] for p in cf["sweep"]], 0.0)
    report = {"camera_pivot": [round(px, 2), round(pz, 2)],
              "camera_skin_left": round(float(np.min(up - SKIN_MIN_MM - np.array([p[1] for p in cf["sweep"]]))), 2),
              "dipole_x": round(xd, 2),
              "gps": None if spot is None else [round(spot[0], 2), round(spot[1], 2)],
              "lollipop": [round(xl, 2), round(yl, 2)]}
    return {"cuts": cuts, "adds": adds, "parts": parts, "report": report, "reference": ref}


def _payload_ref(bd, d, L, cf):
    """The camera, level and at its lowest tilt, and the VTX where they sit."""
    from shapely.geometry import Polygon
    import airfoil.airfoil_model as am
    from sim import antenna_cad as ac
    v, vs = L["vtx"], vtx_size_mm()
    px, pz = cf["pivot"]
    # the camera as it is: its body a box, its lens barrel round
    cam = _xz_prism(bd, Polygon(np.array(cf["level_body"])), 0.5 * cf["width"])
    (xa, za), _ = cf["barrel"][0]
    cam = cam + _between(bd, (xa, 0.0, za), (px + am.CAMERA_PIVOT * 1e3, 0.0, pz), 1e3 * am.CAMERA_BARREL[1])
    return {"camera": cam, "camera_down": _pitched(bd, cam, (px, 0.0, pz), am.CAMERA_TILT[1]),
            "vtx": bd.Pos(0.5 * (v["xAft"] + v["xFwd"]), ac.vtx_y(d), v["zFloor"] + 0.5 * vs[2]) * bd.Box(*vs)}


def am_const(name):
    import airfoil.airfoil_model as am
    return getattr(am, name)


def vtx_size_mm():
    """airfoil_model.VTX_SIZE, mm."""
    return tuple(1e3 * v for v in am_const("VTX_SIZE"))


def _cut_pieces(pieces, cuts):
    """Each piece less the cuts whose boxes reach it, the pieces side by side
    in threads.  The plainest cuts first: OCC hung on a servo notch once the
    motor leads' channels (~850 faces each) had been cut beside it."""
    from concurrent.futures import ThreadPoolExecutor
    bd = _bd()
    cuts = sorted(cuts, key=lambda c: len(c.faces()))
    boxes = [c.bounding_box() for c in cuts]

    def one(piece):
        for c, k in zip(cuts, boxes):
            p = piece.bounding_box()
            if (k.min.X < p.max.X and k.max.X > p.min.X and k.min.Y < p.max.Y and k.max.Y > p.min.Y
                    and k.min.Z < p.max.Z and k.max.Z > p.min.Z):
                piece = piece - c
        # crumbs cut loose where two leads' slots cross
        whole = [s for s in piece.solids() if s.volume > 1.0]
        if len(whole) < len(piece.solids()):
            piece = whole[0] if len(whole) == 1 else bd.Compound(whole)
        return piece
    with ThreadPoolExecutor(len(pieces)) as ex:
        return dict(zip(pieces, ex.map(one, pieces.values())))


def build(d, L=None, R=None, cavities=None):
    """{part name: solid}, CAD frame, mm: the centre piece, the two wing
    panels (and their tips, tip_split) and the two elevons, and the hardware
    printed with them.  ``cavities``, a dict, gets {part: [oriented box]}
    round the cavities that print bridged, without support (cavities.json:
    the joint keys' slots, the elevon's horn pocket, the motor mount's
    socket, the hinge cones' recesses)."""
    cav = {} if cavities is None else cavities
    hold = lambda part, box: cav.setdefault(part, []).append(box)
    bd = _bd()
    L = layout(d) if L is None else L
    T = placements(d, L)
    R = knuckle_radius(d) if R is None else R
    wing = wing_solid(d)
    # the surfaces the channels follow are the nacelles' too: the motor
    # leads run along their keels
    nacelled = with_nacelles(d, L, wing)
    global _SURF
    _SURF = (d, nacelled)
    chan = []
    cuts, adds = body_cuts_and_adds(d, L, T, chan)
    global LAST_PAYLOAD
    pl = payload(d, L, wing, cuts) if "vtx" in L else None
    LAST_PAYLOAD = pl
    if pl is not None:
        cuts, adds = cuts + pl["cuts"], adds + pl["adds"]
    body = nacelled
    for a in adds:
        body = body + a
    parts = {}
    dd = direct_drive(L)
    for name, side in (("elevon_right", 1), ("elevon_left", -1)):
        pv = pivots(d, side)
        if dd:
            # on to the servo's face, pressed over its horn: the servo is the
            # inboard bearing, no cone there; the outboard cone as ever
            dp = dd_parts(d, L, T, side)
            el, socket = elevon_tools(d, side, R, s_in=dp["elevon_from"])
            parts[name] = (wing & el) - dp["horn"] + pv["elevon_add_out"]
            body = body - socket - pv["body_cut_out"]
            continue
        el, socket = elevon_tools(d, side, R)
        *_, s_tab, _ = linkage(d, L, T, side)
        hrn, _ = horn(d, side, s_tab, L["horn"]["x"], L["horn"]["y"])
        # the rod's run passes the tab, and swings up under the elevon's nose
        body_ = wing & el
        for c_ in elevon_relief(d, L, T, side):
            body_ = body_ - c_
        parts[name] = body_ + pv["elevon_add"] + hrn + pv["elevon_add_out"]
        body = body - socket - pv["body_cut"] - pv["body_cut_out"]
        s_run = linkage(d, L, T, side)[1]
        for n_ in horn_notch(d, side, s_tab, L["horn"]["x"], L["horn"]["y"], d["elevonMaxDeg"],
                             -np.sign(s_run - s_tab) * (ROD_STUB + ROD_R + 0.2)):
            body = body - n_
    nose = nose_split(d)
    yj = joint_y(d, L)
    big = 1000.0
    if nose:
        for c in cuts:
            body = body - c
    else:
        # split first, each piece cut only by what reaches it: on the whole
        # wing every cut meets every face the others left (minutes and
        # gigabytes)
        spans = {"fuselage": (-yj, yj), "wing_right": (-big, -yj), "wing_left": (yj, big)}
        split = _cut_pieces({k: body & (bd.Pos(0, 0.5 * (y0 + y1), 0) * bd.Box(2 * big, y1 - y0, 2 * big))
                             for k, (y0, y1) in spans.items()}, cuts)
    # the panels over the servos, with the channels that pass under them
    for name, side in (("servo_cover_right", 1), ("servo_cover_left", -1)):
        if dd:
            cov = dd_parts(d, L, T, side)["cover"]
            region = cov[0]
            for c_ in cov[1:]:
                region = region + c_
            panel = wing & region
            if servo_deep(d, L):
                from sim import antenna_cad as ac
                plan = ac._plan(bd, servo_tongue(d, L, side, T), _belly_z(d) - 3.0, 15.0)
                panel = panel + ((wing & plan) - bd.Pos(0, 0, SERVO_DEEP[2]) * wing)
            for c_ in _covers_slots(d, L, T, side) + dd_parts(d, L, T, side)["holes"]:
                panel = panel - c_
            parts[name] = panel
            continue
        parts[name] = servo_cover(d, L, T, side, wing, _covers_slots(d, L, T, side)
                                  + [rod_groove(d, L, T, side)[0]])
    # the pieces: the centre, a panel either side, and with tip_split a tip
    # beyond each panel; or with nose_split the nose, the rest (the centre
    # and both panels in one: "body") and the tips
    if nose:
        x0 = nose_x(L)
        ahead = bd.Pos(x0 + 0.5 * big, 0, 0) * bd.Box(big, big, big)
        rest = body - ahead
        parts["nose"] = body & ahead
        for (dowel, hole, b_rest, b_nose), lr in zip(nose_pins(bd, d, L, body), ("right", "left")):
            rest, parts["nose"] = rest - hole, parts["nose"] - hole
            parts[f"nose_pin_{lr}"] = dowel
            hold("body", b_rest)
            hold("nose", b_nose)
    else:
        parts["fuselage"] = split["fuselage"]
    parts["bay_cover"] = bay_cover(d, L, T, wing)
    if L.get("gps", {}).get("onFc"):
        parts["fc_plate"] = fc_plate_part(d, L, T)
    parts["motor_mount_right"], parts["motor_mount_left"] = motor_mount(d, L, 1), motor_mount(d, L, -1)
    parts["motor_spigot_right"], parts["motor_spigot_left"] = motor_spigot(L, 1), motor_spigot(L, -1)
    # the wire channels and the latch's cavity, to whichever pieces they reach
    for box in chan:
        c_, ax_, h_ = (np.asarray(box[k]) for k in ("center", "axes", "half"))
        if nose:
            ex = float(np.abs(ax_[:, 0]) @ h_)
            if c_[0] - ex < x0:
                hold("body", box)
            if c_[0] + ex > x0:
                hold("nose", box)
            continue
        ey = float(np.abs(ax_[:, 1]) @ h_)
        if abs(c_[1]) - ey < yj:
            hold("fuselage", box)
        if abs(c_[1]) + ey > yj:
            hold("wing_right" if c_[1] < 0 else "wing_left", box)
    # the nacelles, to print stronger: to whichever pieces they reach
    for side in (1, -1):
        box = nacelle_reinforce_box(d, L, side)
        c_, h_ = np.asarray(box["center"]), np.asarray(box["half"])
        if nose:
            hold("body", box)
            if c_[0] + h_[0] > x0 + 0.5:
                hold("nose", box)
            continue
        if abs(c_[1]) - h_[1] < yj:
            hold("fuselage", box)
        if abs(c_[1]) + h_[1] > yj:
            hold("wing_right" if c_[1] < 0 else "wing_left", box)
    for name, side in (("wing_right", 1), ("wing_left", -1)):
        sgn = 1.0 if side > 0 else -1.0
        lr = name.split("_")[1]
        if nose:
            name, panel = "body", rest
        else:
            panel = split[name]
            key, slot, box = joint_key(bd, d, L, side, R)
            if key is not None:
                panel = panel - slot
                parts["fuselage"] = parts["fuselage"] - slot
                parts[f"joint_key_{lr}"] = key
                hold("fuselage", box)
                hold(name, box)
        # the motor mount's socket
        hold(f"motor_mount_{lr}", motor_socket_box(L, side))
        o, a, aft, up = tip_plane(d, side)
        r0, _, h_ = PIVOT
        cone = _obb(o + a * 0.5 * (h_ + PIVOT_CLEAR - SPAN_GAP), (a, aft, up),
                    (0.5 * (SPAN_GAP + h_ + PIVOT_CLEAR), r0 + PIVOT_CLEAR, r0 + PIVOT_CLEAR))
        if tip_split(d, L):
            beyond = _halfspace_box(bd, o, aft, a, up)
            tip = panel & beyond
            panel = panel - beyond
            key, slot, box = tip_key(bd, d, L, side, R)
            if key is not None:
                panel, tip = panel - slot, tip - slot
                parts[f"tip_key_{lr}"] = key
                hold(name, box)
                hold(f"wingtip_{lr}", box)
            parts[f"wingtip_{lr}"] = tip
            hold(f"wingtip_{lr}", cone)
        else:
            hold(name, cone)
        if dd:
            hold(f"elevon_{lr}", dd_parts(d, L, T, side)["horn_box"])
        if nose:
            rest = panel
        else:
            parts[name] = panel
    if nose:
        parts["body"] = rest
    if pl is not None:
        parts.update(pl["parts"])
        if "antenna_cover" in parts:                # the left motor's leads cross it
            for c_ in _covers_slots(d, L, T, -1):
                parts["antenna_cover"] = parts["antenna_cover"] - c_
    return parts


def motor_socket_box(L, side):
    """The keyed socket in the motor mount's sleeve, as an oriented box
    (motor_mount)."""
    sp = spigot()
    m = L["motor"]
    sgn = 1.0 if side > 0 else -1.0
    y = sgn * m["y"]
    boom_front = m["mountX"] - sp["flange"]
    sh = sp["shaft"]
    yz = np.array([(y + sgn * (yy - sh[0]), m["z"] + (zz - sh[1])) for yy, zz in sp["yz"]])
    lo = np.array([nacelle_front(L), *(yz.min(0) - SPIGOT_CLEAR)])
    hi = np.array([boom_front, *(yz.max(0) + SPIGOT_CLEAR)])
    return _obb(0.5 * (lo + hi), np.eye(3), 0.5 * (hi - lo))


def _covers_slots(d, L, T, side):
    """The servo channel, where it runs into the panel's recess."""
    from sim import components as comp
    bd = _bd()
    sgn = 1.0 if side > 0 else -1.0
    Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo"]
    import airfoil.airfoil_model as am
    bw = 0.5 * BAY_W
    top = (L["battery"]["zFloor"] + am.BATTERY_THICKNESS * 1e3 + CLEAR + am.BATTERY_LEAD_HEIGHT * 1e3
           + SLOT_HOLD)
    if servo_deep(d, L):                              # the servo's passes over the panel
        return motor_channels(bd, d, L, T, sgn, _belly_z(d) - 3.0, top, bw, Ts)
    return lead_channels(bd, d, L, T, sgn, _belly_z(d) - 3.0, top, top, bw, Ts)


def motor_solid(side=1):
    """The motor from its drawing, mount face at the origin, shaft along +x
    (mm), and its prop disk: {"motor": solid, "bell": the spinning bell,
    "prop": the disk swept by the blades, at its mid-plane}.  The right
    motor's; side=-1 for the left, its mirror."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    bd = _bd()
    sp = spigot()
    ax = bd.Plane.YZ                                   # normal +x
    cyl = lambda r, x0, x1: bd.Pos(x0, 0, 0) * bd.Rot(0, 90, 0) * bd.Cylinder(
        r, x1 - x0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    bell_r = 0.5 * am.MOTOR_BELL_DIAMETER * 1e3
    length = am.MOTOR_LENGTH * 1e3
    rear = am.MOTOR_BELL_REAR * 1e3
    proud = am.MOTOR_SHAFT_PROUD * 1e3
    # base: the rounded triangle round the screws, and the lead pads' tab
    flip = -1.0 if side < 0 else 1.0
    base = _prism(bd, ax, [(flip * py, pz) for py, pz in base_outline(sp["screws"], BASE_PLATE[0])],
                  BASE_PLATE[1])
    for dy, dz in sp["screws"]:
        base = base - bd.Pos(0, flip * dy, dz) * cyl(0.7, -0.1, 1.1)
    base = base + _prism(bd, ax, [(flip * py, pz) for py, pz in pad_outline()], 1.0)
    stator = cyl(5.0, 1.0, rear)
    bell = cyl(bell_r, rear, length)
    shaft = cyl(0.75, -0.8, length + proud)
    hub = cyl(2.5, length, length + proud)
    disk_x = am.MOTOR_BODY_LENGTH * 1e3
    prop = cyl(0.5 * am.PROP_DIAMETER * 1e3, disk_x - 0.25, disk_x + 0.25)
    return {"motor": base + stator + bell + shaft + hub, "bell": bell, "prop": prop}


def motors(L):
    """Each side's motor solids, placed: {"right"/"left": motor_solid()}."""
    bd = _bd()
    m = L["motor"]
    out = {}
    for name, sgn in (("right", 1.0), ("left", -1.0)):
        loc = bd.Pos(m["mountX"], sgn * m["y"], m["z"])
        out[name] = {k: loc * v for k, v in motor_solid(int(sgn)).items()}
    return out


def motor_clearance(d, L, loft=None):
    """What the motors clear the wing by, mm: the spinning bell and the prop
    disk (a 0.5 mm slab on its mid-plane; the blades' own thickness comes
    off this) to the wing's own surface, nacelles left out, and the disk's
    axial gap ahead of the leading edge at the motor's station.  Touching or
    overlapping reads zero."""
    loft = wing_solid(d) if loft is None else loft
    m0 = L["motor"]
    import airfoil.airfoil_model as am
    disk_x = m0["mountX"] + am.MOTOR_BODY_LENGTH * 1e3
    out = {}
    for name, m in motors(L).items():
        out[name] = {
            "bell_to_wing": round(m["bell"].distance_to(loft), 2),
            "prop_disk_to_wing": round(m["prop"].distance_to(loft), 2),
            "prop_disk_ahead_of_le": round(disk_x + surface_le(d, abs(m0["y"])), 2),
            # the back of the radial screws' head pockets ahead of the leading
            # edge, at its most forward across the nacelle
            "radial_screws_ahead_of_le": round(
                m0["mountX"] - am.MOTOR_RADIAL_SCREW_AFT * 1e3
                + min(surface_le(d, abs(m0["y"]) + dy) for dy in (-nacelle_max_radius(), 0.0, nacelle_max_radius())), 2),
        }
    return out


# --- the hardware, and whether it fits ---------------------------------------------


def hardware_meshes(d, L=None):
    """{name: triangles, mm} for the printed hardware and the reference
    components, where this layout puts them (both sides).  The motors are
    built from their drawing instead (motor_solid)."""
    from sim import components as comp
    L = layout(d) if L is None else L
    T = placements(d, L)
    out = {}
    for name in ("battery", "fc", "fc_plate"):
        out[name] = comp.transform(comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), T[name])
    for name, t in (("motor_mount", T["motor_mount"]), ("servo", T["servo"]),
                    ("servo_horn", T["servo_horn"])):
        right = comp.transform(comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), t)
        out[f"{name}_right"], out[f"{name}_left"] = right, comp.mirror_y(right)
    return out


def fit_report(d, L=None):
    """Room round each component, mm: the skin left over its pocket
    (``roof``: the part's top plus CLEAR to the upper surface; for the
    board, over the lid's diamond and over the window its tallest parts
    stand through) and under it (``floor``, negative where it hangs below
    the belly), at the worst point, sampled on the surfaces the wing is
    lofted through."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    L = layout(d) if L is None else L
    T = placements(d, L)
    b, fc, s = L["battery"], L["fc"], L["servo"]
    rep = {}

    pv = _pivots(L)

    def room(name, xy, z0, z1):
        # bottom and top along the item's pitch, through its pivot
        rise = (xy[:, 0] - pv[name][0]) * np.tan(np.radians(L[name]["pitchDeg"]))
        lo, up = surface_z(d, xy[:, 0], xy[:, 1])
        r = {"roof": round(float(np.min(up - z1 - CLEAR - rise)), 2),
             "floor": round(float(np.min(z0 + rise - lo)), 2)}
        rep[name] = {k: min(v, rep.get(name, {}).get(k, v)) for k, v in r.items()}

    g = np.linspace(0.0, 1.0, 7)
    bw = 0.5 * am.BATTERY_WIDTH * 1e3
    xy = np.array([(b["xAft"] + u * (b["xFwd"] - b["xAft"]), v) for u in g for v in (-bw, 0.0, bw)])
    room("battery", xy, b["zFloor"], b["zFloor"] + am.BATTERY_THICKNESS * 1e3)
    # the board's lid, the whole diamond of it
    rd = FC_LID_HALF
    side = FC_LID_OFFSET * float(fc.get("plugSide", 1))      # +: to the left
    xy = np.array([(fc["x"] + u, side + v) for u in np.linspace(-rd, rd, 9) for v in np.linspace(-rd, rd, 9)
                   if abs(u) + abs(v) <= rd + 1e-9])
    room("fc", xy, fc["zFloor"], fc["zFloor"] + am.FC_LID_TOP * 1e3)
    (bx0, bx1), (by0, by1) = comp.SERVO_BOXES["body"]
    xy = np.array([_servo_point(T["servo_level"], (bx0 + u * (bx1 - bx0), by0 + v * (by1 - by0), 0.0))[:2]
                   for u in g for v in g])
    if direct_drive(L):
        # the box's own top and bottom faces, wherever they are
        hd = comp.SERVO_HALF_DEPTH
        pts = np.array([[_servo_point(T["servo"], (bx0 + u * (bx1 - bx0), by0 + v * (by1 - by0), z))
                         for u in g for v in g] for z in (-hd, hd)])
        lo, up = surface_z(d, pts[0, :, 0], pts[0, :, 1])
        zz = pts[:, :, 2]
        rep["servo"] = {"roof": round(float(np.min(up - zz.max(0) - CLEAR)), 2),
                        "floor": round(float(np.min(zz.min(0) - lo)), 2)}
    else:
        room("servo", xy, s["zFloor"], s["zFloor"] + 2 * comp.SERVO_HALF_DEPTH)
    rep["fc"]["stacked"] = bool(fc.get("stacked", 1.0) >= 0.5)
    rep["layout"] = L["source"]
    return rep


def _stl_closed(path):
    """Whether a binary STL is closed: every edge shared by exactly two
    triangles."""
    with open(path, "rb") as f:
        f.seek(80)
        n = int(np.frombuffer(f.read(4), np.uint32)[0])
        rec = np.frombuffer(f.read(50 * n), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    _, idx = np.unique(np.round(rec["v"].reshape(-1, 3), 5), axis=0, return_inverse=True)
    tri = idx.reshape(-1, 3)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(count == 2))


STL_FINE_TOLERANCE = 1e-4      # mm


def export_closed_stl(bd, solid, path):
    """The STL at build123d's tolerance, or finer where that leaves it open:
    pod_abs's winglet ends, a 15 mm chord at 20%, tessellate with a gap at
    the default and close at STL_FINE_TOLERANCE (twice the triangles)."""
    bd.export_stl(solid, path)
    if not _stl_closed(path):
        bd.export_stl(solid, path, tolerance=STL_FINE_TOLERANCE)
        if not _stl_closed(path):
            print(f"warning: {os.path.basename(path)} is not closed even at {STL_FINE_TOLERANCE} mm")


SPLIT_PIECES = {"fuselage", "wing_left", "wing_right", "joint_key_left", "joint_key_right",
                "nose", "body", "nose_pin_left", "nose_pin_right"}


def export(parts, out_dir, hardware=None, fit=None, L=None, d=None, cavities=None):
    bd = _bd()
    from sim import components as comp
    os.makedirs(out_dir, exist_ok=True)
    # the other split's pieces, from an earlier run (sim.orca_project takes
    # every piece it finds)
    for name in SPLIT_PIECES - set(parts):
        path = os.path.join(out_dir, f"{name}.stl")
        if os.path.exists(path):
            os.remove(path)
    for name, solid in parts.items():
        export_closed_stl(bd, solid, os.path.join(out_dir, f"{name}.stl"))
    bd.export_step(bd.Compound(children=list(parts.values())),
                   os.path.join(out_dir, "airframe.step"))
    ref = os.path.join(out_dir, "reference")
    if hardware:
        os.makedirs(ref, exist_ok=True)
        printed = {"fc_plate", "motor_mount_left", "motor_mount_right"}
        for name, tris in hardware.items():
            if name in parts:                       # built here
                continue
            sub = "" if name in printed else "reference"
            comp.write_stl(os.path.join(out_dir, sub, f"{name}.stl"), tris)
    if L is not None:
        os.makedirs(ref, exist_ok=True)
        solids = []
        T = placements(d, L)
        for name, side in ((("rod_right", 1), ("rod_left", -1)) if not direct_drive(L) else ()):
            start, s_h, _, s_tab, s_hole = linkage(d, L, T, side)
            _, e_hole = horn(d, side, s_tab, L["horn"]["x"], L["horn"]["y"])
            a = hinge_frame(d, side)[1]
            run_end = e_hole + a * (s_h - s_tab)
            past = 0.5 * HORN["plate"] + ROD_STUB
            rod = (_between(bd, start, run_end, ROD_R)
                   + _between(bd, start, s_hole - (start - s_hole) / np.linalg.norm(start - s_hole) * ROD_STUB, ROD_R)
                   + _between(bd, run_end, e_hole - a * np.sign(s_h - s_tab) * past, ROD_R))
            bd.export_stl(rod, os.path.join(ref, f"{name}.stl"))
            solids.append(rod)
        for side, m in motors(L).items():
            bd.export_stl(m["motor"], os.path.join(ref, f"motor_{side}.stl"))
            bd.export_stl(m["prop"], os.path.join(ref, f"prop_disk_{side}.stl"))
            solids += [m["motor"], m["prop"]]
        bd.export_step(bd.Compound(children=solids), os.path.join(ref, "motors.step"))
        if L.get("gps", {}).get("onFc"):
            g = gps_over_fc(bd, d, L)["ref"]
            bd.export_stl(g[0] + g[1], os.path.join(ref, "gps.stl"))
    if fit is not None:
        with open(os.path.join(out_dir, "fit.json"), "w") as f:
            json.dump(fit, f, indent=1)
    if cavities is not None:
        with open(os.path.join(out_dir, "cavities.json"), "w") as f:
            json.dump(cavities, f, indent=1)


BAY_TEST_MARGIN = (4.0, 2.0)  # mm of the centre piece kept round the bay cover: fore
                          # and aft, and either side (more cuts into the fillet where
                          # the lofts meet, and its tessellation comes out open)


def bay_test(parts):
    """A test print of the bay alone: the centre piece cut down to
    BAY_TEST_MARGIN round the bay cover (the FC pocket, the battery bay, the
    lips' grooves and the latch), and the cover to fit to it."""
    bd = _bd()
    bb = parts["bay_cover"].bounding_box()
    mx, my = BAY_TEST_MARGIN
    crop = bd.Pos(0.5 * (bb.min.X + bb.max.X), 0.5 * (bb.min.Y + bb.max.Y), 0.0) * bd.Box(
        bb.max.X - bb.min.X + 2 * mx, bb.max.Y - bb.min.Y + 2 * my, 200.0)
    if "fuselage" not in parts:                     # nose_split: the bay spans the cut
        return {"bay_test_body": (parts["nose"] & crop) + (parts["body"] & crop),
                "bay_cover": parts["bay_cover"]}
    return {"bay_test_body": parts["fuselage"] & crop, "bay_cover": parts["bay_cover"]}


def use_components(d):
    """A config's own hardware (its "components", which the FPV cruiser
    writes): its cell, motor and payload sizes set on airfoil_model, which
    the pockets are cut from, its motor's screw pattern (MOTOR_MOUNT) and
    its nacelle (BOOM_D).  The as-built's without one."""
    global MOTOR_MOUNT, BOOM_D
    import airfoil.airfoil_model as am
    c = d.get("components", {})
    for k, v in c.get("constants", {}).items():
        setattr(am, k, tuple(v) if isinstance(v, list) else v)
    MOTOR_MOUNT = c.get("motorMount")
    BOOM_D = am.BOOM_DIAMETER * 1e3


TEST_MARGIN = 4.0         # mm of airframe kept round a feature in its test print
BELLY_SLAB = 6.0          # the belly test's slab, up from the lower surface
# The channel coupons (channel_coupons): one strip per channel type and sweep,
# each a row of short channels of that type's width, numbered by tally lines
# on the back behind each one (1 to 5, in the order below)
COUPON_MOUTHS = (0.0, 0.2, 0.3, 0.4, 0.6)   # mm narrower at the mouth, at SLOT_HOLD
COUPON_HOLDS = (0.4, 0.8, 1.2)              # mm deeper than the wire, at SLOT_MOUTH
COUPON_LEN = 12.0         # each channel's length (the strip's height, or its length
                          # for a channel that runs level as it prints)
COUPON_WALL = (5.0, 2.5)  # between neighbouring channels: up through the layers (room
                          # behind for the tally lines), and level (lines along it)
COUPON_BACK = 1.2         # behind the deepest channel, as SLOT_SKIN
COUPON_TALLY = (0.5, 0.4, 1.0)   # the back's tally lines: wide, deep, apart
COUPON_FOOT = (3.0, 2.0)  # a level channel's strip stands tall: a foot this much
                          # wider either side, and thick, under it
# channel type: (its slot (width, the wire's depth), whether it runs level as
# it prints: the battery lead's along the bay, in a span-vertical centre piece;
# the rest run up through the layers)
COUPON_TYPES = {"motor": (MOTOR_SLOT, False), "servo": (SERVO_SLOT, False),
                "battery": ((LEAD_CHANNEL_W, None), True), "gps": (LEAD_SLOT, False),
                "dipole": (DIPOLE_SLOT, False)}


def channel_coupons():
    """Coupons to pick the channels' press fits on: {name: solid}, as they
    print (z up), small strips each with a row of short channels of one type
    (COUPON_TYPES) cut into its front, the mouths' lips as the airframe's
    (_lip_sides, the way the channel prints: a level channel's all on its
    lower wall).  <type>_mouths sweeps COUPON_MOUTHS at SLOT_HOLD,
    <type>_depths COUPON_HOLDS at the type's SLOT_MOUTH; behind channel k on
    the back, k tally lines.  Channel 1 is at the strip's end with the
    chamfered top corner, or for a level channel's strip (standing on a foot,
    twice COUPON_LEN long, the channels one over another) the lowest.  The
    battery lead's depth is airfoil_model.BATTERY_LEAD_HEIGHT's."""
    import airfoil.airfoil_model as am
    bd = _bd()
    zup = np.array([0.0, 0.0, 1.0])
    tw, td, tp = COUPON_TALLY
    out = {}
    for kind, ((w, wire), level) in COUPON_TYPES.items():
        wire = am.BATTERY_LEAD_HEIGHT * 1e3 if wire is None else wire
        hold = SLOT_HOLD_GPS if kind == "gps" else SLOT_HOLD
        for sweep, variants in (("mouths", [(mo, hold) for mo in COUPON_MOUTHS]),
                                ("depths", [(SLOT_MOUTH[kind], h) for h in COUPON_HOLDS])):
            n = len(variants)
            wall = COUPON_WALL[1 if level else 0]
            pitch = w + wall
            run = n * pitch + wall                       # along the row
            deep = wire + max(h for _, h in variants)
            thick = deep + COUPON_BACK + td
            # the strip: x along the row (or along the channels, level), y
            # front to back, z up; the row stacks up z for level channels
            L_, H_ = (2 * COUPON_LEN, run) if level else (run, COUPON_LEN)
            z_off = COUPON_FOOT[1] if level else 0.0
            strip = bd.Pos(0.5 * L_, 0.5 * thick, z_off + 0.5 * H_) * bd.Box(L_, thick, H_)
            if level:
                strip = strip + bd.Pos(0.5 * L_, 0.5 * thick, 0.5 * z_off) * bd.Box(
                    L_, thick + 2 * COUPON_FOOT[0], z_off)
            if not level:
                # chamfer the top of channel 1's end, so the order reads either way round
                c = 1.5 * np.sqrt(2)
                strip = strip - bd.Pos(0.0, 0.5 * thick, H_) * bd.Rot(0, 45, 0) * bd.Box(c, thick + 1.0, c)
            n3 = zup if level else np.array([1.0, 0.0, 0.0])
            for k, (mouth, hold) in enumerate(variants):
                s0 = wall + k * pitch                    # its low wall, along the row
                dd = wire + hold
                n_lo, n_hi = _lip_sides(mouth, n3, zup)

                def along(a0, a1, y0, y1, extra=1.0):
                    # a box over a0..a1 across the row, y0..y1, the channel's length
                    if level:
                        return bd.Pos(0.5 * L_, 0.5 * (y0 + y1), z_off + 0.5 * (a0 + a1)) * bd.Box(
                            L_ + extra, y1 - y0, a1 - a0)
                    return bd.Pos(0.5 * (a0 + a1), 0.5 * (y0 + y1), 0.5 * H_) * bd.Box(
                        a1 - a0, y1 - y0, H_ + extra)

                ch = along(s0, s0 + w, -1.0, dd)
                for a0, nn in ((s0, n_lo), (s0 + w - n_hi, n_hi)):
                    if nn > 0.0:
                        ch = ch - along(a0, a0 + nn, -1.5, SLOT_LIP, extra=2.0)
                strip = strip - ch
                # k + 1 tally lines on the back behind it, up through the layers
                mid = s0 + 0.5 * w
                for j in range(k + 1):
                    if level:
                        xt = 0.5 * L_ + (j - 0.5 * k) * tp
                        strip = strip - bd.Pos(xt, thick, z_off + mid) * bd.Box(tw, 2 * td, w)
                    else:
                        xt = mid + (j - 0.5 * k) * tp
                        strip = strip - bd.Pos(xt, thick, 0.5 * H_) * bd.Box(tw, 2 * td, H_ + 1.0)
            out[f"{kind}_{sweep}"] = strip
    return out


# The motor leads' channels (MOTOR_CHANNEL, pod_abs_v4) as coupons: a comb of
# MOTOR_WIRES channels for each mouth narrowing here, printed both ways the
# airframe has them: up through the layers (as along the nacelle's keel, the
# body printing nose down) and level (as across the belly).  Comb k (1 to 3)
# has k tally lines on the back; the middle one is MOTOR_MOUTH.
MOTOR_COMB_MOUTHS = (0.35, 0.45, 0.55)


def motor_comb_coupons():
    """{"motor_comb_upright": solid, "motor_comb_level": solid}, as they
    print (z up): strips with a comb of MOTOR_WIRES channels cut into the
    front face for each of MOTOR_COMB_MOUTHS, each channel MOTOR_CHANNEL[0]
    wide and MOTOR_WIRE + MOTOR_HOLD deep, its mouth narrowed by a lip
    MOTOR_LIP tall on one wall (level: the lower one, as _skin_channel puts
    it)."""
    bd = _bd()
    w, pitch = MOTOR_CHANNEL
    deep = MOTOR_WIRE + MOTOR_HOLD
    tw, td, tp = COUPON_TALLY
    comb = (MOTOR_WIRES - 1) * pitch + w
    out = {}
    for level in (False, True):
        gap = COUPON_WALL[1 if level else 0]
        run = len(MOTOR_COMB_MOUTHS) * (comb + gap) + gap
        thick = deep + COUPON_BACK + td
        L_, H_ = (2 * COUPON_LEN, run) if level else (run, COUPON_LEN)
        z_off = COUPON_FOOT[1] if level else 0.0
        strip = bd.Pos(0.5 * L_, 0.5 * thick, z_off + 0.5 * H_) * bd.Box(L_, thick, H_)
        if level:
            strip = strip + bd.Pos(0.5 * L_, 0.5 * thick, 0.5 * z_off) * bd.Box(
                L_, thick + 2 * COUPON_FOOT[0], z_off)

        def along(a0, a1, y0, y1, extra=1.0):
            # a box over a0..a1 across the row, y0..y1 into the strip, the channel's length
            if level:
                return bd.Pos(0.5 * L_, 0.5 * (y0 + y1), z_off + 0.5 * (a0 + a1)) * bd.Box(
                    L_ + extra, y1 - y0, a1 - a0)
            return bd.Pos(0.5 * (a0 + a1), 0.5 * (y0 + y1), 0.5 * H_) * bd.Box(a1 - a0, y1 - y0, H_ + extra)

        for k, m in enumerate(MOTOR_COMB_MOUTHS):
            c0 = gap + k * (comb + gap)
            for j in range(MOTOR_WIRES):
                s0 = c0 + j * pitch
                ch = along(s0, s0 + w, -1.0, deep)
                # the lip: on the lower wall when level (it stands on the
                # layers under it), else on the channel's +a wall
                l0 = s0 if level else s0 + w - m
                ch = ch - along(l0, l0 + m, -1.5, MOTOR_LIP, extra=2.0)
                strip = strip - ch
            mid = c0 + 0.5 * comb
            for i in range(k + 1):
                if level:
                    xt = 0.5 * L_ + (i - 0.5 * k) * tp
                    strip = strip - bd.Pos(xt, thick, z_off + mid) * bd.Box(tw, 2 * td, comb)
                else:
                    xt = mid + (i - 0.5 * k) * tp
                    strip = strip - bd.Pos(xt, thick, 0.5 * H_) * bd.Box(tw, 2 * td, H_ + 1.0)
        out["motor_comb_level" if level else "motor_comb_upright"] = strip
    return out


def motor_channel_tests(d, L, pieces):
    """The airframe itself round the motor leads' channels, to print as the
    body does (nose down) before the whole: {"nacelle": the right nacelle
    from its front to past the turn, with the keel's channels; "run": a
    span of the belly with the channels across it}, each cut from whichever
    of ``pieces`` (the printed structure) it is on, the largest (None if
    none reaches)."""
    bd = _bd()
    m = L["motor"]
    y_m = -abs(m["y"])
    x_turn = float(motor_route(d, L)[1][0])          # where the turn leaves the keel
    x_le = -surface_le(d, abs(m["y"]))
    big = 200.0
    box = lambda x0, x1, y0, y1: bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0) * bd.Box(x1 - x0, y1 - y0, big)
    r = nacelle_max_radius() + TEST_MARGIN
    def cut(b):
        got = []
        for p_ in pieces:
            try:
                c_ = p_ & b
                if c_.volume > 1e-3:
                    got.append(c_)
            except Exception:
                pass
        return max(got, key=lambda c_: c_.volume) if got else None
    out = {"nacelle": cut(box(x_turn - MOTOR_TURN_R - TEST_MARGIN, nacelle_front(L) + 0.01,
                              y_m - r, y_m + MOTOR_TURN_R + r))}
    # 15 mm of the longest straight leg, as near the nacelle as it allows
    path = np.asarray(motor_lead_path(d, L, 1.0))
    j = int(np.argmax(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    (xa0, ya0), (xa1, ya1) = path[j], path[j + 1]
    lo_y, hi_y = min(ya0, ya1), max(ya0, ya1)
    ya = float(np.clip(y_m + MOTOR_TURN_R + r + 10.0, lo_y, max(lo_y, hi_y - 15.0)))
    xa = float(np.interp(ya, [ya0, ya1] if ya0 < ya1 else [ya1, ya0], [xa0, xa1] if ya0 < ya1 else [xa1, xa0]))
    x1 = max(-surface_le(d, abs(ya)), -surface_le(d, abs(ya + 15.0)), xa + 8.0)
    out["run"] = cut(box(xa - 8.0, x1 + 0.01, ya, ya + 15.0))
    return out


GPS_COUPON_LEAD = 12.0    # the lead's groove on the GPS coupon, out from the recess


def gps_coupon():
    """The GPS's recess (gps_cuts) in a flat slab as deep as the wing must be
    there: the module's pocket open to its underside as to the belly, the
    patch's let into the roof SKIN_MIN_MM under its top face, the pads'
    GPS_PAD_GAP opening and the taper into GPS_COUPON_LEAD of the lead's
    groove, LEAD_SLOT SLOT_HOLD deeper with its mouth SLOT_MOUTH["gps"]
    narrower.  For a design whose GPS finds no spot (_gps_spot); prints on
    its underside."""
    from shapely.geometry import Polygon
    bd = _bd()
    gx, gy, gz = GPS
    px_, py_, ph = GPS_PATCH
    c, m = BELLY_CLEAR, TEST_MARGIN
    w, dp = LEAD_SLOT[0], LEAD_SLOT[1] + SLOT_HOLD_GPS
    T = gps_height() + SKIN_MIN_MM
    run = GPS_PAD_SLOT + GPS_LEAD_TAPER + GPS_COUPON_LEAD
    X, Y = gx + 2 * (c + m), gy + 2 * (c + m) + run
    box = lambda x0, x1, y0, y1, z0, z1: bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0)
    slab = box(0, X, 0, Y, 0, T)
    xc, yc = 0.5 * X, m + c + 0.5 * gy
    roof = T - SKIN_MIN_MM
    top = roof - ph - c
    slab = slab - box(xc - 0.5 * px_ - c, xc + 0.5 * px_ + c, yc - 0.5 * py_ - c, yc + 0.5 * py_ + c, top - 0.01, roof)
    slab = slab - box(xc - 0.5 * gx - c, xc + 0.5 * gx + c, yc - 0.5 * gy - c, yc + 0.5 * gy + c, -1.0, top)
    ye = yc + 0.5 * gy + c                    # the pads' edge, the lead running out along +y
    g2 = 0.5 * GPS_PAD_GAP
    # from the patch's pocket out: the pads are in the board's margin beside the patch
    slab = slab - box(xc - g2, xc + g2, yc + 0.5 * py_ + c - 0.5, ye + GPS_PAD_SLOT, -1.0, roof)
    y1 = ye + GPS_PAD_SLOT + GPS_LEAD_TAPER
    ys0 = ye + GPS_PAD_SLOT - 0.5
    taper = _prism(bd, bd.Plane.XY.offset(-1.0),
                   [(xc - g2, ys0), (xc + g2, ys0), (xc + 0.5 * w, y1), (xc - 0.5 * w, y1)], roof + 1.0)
    # ramping from the pads' height (the patch's side of the board) down to the groove's
    ramp = bd.Pos(xc, 0, 0) * bd.Rot(0, 0, 90) * _xz_prism(
        bd, Polygon([(ys0, -1.0), (ys0, roof), (y1, dp), (y1, -1.0)]), 100.0)
    slab = slab - (taper & ramp)
    groove = box(xc - 0.5 * w, xc + 0.5 * w, y1 - 0.5, Y + 1.0, -1.0, dp)
    for sgn, n in zip((-1.0, 1.0), _lip_sides(SLOT_MOUTH["gps"], np.array([1.0, 0.0, 0.0]))):
        if n > 0.0:
            groove = groove - box(xc + sgn * 0.5 * (w - n) - 0.5 * n, xc + sgn * 0.5 * (w - n) + 0.5 * n,
                                  y1 + 1.0, Y + 2.0, -1.0, SLOT_LIP)
    return slab - groove


def _belly_slab(d, box, x0, x1, y0, y1, thick=BELLY_SLAB, bands=8):
    """A crop for a slab of the belly ``thick`` over the lower surface over
    x0..x1, y0..y1: in bands across the span, each over its own belly."""
    slab = None
    edges = np.linspace(y0, y1, bands + 1)
    for ya, yb in zip(edges[:-1], edges[1:]):
        xs, ys = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(ya, yb, 3))
        lo, _ = surface_z(d, xs.ravel(), ys.ravel())
        band = box(x0, x1, ya, yb, -100.0, float(lo.max()) + thick)
        slab = band if slab is None else slab + band
    return slab


def mount_tests(d, L, parts, fit):
    """Test prints of the FPV build's mounts, each the airframe cut down
    round one feature, with the part that goes in it: {test: {name: solid}}.

      motor    the right nacelle with its socket, and its mount
      camera   the nose round the camera's pocket, its screws' counterbores
               out through its sides
      vtx      the cavity's front: the VTX's pocket, the lollipop's alcove and
               the dipole's grooves to their ends; and the VTX's cover
      lollipop the lollipop's alcove alone, with the cavity's side wall by it,
               up to TEST_MARGIN over its top
      dipole   a slab of the belly BELLY_SLAB thick along the left arm's
               groove, from the cavity's side out past its end
      gps      a slab of the belly BELLY_SLAB thick round the GPS's recess and
               its lead's groove into the cavity; or, where the GPS found no
               spot, gps_coupon's flat slab
      channels the channel coupons (channel_coupons), to pick SLOT_MOUTH and
               SLOT_HOLD on"""
    bd = _bd()
    m, v, pl = TEST_MARGIN, L["vtx"], fit["payload"]
    box = lambda x0, x1, y0, y1, z0=-100.0, z1=100.0: bd.Pos(
        0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)) * bd.Box(x1 - x0, y1 - y0, z1 - z0)
    yj = joint_y(d, L)
    mo, sp = L["motor"], spigot()
    if "fuselage" in parts:
        body = parts["fuselage"]
        nac = body if abs(mo["y"]) < yj else parts["wing_right"]
    else:                                          # nose_split
        body = parts["nose"] + parts["body"]
        nac = parts["body"]
    r = nacelle_max_radius() + m
    x_back = mo["mountX"] - sp["flange"] - sp["depth"] - SOCKET_DEPTH_CLEAR - FAIRING
    out = {"motor": {"nacelle": nac & box(x_back, mo["mountX"] + 1.0, mo["y"] - r, mo["y"] + r),
                     "motor_mount_right": parts["motor_mount_right"],
                     "motor_spigot_right": parts["motor_spigot_right"]}}
    cf = camera_frame(L, d)
    cam_back = min(p[0] for p in cf["sweep"])
    hw = cf["half"] + CAMERA_SCREW_WALL + 8.0
    out["camera"] = {"camera_nose": body & box(cam_back - m, 10.0, -hw, hw)}
    if "antennas" in pl:
        for k, (x0, x1, y0, y1) in pl["tests"].items():
            out[k] = {f"{k}_body": body & box(x0, x1, y0, y1),
                      **{n: parts[n] for n in {"antenna": ("antenna_cover",), "dipole": ("dipole_plug",), "gps": ("gps_cover",)}.get(k, ())}}
        out["channels"] = channel_coupons()
        return out
    vs = vtx_size_mm()
    out["vtx"] = {"vtx_body": body & box(v["xAft"] - VTX_CLEAR - m, v["xFwd"] + VTX_CLEAR + m,
                                         -DIPOLE_HALF - m, DIPOLE_HALF + m),
                  **({"vtx_cover": parts["vtx_cover"]} if "vtx_cover" in parts else {})}
    vy = 0.5 * vs[1] + VTX_CLEAR
    # the lollipop's alcove (payload: the head standing on the belly, its
    # axis across the span, the alcove lt + 2c + 1 across)
    xl, yl = pl["lollipop"]
    ld, lt = LOLLIPOP
    c = BELLY_CLEAR
    lo_l, _ = surface_z(d, [xl - 0.5 * ld, xl, xl + 0.5 * ld], [yl] * 3)
    out["lollipop"] = {"lollipop_body": body & box(
        xl - 0.5 * ld - c - m, xl + 0.5 * ld + c + m, vy - 2.0, yl + 0.5 * lt + c + 0.5 + m,
        -100.0, float(lo_l.max()) + ld + 2 * c + m)}
    xd = pl["dipole_x"]
    out["dipole"] = {"dipole_body": body & _belly_slab(
        d, box, xd - 0.5 * DIPOLE_SLOT[0] - m, xd + 0.5 * DIPOLE_SLOT[0] + m,
        vy - 2.0, DIPOLE_HALF + 1.0 + m)}
    if pl["gps"] is not None:
        xg, yg = pl["gps"]
        out["gps"] = {"gps_body": body & _belly_slab(
            d, box, xg - 0.5 * GPS[0] - m, xg + 0.5 * GPS[0] + m,
            yg - 0.5 * GPS[1] - m, -0.5 * vs[1] + m)}
    else:                     # no spot on this design: the recess and groove flat
        out["gps"] = {"gps_coupon": gps_coupon()}
    out["channels"] = channel_coupons()
    return out


HORN_TEST_ANGLES = (0.0, 3.0, 6.0)   # deg, HORN_SPLINE_DEG's trial values
HORN_TEST_PAST = 1.0      # each piece runs this far past the horn pocket's floor
HORN_TEST_SIDE = -1       # the left elevon's (+1: the right's)
HORN_TEST_MARK = (0.6, 0.5, 2.5, 8.0)  # its marks on the cut face: dimple radius,
                          # depth, pitch, the first this far aft of the hinge axis


def horn_angle_tests(d, L, R=None):
    """Direct drive: test prints to pick HORN_SPLINE_DEG on, {name: solid}:
    the left elevon's inboard end with its horn pocket turned each of
    HORN_TEST_ANGLES (trailing edge down), cut square to the hinge axis
    HORN_TEST_PAST beyond the pocket's floor.  Piece k carries k + 1
    dimples on its cut face (0 deg: one).  They print as the elevon does,
    on the inboard end."""
    global HORN_SPLINE_DEG
    from sim import components as comp
    bd = _bd()
    R = knuckle_radius(d) if R is None else R
    wing = _SURF[1] if _SURF is not None and _SURF[0] is d else wing_solid(d)
    side = HORN_TEST_SIDE
    p, a, aft, *_ = hinge_frame(d, side)
    up = np.cross(a, aft)
    saved = HORN_SPLINE_DEG
    out = {}
    try:
        for k, deg in enumerate(HORN_TEST_ANGLES):
            HORN_SPLINE_DEG = deg
            T = placements(d, L)
            dp = dd_parts(d, L, T, side)
            el, _ = elevon_tools(d, side, R, s_in=dp["elevon_from"])
            piece = (wing & el) - dp["horn"]
            Ts = np.diag([1.0, 1.0 if side > 0 else -1.0, 1.0, 1.0]) @ T["servo"]
            o = _servo_point(Ts, (comp.HORN_AXIS[0], 0.0, comp.HORN_AXIS[1]))
            cut = o + a * (comp.HORN_PLATE[1] + HORN_POCKET_FLOOR + HORN_TEST_PAST)
            piece = piece - _halfspace_box(bd, cut, aft, a, up)
            r, dep, pitch, first = HORN_TEST_MARK
            for i in range(k + 1):
                q = cut + aft * (first + pitch * i)
                piece = piece - _between(bd, q + a * 0.1, q - a * dep, r)
            out[f"elevon_{'right' if side > 0 else 'left'}_horn_{deg:g}deg"] = piece
    finally:
        HORN_SPLINE_DEG = saved
    return out


def main():
    global LOFT_FILLET
    args = sys.argv[1:]
    if "--fillet" in args:
        i = args.index("--fillet")
        LOFT_FILLET = float(args[i + 1])
        del args[i:i + 2]
    src = args[0] if len(args) > 0 else os.path.join(ROOT, "sim", "as_built.json")
    out = args[1] if len(args) > 1 else os.path.join(
        ROOT, "sim", "cad_out", os.path.splitext(os.path.basename(src))[0])
    with open(src) as f:
        d = json.load(f)
    import airfoil.airfoil_model as am
    am.PROP_DIAMETER = d.get("propDiameter", am.PROP_DIAMETER)    # the wing's own prop
    use_components(d)
    L = layout(d)
    R = knuckle_radius(d)
    cavities = {}
    parts = build(d, L, R, cavities)
    fit = fit_report(d, L)
    fit["knuckle_radius"] = round(R, 2)
    fit["motors"] = motor_clearance(d, L)
    fit["linkage"] = ("direct drive" if direct_drive(L)
                      else linkage_report(d, L, placements(d, L)))
    fit["leads"] = lead_report(d, L)
    fit["elevon_end_exit"] = elevon_end_exit(d)
    if fit["elevon_end_exit"][0] == "centreline":
        print(f"WARNING: the elevons' inboard ends reach the centreline at x "
              f"{fit['elevon_end_exit'][1][0]} mm: each takes a wedge of the centre "
              "piece's trailing edge and they overlap (an aft-swept hinge; "
              "airfoil_model.elevon_end_slack)")
    if "vtx" in L:
        pl = LAST_PAYLOAD                 # build's: the GPS's spot depends on the other cuts
        fit["payload"] = pl["report"]
        os.makedirs(os.path.join(out, "reference"), exist_ok=True)
        for name, s in pl["reference"].items():
            _bd().export_stl(s, os.path.join(out, "reference", f"{name}.stl"))
    export(parts, out, hardware_meshes(d, L), fit, L, d, cavities)
    if d.get("components"):
        # the config's own cell in place of the as-built one's mesh
        bd, b = _bd(), L["battery"]
        # the cell itself, BAY_W's 15.5 mm, not the bag's nominal width
        bl, bw, bt = (am.BATTERY_LENGTH * 1e3, min(am.BATTERY_WIDTH * 1e3, BAY_W - 0.1),
                      am.BATTERY_THICKNESS * 1e3)
        xm = 0.5 * (b["xFwd"] + b["xAft"])          # zFloor is at its middle
        cell = bd.Pos(xm, 0, b["zFloor"] + 0.5 * bt) * bd.Box(bl, bw, bt)
        bd.export_stl(_pitched(bd, cell, (xm, 0.0, b["zFloor"]), b["pitchDeg"]),
                      os.path.join(out, "reference", "battery.stl"))
    os.makedirs(os.path.join(out, "bay_test"), exist_ok=True)
    for name, s in bay_test(parts).items():
        export_closed_stl(_bd(), s, os.path.join(out, "bay_test", f"{name}.stl"))
    if "vtx" in L:
        import shutil
        shutil.rmtree(os.path.join(out, "test_prints"), ignore_errors=True)
        for test, ps in mount_tests(d, L, parts, fit).items():
            os.makedirs(os.path.join(out, "test_prints", test), exist_ok=True)
            for name, s in ps.items():
                try:
                    empty = s is None or s.volume < 1e-6
                except AssertionError:          # build123d: an empty shape
                    empty = True
                if empty:
                    print(f"warning: test print {test}/{name} is empty for this design: skipped")
                    continue
                export_closed_stl(_bd(), s, os.path.join(out, "test_prints", test, f"{name}.stl"))
    # the motor leads' channels: coupons to pick the mouth on, and the
    # airframe's own nacelle and run round them
    import shutil
    mdir = os.path.join(out, "test_prints", "motor_channels")
    shutil.rmtree(mdir, ignore_errors=True)
    os.makedirs(mdir, exist_ok=True)
    # the structure round the right nacelle and its run: the one body, or
    # the centre piece and the right panel, whichever the nacelle is on
    pieces = [parts[k] for k in ("body", "fuselage", "wing_right") if k in parts]
    tests = {**motor_comb_coupons(), **(motor_channel_tests(d, L, pieces) if pieces else {})}
    for name, s in tests.items():
        if s is None:
            print(f"warning: test print motor_channels/{name} is empty for this design: skipped")
            continue
        export_closed_stl(_bd(), s, os.path.join(mdir, f"{name}.stl"))
        print(f"test print motor_channels/{name}: {s.volume / 1e3:.2f} cm3")
    if direct_drive(L):
        import shutil
        hdir = os.path.join(out, "test_prints", "horn_angle")
        shutil.rmtree(hdir, ignore_errors=True)
        os.makedirs(hdir, exist_ok=True)
        for name, s in horn_angle_tests(d, L, R).items():
            export_closed_stl(_bd(), s, os.path.join(hdir, f"{name}.stl"))
            print(f"test print horn_angle/{name}: {s.volume / 1e3:.2f} cm3, valid {s.is_valid}")
    for name, s in parts.items():
        print(f"{name:13s} volume {s.volume / 1e3:7.1f} cm3  valid {s.is_valid}")
    print(f"layout: {L['source']}   elevon nose radius {R:.2f} mm")
    for name in ("battery", "fc", "servo"):
        r = fit[name]
        print(f"{name:8s} skin over it {r['roof']:+5.1f} mm, under it {r['floor']:+5.1f} mm"
              + ("  (on the cell)" if r.get("stacked") else ""))
    for side, r in fit["motors"].items():
        print(f"motor {side:5s} bell clears the wing by {r['bell_to_wing']:.2f} mm, "
              f"prop disk by {r['prop_disk_to_wing']:.2f} mm "
              f"({r['prop_disk_ahead_of_le']:.1f} mm ahead of the leading edge at the motor), "
              f"radial screws {r['radial_screws_ahead_of_le']:.1f} mm ahead of it")
    print(f"linkage: {fit['linkage']}")
    print(f"motor leads: {fit['leads']}")
    print(f"wrote {out}/ (bay_test/: the bay alone, to test the cover)")


if __name__ == "__main__":
    main()
