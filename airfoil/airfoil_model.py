"""JAX model of a tailsitter flying wing: elevon sizing, trim, and stall.

The aircraft is a 3D-printed twin-motor tailsitter VTOL.  It starts in hover,
transitions, and cruises, so the control surfaces must work in three regimes
that stress them in completely different ways.  The elevons are sized by the
worst of the three, which is usually *not* cruise, so all three are modelled.

Two things make this different from a textbook wing-sizing problem:

Reynolds number.  A 60 mm chord at 10 m/s gives Re ~ 40,000.  Below Re ~ 70,000
the boundary layer separates while still laminar and does not reattach, so the
usual attached-flow machinery (panel methods, integral boundary layers, the
pressure-gradient separation criteria built on them) is solving the wrong
problem.  What survives at this Reynolds number is inviscid theory for lift and
moment -- those are set by the shape turning the flow, which happens whether the
layer is laminar or not -- plus empirical correlations for anything viscous.  So
Cl, Cm, and elevon effectiveness come from thin-airfoil theory (exact, closed
form, differentiable), and Cl_max comes from a correlation.  The correlation is
openly approximate; that is preferable to a detailed model that would be
confidently wrong here.

Propeller slipstream.  Control power scales with local dynamic pressure, and the
props blow over part of the elevon span.  In hover that is the *only* reason the
aircraft is controllable at all: freestream is zero, so an unwashed elevon does
nothing.  In forward flight the washed strip is roughly 1.5x as effective per
degree as the unwashed strip, which makes the elevon a non-uniform control
surface whose authority depends on throttle.  Motor spanwise position therefore
sets both yaw authority (differential thrust moment arm) and how much of the
elevon is usefully blown, which is why it is a design variable rather than a
layout decision made up front.

Sign conventions follow the classic thin-airfoil development: x measured from
the leading edge as a fraction of chord, flap deflection eta positive downward,
pitching moment positive nose-up.
"""

import functools
from typing import Any, NamedTuple
import sys

import jax
import jax.numpy as jnp
import numpy as np

from airfoil import aero3d, export_cache, lateral, linkage_coupling

jax.config.update("jax_enable_x64", True)

# --- Physical constants -------------------------------------------------------

RHO = 1.225          # kg/m^3, sea level
MU = 1.81e-5         # Pa.s, dynamic viscosity of air
G = 9.81             # m/s^2

# --- Airframe constants -------------------------------------------------------
#
# Measured or specified.  Thrust is the least certain of these: it was specced
# for TWR > 1 from motor/prop data (1002 21000kv, 2x0.9in 3-blade) but has not
# been measured, and it sets whether the aircraft can hover at all.  Everything
# downstream of THRUST_PER_MOTOR should be treated as provisional until it is.

# Span used to be fixed at 0.256 m, one printer bed wide.  It is now a design
# variable, because span is the strongest lever the model has on stall speed --
# it buys area without buying chord, so it lowers wing loading while *raising*
# the aspect ratio and the tip Reynolds number, which are the two things the
# chord bound and the aspect-ratio floor exist to protect.  Nothing in the model
# pushed back on it before, and that was the honest reason to hold it fixed.
#
# The cap is 512 mm, two bed widths: the wing is printed as left and right
# panels joined at the centreline, so the bed limits the *semi*-span rather than
# the span.  What the model still cannot see is that a longer span costs
# structure -- the root bending moment grows with the square of it and the skin
# thickness here is a constant -- so expect the optimizer to sit on this bound,
# and read it as "the printer allows this", not "the structure does".
MAX_SPAN = 0.512             # m, two printer beds, joined at the centreline
# The props measured on the thrust stand, on the 1002 21000kv motor; use_prop
# picks one.  "thrust" is full throttle in kgf.  "sim" is the flight sim's prop
# model for it (sim.wing_variants writes it into the wing's config), where one
# was fitted; otherwise the sim keeps the as-built 51 mm model and scales it.
PROPS = {
    # ~43k rpm and ~50 g at 3.9 V (it was 52 g, set for TWR 1.3 at 80 g,
    # before it was measured)
    "51mm_tri": {"diameter": 0.051, "thrust": 0.050},
    # 60 g at 6 A, the cell sagging from 3.8 V to 3.4 V.  Through the sim's
    # motor model (kv 22550, 0.313 ohm, 0.94 A) that is 34.3k rpm and
    # 1.86 mN m: C_T 0.082, C_P 0.025 static.  Their fall with advance ratio
    # is the as-built prop's, scaled, so the zero-thrust advance ratio is the
    # same; the inertia is an estimate (0.6 g of blade, a 65 mm rod).
    "65mm_bi": {"diameter": 0.065, "thrust": 0.060,
                "sim": {"bladeCount": 2, "maxRpm": 36000.0, "inertia": 2.1e-7,
                        "ct": {"x": 0.0822, "y": -0.0846, "z": -0.0569},
                        "cp": {"x": 0.0252, "y": 0.00104, "z": -0.0494}}},
}
PROP = "65mm_bi"      # pod_abs_65's; "51mm_tri" is the earlier pods'
THRUST_PER_MOTOR = PROPS[PROP]["thrust"]     # kgf per motor
PROP_DIAMETER = PROPS[PROP]["diameter"]      # m


def use_prop(name):
    """Set PROP, PROP_DIAMETER and THRUST_PER_MOTOR to one of PROPS.  Before
    the cost is traced: they are read as constants."""
    global PROP, PROP_DIAMETER, THRUST_PER_MOTOR
    PROP, PROP_DIAMETER, THRUST_PER_MOTOR = name, PROPS[name]["diameter"], PROPS[name]["thrust"]

# --- Mass breakdown -----------------------------------------------------------
#
# Weighed, per item, on the built aircraft.  The wiring is not a separate item:
# it was weighed in with whatever it hangs off.  The FC is an AIO board (FC,
# receiver, and ESC on one), near the centre where its exact station matters
# least; the motors are the only significant mass forward of the wing, and the
# battery the largest aft, which is the part that matters for the CG.
#
# These were estimates once, and the estimates came to 25 g against the 36 g
# actually on the scale -- 11 g that the TWR constraint never saw.
BATTERY_MASS = 0.013         # kg, the 1S cell
MOTOR_MASS = 0.007           # kg, both motors with their props, 3.5 g each
AVIONICS_MASS = 0.007        # kg, AIO board (FC + RX + ESC) and its wiring
SERVO_MASS = 0.009           # kg, both servos, 4.5 g each

# Payload carried beyond the as-built aircraft's own hardware (none on it):
# PAYLOAD_NOSE_MASS of it at PAYLOAD_NOSE_X aft of the root leading edge (a
# forward-looking camera), the rest with the flight controller (VTX, GPS).
# Its volume is not packaged: it rides in or on the centre pod, but for the
# GPS over the board (GPS_ON_FC).
PAYLOAD_MASS = 0.003         # kg, all of it: the GPS (pod_abs_v3), 3 g weighed
PAYLOAD_NOSE_MASS = 0.0      # kg, the part at the nose
PAYLOAD_NOSE_X = 0.010       # m aft of the root leading edge
# VTX_MASS of the payload is a video transmitter in a pocket of its own on the
# centreline, at vtx_station, rather than with the board: stacked on the
# board and the cell it would set the root's depth.  Its volume is packaged
# (vtx_slack): VTX_SIZE along the chord, across the span and deep, open to the
# belly under a cover, clear of the cell and the board fore and aft.  None
# when VTX_MASS is 0, and vtx_station then does nothing.
VTX_MASS = 0.0               # kg
VTX_SIZE = (0.0235, 0.0235, 0.008)  # m
VTX_COVER = 0.0011           # m, the cover it rests on, flush with the belly
VTX_GAP = 0.002              # m, wall between its pocket and the board's or camera's
VTX_CELL_GAP = 0.002         # m, and the cell's (wider where something runs between)
VTX_STATION_DEFAULT = 0.15   # its centre, as a fraction of the root chord
VTX_ON_CELL = False          # may it rest on the cell (stacked), as the board does
# The camera in the nose (none when CAMERA_LENGTH is 0): its lens face
# CAMERA_FACE_X aft of the root leading edge, its body CAMERA_LENGTH behind
# that, CAMERA_SIZE across and tall.  It turns on two screws through its
# sides, CAMERA_PIVOT behind the lens face at mid height, from level to
# straight down (CAMERA_TILT), and goes in from the belly; the pivot is at
# the nose's mid depth (camera_pivot).  Not a constraint: sim.wing_cad
# cuts its swept path out of whatever nose the design has (camera_slack
# reports whether that breaks through the top skin).
CAMERA_LENGTH = 0.0          # m
CAMERA_SIZE = (0.014, 0.012) # m, across and tall
CAMERA_FACE_X = 0.0          # m aft of the root LE
CAMERA_PIVOT = 0.005         # m behind the lens face
# Its lens barrel, ahead of the body: length and radius (0: the body is a box
# to the lens face).  CAMERA_LENGTH includes it.
CAMERA_BARREL = (0.0, 0.0)
CAMERA_TILT = (0.0, -90.0)   # deg, nose-down negative
CAMERA_CLEAR = 0.0003        # m round its swept path

FIXED_MASS = (BATTERY_MASS + MOTOR_MASS + AVIONICS_MASS + SERVO_MASS
              + PAYLOAD_MASS)  # kg

# Motor boom.  The standoff is a printed strut carrying the motor ahead of the
# leading edge, so its mass is its length -- and that is the term that was
# missing while the standoff was a constant: with no mass on it, a longer boom
# was free, bought static margin for nothing, and the optimizer ran it to
# whatever the box allowed.  It is not free.  A boom costs mass twice over, once
# on the scale and once by putting that mass at the end of a lever, and mass is
# what the binding TWR constraint is made of.
#
# As built, each boom is a cylinder of BOOM_DIAMETER on the motor axis, its
# front face the motor mount, blended smoothly into the nose behind the leading
# edge.  It is part of the same printed solid as the wing, so it prints the same
# way: a shell of WALL_THICKNESS, capped at the mount face, around the same
# honeycomb as the wing (see INFILL_VOLUME_FRACTION).  Only the length standing
# proud of the leading edge -- the standoff -- is charged here.  The blend into
# the nose is not modelled separately; it is the kind of solid material near the
# shell that SHELL_CALIBRATION absorbs.
BOOM_DIAMETER = 0.011        # m


def boom_length(standoff):
    """Length of each boom, m: from the leading edge to the motor's mount
    face, which sits MOTOR_BODY_LENGTH behind the prop disk.  Zero when the
    disk is closer than that -- the motor is then let into the nose."""
    return jnp.maximum(standoff - MOTOR_BODY_LENGTH, 0.0)


# The nacelles print stronger than the rest (pod_abs_v4: sim.wing_cad
# NACELLE_REINFORCE, sim.orca_project NACELLE_SETTINGS -- two walls and 15%
# honeycomb in a box round each, from its front to 16 mm behind the leading
# edge).  Sliced, that is 1.31 g more ABS for the pair on pod_abs_v4, whose
# nacelles are the 13.59 mm bell's diameter: this much filament each, as
# sliced, and scaled with the nacelle's diameter squared.  It rides with the
# booms.  0: not reinforced.
NACELLE_REINFORCE_VOLUME = 0.63e-6       # m^3 each, at NACELLE_REINFORCE_D
NACELLE_REINFORCE_D = 0.01359            # m


def nacelle_reinforce_mass():
    """Both nacelles' reinforcement, kg (NACELLE_REINFORCE_VOLUME)."""
    d = max(BOOM_DIAMETER, MOTOR_BELL_DIAMETER)
    return 2.0 * NACELLE_REINFORCE_VOLUME * (d / NACELLE_REINFORCE_D) ** 2 * FILAMENT_DENSITY


def boom_mass(standoff):
    """Mass of both motor booms, in kg, for a given standoff (prop disk ahead
    of the leading edge, m), with the nacelles' reinforcement."""
    length = boom_length(standoff)
    section = 0.25 * jnp.pi * BOOM_DIAMETER ** 2
    shell = (jnp.pi * BOOM_DIAMETER * length + section) * WALL_THICKNESS
    shell_mass = shell * skin_areal_density() / WALL_THICKNESS
    infill = INFILL_VOLUME_FRACTION * FILAMENT_DENSITY * section * length
    return 2.0 * (shell_mass + infill) + nacelle_reinforce_mass()

# --- Motor mounting geometry --------------------------------------------------
#
# The motor station is derived rather than chosen, because it is not free: the
# prop has to clear the leading edge, and that clearance plus the motor's own
# length is the whole of it.
#
# Working aft from the prop disk:
#
#   * the prop tip sweeps a circle of radius PROP_DIAMETER/2 about the shaft, so
#     the leading edge must sit at least that far aft of the disk plus a margin,
#     or the blade strikes the wing;
#   * the motor body occupies MOTOR_BODY_LENGTH between the disk and its mount
#     face;
#   * the mount face itself has to stand proud of the leading edge by the
#     standoff, so it is a flat pad rather than a knife edge.
#
# The motor's mass centre sits about halfway along its body, which is what the
# CG calculation wants, and that lands *ahead* of the leading edge -- a negative
# chord station.  That is the point: the motors are the only significant mass
# forward of the wing, and they are what makes a tailless layout balance.
#
# The standoff used to be a constant 3 mm, which was 1 mm short of the tip
# clearance it has to cover -- so the design was infeasible on its own terms and
# nothing said so.  As a design variable it is free to clear that, and it earns
# its place in the vector by doing three things at once: it holds the prop disk
# off the leading edge, it carries the motor mass forward, which is the only
# forward lever the CG has, and it costs the mass of the boom that does the
# carrying.  Prop clearance floors it, static margin rewards it, and TWR charges
# for it, which is what makes it a trade rather than a packaging number.  See
# boom_mass: while the boom was massless the reward had no cost and
# the standoff ran to whatever the box allowed.
#
# It IS coupled to sweep, and a third version of prop_clearance_slack that
# claimed otherwise was wrong.  The blade sweeps the whole disk, and on a
# swept wing the leading edge steps forward inboard of the motor, so sections
# there cross the disk plane and the blade passes through them.  The
# as-built geometry has about a millimetre to spare at the grazing station.
# prop_disk_slack measures that gap; prop_clearance_slack covers only the
# axial margin at the motor's own station, and both have to hold.
# The motor, from its drawing: a 13.59 mm bell whose top is 8.25 mm ahead of
# the mount face (the back of its 1 mm base plate), the 1.5 mm shaft standing
# 3.75 mm proud of the bell for the prop, and three M1.4 screws on a 6.6 mm
# circle.  The bell's open rear edge is not dimensioned; scaled off the
# drawing it is 2.9 mm ahead of the face.  The prop hub is taken to fill the
# exposed shaft, so the disk's mid-plane is half of it beyond the bell.
#
# The standoff is the *disk's* distance ahead of the leading edge -- that is
# what the blade has to clear -- so the mount face sits MOTOR_BODY_LENGTH aft
# of it and the boom only runs from the leading edge to the face.
MOTOR_BELL_DIAMETER = 0.01359    # m
MOTOR_LENGTH = 0.00825           # m, mount face to the bell's top
MOTOR_BELL_REAR = 0.0029         # m, mount face to the bell's rear edge (scaled)
MOTOR_SHAFT_PROUD = 0.00375      # m, shaft beyond the bell, the prop's hub
MOTOR_BODY_LENGTH = MOTOR_LENGTH + 0.5 * MOTOR_SHAFT_PROUD   # m, face to disk mid-plane
# The mount's three radial screws, into the spigot from the nacelle's skin:
# the back of their head's counterbore behind the mount face (the flange's
# 1.53 mm -- as built 2.03, less sim/wing_cad MOUNT_FLANGE_TRIM -- then
# RADIAL_HOLE and RADIAL_CBORE), and the bare nacelle kept between that and
# the leading edge.  Inside the leading edge the holes break through the
# wing's nose and a driver cannot reach them.
MOTOR_RADIAL_SCREW_AFT = 0.00573      # m
MOTOR_RADIAL_SCREW_CLEARANCE = 0.001  # m
# The motor's mass centre ahead of its mount face: bell, stator and base
# (3.0 g) at the middle of the 8.25 mm body, the prop (0.5 g) on the disk.
MOTOR_CG_AHEAD_OF_MOUNT = (3.0 * 0.5 * MOTOR_LENGTH + 0.5 * MOTOR_BODY_LENGTH) / 3.5
# The spinning bell has to clear the wing as well as the prop does: its rear
# edge this far ahead of the leading edge over the span it covers (it is
# wider than the boom, so a short boom on a swept wing puts it in the nose).
MOTOR_BELL_CLEARANCE = 0.001     # m
# Axial gap between the prop disk and the leading edge.  Not zero: the blade
# flexes forward under load and the wing is not a perfect surface.
PROP_TIP_CLEARANCE = 0.004   # m
# How far the swept blade must stay off the wing surface at the disk plane,
# on top of PROP_TIP_CLEARANCE.  Set to the as-built margin: the real wing's
# disk grazes the swept leading edge by about a millimetre at the inboard
# stations, and that has flown without strikes.
PROP_DISK_MARGIN = 0.001     # m

# --- Hardware packaging -------------------------------------------------------
#
# Every size here is measured off the as-built Onshape parts, cached with their
# assembly placements in sim/assets/components/ (sim.components; the
# test_components test holds these constants to the meshes).
#
# The battery and the flight controller share the centreline bay.  As built
# they are *stacked*: the AIO board sits directly on the cell, under a lid in
# the top skin, with the cell open to the belly and held by a clip -- a 14 mm
# stack in a section whose straight slot there is 14.4 mm.  The model used to
# carry that as one 11 mm "battery", which is too much for the cell (7 mm) and
# too little for the stack, and it pinned the board to the battery whatever
# else the design wanted.  The board is its own item now, at fc_station, and
# it only stacks where it lands on the cell (see bay_layout).
BATTERY_LENGTH = 0.065       # m, the 480 mAh 1S cell, 65 x 17 x 7 mm
BATTERY_THICKNESS = 0.007    # m, the cell alone; the board stacks on top
# The battery has to fit in the section at its own edge, not only on the
# centreline (see battery_edge_slack), with a wall either side.
BATTERY_WIDTH = 0.017        # m
BATTERY_SIDE_CLEARANCE = 0.001   # m each side
MIN_ROOT_THICKNESS = 0.015   # m, floor regardless of what the battery needs

# Chord fraction where the battery's forward face sits.  A design variable now
# rather than a constant, because it trades against root thickness in a way that
# is not obvious: forward is better for the centre of gravity, but the section
# is still thin near the nose, so a battery pushed forward forces a thicker root
# to keep the same depth under it.  The starting value is nose-ward; the
# optimizer moves it.
BATTERY_STATION_DEFAULT = 0.05

# The flight controller: an AIO board (FC, receiver, ESC) on a 25.5 mm square
# hole pattern, mounted turned 45 degrees so its four arms point fore, aft and
# to either side.  1.5 mm board, components on both faces, 7 mm overall; the
# populated core runs 34 mm along the chord, and the arm tips with their mount
# grommets (4 mm tall) reach 20.3 mm out either side.
FC_LENGTH = 0.034            # m, along the chord
FC_HEIGHT = 0.0053           # m, the stack over the cell, grommet to lid
FC_ARM_SPAN = 0.0407         # m, arm tip to arm tip across the span
FC_ARM_WIDTH = 0.0106        # m, across each arm: the board is a plus in plan
FC_ARM_HEIGHT = 0.004        # m, the grommet at each arm tip
# The plate the board hangs from is packaged as part of that plus: trimmed to
# the board's arms, 5.1 mm tall at their tips.  Its pocket keeps a side wall of
# SKIN_MIN past its clearance (sim.wing_cad: 0.3 + 0.2 mm), or a narrow nose has
# the pocket open its sides.  (The plate as built, fc_plate.stl, is a 44 mm
# diamond, and sim.wing_cad still makes that one and its pocket: they reach
# further than this between the arms, and 1.7 to 2.9 mm further at their tips.)
FC_PLATE_EDGE = (0.005, 0.0051)   # m, along the chord, tall
FC_PLATE_CLEAR = 0.0005      # m
# The board goes in flipped, turned 90 degrees, so its USB plug hangs down
# beside the cell, toward the open belly, and takes no height over it.  What
# stands over the cell is then the arm grommet, the board, and the lid it hangs
# from, whose opening takes the block on the board's other face.  So the stack
# is the lid's top above the grommet's foot, and the roof has only the plus to
# clear (sim/assets/components fc_plate, fc).
FC_LID_TOP = 0.0053          # m, above the board's bottom
FC_LID_T = 0.001             # m, the lid's own thickness (sim.components profiles)
# The GPS over the board (pod_abs_v3): in a recess in the roof over the FC's
# pocket, open into it, which it goes up into through a hole in the lid, so it
# stands on the lid's underside, its patch up under SKIN_MIN of roof (sim.wing_cad
# gps_height: the module, its patch and their clearances).  Its mass is in
# PAYLOAD_MASS, with the board.  None: no GPS there (the FPV cruiser's is aft).
GPS_ON_FC = {"dx": -0.002,          # m, its centre aft of the board's (ahead: -)
             "side": 0.0156,        # m, 15 mm square and its clearance
             "stack": 0.0071}       # m, bottom to the patch's top
# Fore-and-aft gap the board needs from the cell to sit beside it rather than
# on it: the battery lead and plug, and a printed wall between the pockets.
# Closer than this (or overlapping) and the board is on the cell.
FC_BATTERY_GAP = 0.002       # m
# As built the clip holds the cell and the board hangs from the lid (four
# posts through its mount holes), the lid let into the ceiling of a pocket
# that is closed above and open to the belly: the board goes in from below.
# Every pocket keeps a roof of two printed walls between it and the upper
# surface, and the cell's lead leaves its end through a pocket above it.
SKIN_MIN = 0.0008              # m, roof left over any pocket: two 0.4 mm walls
SERVO_COVER = 0.001            # m, the panel screwed over the press-fit servo
POCKET_CLEAR = 0.0003          # m, between a part and its pocket's ceiling (the CAD's)
# The bay's cover under the cell, and the clearance over it (sim.wing_cad's
# COVER_AFT and CLEAR): the cell rests on it, not on the belly.  0 where the
# CAD's tilt of the cell (_lift_cell) is trusted to find the room.
BATTERY_COVER = 0.0          # m
BATTERY_LEAD_LENGTH = 0.006  # m, the lead pocket at the cell's end
BATTERY_LEAD_HEIGHT = 0.003  # m, above the cell (as built: 3 mm)
# The elevon turns on a straight hinge: a knuckle nose round the axis and a
# conical pivot at each end of it (sim.wing_cad, as built: 2.5 mm base
# radius).  At the ends the axis has to stay HINGE_COVER inside both
# surfaces -- room for a pivot's base and a wall round it -- and in between
# HINGE_COVER_SPAN, inside the wing with a wall's margin for the knuckle.  A
# twisted, cranked or gulled wing can break either: its camber line bows
# away from any straight line between the elevon's ends.
HINGE_COVER = 0.0025 + SKIN_MIN     # m, at the elevon's ends
HINGE_COVER_SPAN = 0.001            # m, along it
HORN_ROD_CLEAR = 0.0004 + 0.0005    # m, the rod's radius and room past the elevon's nose
# Starting station of the board's centre, as a fraction of the root chord:
# where the model used to place the avionics for the CG and the wire runs.
FC_STATION_DEFAULT = 0.35

# The linear servo, measured off its part: a 16 x 18 x 8.2 mm body with a
# 6 x 3.8 mm gearbox end, the output slider on one long face, and mounting
# ears.  It is mounted square to the hinge with its stroke along the pushrod,
# so its 16 mm side lies along the chord and its 21.8 mm side (body and
# gearbox) along the span.  These were 21 x 15 x 8 before, the long side the
# wrong way round.
#
# The depth is what fights section thickness: at 8.2 mm this servo only fits
# near maximum thickness, which is the reason servo_chord_frac is a design
# variable.
SERVO_LENGTH = 0.016         # m, along the chord (the stroke)
SERVO_DEPTH = 0.0082         # m, the dimension that fights section thickness
SERVO_WIDTH = 0.0218         # m, spanwise, gearbox end included

# Servo output force at stall, along its stroke.  The servo is rated 0.5
# kg-cm (0.049 N m) at its output; taken as an arm sweeping the 9 mm stroke
# over +-45 degrees, a 6.4 mm arm, that is 7.7 N.  (It was a 1 N placeholder,
# which capped the elevon throw at ~25 degrees through delta_force.)  The
# SERVO_FORCE_MARGIN derating below still applies.
SERVO_MAX_FORCE = 0.5 * 9.81 * 0.01 / (0.0045 / np.sin(np.radians(45.0)))   # N

# The linkage's mechanical advantage used to be a constant here, measured from a
# separate optimization of the linkage alone.  It is now a design output --
# the linkage geometry is part of the same design vector as the wing, and the
# advantage falls out of it.  See airfoil.linkage_coupling.

# Safety factor on the required servo force.
#
# The hinge moment model is the weakest part of this file -- see hinge_moment,
# whose coefficients are representative plain-flap values rather than anything
# derived or measured -- so the constraint is applied against a derated servo
# rather than pretending the prediction is tight.
SERVO_FORCE_MARGIN = 1.5

# Direct drive: no linkage.  The servo's output turns about an axis along its
# 21.8 mm side, on the output (+y) face at HORN_AXIS -- 4 mm from one end of
# its 16 mm length, at mid-depth (sim.components) -- so it lies flat in the
# wing as in its linkage pocket, turned 180 deg about that axis, with the
# axis on the hinge line and its output face at the elevon's inboard end.
# The body is then DD_BODY_FWD ahead of the hinge and DD_BODY_AFT behind it,
# and the elevon is driven through the horn disc on the output (DD_OUTPUT).
# The throw is the servo's own (+-45 deg, as the linkage was built to give),
# and SERVO_MAX_FORCE's arm turns its force back into the rated torque.
# The design variables that place the servo and shape the linkage are then
# unused: the servo's station follows from the hinge and the elevon.
DIRECT_DRIVE = True    # pod_abs: servos on the hinge
DD_BODY_FWD = 0.01194        # m, body ahead of the output axis
DD_BODY_AFT = 0.00405        # m, behind it
DD_OUTPUT = 0.0005 + 0.00385 # m, output face to the elevon's end: gap, slider and horn disc
# Along the axis inboard of the output face: the body, then the gearbox, which
# runs between these two distances aft of the axis (m, negative: ahead of it;
# sim.components SERVO_BOXES "gearbox": x 1.51..7.94 mm, the axis at x -4).
DD_SERVO_BODY = 0.018        # m
DD_SERVO_GEARBOX = (-DD_BODY_FWD, -0.00551)
DD_THROW_DEG = 45.0
DD_ARM = 0.0045 / np.sin(np.radians(45.0))   # m, SERVO_MAX_FORCE's arm

# Wiring reach.  Both are hard limits set by the harness that already exists,
# not by aerodynamics, and both bind against things the optimizer wants: it
# pushes the motors outboard for yaw authority and the servos outboard to sit
# in thinner, shorter-chord section.  Lengthening either harness would buy real
# performance, so these are worth revisiting rather than treating as fixed.
#
# These are lengths of *wire*, measured from where the wire starts.  That is the
# flight controller, which sits with the avionics on the battery -- not the
# centreline, and not the leading edge.  Measuring from the centreline was a
# simplification that stopped being harmless once the motors moved onto booms:
# a motor 30 mm outboard on a 22 mm standoff ahead of a swept leading edge is a
# good deal further from the FC than its spanwise station alone suggests, and
# the harness has to cover the whole run.
#
# Both limits are read off the build rather than guessed: the run each
# harness covers on the as-built airframe, measured the way the model measures
# it (straight, from the board's centre), from the assembly placements in
# sim/assets/components.  Motor: to the mount face 60 mm out and 12.3 mm ahead
# of the board, 61.1 mm, plus the 20 mm longer leads soldered on since.  It was
# 85.5 mm while the board sat at a fixed 35% of the root chord -- 12 mm aft of
# where it is -- and the run ended at the motor's mass centre.  Servo: to the
# servo body's centre, 57 mm out and 48 mm aft of the board, 74.7 mm, plus
# 20 mm longer leads (it was 60 mm, which the built wing's own servos are
# well outside).
MAX_MOTOR_WIRE = 0.100       # m of wire, FC to motor mount (the longest leads to hand)
MAX_SERVO_WIRE = 0.0947      # m of wire, FC to servo (longer leads: +20 mm)

# Where the leads leave the board, in its own frame seen from the side its USB
# plug stands out of (m, the plug's arm along -x): the motor pads on the arm at
# -y, one on each edge of it, and the battery's on the plug arm's -y edge.  Read
# off a sketch of the board, not measured; the motor pads' arm checked against
# the board as built: with the plug on the right they are on the arm aft of
# its centre, toward the cell (it was +y, which put them on the forward arm).
FC_MOTOR_PAD = (0.005, -0.014)   # |x| of the pads, y of the arm
FC_BATTERY_PAD = (-0.012, -0.005)
# The board goes in flipped, its plug hanging beside the cell on the left (+1)
# or the right (-1); turning it to put the plug on the other side swings the
# motor pads from the arm aft of its centre (plug right) to the one forward of
# it, and the battery's pad from forward of it to aft.  Right: pod_lead, optimized both
# ways, came out better in everything but yaw with it there.
FC_PLUG_SIDE = -1
# The motor leads, run in their channel: from the pad, behind the leading edge
# (sim.wing_cad's lead channel, with its walls), and out beside the nacelle to
# the mount face (motor_lead_route).  None: no limit, they are spliced to
# whatever length the motors need.  The leads as they come reach 60.84 mm
# routed, a motor 55 mm out with the board where pod_build has it -- pod_lead
# was designed to that, and lost roll authority in sideslip by it.
MOTOR_LEAD = None            # m, routed, or None
LEAD_LE_WALL = 0.002 + 0.0009            # channel centre behind the leading edge
LEAD_NACELLE_WALL = 0.0055 + 0.0015 + 0.0009   # and inboard of the motor's axis
# The battery's leads reach this far from their pad to the bay's end.
BATTERY_LEAD_REACH = 0.020   # m
BATTERY_BAY_FWD = 0.00458    # m, the bay past the cell's connector end (as built)
BATTERY_BAY_AFT = 0.00141    # m, and past its other end


def fc_pad(fc_x, pad, side=None):
    """A pad on the board, in the wing's frame (m aft of the root LE, m to the
    left): the board flipped and turned so its plug is on ``side``."""
    s = FC_PLUG_SIDE if side is None else side
    return fc_x + s * pad[1], -s * pad[0]


def motor_lead_route(pf, fc_x, motor_y, standoff, side=None):
    """The motor leads' run, m: from the pad on the motor's side of the board's
    motor arm along behind the leading edge -- across to it at the panel's
    break, along it to just inboard of the nacelle -- and out to the mount
    face.  The path sim.wing_cad cuts its lead channel along."""
    semi = 0.5 * pf.span
    my = jnp.abs(motor_y)
    px, _ = fc_pad(fc_x, FC_MOTOR_PAD, side)
    py = FC_MOTOR_PAD[0]
    y_out = my - LEAD_NACELLE_WALL
    y_knee = jnp.minimum(jnp.maximum(pf.f[2] * semi + 0.002, 0.030), y_out)
    behind = lambda y: pf_le_point(pf, jnp.clip(y / semi, 0.0, 1.0))[0] + LEAD_LE_WALL
    k = jnp.stack([behind(y_knee), y_knee])
    t = jnp.stack([behind(y_out), y_out])
    m = jnp.stack([pf_le_point(pf, jnp.clip(my / semi, 0.0, 1.0))[0] + motor_mount_station(standoff), my])
    seg = lambda a, b: jnp.sqrt(jnp.sum((a - b) ** 2) + 1e-12)
    return seg(jnp.stack([px, py]), k) + seg(k, t) + seg(t, m)


def battery_lead_gap(root_chord, battery_station, fc_x, side=None):
    """How far the battery's pad is from the nearer end of its bay, m (the
    leads come off one end or the other: the cell turns end for end), with
    the board on ``side``, or turned whichever way round (fc_side) brings the
    pad nearer if None."""
    if side is None:
        return jnp.minimum(battery_lead_gap(root_chord, battery_station, fc_x, 1.0),
                           battery_lead_gap(root_chord, battery_station, fc_x, -1.0))
    px, py = fc_pad(fc_x, FC_BATTERY_PAD, side)
    fwd = battery_station * root_chord - BATTERY_BAY_FWD
    aft = battery_station * root_chord + BATTERY_LENGTH + BATTERY_BAY_AFT
    out = jnp.maximum(jnp.abs(py) - 0.5 * BATTERY_WIDTH, 0.0)
    return jnp.minimum(jnp.hypot(px - fwd, out), jnp.hypot(px - aft, out))


def fc_side(root_chord, battery_station, fc_x):
    """Which way round the board goes (its plug's side, fc_pad): it turns
    180 deg as freely as the cell turns end for end, so the way that brings
    its battery pad nearer the cell's lead (battery_lead_gap).  Its motor
    pads go with it."""
    return jnp.where(battery_lead_gap(root_chord, battery_station, fc_x, 1.0)
                     <= battery_lead_gap(root_chord, battery_station, fc_x, -1.0), 1.0, -1.0)

# Elevon planform: the hinge is a straight line through a chord fraction at
# each end of the elevon (x_hinge, x_hinge_out; hinge_line_at).  One fraction
# at both ends converges the hinge on the trailing edge as the chord tapers,
# so the elevon shrinks outboard; a hinge parallel to the trailing edge (a
# constant-chord elevon) or square to the span are other choices of the pair,
# and the optimizer makes it.  The elevon_chord and servo constraints are what
# keep either end buildable.

# Minimum elevon chord that can actually be built: below this there is no room
# for a hinge, a horn, and a pushrod attachment.
MIN_ELEVON_CHORD = 0.012     # m

# Fixed wing left outboard of the elevon, so the hinge has structure to anchor
# into at its outer end rather than terminating in mid-air at the wingtip.
ELEVON_TIP_MARGIN = 0.010    # m

# Width of the constant-chord centre section, tip to tip across the centreline,
# so half of it sits either side.  The root section is held at root_chord over
# this strip and only then starts tapering toward the tip, which is what gives
# the centreline hardware -- the battery in particular -- a parallel-sided bay
# to sit in instead of a wedge that starts losing chord immediately.
#
# Constant rather than a design variable for now: it trades printability and
# packaging room against a little area and mass, and there is nothing in the
# objective that can price that trade honestly yet.
ROOT_SECTION_WIDTH = 0.010   # m, full width across the centreline

# Thickness ratio band, from published low-Reynolds-number section data rather
# than from anything this model computes -- nothing here predicts Cl_max against
# thickness, so this is an imported bound of the same character as the aspect
# ratio floor.  Between roughly Re 30,000 and 70,000 the useful range is 6-9%:
# below about 4% the leading edge is sharp enough that stall becomes abrupt and
# very sensitive to angle of attack, and above about 12% the laminar boundary
# layer separates over the aft upper surface and Cl_max falls.
#
# Without this the optimizer drives the tip to whatever minimum thickness is
# allowed, because thinner means less skin area means less mass means lower
# stall speed, and nothing else pushes back.  That trades a badly behaved tip
# section for a fraction of a gram.
#
# The ceiling holds from the break outward, not at the root: the root strip
# is the hardware bay, a narrow body whose depth is set by what it carries
# (the cell and the board stacked are ~17 mm with their roof), and the stall
# this band is about is the outer wing's.
MIN_THICKNESS_RATIO = 0.06
MAX_THICKNESS_RATIO = 0.12

# Section thickness profile.  A typical section reaches maximum thickness near
# 30% chord and thins toward the trailing edge roughly as a quadratic.  This is
# what makes servo *chordwise position* matter: the same servo needs far less
# root thickness at 45% chord than at the hinge line, which is the whole reason
# to consider moving it forward.
MAX_THICKNESS_STATION = 0.30

# Printed as a hollow shell, so skin mass is wall thickness times material
# density.  Set FILAMENT_DENSITY to the *as-printed* density, not the spool
# figure: LW-PLA foams to roughly 0.4-0.6 g/cm^3 when printed hot enough to
# activate, and stays near 1.2 g/cm^3 when it does not.  The difference is a
# factor of two or three in wing mass, which propagates straight into TWR.
#
# Calibrated against the built airframe.  OrcaSlicer, slicing the CAD at 0.9
# g/cm^3, predicts 46 g -- 31 g of shell, 8 g of honeycomb, and about 7 g of
# other solid infill -- and the printed airframe weighs 44 g, so the as-printed
# density is 0.9 * 44/46.
WALL_THICKNESS = 0.4e-3      # m
FILAMENT_DENSITY = 1040.0 * 44.0 / 46.0   # kg/m^3, as printed: MATERIAL "abs", below

# Filaments a design may be printed in, as-printed density, kg/m^3; use_material
# picks one.  ABS does not foam: Polymaker PolyLite ABS is 1.04 g/cm^3 (TDS
# V5.6, ISO 1183), and the slicer-to-scale ratio the LW-PLA figure carries
# (44/46, above) is the model's, not the filament's, so it carries over.
MATERIALS = {
    "lwpla": 860.0,
    "abs": 1040.0 * 44.0 / 46.0,
}
MATERIAL = "abs"


def use_material(name):
    """Set MATERIAL and FILAMENT_DENSITY to one of MATERIALS.  Before the cost
    is traced: the density is read as a constant."""
    global MATERIAL, FILAMENT_DENSITY
    MATERIAL, FILAMENT_DENSITY = name, MATERIALS[name]

# The skin model is a perimeter-factor estimate of a single wall, and the slicer
# also lays solid infill against the shell -- top and bottom layers, around
# holes, wherever a region is too thin for the honeycomb.  Neither has a model
# here, so both are folded into the shell as one factor: the one that brings
# shell plus booms to the slicer's shell plus solid infill (38 g at 0.9 g/cm^3)
# on the current design with its as-built 17.7 mm booms.  That puts the solid
# infill at the skin centroid, which is wrong in detail but small against the
# other unmeasured stations in the CG sum.
SHELL_CALIBRATION = 1.316


def skin_areal_density():
    """Calibrated shell mass per unit wetted area, kg/m^2.

    A function rather than a constant so that sweeping FILAMENT_DENSITY moves
    shell and infill together.
    """
    return WALL_THICKNESS * FILAMENT_DENSITY * SHELL_CALIBRATION

# Infill.  The shell is not empty: the slicer fills it with a 2D hexagonal
# lattice in the print plane (XY, which is the planform -- the panels print
# flat) extruded straight through Z and intersected with the solid body.  So
# every cell wall is a vertical web running the full local depth of the section,
# and the infill is a honeycomb core whose mass goes with the section's internal
# *volume* rather than its surface.  That is the distinction that matters: skin
# mass charges planform area, infill mass charges area times thickness, so it
# is the term that finally makes a thick root cost something on the scale.
#
# A regular hexagonal lattice with flat-to-flat width d (the inscribed circle's
# diameter) has 2/d of wall length per unit area -- each cell of area
# (sqrt(3)/2) d^2 owns three of its six edges of length d/sqrt(3).  Each wall is
# one extrusion line wide.  The lattice is treated as homogenized: at 26 mm
# cells there are dozens of them across the wing, so the phase of the lattice
# against the part shifts the answer by much less than the uncertainty in the
# as-printed density.  Cut-outs (battery bay, servo pockets) are not modelled,
# so this errs heavy.
INFILL_CELL_INSCRIBED_DIAMETER = 0.026  # m, flat-to-flat
INFILL_LINE_WIDTH = WALL_THICKNESS      # m, one extrusion line per web
INFILL_WALL_LENGTH_PER_AREA = 2.0 / INFILL_CELL_INSCRIBED_DIAMETER  # m/m^2
# Volume of web per unit volume of enclosed section: the effective infill
# fraction the slicer would report, about 3% at these numbers.
INFILL_VOLUME_FRACTION = INFILL_WALL_LENGTH_PER_AREA * INFILL_LINE_WIDTH

# Mean of the normalized section thickness profile over the chord, so a
# section's enclosed area is this times chord times maximum thickness.  The
# integral of the NACA four-digit polynomial in thickness_at, term by term,
# divided by its 0.1 peak.
SECTION_AREA_FACTOR = (0.2969 * 2.0 / 3.0 - 0.1260 / 2.0 - 0.3516 / 3.0
                       + 0.2843 / 4.0 - 0.1015 / 5.0) / 0.1000
# Thickness-weighted chordwise centroid of the same profile, as a chord
# fraction: where the infill's mass sits within each section.  Forward of mid
# chord, because the section is deepest there.
SECTION_AREA_CENTROID = ((0.2969 * 2.0 / 5.0 - 0.1260 / 3.0 - 0.3516 / 4.0
                          + 0.2843 / 5.0 - 0.1015 / 6.0) / 0.1000
                         / SECTION_AREA_FACTOR)

# --- Model constants ----------------------------------------------------------

# Thin-airfoil theory overpredicts flap effectiveness because it ignores the
# boundary layer thickening over the deflected surface.  The usual correction is
# 0.7-0.85 at normal Reynolds numbers; at Re ~ 40,000 the layer is thicker
# relative to the chord and the loss is worse.  This is the single largest
# source of error in the control-authority numbers, so it is deliberately
# pessimistic: an elevon sized against it will be adequate, one sized against
# inviscid theory may not be.
#
# Calibrated to flight: the pod_abs blackbox logs (2026-11-26..28, forward
# flight at 8-13 m/s and hover) put the real elevons' authority at about half
# the sim's at 0.65 (the fitted pitch model and the reproduced 2 Hz pitch mode),
# so 0.65 x 0.5.  The fit only sees small deflections about trim.
FLAP_EFFECTIVENESS_FACTOR = 0.325

# Past some deflection the flow separates over the deflected surface and
# further deflection buys much less than theory says.  A plain flap in free
# stream is usually put at 15-20 degrees; this one spends much of its life in
# prop wash, where 3D aircraft use 30-45 degrees of throw to good effect.  So
# the deflection is fully effective up to FLAP_STALL_DEG (a judgement, not a
# measurement), and past it each further degree is worth less, exp(-excess /
# (FLAP_SATURATION_DEG - FLAP_STALL_DEG)) of a degree: 45 deg acts as about 39.5,
# and no deflection acts as more than FLAP_SATURATION_DEG.  Monotonic: more
# throw never buys *less* moment (an earlier form scaled the whole deflection
# by the roll-off, which turned the moment over at 30 deg and reversed it past
# that -- a servo saturating at 45 then gave less moment than one at 30).
#
# ELEVON_THROW_DEG is the throw the linkage is built for (constraints:
# full_throw) and the deflection the aero3d objective credits: it is in the
# design vector, and the servo is well inside its force limit.
FLAP_STALL_DEG = 30.0
FLAP_SATURATION_DEG = 45.0
ELEVON_THROW_DEG = 45.0

# Near the section's own stall a deflected plain flap does not act as a pure
# change of incidence (which would stall a trailing-edge-down section early
# and *reverse* the elevon's roll there): it raises the section's Cl_max as
# well as lowering its stall angle.  The strip models (sim/wing_jax.py,
# wing_jax.py, TailsitterPhysics) carry FLAP_CLMAX_KEEP of the flap's lift
# increment as a shift of the whole lift curve -- Cl_max up by that much,
# ~0.6 of the flap's low-angle increment for a plain flap (DATCOM's
# dCl_max / dCl_0 for plain flaps runs ~0.5-0.7) -- and the rest as the
# incidence shift, and fade the curve shift out over the FLAP_POST_FADE_DEG
# past the stall, into the flat plate (Viterna) of deep stall, where the
# deflected flap acts through the incidence alone.
FLAP_CLMAX_KEEP = 0.6
FLAP_POST_FADE_DEG = 15.0

# Momentum theory gives the *fully developed* slipstream velocity, reached a few
# diameters downstream.  The elevon sits close behind the disk where only about
# half the contraction has happened.
SLIPSTREAM_DEVELOPMENT = 0.5

# The slipstream contracts slightly; immediately behind the disk its width is
# close to the prop diameter.
SLIPSTREAM_WIDTH_FACTOR = 1.0

ARCCOS_EPS = 1e-9

# Cl_max correlation.  See max_lift_coefficient for what these mean and how far
# they should be trusted, which is not very far: the base value is the flat-plate
# figure this model used as a constant before camber existed, and the gains are
# representative of published low-Reynolds-number section data rather than fitted
# to any particular one.
#
# CL_MAX_CAMBER_GAIN is the important one.  At 2% camber it adds about 0.16 to
# Cl_max, which is roughly a 10% reduction in stall speed -- enough that camber
# is worth having, not so much that it overwhelms the trim cost that pays for it.
# If this number is badly wrong, the balance between camber and reflex is wrong
# with it, which is the first thing to check if the optimum looks strange.
CL_MAX_BASE = 0.80
CL_MAX_CAMBER_GAIN = 8.0     # per unit camber/chord
CL_MAX_TC_GAIN = 1.5         # per unit thickness ratio, about the reference
CL_MAX_TC_REF = 0.085        # t/c where the band is happiest
CL_MAX_RE_GAIN = 0.12        # per e-fold of Reynolds number
CL_MAX_RE_REF = 40000.0      # the Reynolds number this wing actually flies at
# Nothing at this Reynolds number reaches a Cl_max like this; the ceiling exists
# so an optimizer probing absurd camber cannot buy unlimited stall speed.
CL_MAX_CEILING = 1.35


# --- Thin-airfoil flap theory -------------------------------------------------
#
# Closed form, so the derivatives with respect to hinge position are exact.  The
# hinge position is a design variable and these are the equations that pick it,
# so that matters.


def hinge_angle(x_hinge):
    """Angular hinge location theta_f = arccos(1 - 2 x_f).

    x_hinge is the hinge station as a fraction of chord from the leading edge,
    so a 25% chord elevon is x_hinge = 0.75.
    """
    # arccos has infinite derivative at +/-1, which a hinge at the leading or
    # trailing edge would hit.  Neither is a real design, but the optimizer may
    # probe the bounds, and a NaN there poisons the whole gradient.
    c = jnp.clip(1.0 - 2.0 * x_hinge, -1.0 + ARCCOS_EPS, 1.0 - ARCCOS_EPS)
    return jnp.arccos(c)


def flap_lift_slope(x_hinge):
    """dCl/deta, per radian of flap deflection.  Inviscid."""
    theta_f = hinge_angle(x_hinge)
    return 2.0 * (jnp.pi - theta_f + jnp.sin(theta_f))


def flap_moment_slope(x_hinge):
    """dCm/deta about the quarter chord, per radian.  Inviscid.

    Negative: a downward deflection pitches the section nose-down.
    """
    theta_f = hinge_angle(x_hinge)
    return 0.25 * (jnp.sin(2.0 * theta_f) - 2.0 * jnp.sin(theta_f))


def flap_effectiveness_ratio(x_hinge):
    """Flap deflection worth this many degrees of angle of attack.

    The classic result that a degree of flap is worth roughly half a degree of
    alpha for a typical 25% chord surface.  Useful as a sanity check and as the
    quantity that actually matters when trading hinge position against
    deflection range.
    """
    return flap_lift_slope(x_hinge) / (2.0 * jnp.pi)


def flap_deflection_efficiency(deflection_deg):
    """Effective deflection over actual deflection (see FLAP_STALL_DEG).

    Unity up to FLAP_STALL_DEG; past it the effective deflection grows by
    exp(-excess / width) per degree, so it is continuous in value and slope
    there and approaches FLAP_SATURATION_DEG.  Written without a branch so
    the gradient is smooth through zero deflection.
    """
    d = jnp.abs(deflection_deg)
    w = FLAP_SATURATION_DEG - FLAP_STALL_DEG
    excess = jnp.maximum(d - FLAP_STALL_DEG, 0.0)
    lost = excess - w * (1.0 - jnp.exp(-excess / w))
    return 1.0 - lost / jnp.maximum(d, FLAP_STALL_DEG)


def effective_flap_lift_slope(x_hinge, deflection_deg):
    """dCl/deta corrected for viscosity and for deflection-angle stall."""
    return (flap_lift_slope(x_hinge)
            * FLAP_EFFECTIVENESS_FACTOR
            * flap_deflection_efficiency(deflection_deg))


def effective_flap_moment_slope(x_hinge, deflection_deg):
    """dCm/deta corrected for viscosity and for deflection-angle stall."""
    return (flap_moment_slope(x_hinge)
            * FLAP_EFFECTIVENESS_FACTOR
            * flap_deflection_efficiency(deflection_deg))


# --- Camber -------------------------------------------------------------------
#
# The camber line is parameterized by its Birnbaum-Glauert coefficients A1 and
# A2 rather than by a geometric shape, which is worth explaining because it is
# the unusual choice.
#
# Thin-airfoil theory only ever sees the camber line through the first three
# coefficients of the Fourier series for its slope:
#
#     dz/dx(theta) = A0' + A1 cos(theta) + A2 cos(2 theta) + ...
#     Cl      = 2 pi (alpha - alpha_L0)
#     Cm_c/4  = (pi / 4) (A2 - A1)
#
# Everything past A2 changes the shape without changing either the lift or the
# moment, so a parameterization carrying more terms would hand the optimizer
# variables the objective cannot see -- exactly the failure documented at
# yaw_moment, where a flat cost returns whatever the random start held.
#
# Parameterizing by A1 and A2 directly has a second payoff.  Reflex -- the
# trailing-edge upsweep a tailless wing uses to trim itself -- is the condition
# Cm_c/4 = 0, which in these coordinates is exactly A2 = A1.  As a geometric
# shape, say a NACA 5-digit reflexed section, the same condition is a root-solve
# against fitted table constants that are not differentiable in the design
# variable.  Here it is algebra, and the gradient is exact.
#
# The cost is that the design variables are no longer directly meaningful to
# look at, which is what camber_line and camber_max exist to undo.


def camber_slope(x, a1, a2):
    """dz/dx of the camber line at chord fraction ``x``.

    The A0' term is omitted deliberately: it is a uniform incidence of the whole
    camber line, which is indistinguishable from flying at a different angle of
    attack and would double-count against alpha.  What is left is the shape.
    """
    theta = hinge_angle(x)
    return a1 * jnp.cos(theta) + a2 * jnp.cos(2.0 * theta)


def camber_line(x, a1, a2):
    """Camber line height z/c at chord fraction ``x``.

    Integrated from the slope in the theta variable, where the integral is
    closed form.  With x = (1 - cos theta)/2, dx = (sin theta / 2) dtheta,

        z(theta) = integral from 0 to theta of (A1 cos u + A2 cos 2u)(sin u / 2) du
                 = A1 sin^2(theta) / 4
                 + A2 (-cos^3(theta)/3 + cos(theta)/2 - 1/6)

    The A1 term closes on its own -- it is zero at both ends -- but the A2 term
    is not: it reaches -A2/3 at the trailing edge.  That is not an algebra slip
    but a real property of the series, and it means the raw integral describes a
    line whose endpoints do not both lie on the chord line.

    Subtracting the linear ramp that joins those endpoints is what makes this a
    camber line *measured from the chord*, which is the definition every other
    quantity here assumes.  Geometrically the ramp is a uniform rotation of the
    section, indistinguishable from flying at a different angle of attack, so
    removing it here and letting alpha carry it is the same bookkeeping choice
    that drops the A0' term in camber_slope.  Neither Cl nor Cm_c/4 is affected.
    """
    theta = hinge_angle(x)
    term_a1 = a1 * jnp.sin(theta) ** 2 / 4.0
    cos_t = jnp.cos(theta)
    term_a2 = a2 * (-cos_t ** 3 / 3.0 + cos_t / 2.0 - 1.0 / 6.0)
    # Re-reference to the straight line from the leading to the trailing edge.
    # Only the A2 term has anything to remove; x is the fraction along it.
    return term_a1 + term_a2 + a2 * x / 3.0


def alpha_zero_lift(a1, a2):
    """Zero-lift angle of attack, in radians.

    Negative for a conventionally cambered section: it already makes lift at
    zero incidence, so it reaches zero lift only when pitched nose-down.  This
    is why a cambered wing cruises at a lower angle of attack than a symmetric
    one of the same area, which shows up downstream as a slightly smaller hinge
    moment.

    Measured from the chord line the section is drawn on -- leading edge to
    trailing edge, which camber_line re-references to by adding the A2 x/3
    ramp -- so the A2 term moves it by +A2/3.  (It was -A1/2 alone, the
    zero-lift angle of the un-ramped series: an aero model flying every
    reflexed section A2/3 more nose-up than the shape that is built, 2.6 deg
    on the as-built wing.  AVL, on the drawn sections, showed it.)
    """
    return -0.5 * a1 + a2 / 3.0


def cm_quarter_chord(a1, a2):
    """Section pitching moment about the quarter chord.  Inviscid.

    Independent of angle of attack -- that is what makes the quarter chord the
    aerodynamic centre -- so this is the constant the wing has to trim against.
    Negative (nose-down) for ordinary camber, zero when A2 = A1, and positive
    for reflex, which is the whole reason reflex exists.
    """
    return 0.25 * jnp.pi * (a2 - a1)


def camber_max(a1, a2, n=41):
    """Largest |z|/c on the camber line, and the station where it occurs.

    Sampled rather than solved: the extremum of a two-term series has a closed
    form, but it involves a case split on which term dominates, and a split is a
    discontinuity the optimizer would feel.  A fixed grid is smooth in the
    coefficients, which matters more here than the last fraction of a percent of
    accuracy, since this feeds an already-approximate Cl_max correlation.
    """
    x = jnp.linspace(0.0, 1.0, n)
    z = camber_line(x, a1, a2)
    k = jnp.argmax(jnp.abs(z))
    return jnp.abs(z[k]), x[k]


# --- Propeller slipstream -----------------------------------------------------


def induced_velocity(thrust_n, v_inf, disk_area):
    """Slipstream velocity increment from momentum theory.

    Solves the general (non-static) momentum-theory relation

        T = 2 rho A (v_inf + w) w

    for the induced velocity w, which is a quadratic with the positive root

        w = -v_inf/2 + sqrt((v_inf/2)^2 + T / (2 rho A))

    Static hover is the v_inf -> 0 limit, w = sqrt(T / (2 rho A)), so the same
    expression covers hover, transition, and cruise without a special case.
    That matters here because transition is exactly the regime where neither
    limit is a good approximation.
    """
    half_v = 0.5 * v_inf
    return -half_v + jnp.sqrt(half_v ** 2 + thrust_n / (2.0 * RHO * disk_area))


def slipstream_velocity(thrust_n, v_inf, disk_area):
    """Local flow speed over an elevon inside the slipstream."""
    w = induced_velocity(thrust_n, v_inf, disk_area)
    return v_inf + SLIPSTREAM_DEVELOPMENT * 2.0 * w


def washed_span_fraction(motor_y, elevon_inboard_y, elevon_outboard_y):
    """Fraction of the elevon span that sits inside the slipstream.

    Computed as the overlap of two intervals along the span: the slipstream
    footprint centred on the motor, and the elevon.  Written with clipped
    differences so it stays differentiable as the motor slides across the elevon
    edge, which the optimizer will do.
    """
    half_width = 0.5 * SLIPSTREAM_WIDTH_FACTOR * PROP_DIAMETER
    wash_lo = motor_y - half_width
    wash_hi = motor_y + half_width

    overlap = (jnp.minimum(wash_hi, elevon_outboard_y)
               - jnp.maximum(wash_lo, elevon_inboard_y))
    elevon_span = jnp.maximum(elevon_outboard_y - elevon_inboard_y, 1e-9)
    return jnp.clip(overlap / elevon_span, 0.0, 1.0)


def dynamic_pressure_ratio(thrust_n, v_inf, motor_y,
                           elevon_inboard_y, elevon_outboard_y):
    """Span-averaged q over the elevon, relative to freestream q.

    This is the multiplier on control authority from prop wash.  In hover the
    freestream contributes nothing and the ratio is formally infinite, so
    callers in hover should use :func:`control_authority` with the absolute
    dynamic pressure instead of this ratio.
    """
    disk_area = 0.25 * jnp.pi * PROP_DIAMETER ** 2
    v_wash = slipstream_velocity(thrust_n, v_inf, disk_area)
    f = washed_span_fraction(motor_y, elevon_inboard_y, elevon_outboard_y)

    q_inf = jnp.maximum(v_inf ** 2, 1e-9)
    return f * (v_wash ** 2) / q_inf + (1.0 - f)


def elevon_dynamic_pressure(thrust_n, v_inf, motor_y,
                            elevon_inboard_y, elevon_outboard_y):
    """Span-averaged absolute dynamic pressure over the elevon, in Pa.

    Valid in every regime including hover, where the freestream term vanishes
    and the whole contribution comes from the washed fraction.
    """
    disk_area = 0.25 * jnp.pi * PROP_DIAMETER ** 2
    v_wash = slipstream_velocity(thrust_n, v_inf, disk_area)
    f = washed_span_fraction(motor_y, elevon_inboard_y, elevon_outboard_y)

    q_washed = 0.5 * RHO * v_wash ** 2
    q_clean = 0.5 * RHO * v_inf ** 2
    return f * q_washed + (1.0 - f) * q_clean


# --- Control authority --------------------------------------------------------


def pitch_moment(deflection_deg, x_hinge, thrust_n, v_inf, motor_y,
                 elevon_inboard_y, elevon_outboard_y, area, chord):
    """Pitching moment from symmetric elevon deflection, in N.m.

    Both elevons deflect together, so the moment is the section moment carried
    over the elevon span at the local dynamic pressure.
    """
    q = elevon_dynamic_pressure(thrust_n, v_inf, motor_y,
                                elevon_inboard_y, elevon_outboard_y)
    dcm = effective_flap_moment_slope(x_hinge, deflection_deg)
    return q * area * chord * dcm * jnp.radians(deflection_deg)


def roll_moment(deflection_deg, x_hinge, thrust_n, v_inf, motor_y,
                elevon_inboard_y, elevon_outboard_y, chord):
    """Rolling moment from differential elevon deflection, in N.m.

    The lift increment acts at the elevon's spanwise centroid, and both sides
    contribute, hence the factor of two.  Outboard elevon area is worth more
    for roll than inboard area because of the longer moment arm, which is part
    of why elevon spanwise extent is a design variable and not just a fraction.
    """
    q = elevon_dynamic_pressure(thrust_n, v_inf, motor_y,
                                elevon_inboard_y, elevon_outboard_y)
    dcl = effective_flap_lift_slope(x_hinge, deflection_deg)

    elevon_span = elevon_outboard_y - elevon_inboard_y
    centroid_y = 0.5 * (elevon_inboard_y + elevon_outboard_y)
    elevon_area = elevon_span * chord

    delta_lift = q * elevon_area * dcl * jnp.radians(deflection_deg)
    return 2.0 * delta_lift * centroid_y


def yaw_moment(differential_thrust_n, motor_y):
    """Yaw moment from differential thrust, in N.m.

    The only yaw control on the aircraft -- there is no rudder -- so the motor
    spanwise position is what sets yaw authority, and it trades directly against
    the wash coverage and roll inertia that the same variable controls.

    Note the objective cannot currently see any of that.  Every authority floor
    is met with a wide margin at every reachable motor position, and stall speed
    does not depend on where the motors sit, so the cost is flat in motor_frac
    and the optimizer leaves it wherever it started.  Motor position is chosen
    by :func:`motor_frac_preference` below rather than optimized; the sweep in
    ``sweep.py`` is what shows the tradeoff.
    """
    return differential_thrust_n * motor_y


def available_differential_thrust():
    """Largest right-minus-left thrust, in N: one motor at full, the other off.

    Not limited by the throttle: Betaflight's airmode mixer gives up thrust
    tracking for attitude control, shifting the collective to fit the split
    the PID loops ask for inside the motors' range.  (A flight shows it: from
    0.25 on both, a yaw demand took the motors to 0.81 and 0.06.)  The thrust
    is what it costs, for as long as the demand lasts.
    """
    return THRUST_PER_MOTOR * G


def hinge_moment(deflection_deg, x_hinge, thrust_n, v_inf, motor_y,
                 elevon_inboard_y, elevon_outboard_y, chord, alpha_deg=0.0):
    """Aerodynamic torque about the hinge line, in N.m.

    This is what the servo fights, and it is the number the linkage model
    consumes.  Note the elevon chord enters squared while authority grows
    roughly linearly with it, which is the real cost of an oversized elevon.

    Thin-airfoil theory predicts hinge moment poorly because it is dominated by
    the pressure distribution right at the hinge, where the thin approximation
    is weakest.  The coefficients below are representative empirical values for
    a plain flap rather than anything derived, so size the servo with margin.
    """
    q = elevon_dynamic_pressure(thrust_n, v_inf, motor_y,
                                elevon_inboard_y, elevon_outboard_y)
    elevon_chord = (1.0 - x_hinge) * chord
    elevon_span = elevon_outboard_y - elevon_inboard_y

    # Both negative: the aerodynamic load tends to centre the surface.
    ch_alpha = -0.55
    ch_delta = -0.85
    ch = ch_alpha * jnp.radians(alpha_deg) + ch_delta * jnp.radians(deflection_deg)

    return q * (elevon_chord ** 2) * elevon_span * jnp.abs(ch)


def servo_force(hinge_moment_nm, advantage):
    """Servo force needed to hold a hinge moment, in N.

    Virtual work through the linkage: the servo pushes F along its rail while
    the elevon absorbs tau at the hinge, so F = tau / (dx/dtheta) and the
    denominator is exactly the mechanical advantage the linkage model reports.

    ``advantage`` is a design output rather than a constant -- it comes from the
    linkage geometry, which the optimizer chooses -- so it is passed in.  See
    airfoil.linkage_coupling for the units and for why it is no longer pasted
    in from a separate optimization.

    This is the term that punishes an oversized elevon.  Authority grows about
    linearly with elevon chord while hinge moment grows with its square, so past
    some size the servo saturates and further chord buys deflection the servo
    cannot hold -- which is to say, no authority at all.
    """
    return hinge_moment_nm / jnp.maximum(advantage, 1e-9)


# --- Geometry and mass --------------------------------------------------------


def root_section_fraction(span, width=None):
    """Semi-span fraction occupied by the constant-chord centre section.

    Note this *shrinks* as the span grows: the centre strip is a fixed width in
    millimetres, set by the hardware that has to sit in it, so a longer wing is
    a smaller fraction parallel-sided.  Span is a design variable now, so this
    fraction moves with it rather than being a constant of the geometry.
    """
    width = ROOT_SECTION_WIDTH if width is None else width
    return jnp.clip(0.5 * width / (0.5 * span), 0.0, 1.0)


def taper_fraction(span, span_fraction):
    """How far into the taper a station sits, 0 at the root, 1 at the tip.

    Zero across the whole constant-chord centre section, then rising linearly
    over what is left of the semi-span.  Everything that lofts between the root
    and tip sections -- chord, thickness, and the leading edge -- goes through
    this, so the parallel-sided centre strip exists once rather than being
    re-derived in every consumer.
    """
    f0 = root_section_fraction(span)
    remaining = jnp.maximum(1.0 - f0, 1e-9)
    return jnp.clip((span_fraction - f0) / remaining, 0.0, 1.0)


def planform(span, root_chord, tip_chord, pf=None):
    """Wing area and mean aerodynamic chord.

    The wing is a constant-chord centre section of width ROOT_SECTION_WIDTH
    joined to a straight-tapered outer panel, so both quantities are the
    span-weighted combination of a rectangle and a trapezoid rather than the
    single trapezoid a pure taper would give.

    MAC is the standard integral (2/S) * integral of c^2 over the semi-span,
    which for these two pieces is closed form: the rectangle contributes
    c_root^2 over its span, the trapezoid the usual (2/3) c_r (1+L+L^2)/(1+L).

    With ``pf`` (see make_planform) the chord runs root -> break -> tip.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord)
    area = 2.0 * pf_integral(pf, lambda s: s.chord, lifting=True)
    int_c2 = pf_integral(pf, lambda s: s.chord ** 2, lifting=True)
    mac = 2.0 * int_c2 / jnp.maximum(area, 1e-12)
    return area, mac


# --- Planform: three sections and a break station --------------------------------
#
# The wing is lofted through three independent sections -- root, break and tip
# -- at four spanwise stations, as fractions of the semi-span: the root (0), the
# edge of the constant-chord centre strip (f0, a prism of the root section), the
# break (fb, anywhere along the tapered span), and the tip (1).  Each section
# has its own chord, maximum thickness, camber (A1, A2), leading-edge position
# fore-and-aft and up-and-down, and incidence, and everything runs linearly
# between stations.  Nothing ties the break section to the root or the tip: it
# can be longer than the root, thinner than the tip, sit ahead of both, or
# carry a different camber and twist from either.  So the inner panel (f0..fb)
# can be a deep, heavily swept nose fairing and the outer panel (fb..1) a thin,
# moderately swept wing -- or a gull, or a cranked arrow.
#
# Conventions, the same as the strip model's (sim/wing_jax.py):
#   le    leading edge of the *untwisted* section, m aft of the root LE
#   z     height of that leading edge above the root chord plane, m (up +)
#   inc   incidence, degrees, nose-up positive, about the section's quarter
#         chord -- so (le + c/4, z) is the point that stays put as it twists
# The root's le and z are the origin; its incidence is relative to the body x
# axis, which is the thrust line.
#
# Everything that integrates over the span (area, MAC, centroids, volume,
# aerodynamic centre) does it by Gauss-Legendre over the three linear segments,
# which is exact for the polynomial integrands involved.


class Planform(NamedTuple):
    span: Any
    f: Any         # (4,) semi-span fractions of the stations
    chord: Any     # (4,) m
    thick: Any     # (4,) m, maximum section thickness
    le: Any        # (4,) m, leading edge aft of the root LE
    a1: Any        # (4,) camber coefficients
    a2: Any
    z: Any         # (4,) m, leading edge above the root chord plane
    inc: Any       # (4,) deg, incidence about the quarter chord, nose-up +
    wl: Any = None      # the winglet's variables (winglet_*), or None: no winglet


class Section(NamedTuple):
    """The loft at one or more semi-span fractions (see pf_at)."""
    chord: Any
    thick: Any
    le: Any
    a1: Any
    a2: Any
    z: Any
    inc: Any


# The break is kept this far inside the tapered span, so neither panel has
# zero width.  Not a design bound: a break at the end of the span is the same
# wing as one just inside it.
BREAK_FRAC_EPS = 0.01


def make_planform(span, root_chord, tip_chord, root_thickness=0.0,
                  tip_thickness=0.0, le_sweep_deg=0.0, a1=0.0, a2=0.0,
                  tip_a1=None, tip_a2=None, break_frac=0.5, break_chord=None,
                  break_thickness=None, break_a1=None, break_a2=None,
                  break_le=None, tip_le=None, break_z=0.0, tip_z=0.0,
                  root_inc=0.0, break_inc=None, tip_inc=0.0, root_width=None,
                  winglet=None):
    """The planform from root, break and tip sections.

    ``break_frac`` places the break along the tapered span (0 at the centre
    strip's edge, 1 at the tip).  Every break-section value left as None is
    put on the straight line from root to tip, and the leading edges, when
    not given, on a single line swept at ``le_sweep_deg`` -- which is the
    two-section wing the older callers mean.
    """
    tip_a1 = a1 if tip_a1 is None else tip_a1
    tip_a2 = a2 if tip_a2 is None else tip_a2
    tb = jnp.clip(break_frac, BREAK_FRAC_EPS, 1.0 - BREAK_FRAC_EPS)
    semi = 0.5 * span
    f0 = root_section_fraction(span, root_width)
    fb = f0 + tb * (1.0 - f0)
    line = lambda root, tip, given: root + tb * (tip - root) if given is None else given
    tan_le = jnp.tan(jnp.radians(le_sweep_deg))
    tip_le = tan_le * (1.0 - f0) * semi if tip_le is None else tip_le
    st = lambda r, b, t: jnp.stack(jnp.broadcast_arrays(r, r, b, t)).astype(float)
    return Planform(
        span=span,
        f=jnp.stack(jnp.broadcast_arrays(0.0, f0, fb, 1.0)).astype(float),
        chord=st(root_chord, line(root_chord, tip_chord, break_chord), tip_chord),
        thick=st(root_thickness, line(root_thickness, tip_thickness, break_thickness),
                 tip_thickness),
        le=st(0.0, line(0.0, tip_le, break_le), tip_le),
        a1=st(a1, line(a1, tip_a1, break_a1), tip_a1),
        a2=st(a2, line(a2, tip_a2, break_a2), tip_a2),
        z=st(0.0, break_z, tip_z),
        inc=st(root_inc, line(root_inc, tip_inc, break_inc), tip_inc),
        wl=winglet)


def planform_of(g):
    """The planform of an unpacked design (see unpack)."""
    return make_planform(
        g["span"], g["root_chord"], g["tip_chord"], g["root_thickness"],
        g["tip_thickness"], 0.0, g["camber_a1"], g["camber_a2"],
        g["tip_camber_a1"], g["tip_camber_a2"], g["break_frac"],
        g["break_chord"], g["break_thickness"], g["break_camber_a1"],
        g["break_camber_a2"], g["break_le"], g["tip_le"], g["break_z"],
        g["tip_z"], g["root_incidence_deg"], g["break_incidence_deg"],
        g["tip_incidence_deg"], g["root_width"],
        {k: g[k] for k in WINGLET_VARS} if WINGLET else None)


# --- Winglets ------------------------------------------------------------------
#
# The wing carried on past its tip along a curve in the y-z plane: a circular
# blend of radius winglet_radius turning the outer panel down by
# winglet_cant_deg (90: square to it, more: leaning back inboard), then a
# straight fin winglet_height long.  The sections loft on along it: the
# leading edge swept back at winglet_sweep_deg along the curve, the chord to
# winglet_chord_frac of the tip's, the thickness ratio to winglet_tc, the
# camber to winglet_camber (A1, no reflex), and the incidence, turned about
# the curve, to winglet_toe_deg (toe-out positive: the leading edge outboard
# on a fin hanging down) -- within the blend, so the straight fin has the one
# toe all along it rather than twisting on down its length.  The strip model carries it in the same lattice as
# the wing (sim/wing_jax.py winglet strips), and it is a hollow shell with
# infill like the rest of the wing.
#
# WINGLET switches it on: a design without one has no such strips, and the
# variables then do nothing.
WINGLET = True
WINGLET_VARS = ("winglet_cant_deg", "winglet_radius", "winglet_height", "winglet_chord_frac",
                "winglet_sweep_deg", "winglet_toe_deg", "winglet_tc", "winglet_camber")
WINGLET_BLEND_SEGMENTS = 8   # straight pieces the blend's arc is lofted through
WINGLET_STRIPS = 6           # strip-model strips per winglet
WINGLET_MIN_THICKNESS = 0.003   # m, at the fin's tip: two walls and a web between


def winglet_stations(pf):
    """The right winglet's stations (u, y, z, le, chord, tc, a1, a2,
    twist_deg), the tip first: the curve's length from the tip, out from the
    centreline, the leading edge's height above the root chord plane and
    distance aft of the root's, m (sim/wing_config.py Params.winglet)."""
    wl = pf.wl
    semi = 0.5 * pf.span
    phi0 = jnp.arctan2(pf.z[3] - pf.z[2], jnp.maximum((pf.f[3] - pf.f[2]) * semi, 1e-9))
    th = jnp.radians(wl["winglet_cant_deg"])
    R, h = wl["winglet_radius"], wl["winglet_height"]
    k = jnp.arange(WINGLET_BLEND_SEGMENTS + 1) / WINGLET_BLEND_SEGMENTS
    phi = phi0 - th * k
    cy, cz = semi + R * jnp.sin(phi0), pf.z[3] - R * jnp.cos(phi0)       # the arc's centre
    yb, zb = cy - R * jnp.sin(phi), cz + R * jnp.cos(phi)
    # the arc's length, kept off zero so the stations stay apart at no cant
    lb = jnp.maximum(R * th, 1e-4)
    u = jnp.concatenate([lb * k, (lb + h)[None]])
    y = jnp.concatenate([yb, (yb[-1] + h * jnp.cos(phi[-1]))[None]])
    z = jnp.concatenate([zb, (zb[-1] + h * jnp.sin(phi[-1]))[None]])
    s = u / u[-1]
    c0, tc0 = pf.chord[3], pf.thick[3] / jnp.maximum(pf.chord[3], 1e-9)
    lerp = lambda a, b: a + (b - a) * s
    return {"u": u, "y": y, "z": z,
            "le": pf.le[3] + jnp.tan(jnp.radians(wl["winglet_sweep_deg"])) * u,
            "chord": lerp(c0, wl["winglet_chord_frac"] * c0), "tc": lerp(tc0, wl["winglet_tc"]),
            "a1": lerp(pf.a1[3], wl["winglet_camber"]), "a2": lerp(pf.a2[3], 0.0),
            "twist_deg": pf.inc[3] + (wl["winglet_toe_deg"] - pf.inc[3]) * jnp.minimum(u / lb, 1.0)}


def winglet_mass(pf, n=24):
    """One winglet's shell and infill, as the wing's (wing_mass, infill_mass)
    per unit length of the curve, at n points along it: (dm kg, x m aft of
    the root LE, y m out, z m up), arrays."""
    st = winglet_stations(pf)
    u = (jnp.arange(n) + 0.5) / n * st["u"][-1]
    i = lambda k: jnp.interp(u, st["u"], st[k])
    c, tc, le = i("chord"), i("tc"), i("le")
    du = st["u"][-1] / n
    shell = 2.0 * (1.0 + 1.5 * tc ** 2) * c * du * skin_areal_density()
    fill = (INFILL_VOLUME_FRACTION * FILAMENT_DENSITY
            * jnp.maximum(SECTION_AREA_FACTOR * c * tc * c - 2.0 * WALL_THICKNESS * c, 0.0) * du)
    dm = shell + fill
    x = (shell * (le + 0.5 * c) + fill * (le + SECTION_AREA_CENTROID * c)) / jnp.maximum(dm, 1e-12)
    return dm, x, i("y"), i("z")


def winglet_constraints(pf):
    st = winglet_stations(pf)
    return {"winglet_thickness": jnp.maximum(
                0.0, WINGLET_MIN_THICKNESS - st["tc"][-1] * st["chord"][-1]) / 0.001,
            "winglet_span": jnp.maximum(0.0, jnp.max(st["y"]) - 0.5 * MAX_SPAN) / 0.001}


def winglet_items(pf):
    """Both winglets' mass and its centroid (m aft of the root LE, m above the
    root chord plane), zero without them."""
    if pf is None or pf.wl is None:
        return jnp.zeros(()), jnp.zeros(()), jnp.zeros(())
    dm, x, _, z = winglet_mass(pf)
    m = jnp.sum(dm)
    return 2.0 * m, jnp.sum(dm * x) / m, jnp.sum(dm * z) / m


def pf_at(pf, span_fraction):
    """The loft (a Section) at a semi-span fraction, or an array of them.

    Linear across each panel, but the thickness as the CAD and the strips
    loft it (sim.wing_mesh.section_geom): the thickness *ratio* linear, times
    the chord.  Linear thickness, as this used to be, is up to ~3 mm thicker
    mid-panel on a steeply tapered thick root (FPV v5's 155 -> 67 mm inner
    panel), which put a direct-drive servo the model passed 1.3 mm through
    the printed belly."""
    # One panel lookup shared by every field.  A jnp.interp per field traces
    # to ~100 operations each, and with ~240 calls that was 80% of the
    # model's graph, enough to run a CPU compile of its gradient out of memory.
    u = jnp.asarray(span_fraction, pf.f.dtype)
    k = jnp.clip(jnp.sum(u[..., None] >= pf.f, axis=-1) - 1, 0, pf.f.shape[0] - 2)
    width = pf.f[k + 1] - pf.f[k]
    t = jnp.clip((u - pf.f[k]) / jnp.where(width > 0.0, width, 1.0), 0.0, 1.0)
    fields = jnp.stack([pf.chord, pf.thick / jnp.maximum(pf.chord, 1e-9), pf.le,
                        pf.a1, pf.a2, pf.z, pf.inc])
    chord, tc, le, a1, a2, z, inc = fields[:, k] * (1.0 - t) + fields[:, k + 1] * t
    return Section(chord, tc * chord, le, a1, a2, z, inc)


def pf_le_point(pf, span_fraction):
    """Where the leading edge actually is once the section is twisted about
    its quarter chord: (m aft of the root LE, m above the root chord plane).

    The motor booms leave the wing here.  Twist moves it by a quarter chord
    times the angle, which is a millimetre or two -- small, but it is what
    puts a motor on a twisted section where the section really is.
    """
    s = pf_at(pf, span_fraction)
    tw = jnp.radians(s.inc)
    return (s.le + 0.25 * s.chord * (1.0 - jnp.cos(tw)),
            s.z + 0.25 * s.chord * jnp.sin(tw))


_GL_U, _GL_W = (0.5 * (np.polynomial.legendre.leggauss(4)[0] + 1.0),
                0.5 * np.polynomial.legendre.leggauss(4)[1])


def pf_centre_lift(pf):
    """(fraction of its lift, where it acts in m aft of the root LE) for the
    centre strip: it lifts only where its chord overlaps the first lifting
    section outboard -- the root while the inner panel lifts, the break once
    the inner panel is past the cutoff -- so a nose or pod ahead of the wing
    is body, not wing (sim/wing_jax.strips does the same)."""
    from sim import wing_jax
    rc = pf.chord[0]
    lf_in = wing_jax.lift_scale(jnp.radians(pf_panel_sweeps(pf, 0.25)[0]), MAX_PANEL_SWEEP_DEG)
    b_le = pf.le[2]
    lap = jnp.clip(jnp.minimum(rc, b_le + pf.chord[2]) - jnp.maximum(0.0, b_le), 0.0, rc)
    frac = lf_in + (1.0 - lf_in) * lap / jnp.maximum(rc, 1e-9)
    x = (lf_in * 0.25 * rc + (1.0 - lf_in) * (jnp.maximum(0.0, b_le) + 0.25 * lap)) \
        / jnp.maximum(frac, 1e-9)
    return frac, x


def pf_lift_factors(pf):
    """Fraction of its lift each of the three segments (centre strip, inner
    panel, outer panel) keeps: the strip model's fade past
    MAX_PANEL_SWEEP_DEG of quarter-chord sweep (sim/wing_jax.lift_scale), and
    the centre strip's overlap rule (pf_centre_lift)."""
    from sim import wing_jax
    lam_in, lam_out = pf_panel_sweeps(pf, 0.25)
    return [pf_centre_lift(pf)[0]] + [wing_jax.lift_scale(jnp.radians(lam), MAX_PANEL_SWEEP_DEG)
                                      for lam in (lam_in, lam_out)]


def pf_integral(pf, fn, along_surface=False, lifting=False):
    """Integral over one semi-span (in metres of span) of fn(Section), every
    field linear on each segment.

    ``along_surface`` integrates along the panels rather than their plan
    view: a panel with dihedral is longer than its span by the secant of the
    angle, which is what its skin and its volume see (its lift does not).
    ``lifting`` weights each panel by the lift it keeps (pf_lift_factors), so
    a panel swept past the cutoff drops out of area, MAC and the
    aerodynamic centre the way it drops out of the strip model."""
    total = 0.0
    semi = 0.5 * pf.span
    lf = pf_lift_factors(pf) if lifting else [1.0, 1.0, 1.0]
    for k in range(3):
        df = pf.f[k + 1] - pf.f[k]
        f = pf.f[k] + _GL_U * df
        seg = jnp.sum(_GL_W * fn(pf_at(pf, f))) * df
        if along_surface:
            dz = pf.z[k + 1] - pf.z[k]
            seg = seg * jnp.sqrt(1.0 + (dz / jnp.maximum(df * semi, 1e-9)) ** 2)
        total = total + seg * lf[k]
    return total * semi


def faded_span(pf):
    """Fraction of the semi-span whose lift the model leaves out past the
    sweep cutoff, each segment (centre strip, inner and outer panel)
    weighted by the share of its lift it loses (pf_lift_factors)."""
    lf = pf_lift_factors(pf)
    spans = (pf.f[1] - pf.f[0], pf.f[2] - pf.f[1], pf.f[3] - pf.f[2])
    return sum((1.0 - l) * w for l, w in zip(lf, spans))


def elevon_root_y(pf):
    """Innermost span station (m) an elevon may start at: the edge of the
    centre strip, carried out to the break by as much of the inner panel as
    the sweep cutoff fades out (pf_lift_factors) -- a panel that does not
    lift is the transition from the pod to the wing."""
    y = pf.f * 0.5 * pf.span
    return y[1] + (1.0 - pf_lift_factors(pf)[1]) * (y[2] - y[1])


def pf_panel_sweeps(pf, chord_fraction=0.25):
    """Sweep of a constant-chord-fraction line on the inner (f0..fb) and outer
    (fb..1) panels, degrees, positive aft."""
    x = pf.le + chord_fraction * pf.chord
    y = pf.f * 0.5 * pf.span
    ang = lambda i, j: jnp.degrees(jnp.arctan2(x[j] - x[i], jnp.maximum(y[j] - y[i], 1e-9)))
    return ang(1, 2), ang(2, 3)


def pf_panel_dihedrals(pf):
    """Dihedral of the inner (f0..fb) and outer (fb..1) panels, degrees,
    tips up positive (anhedral negative), from the leading-edge heights."""
    y = pf.f * 0.5 * pf.span
    ang = lambda i, j: jnp.degrees(jnp.arctan2(pf.z[j] - pf.z[i], jnp.maximum(y[j] - y[i], 1e-9)))
    return ang(1, 2), ang(2, 3)


def reynolds(v_inf, chord):
    """Chord-based Reynolds number.

    Worth computing at the tip as well as the mean: the tip chord is smaller, so
    the tip runs at a lower Re and stalls earlier, compounding the tip-stall
    tendency that sweep already creates.
    """
    return RHO * v_inf * chord / MU


# --- Sweep --------------------------------------------------------------------
#
# Area and mean aerodynamic chord depend only on the chord distribution, not on
# where the sections sit fore and aft, so nothing above needs sweep.  What sweep
# changes is where the lift acts, which is what a stability model would use --
# and there is not one here yet.  These functions exist so the geometry is
# stated explicitly rather than implied by whatever the plots happen to draw,
# and so the quarter-chord sweep is visible: with a straight leading edge and
# taper, the quarter-chord line sweeps *forward*, which is the wrong direction
# for a tailless aircraft.


def leading_edge_x(span, span_fraction, le_sweep_deg, pf=None):
    """Leading edge position aft of the root leading edge, in m.

    The centre section is unswept as well as untapered -- it is a straight
    extrusion of the root -- so the sweep starts at the outboard edge of that
    strip.  ``le_sweep_deg`` is the sweep of the outer panel, and the tip ends
    up slightly less far aft than a wing swept from the centreline would.
    """
    if pf is None:
        f0 = root_section_fraction(span)
        swept = jnp.maximum(span_fraction - f0, 0.0) * 0.5 * span
        return jnp.tan(jnp.radians(le_sweep_deg)) * swept
    return pf_at(pf, span_fraction)[2]


def quarter_chord_sweep_deg(span, root_chord, tip_chord, le_sweep_deg, pf=None):
    """Sweep of the quarter-chord line, degrees, positive aft.

    The aerodynamically meaningful sweep, since section lift acts near the
    quarter chord.  Taper drags it forward of the leading-edge sweep: each
    section's quarter chord sits a quarter of its own chord aft of its leading
    edge, and outboard chords are shorter, so the quarter-chord line leans
    forward relative to the leading edge by an amount that grows with taper.

    Root to tip, as one line; pf_panel_sweeps gives each panel's.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, le_sweep_deg=le_sweep_deg)
    semi = 0.5 * span
    dx = (pf.le[3] + 0.25 * pf.chord[3]) - 0.25 * pf.chord[0]
    return jnp.degrees(jnp.arctan2(dx, semi))


def trailing_edge_sweep_deg(span, root_chord, tip_chord, le_sweep_deg, pf=None):
    """Sweep of the trailing edge, degrees, positive aft."""
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, le_sweep_deg=le_sweep_deg)
    semi = 0.5 * span
    dx = (pf.le[3] + pf.chord[3]) - pf.chord[0]
    return jnp.degrees(jnp.arctan2(dx, semi))


def surface_area(pf):
    """Planform area measured along the panels, both halves, in m^2: the
    lifting area (see planform) stretched by each panel's dihedral, which is
    what the skin covers."""
    return 2.0 * pf_integral(pf, lambda s: s.chord, along_surface=True)


def wing_mass(span, root_chord, tip_chord, root_thickness, tip_thickness, pf=None):
    """Structural mass of a hollow printed shell, in kg.

    Wetted area is approximated as the planform area times a perimeter factor
    that accounts for the airfoil's curved upper and lower surfaces being longer
    than the chord.  For thin sections the factor is close to 2; thickness adds
    a little.  Both surfaces, hence the 2.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, root_thickness, tip_thickness)
    area = surface_area(pf)
    # mean thickness ratio: the mean of root and tip, as for the two-section
    # wing, plus half the break section's departure from the section the
    # straight root-to-tip wing has there (zero for a break on that line)
    tau = pf.thick / jnp.maximum(pf.chord, 1e-9)
    s_b = (pf.f[2] - pf.f[1]) / jnp.maximum(pf.f[3] - pf.f[1], 1e-12)
    line = lambda v: v[1] + (v[3] - v[1]) * s_b
    tau_line = line(tau)                  # the ratio is what is linear (pf_at)
    mean_thickness_ratio = 0.5 * (tau[1] + tau[3]) + 0.5 * (tau[2] - tau_line)
    perimeter_factor = 2.0 * (1.0 + 1.5 * mean_thickness_ratio ** 2)
    return area * perimeter_factor * skin_areal_density()


def wing_internal_volume(span, root_chord, tip_chord, root_thickness,
                         tip_thickness, pf=None):
    """Volume enclosed by the wing skin, in m^3.

    Each section encloses SECTION_AREA_FACTOR * chord * thickness, less the
    depth the skin itself takes up top and bottom.  Chord and thickness are both
    linear across the tapered panel, so their product is quadratic and its
    integral closed form; the centre strip is a prism of the root section.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, root_thickness, tip_thickness)
    int_ct = pf_integral(pf, lambda s: s.chord * s.thick, along_surface=True)
    area = surface_area(pf)
    gross = 2.0 * SECTION_AREA_FACTOR * int_ct
    return jnp.maximum(gross - 2.0 * WALL_THICKNESS * area, 0.0)


def infill_mass(span, root_chord, tip_chord, root_thickness, tip_thickness, pf=None):
    """Mass of the honeycomb infill inside the shell, in kg.

    The webs run the full internal depth wherever they fall, so the infill is a
    fixed volume fraction of the enclosed section -- see
    INFILL_VOLUME_FRACTION.
    """
    return (INFILL_VOLUME_FRACTION * FILAMENT_DENSITY
            * wing_internal_volume(span, root_chord, tip_chord,
                                   root_thickness, tip_thickness, pf=pf))


def total_mass(span, root_chord, tip_chord, root_thickness, tip_thickness,
               standoff, pf=None):
    """All-up mass, in kg.

    Everything except the booms is fixed; the booms are not, which is what makes
    the motor standoff cost something on the scale rather than only in the CG.
    """
    return (wing_mass(span, root_chord, tip_chord, root_thickness,
                      tip_thickness, pf=pf)
            + infill_mass(span, root_chord, tip_chord, root_thickness,
                          tip_thickness, pf=pf)
            + FIXED_MASS
            + boom_mass(standoff)
            + winglet_items(pf)[0])


# --- Balance ------------------------------------------------------------------
#
# Everything in this section measures chordwise position aft of the *root*
# leading edge, in metres.  That origin is arbitrary but it has to be stated,
# because the centre of gravity and the aerodynamic centre are only meaningful
# relative to each other and a sign error between them inverts the stability
# conclusion.  Aft is positive throughout.


def motor_station(standoff):
    """Chordwise position of the motor mass centre, in m aft of the leading
    edge *at the motor's own spanwise station*.  See :func:`motor_le_x` for
    where that leading edge is.

    Derived from the prop rather than chosen.  The prop disk is ``standoff``
    ahead of the leading edge (the clearance checks hold it there), the mount
    face MOTOR_BODY_LENGTH behind the disk, and the mass centre
    MOTOR_CG_AHEAD_OF_MOUNT ahead of the face -- all measured off the motor
    part.

    The result is negative on any boom long enough to clear the prop -- the
    motors sit ahead of the wing -- which is the entire reason a tailless
    aircraft with the battery inside the wing can balance at all.

    Prop tip clearance is checked separately in :func:`prop_clearance_slack`
    rather than folded in here.  Both are set by the same standoff, but they ask
    different questions of it: that one asks whether the blade misses the
    leading edge, this one where the motor's mass acts.
    """
    return -(standoff - MOTOR_BODY_LENGTH + MOTOR_CG_AHEAD_OF_MOUNT)


def motor_mount_station(standoff):
    """The mount face, in m aft of the leading edge at the motor's station:
    where the boom ends and the motor's leads come out."""
    return -(standoff - MOTOR_BODY_LENGTH)


def prop_clearance_slack(standoff):
    """Axial gap between the prop disk and the leading edge, in m.

    Positive means the blade clears.  This is one subtraction, and it is only
    half the check: the disk plane is ``standoff`` ahead of the leading edge
    at the motor's own station, so this is the margin that station keeps.
    What it cannot see is that the swept leading edge is *forward* of the
    disk plane at inboard stations, where the blade still reaches -- that gap
    is prop_disk_slack's, and it binds first on most sweeps.
    """
    return standoff - PROP_TIP_CLEARANCE


def prop_disk_slack(motor_y, standoff, pf):
    """Smallest gap between the swept prop disk and the wing, in m.

    The prop is a tractor: its blades sweep every point within PROP_DIAMETER/2
    of the shaft in one chordwise plane, ``standoff`` ahead of the leading
    edge at the motor's station.  On a swept wing the leading edge steps
    *forward* inboard of that station, so inboard sections can cross the disk
    plane -- and where one does, the blade passes through the wing.  That is
    the term two earlier versions approximated as tan(sweep) * prop_radius and
    a third called fictitious; it is real (the disk has no chordwise extent,
    but the *wing* crosses the disk plane), though the early bound was loose:
    the blade reaches an inboard station only where its z there falls on the
    section, so the strike set is narrower than the whole swept circle.

    Measured as the least distance in the disk plane between the shaft axis
    and the wing surface, over the stations the disk reaches, minus the blade
    radius.  Positive means the blades miss.  The distance is in the yz
    plane: the disk cuts a chordwise slice through each inboard section, and
    only the z interval that slice occupies can be struck.  Sections are
    evaluated the way wing_mesh.station draws them -- camber plus half
    thickness, rotated about the quarter chord by the local incidence, at the
    section's own height.  The shaft sits on the leading edge of the motor's
    section, parallel to the body x axis (see pf_le_point).
    """
    semi = 0.5 * pf.span
    R = 0.5 * PROP_DIAMETER
    my = jnp.clip(jnp.abs(motor_y), 0.0, semi)
    x_le, z_motor = pf_le_point(pf, my / semi)
    x_disk = x_le - standoff
    # stations the blade reaches, from the motor to its inboard tip
    y = jnp.clip(my - jnp.linspace(0.0, 1.0, 64) * R, 0.0, semi)
    sec = pf_at(pf, y / semi)
    chord = sec.chord
    # chordwise offset of the disk plane behind the local nose; the wing is
    # only struck where it exists at the disk plane
    u = x_disk - sec.le
    in_wing = (u >= 0.0) & (u <= chord)
    xf = jnp.clip(u / chord, 0.0, 1.0)
    ht = 0.5 * thickness_at(xf, sec.thick / chord)
    zc = camber_line(xf, sec.a1, sec.a2)
    xa = xf - 0.25
    tw = jnp.radians(sec.inc)
    stw, ctw = jnp.sin(tw), jnp.cos(tw)
    z_up = sec.z + (-xa * stw + (zc + ht) * ctw) * chord      # up, root plane 0
    z_dn = sec.z + (-xa * stw + (zc - ht) * ctw) * chord
    dz = jnp.maximum(0.0, jnp.maximum(z_dn - z_motor, z_motor - z_up))
    # floored so the gradient stays finite where the shaft meets a section
    # (masked out below, but a where() still differentiates sqrt(0))
    dist = jnp.sqrt(jnp.maximum((y - my) ** 2 + dz ** 2, 1e-18))
    return jnp.min(jnp.where(in_wing, dist, 1e9)) - R


def motor_le_x(span, le_sweep_deg, motor_y, pf=None):
    """Leading edge at the motor's spanwise station, in m aft of the root LE.

    Where the boom leaves the wing, and so the origin both motor_station and
    the boom are measured from.  On a swept wing this is well aft of the root:
    at 41 degrees and 60 mm out it is 48 mm, which is more than the boom is
    long.  The CG sum and the wire run read it from here so the two cannot
    disagree about where the motor is.
    """
    return leading_edge_x(span, jnp.abs(motor_y) / jnp.maximum(0.5 * span,
                                                               1e-9),
                          le_sweep_deg, pf=pf)


def fc_station(root_chord, station=FC_STATION_DEFAULT):
    """Chordwise position of the flight controller's centre, in m aft of the
    root LE, for its ``station`` as a fraction of the root chord.

    On the centreline, on the cell or beside it (see bay_layout); every
    harness starts here.
    """
    return station * root_chord


def motor_wire_length(span, root_chord, le_sweep_deg, motor_y, standoff, pf=None,
                      fc_station_frac=FC_STATION_DEFAULT):
    """Wire run from the flight controller to a motor, in m.

    A straight-line distance in three components, because that is what a harness
    actually has to span and no one of them dominates:

      * spanwise, from the centreline out to the motor's station;
      * chordwise, from the FC's station forward to the leading edge at the
        motor -- which sweep pushes *aft*, lengthening the run;
      * the boom, forward again to the mount face, where the motor's leads
        come out of its base.

    Measuring only the spanwise term, which is what this model did before the
    motors sat on booms, understates the run badly on a swept wing: at 45
    degrees the leading edge at a 30 mm station is already 30 mm aft of the
    root's, and the boom adds its own length on top of that.  The harness is a
    fixed length of wire, so the whole run is what it has to cover.

    Straight-line rather than routed around the structure.  A real harness runs
    inside the wing and turns corners, so this is a lower bound on the length
    needed; MAX_MOTOR_WIRE is read off the build the same way, so the two
    errors are alike.
    """
    dy = jnp.abs(motor_y)
    x_fc = fc_station(root_chord, fc_station_frac)
    x_mount = motor_le_x(span, le_sweep_deg, motor_y, pf=pf) + motor_mount_station(standoff)
    dx = x_fc - x_mount
    return jnp.sqrt(dy ** 2 + dx ** 2)


def servo_wire_length(span, root_chord, tip_chord, root_thickness,
                      tip_thickness, le_sweep_deg, servo_span_frac,
                      servo_chord_frac, pf=None, fc_station_frac=FC_STATION_DEFAULT):
    """Wire run from the flight controller to a servo, in m.

    The same two components as the motor's, without a boom: out to the servo's
    spanwise station, and fore or aft to where it sits in its own section, which
    sweep has carried aft along with the leading edge.
    """
    semi = 0.5 * span
    dy = jnp.abs(servo_span_frac * semi)

    servo_chord, _ = local_geometry(span, root_chord, tip_chord, root_thickness,
                                    tip_thickness, servo_span_frac, pf=pf)
    x_servo = (leading_edge_x(span, servo_span_frac, le_sweep_deg, pf=pf)
               + servo_chord_frac * servo_chord)
    dx = x_servo - fc_station(root_chord, fc_station_frac)
    return jnp.sqrt(dy ** 2 + dx ** 2)


def wing_centroid_x(span, root_chord, tip_chord, le_sweep_deg, pf=None):
    """Chordwise centroid of the wing skin, in m aft of the root LE.

    The skin is a lamina of uniform areal density, so its centroid is the
    area-weighted mean of each station's own mid-chord.  Split into the
    constant-chord centre strip and the tapered panel, matching :func:`planform`
    so the two cannot disagree about what the wing is.

    Sweep enters here and nowhere else in the mass accounting, which is what
    makes le_sweep_deg finally cost something: sweeping the wing aft drags the
    skin centroid aft with it, moving the CG toward the aerodynamic centre and
    eating the static margin that the same sweep was meant to buy.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, le_sweep_deg=le_sweep_deg)
    area = pf_integral(pf, lambda s: s.chord)
    moment = pf_integral(pf, lambda s: s.chord * (s.le + 0.5 * s.chord))
    return moment / jnp.maximum(area, 1e-12)


def infill_centroid_x(span, root_chord, tip_chord, root_thickness,
                      tip_thickness, le_sweep_deg, pf=None):
    """Chordwise centroid of the infill, in m aft of the root LE.

    Weighted by section area (chord times thickness) rather than chord alone,
    and sitting at SECTION_AREA_CENTROID of each chord rather than mid chord, so
    it lands inboard and forward of the skin centroid.  The panel integrand is
    cubic in the taper fraction, which three-point Simpson still integrates
    exactly.  The skin-thickness deduction in wing_internal_volume is ignored
    here; it shifts the centroid by a fraction of a millimetre.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, root_thickness, tip_thickness, le_sweep_deg)
    w = pf_integral(pf, lambda s: s.chord * s.thick)
    moment = pf_integral(pf, lambda s: s.chord * s.thick * (s.le + SECTION_AREA_CENTROID * s.chord))
    return moment / jnp.maximum(w, 1e-12)


def cg_station(span, root_chord, tip_chord, root_thickness, tip_thickness,
               le_sweep_deg, battery_station, servo_chord_frac,
               servo_span_frac, standoff, motor_y, pf=None,
               fc_station_frac=FC_STATION_DEFAULT, vtx_station_frac=VTX_STATION_DEFAULT):
    """Centre of gravity, in m aft of the root leading edge.

    A mass-weighted sum over every item the aircraft is made of.  The wing skin
    and the battery dominate and pull aft; the motors are the only thing pulling
    forward, and they do it with a short arm and a small mass, which is why the
    battery station ends up being the strongest lever the optimizer has on
    balance.

    The servos are placed at their own spanwise station's leading edge plus
    their chordwise fraction, so moving them fore and aft moves the CG the way
    it really would.  It is a small term -- 9 g against 80 -- but it is free to
    include and it stops servo_chord_frac from being decided purely by
    packaging.  The flight controller the same: 7 g at its own station.
    """
    items = mass_items(span, root_chord, tip_chord, root_thickness,
                       tip_thickness, le_sweep_deg, battery_station,
                       servo_chord_frac, servo_span_frac, standoff, motor_y,
                       pf=pf, fc_station_frac=fc_station_frac,
                       vtx_station_frac=vtx_station_frac)
    mass = sum(m for m, _ in items.values())
    moment = sum(m * x for m, x in items.values())
    return moment / jnp.maximum(mass, 1e-12)


def mass_items(span, root_chord, tip_chord, root_thickness, tip_thickness,
               le_sweep_deg, battery_station, servo_chord_frac,
               servo_span_frac, standoff, motor_y, pf=None,
               fc_station_frac=FC_STATION_DEFAULT, vtx_station_frac=VTX_STATION_DEFAULT):
    """Every item of mass as ``name -> (mass in kg, station in m aft of root LE)``.

    The breakdown :func:`cg_station` sums, exposed rather than kept internal so
    that anything wanting to show *why* the centre of gravity sits where it does
    -- the plots, in particular -- reads the same numbers the constraint does
    instead of recomputing them and drifting out of agreement.
    """
    w_mass = wing_mass(span, root_chord, tip_chord, root_thickness,
                       tip_thickness, pf=pf)
    x_wing = wing_centroid_x(span, root_chord, tip_chord, le_sweep_deg, pf=pf)
    i_mass = infill_mass(span, root_chord, tip_chord, root_thickness,
                         tip_thickness, pf=pf)
    x_infill = infill_centroid_x(span, root_chord, tip_chord, root_thickness,
                                 tip_thickness, le_sweep_deg, pf=pf)

    # Battery: a box on the centreline whose forward face is at its station, so
    # its mass acts half its own length aft of that.
    x_battery = battery_station * root_chord + 0.5 * BATTERY_LENGTH

    # Servos: at their own section, which is swept aft of the root.
    servo_chord, _ = local_geometry(span, root_chord, tip_chord, root_thickness,
                                    tip_thickness, servo_span_frac, pf=pf)
    x_servo = (leading_edge_x(span, servo_span_frac, le_sweep_deg, pf=pf)
               + servo_chord_frac * servo_chord)

    # Avionics: the board on the centreline at its own station, on the cell or
    # beside it.
    x_avionics = fc_station(root_chord, fc_station_frac)

    # Motors: ahead of the leading edge at their own spanwise station, which
    # sweep has carried aft -- so on this wing they sit aft of the root LE
    # despite the boom, and the sweep buys much less forward arm than the bare
    # standoff suggests.  This used to read the leading edge at the root, which
    # put motors 60 mm out some 48 mm further forward than they are.
    x_le_motor = motor_le_x(span, le_sweep_deg, motor_y, pf=pf)
    x_motor = x_le_motor + motor_station(standoff)

    # Booms: struts running from the leading edge forward to the mount face, so
    # unlike the motor they are spread along that length rather than sitting at
    # the end of it.  A uniform strut's mass acts at its midpoint -- a shorter
    # arm than the motor's, so the boom pulls the CG forward less per gram than
    # the mass it carries.  That asymmetry is the whole trade: lengthening the
    # boom moves the motor forward usefully while adding boom mass that is only
    # half as useful and costs TWR regardless.
    x_boom = x_le_motor - 0.5 * boom_length(standoff)

    return {
        "wing": (w_mass, x_wing),
        "infill": (i_mass, x_infill),
        "battery": (BATTERY_MASS, x_battery),
        "servos": (SERVO_MASS, x_servo),
        "avionics": (AVIONICS_MASS, x_avionics),
        "motors": (MOTOR_MASS, x_motor),
        "booms": (boom_mass(standoff), x_boom),
        **({"winglets": winglet_items(pf)[:2]} if pf is not None and pf.wl is not None else {}),
        **({"payload_nose": (PAYLOAD_NOSE_MASS, PAYLOAD_NOSE_X),
            "payload": (PAYLOAD_MASS - PAYLOAD_NOSE_MASS - VTX_MASS, x_avionics)}
           if PAYLOAD_MASS else {}),
        **({"vtx": (VTX_MASS, vtx_station_frac * root_chord)} if VTX_MASS else {}),
    }


def section_height(sec, chord_fraction):
    """Height above the root chord plane of a point ``chord_fraction`` along
    a section's chord line, m: the leading edge's height, less what the
    incidence (about the quarter chord) drops the point by."""
    return sec.z - (chord_fraction - 0.25) * sec.chord * jnp.sin(jnp.radians(sec.inc))


def surfaces_over(chord, thickness, x0, x1, a1, a2, n=9):
    """(floor, ceiling) of the straight slot between chord fractions ``x0`` and
    ``x1``, m from the chord line: the highest point of the lower surface and
    the lowest of the upper over that footprint.  See box_depth, which is the
    difference."""
    x = jnp.linspace(x0, x1, n)
    half = 0.5 * thickness_at(x, thickness)
    camber = camber_line(x, a1, a2) * chord
    return jnp.max(camber - half), jnp.min(camber + half)


def battery_edge_bounds(battery_station, pf, n=9):
    """The belly and the top skin under and over the cell's side edges
    (|y| = BATTERY_WIDTH/2), as (floor, ceiling) in the root's chord frame,
    m: what bay_layout seats the cell on and keeps it under there.

    The cell is wider than a narrow root strip, so its edges lie in the inner
    panel's section, with its own leading edge (stepped aft by the sweep),
    chord, camber, incidence and height.  Near the cell's front that section's
    belly can be higher than the root's: the cell rests on it there, or its
    corners come through the skin.  Each point along the cell's length is
    compared with the root section at the same station, so the cell's pitch
    with the root carries over."""
    semi = 0.5 * pf.span
    root = pf_at(pf, 0.0)
    edge = pf_at(pf, jnp.clip(0.5 * BATTERY_WIDTH / semi, 0.0, 1.0))
    c0 = jnp.maximum(root.chord, 1e-9)
    ce = jnp.maximum(edge.chord, 1e-9)
    x = battery_station * c0 + jnp.linspace(0.0, BATTERY_LENGTH, n)
    ur = jnp.clip((x - root.le) / c0, 0.0, 1.0)
    ue = jnp.clip((x - edge.le) / ce, 0.0, 1.0)
    mid = section_height(edge, ue) + camber_line(ue, edge.a1, edge.a2) * ce
    half = 0.5 * thickness_at(ue, edge.thick)
    base = section_height(root, ur)
    return jnp.max(mid - half - base), jnp.min(mid + half - base)


def fc_plus(x_fc, grow=0.0):
    """The board and its plate in plan, the two arms of a plus, grown by
    ``grow`` all round: (2, 4, 2) m, each one's corners in order, (aft, out)."""
    h, w = 0.5 * FC_ARM_SPAN + grow, 0.5 * FC_ARM_WIDTH + grow
    corners = lambda a, b: np.array([(-a, -b), (-a, b), (a, b), (a, -b)])
    return jnp.stack([x_fc, 0.0]) + jnp.asarray(np.stack([corners(h, w), corners(w, h)]))


def lid_ceiling(fc_station_frac, pf, n=3):
    """The top skin over the board's lid, as the least height of the upper
    surface over the plus it is trimmed to (fc_plus), in the root's chord
    frame, m: its arms reach 20 mm fore, aft and to either side of the board's
    centre, into thinner section than the centreline under the board's core.
    Sampled along the middles and the edges of the arms."""
    semi = 0.5 * pf.span
    root = pf_at(pf, 0.0)
    c0 = jnp.maximum(root.chord, 1e-9)
    xc = fc_station_frac * c0
    h, w = 0.5 * FC_ARM_SPAN, 0.5 * FC_ARM_WIDTH
    t = np.linspace(-1.0, 1.0, 2 * n + 3)
    a, b = (v.ravel() for v in np.meshgrid(h * t, np.array([0.0, w])))
    side = np.abs(a)                     # one side; the other is its mirror
    dx = jnp.asarray(np.concatenate([a, b, -b]))
    dy = jnp.asarray(np.concatenate([b, side, side]))
    s = pf_at(pf, jnp.clip(dy / semi, 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    x = xc + dx
    u = jnp.clip((x - s.le) / c, 0.0, 1.0)
    up = (section_height(s, u) + camber_line(u, s.a1, s.a2) * c
          + 0.5 * thickness_at(u, s.thick))
    lid = jnp.min(up - section_height(root, jnp.clip(x / c0, 0.0, 1.0)))
    if GPS_ON_FC is None:
        return lid
    # ...and with a GPS standing on the lid's underside (GPS_ON_FC), its
    # stack less the lid's thickness over the lid's top, under SKIN_MIN of
    # roof over its square: as a ceiling for the lid, which bay_layout keeps
    # SKIN_MIN + POCKET_CLEAR under
    gs = GPS_ON_FC["side"]
    g = jnp.linspace(-0.5 * gs, 0.5 * gs, 3)
    gx, gy = jnp.meshgrid(xc + GPS_ON_FC["dx"] + g, g)
    gx, gy = gx.ravel(), jnp.abs(gy.ravel())
    s = pf_at(pf, jnp.clip(gy / semi, 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    u = jnp.clip((gx - s.le) / c, 0.0, 1.0)
    up = (section_height(s, u) + camber_line(u, s.a1, s.a2) * c
          + 0.5 * thickness_at(u, s.thick))
    gps = jnp.min(up - section_height(root, jnp.clip(gx / c0, 0.0, 1.0)))
    return jnp.minimum(lid, gps - GPS_ON_FC["stack"] + FC_LID_T + POCKET_CLEAR)


# A GPS in the belly behind the cell's bay (the FPV cruiser's: sim.wing_cad
# _gps_spot), packaged when set (fpv_cruiser sets it; None: no such GPS):
# its recess and pad opening clear of the bay cover's latch, which reaches
# "latch" behind the bay, and of the board's lid, and the section deep enough
# over the recess for the module and its patch.  All m, sim.wing_cad's:
# GPS, GPS_PATCH, BELLY_CLEAR, GPS_WALL, GPS_PAD_SLOT; "latch" measured off
# its cavity (FPV v4 and v5), and "fc_reach" the board's pocket aft of its
# centre: wing_cad cuts it round the board's and plate's own hulls, whose arm
# tips stand past FC_ARM_SPAN's square (FPV v5's, measured); "step" the
# search's (1 mm), so its first clear spot can be that far aft of the edge.
GPS_BELLY = None
GPS_BELLY_FPV = {"size": (0.015, 0.015, 0.004), "patch": 0.0025, "clear": 0.0003,
                 "wall": 0.0015, "pad": 0.002, "latch": 0.0034, "fc_reach": 0.0222,
                 "step": 0.001}


def gps_belly_slack(pf, battery_station, fc_station_frac):
    """How much deeper the section is than the belly GPS needs over its
    recess, m (positive fits), with the recess as far forward as it can go:
    its pad opening's front behind the latch's reach and the board's
    pocket's aft end.  The corners of the recess and its walls, as
    wing_cad._gps_spot samples them, and the middle."""
    gb = GPS_BELLY
    c0 = pf.chord[0]
    semi = 0.5 * pf.span
    gx, gy, gz = gb["size"]
    cw = gb["clear"] + gb["wall"]
    bay_aft = battery_station * c0 + BATTERY_LENGTH + BATTERY_BAY_AFT
    lid_aft = fc_station(c0, fc_station_frac) + gb["fc_reach"]
    x0 = jnp.maximum(bay_aft + gb["latch"], lid_aft) + gb["pad"] + gb["step"]
    import numpy as np
    xs = x0 + jnp.asarray(np.array([0.0, 0.5, 1.0])) * (gx + 2.0 * cw)
    ys = jnp.asarray(np.array([0.0, 0.5 * gy + cw]))
    X, Y = jnp.meshgrid(xs, ys)
    X, Y = X.ravel(), Y.ravel()
    s = pf_at(pf, jnp.clip(Y / semi, 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    u = (X - s.le) / c
    depth = jnp.where((u < 0.0) | (u > 1.0), 0.0, thickness_at(jnp.clip(u, 0.0, 1.0), s.thick))
    return jnp.min(depth) - (gz + gb["patch"] + 2.0 * gb["clear"] + SKIN_MIN)


def bay_layout(root_chord, root_thickness, battery_station, fc_station_frac,
               a1, a2, edge=None, lid=None):
    """Where the cell and the board sit in the root section, and the room
    each has.

    The way they are built: the cell rests on the highest point of the lower
    surface under its footprint (its bay is open to the belly and a clip
    holds it), with its lead leaving its aft end through a pocket
    BATTERY_LEAD_HEIGHT above it; the board hangs from its lid in the
    ceiling of its own pocket, which keeps SKIN_MIN of roof under the lowest
    point of the upper surface over the board's footprint.  If the board is
    over the cell it is clamped between the lid and the cell -- the board is
    a rigid plate, so if any of it is over the cell all of it is lifted --
    and the stack has to fit under the roof.

    ``stacked`` runs from 0, the board at least FC_BATTERY_GAP clear of the
    cell fore or aft, to 1, touching or overlapping it, linearly between: a
    board squeezed against the cell is charged part of the stack, which keeps
    the gradient pointing off the cell instead of jumping at the edge.

    ``edge`` is battery_edge_bounds: where the cell is wider than the root
    strip, the belly and skin at its edges as well.  ``lid`` is
    lid_ceiling: the skin over the board's lid, the whole plus of it.
    The lid is the top of the stack: it has to clear the roof everywhere
    over it (FC_LID_TOP).
    Every ceiling keeps POCKET_CLEAR and then SKIN_MIN under the surface.

    Heights are from the root chord line, m; stations (``*_x``) from the root
    leading edge, m.  The slacks are positive when the item fits.
    """
    c = jnp.maximum(root_chord, 1e-9)
    b0 = battery_station
    b1 = b0 + BATTERY_LENGTH / c
    f0 = fc_station_frac - 0.5 * FC_LENGTH / c
    f1 = fc_station_frac + 0.5 * FC_LENGTH / c
    gap = jnp.maximum(f0 - b1, b0 - f1) * c
    stacked = jnp.clip(1.0 - gap / FC_BATTERY_GAP, 0.0, 1.0)
    b_floor, b_ceil = surfaces_over(c, root_thickness, b0, b1, a1, a2)
    if edge is not None:
        b_floor, b_ceil = jnp.maximum(b_floor, edge[0]), jnp.minimum(b_ceil, edge[1])
    b_floor = b_floor + BATTERY_COVER
    _, lead_ceil = surfaces_over(c, root_thickness, b1 - BATTERY_LEAD_LENGTH / c, b1, a1, a2)
    f_floor, f_ceil = surfaces_over(c, root_thickness, jnp.clip(f0, 0.0, 1.0),
                                    jnp.clip(f1, 0.0, 1.0), a1, a2)
    b_top = b_floor + BATTERY_THICKNESS
    roof = SKIN_MIN + POCKET_CLEAR
    # the board's bottom, hung from the lid as high as the roof allows
    hung = f_ceil - roof - FC_HEIGHT
    if lid is not None:
        hung = jnp.minimum(hung, lid - roof - FC_LID_TOP)
    need = f_floor + stacked * jnp.maximum(b_top - f_floor, 0.0)
    return {
        "battery_x": (b0 * c, b1 * c), "fc_x": (f0 * c, f1 * c),
        "battery_floor": b_floor,
        # on the cell when stacked, hung from the lid when not
        "fc_floor": stacked * b_top + (1.0 - stacked) * hung,
        "stacked": stacked,
        "battery_slack": jnp.minimum(b_ceil - roof - b_top,
                                     lead_ceil - roof - BATTERY_LEAD_HEIGHT - b_top),
        "fc_slack": hung - need,
    }


def hardware_floors(pf, battery_station, fc_station_frac, servo_chord_frac,
                    servo_span_frac):
    """Where the cell, the board and the servo rest: the height of each one's
    bottom face, m above the root chord plane, and the bay (bay_layout).

    Each rests from the belly up -- the cell and the servo on the highest
    point of the lower surface under their footprints, the board the same or
    on the cell -- measured in its own section's chord frame and carried to
    the root plane at its station (dihedral and incidence)."""
    root = pf_at(pf, 0.0)
    c = jnp.maximum(root.chord, 1e-9)
    bay = bay_layout(root.chord, root.thick, battery_station, fc_station_frac,
                     root.a1, root.a2, battery_edge_bounds(battery_station, pf),
                     lid_ceiling(fc_station_frac, pf))
    # The servo spans SERVO_WIDTH, and the section thins outboard: it rests
    # on the higher of the belly under its middle and under its outboard
    # edge, and has to clear the upper surface at both.
    sv = pf_at(pf, servo_span_frac)
    x_servo = sv.le + servo_chord_frac * sv.chord
    semi = 0.5 * pf.span
    edge = pf_at(pf, jnp.clip(servo_span_frac + 0.5 * SERVO_WIDTH / semi, 0.0, 1.0))
    inner = pf_at(pf, jnp.clip(servo_span_frac - 0.5 * SERVO_WIDTH / semi, 0.0, 1.0))
    def seat(s):
        u = (x_servo - s.le) / jnp.maximum(s.chord, 1e-9)
        h = 0.5 * SERVO_LENGTH / jnp.maximum(s.chord, 1e-9)
        lo, hi = surfaces_over(s.chord, s.thick, jnp.clip(u - h, 0.0, 1.0),
                               jnp.clip(u + h, 0.0, 1.0), s.a1, s.a2)
        z = section_height(s, u)
        return z + lo, z + hi
    # the section can be shallower at either of its edges: inboard, where a
    # thick pod fairs into the wing, as well as outboard where it thins
    (f_mid, c_mid), (f_edge, c_edge), (f_in, c_in) = seat(sv), seat(edge), seat(inner)
    # (it sits a cover panel's thickness up from there)
    servo_floor = jnp.maximum(jnp.maximum(f_mid, f_edge), f_in) + SERVO_COVER
    roof = SKIN_MIN + POCKET_CLEAR
    return {
        "battery": section_height(root, battery_station + 0.5 * BATTERY_LENGTH / c)
                   + bay["battery_floor"],
        "fc": section_height(root, fc_station_frac) + bay["fc_floor"],
        "servo": servo_floor,
        "servo_slack": jnp.minimum(jnp.minimum(c_mid, c_edge), c_in) - roof - (servo_floor + SERVO_DEPTH),
        "bay": bay,
    }


def mass_heights(battery_station, servo_chord_frac, servo_span_frac, motor_y, pf,
                 fc_station_frac=FC_STATION_DEFAULT, vtx_station_frac=VTX_STATION_DEFAULT,
                 motor_dz=0.0, servo_z=None):
    """Height of each item in mass_items, m above the root chord plane.

    The wing's own mass on its camber line (the skin at mid chord, the infill
    at its area centroid), the hardware where hardware_floors seats it --
    resting on the belly, or the board on the cell -- and the motors on their
    shafts.  ``servo_z``: the servos' middle where they are on the hinge
    (unpack's servo_z).  Dihedral and twist move all of it.  Same keys as mass_items."""
    semi = 0.5 * pf.span
    mid = lambda s, u: section_height(s, u) + camber_line(u, s.a1, s.a2) * s.chord
    skin_w = pf_integral(pf, lambda s: s.chord, along_surface=True)
    skin_z = pf_integral(pf, lambda s: s.chord * mid(s, 0.5), along_surface=True)
    fill_w = pf_integral(pf, lambda s: s.chord * s.thick, along_surface=True)
    fill_z = pf_integral(pf, lambda s: s.chord * s.thick
                         * mid(s, SECTION_AREA_CENTROID), along_surface=True)
    z_motor = pf_le_point(pf, jnp.abs(motor_y) / jnp.maximum(semi, 1e-9))[1]
    floors = hardware_floors(pf, battery_station, fc_station_frac,
                             servo_chord_frac, servo_span_frac)
    return {
        "wing": skin_z / jnp.maximum(skin_w, 1e-12),
        "infill": fill_z / jnp.maximum(fill_w, 1e-12),
        "battery": floors["battery"] + 0.5 * BATTERY_THICKNESS,
        "servos": floors["servo"] + 0.5 * SERVO_DEPTH if servo_z is None else servo_z,
        "avionics": floors["fc"] + 0.5 * FC_HEIGHT,
        "motors": z_motor + motor_dz,
        # the boom tapers from the motor to the section's mid-depth at the
        # leading edge: its mass about halfway between
        "booms": z_motor + 0.5 * motor_dz,
        **({"winglets": winglet_items(pf)[2]} if pf.wl is not None else {}),
        # the camera on the root chord line, the rest on top of the board
        **({"payload_nose": jnp.zeros(()),
            "payload": floors["fc"] + FC_HEIGHT} if PAYLOAD_MASS else {}),
        **({"vtx": vtx_floor(pf, vtx_station_frac, battery_station) + 0.5 * VTX_SIZE[2]}
           if VTX_MASS else {}),
    }


def hardware_layout(p, f=float):
    """Where a design puts its hardware, as plain floats: what the CAD
    generator (sim.wing_cad, via the "layout" block sim.wing_variants writes)
    builds the pockets, sockets and channels around, from the same numbers
    the CG and the packaging constraints use.

    Model frame: x in m aft of the root leading edge, y in m out from the
    centreline (each item has a mirror image), z in m above the root chord
    plane.  Bottom faces for the boxes (at their middles: each lies along its
    own section's chord line, so it is pitched by that section's incidence,
    ``pitchDeg``, nose-up positive), the mount face and shaft for the motor.
    ``f`` converts each number: pass the identity to trace it under jit."""
    g = unpack(p)
    pf = planform_of(g)
    semi = 0.5 * g["span"]
    floors = hardware_floors(pf, g["battery_station"], g["fc_station"],
                             g["servo_chord_frac"], g["servo_span_frac"])
    bay = floors["bay"]
    x_le_motor, z_motor = pf_le_point(pf, g["motor_y"] / jnp.maximum(semi, 1e-9))
    x_servo = (leading_edge_x(g["span"], g["servo_span_frac"], g["le_sweep_deg"], pf=pf)
               + g["servo_chord_frac"] * g["servo_chord"])
    root_inc = f(pf_at(pf, 0.0).inc)
    return {
        "battery": {"x0": f(bay["battery_x"][0]), "x1": f(bay["battery_x"][1]),
                    "zFloor": f(floors["battery"]), "pitchDeg": root_inc},
        "fc": {"x": f(fc_station(g["root_chord"], g["fc_station"])),
               "zFloor": f(floors["fc"]), "stacked": f(bay["stacked"]),
               "plugSide": f(fc_side(g["root_chord"], g["battery_station"],
                                     fc_station(g["root_chord"], g["fc_station"]))),
               "pitchDeg": root_inc},
        "servo": {"x": f(x_servo), "y": f(g["servo_y"]), "zFloor": f(g["servo_z"] - 0.5 * SERVO_DEPTH if "servo_z" in g
                              else floors["servo"]),
                  "pitchDeg": f(pf_at(pf, g["servo_span_frac"]).inc)},
        # the linkage's horn point: behind and below the hinge axis
        "horn": {"x": f(g["flap_x_mm"]) / 1e3, "y": f(g["flap_y_mm"]) / 1e3},
        "motor": {"mountX": f(x_le_motor + motor_mount_station(g["motor_standoff"])),
                  "y": f(g["motor_y"]), "z": f(z_motor + g["motor_dz"]),
                  # where the boom meets the wing: the leading edge point
                  # the motor is offset from
                  "leZ": f(z_motor)},
        # the GPS over the board (GPS_ON_FC): its centre, on the centreline
        **({"gps": {"x": f(fc_station(g["root_chord"], g["fc_station"])) + GPS_ON_FC["dx"],
                    "onFc": 1.0}} if GPS_ON_FC is not None else {}),
        **({"camera": {"faceX": CAMERA_FACE_X, "pivot": [f(v) for v in camera_pivot(pf)]}}
           if CAMERA_LENGTH else {}),
        **({"vtx": {"x0": f(_vtx_x(pf, g["vtx_station"])[0]),
                    "x1": f(_vtx_x(pf, g["vtx_station"])[1]),
                    "zFloor": f(vtx_floor(pf, g["vtx_station"], g["battery_station"])),
                    "onCell": f(_vtx_stack(pf, g["vtx_station"], g["battery_station"])[1]),
                    "pitchDeg": root_inc}}
           if VTX_MASS else {}),
    }


def cg_height(span, root_chord, tip_chord, root_thickness, tip_thickness,
              battery_station, servo_chord_frac, servo_span_frac, standoff,
              motor_y, pf, fc_station_frac=FC_STATION_DEFAULT,
              vtx_station_frac=VTX_STATION_DEFAULT, motor_dz=0.0, servo_z=None):
    """Centre of gravity, in m above the root chord plane.  See mass_heights."""
    items = mass_items(span, root_chord, tip_chord, root_thickness,
                       tip_thickness, 0.0, battery_station, servo_chord_frac,
                       servo_span_frac, standoff, motor_y, pf=pf,
                       fc_station_frac=fc_station_frac, vtx_station_frac=vtx_station_frac)
    z = mass_heights(battery_station, servo_chord_frac, servo_span_frac, motor_y,
                     pf, fc_station_frac, vtx_station_frac, motor_dz, servo_z)
    mass = sum(m for m, _ in items.values())
    return sum(m * z[k] for k, (m, _) in items.items()) / jnp.maximum(mass, 1e-12)


def aerodynamic_centre_x(span, root_chord, tip_chord, le_sweep_deg, pf=None):
    """Wing aerodynamic centre, in m aft of the root leading edge.

    The area-weighted mean of each station's own quarter chord, which is where
    thin-airfoil theory puts the section aerodynamic centre.  For a straight
    tapered wing this is the standard construction and is good to a few percent
    against lifting-line at this aspect ratio.

    What it does *not* include is the aft shift with Mach number (irrelevant
    here) or the small forward shift from a very low aspect ratio.  The latter
    is real at AR 2.5 but it is smaller than the uncertainty already carried by
    the Cl_max correlation, and including it would imply a precision the rest of
    the model does not have.
    """
    if pf is None:
        pf = make_planform(span, root_chord, tip_chord, le_sweep_deg=le_sweep_deg)
    area = pf_integral(pf, lambda s: s.chord, lifting=True)
    moment = pf_integral(pf, lambda s: s.chord * (s.le + 0.25 * s.chord), lifting=True)
    # the centre strip's lift acts on its lifting part, not its quarter chord
    frac, x_c = pf_centre_lift(pf)
    a0 = frac * pf.chord[0] * pf.f[1] * 0.5 * pf.span
    moment = moment + a0 * (x_c - 0.25 * pf.chord[0])
    return moment / jnp.maximum(area, 1e-12)


def static_margin(span, root_chord, tip_chord, root_thickness, tip_thickness,
                  le_sweep_deg, battery_station, servo_chord_frac,
                  servo_span_frac, standoff, motor_y, mac, pf=None,
                  fc_station_frac=FC_STATION_DEFAULT, vtx_station_frac=VTX_STATION_DEFAULT):
    """Static margin, as a fraction of the mean aerodynamic chord.

    Positive means the centre of gravity is ahead of the aerodynamic centre,
    which is the condition for pitch stability: a gust that raises the nose
    raises the lift, and lift acting behind the CG pitches the nose back down.
    Negative means the aircraft diverges in pitch and has to be flown by a
    controller fast enough to catch it, which is not what this airframe is.

    This is the number that finally prices le_sweep_deg.  Until now nothing in
    the objective could see sweep at all -- it was documented as a variable the
    optimizer would leave wherever it started.
    """
    x_cg = cg_station(span, root_chord, tip_chord, root_thickness,
                      tip_thickness, le_sweep_deg, battery_station,
                      servo_chord_frac, servo_span_frac, standoff, motor_y, pf=pf,
                      fc_station_frac=fc_station_frac, vtx_station_frac=vtx_station_frac)
    x_ac = aerodynamic_centre_x(span, root_chord, tip_chord, le_sweep_deg, pf=pf)
    return (x_ac - x_cg) / jnp.maximum(mac, 1e-9)


def knuckle_half_depth(g, pf, n=17):
    """The elevon's round nose, m: the straight hinge axis's reach to the
    farther surface, where that is greatest along the elevon, and the 0.25 mm
    sim.wing_cad adds (knuckle_radius).  The axis runs straight through the
    middle of the depth at the elevon's ends (hinge_cover), so between them
    camber, dihedral and twist carry the section off it."""
    semi = 0.5 * pf.span
    y = jnp.linspace(g["elevon_inboard_y"], g["elevon_outboard_y"], n)
    t = jnp.linspace(0.0, 1.0, n)
    s = pf_at(pf, jnp.clip(y / semi, 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    x = hinge_line_at(g, pf, y)[0]
    u = jnp.clip((x - s.le) / c, 0.0, 1.0)
    mid = section_height(s, u) + camber_line(u, s.a1, s.a2) * c
    half = 0.5 * thickness_at(u, s.thick)
    z = mid[0] + t * (mid[-1] - mid[0])
    return jnp.max(half + jnp.abs(z - mid)) + 0.00025


def thickness_at(x, max_thickness):
    """Section thickness at chord fraction ``x``, given the maximum thickness.

    The NACA four-digit thickness distribution, a placeholder standing in until
    a section is actually chosen.  It is used rather than something simpler
    because the leading-edge shape decides how much room there is at the front
    of the section, which is where the battery wants to sit.  A profile that
    rises linearly from zero understates that room badly: the real nose goes as
    sqrt(x), so a section is already at half its maximum thickness by 5% chord,
    not by 15%.

    Normalized so the maximum equals ``max_thickness`` exactly, since the raw
    polynomial peaks at 0.1 for a nominal t/c of 0.2, and everything downstream
    treats the argument as the true maximum.

    Note this puts maximum thickness at 30% chord, which is where the four-digit
    family puts it and close to MAX_THICKNESS_STATION.
    """
    xc = jnp.clip(x, 0.0, 1.0)
    shape = (0.2969 * jnp.sqrt(jnp.maximum(xc, 1e-12))
             - 0.1260 * xc
             - 0.3516 * xc ** 2
             + 0.2843 * xc ** 3
             - 0.1015 * xc ** 4)
    # The polynomial's own peak, so the returned maximum is exactly the value
    # asked for regardless of the coefficients above.
    return max_thickness * shape / 0.1000


def local_camber(span, a1, a2, tip_a1, tip_a2, span_fraction, pf=None):
    """Camber coefficients at a fraction of the semi-span.

    Lofted on the same schedule as chord and thickness, so the constant-chord
    centre strip is a true prismatic extrusion of the root section rather than
    one that starts twisting immediately.
    """
    if pf is None:
        t = taper_fraction(span, span_fraction)
        return a1 + (tip_a1 - a1) * t, a2 + (tip_a2 - a2) * t
    s = pf_at(pf, span_fraction)
    return s.a1, s.a2


def local_geometry(span, root_chord, tip_chord, root_thickness, tip_thickness,
                   span_fraction, pf=None):
    """Chord and maximum thickness at a fraction of the semi-span.

    Constant across the centre section, then lofted linearly between the root
    and tip sections over the tapered panel.  Thickness follows the same
    schedule as chord so the centre strip is a true prismatic extrusion of the
    root section rather than a chord-constant but thinning one.
    """
    if pf is None:
        t = taper_fraction(span, span_fraction)
        chord = root_chord + (tip_chord - root_chord) * t
        thickness = root_thickness + (tip_thickness - root_thickness) * t
        return chord, thickness
    s = pf_at(pf, span_fraction)
    return s.chord, s.thick


def hinge_cover(g, pf, n=17):
    """How far the straight hinge axis stays inside the wing, m: (at the
    elevon's ends, where the pivots are; anywhere along it), each the least
    distance to the nearer surface (negative where it leaves the wing).

    The hinge as the physics and sim.wing_mesh draw it: straight in plan
    from x_hinge of the chord at the elevon's inboard end to x_hinge_out at
    its outboard end, and through the middle of the section's depth at both
    ends.  Between them each section sits where its dihedral, twist and
    camber put it, and the axis does not follow."""
    semi = 0.5 * pf.span
    y = jnp.linspace(g["elevon_inboard_y"], g["elevon_outboard_y"], n)
    t = jnp.linspace(0.0, 1.0, n)
    s = pf_at(pf, jnp.clip(y / semi, 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    x = hinge_line_at(g, pf, y)[0]                    # straight in plan
    u = jnp.clip((x - s.le) / c, 0.0, 1.0)
    mid = section_height(s, u) + camber_line(u, s.a1, s.a2) * c
    half = 0.5 * thickness_at(u, s.thick)
    z = mid[0] + t * (mid[-1] - mid[0])               # straight in height
    cover = half - jnp.abs(z - mid)
    return jnp.minimum(cover[0], cover[-1]), jnp.min(cover)


def hinge_line_at(g, pf, y):
    """The straight hinge axis (hinge_cover's) at span station ``y``, m: (x
    aft of the root LE, height above the root chord plane).  Off the elevon's
    ends it is the same line carried on."""
    semi = 0.5 * pf.span
    ends = jnp.stack([g["elevon_inboard_y"], g["elevon_outboard_y"]])
    xh = jnp.stack([g["x_hinge"], g["x_hinge_out"]])
    s = pf_at(pf, jnp.clip(ends / semi, 0.0, 1.0))
    x = s.le + xh * s.chord
    z = section_height(s, xh) + camber_line(xh, s.a1, s.a2) * s.chord
    t = (y - ends[0]) / jnp.maximum(ends[1] - ends[0], 1e-9)
    return x[0] + t * (x[1] - x[0]), z[0] + t * (z[1] - z[0])


def hinge_fraction_on_line(g, pf, y):
    """The straight hinge's chord fraction in the section at span station
    ``y``: x_hinge and x_hinge_out at the elevon's ends, varying between
    (and carried on past them)."""
    s = pf_at(pf, jnp.clip(y / (0.5 * pf.span), 0.0, 1.0))
    return (hinge_line_at(g, pf, y)[0] - s.le) / jnp.maximum(s.chord, 1e-9)


ELEVON_END_MIN_Y = 0.002     # m, where the elevon's end has to be out by

def elevon_end_slack(g, pf, n=33):
    """How far the elevon's inboard end gets out of the wing, m (negative:
    it does not).  The end is a plane square to the hinge (sim.wing_cad: the
    pivots turn in it), so behind an aft-swept hinge it runs inboard as it
    goes aft; it has to leave through the trailing edge before the
    centreline (ELEVON_END_MIN_Y), or each elevon takes a wedge of the centre
    piece's trailing edge, and the two overlap.  Once out, the elevon ends
    there (sim.wing_cad clips it at the exit), whatever the plane meets
    further in, such as a pod's tail.  The most, over the span inboard of
    the elevon, of how far aft of the trailing edge the plane is there.  A
    hinge square to the span or swept forward always gets out."""
    y_i = g["elevon_inboard_y"]
    ends = jnp.stack([y_i, g["elevon_outboard_y"]])
    hx = hinge_line_at(g, pf, ends[1])[0] - hinge_line_at(g, pf, ends[0])[0]
    hy = ends[1] - ends[0]
    x0 = hinge_line_at(g, pf, y_i)[0]
    y = ELEVON_END_MIN_Y + jnp.linspace(0.0, 1.0, n) * (y_i - ELEVON_END_MIN_Y)
    s = pf_at(pf, jnp.clip(y / (0.5 * pf.span), 0.0, 1.0))
    x_plane = x0 + (y_i - y) * hy / jnp.maximum(hx, 1e-6)
    return jnp.where(hx > 1e-6, jnp.max(x_plane - (s.le + s.chord)), 1.0)


def direct_drive_frame(g, pf):
    """Where the direct-drive servo sits, as sim.wing_cad.dd_servo_T places
    it, in the model's frame (x m aft of the root LE, y out, z up): (o, ax, n,
    slope).  ``o`` is on the hinge axis at the output face, DD_OUTPUT inboard
    of the elevon's end along the axis; ``ax`` the axis, unit, outboard; ``n``
    aft, square to it in plan; ``slope`` the box's rise per m along ``n``, the
    chord line of the section at its middle."""
    ye = g["elevon_inboard_y"]
    y2 = ye - SERVO_WIDTH
    xa, za = hinge_line_at(g, pf, y2)
    xb, zb = hinge_line_at(g, pf, ye)
    ax = jnp.stack([xb - xa, ye - y2, zb - za])
    ax = ax / jnp.linalg.norm(ax)
    n = jnp.stack([ax[1], -ax[0]]) / jnp.maximum(jnp.hypot(ax[0], ax[1]), 1e-9)
    o = jnp.stack([xb, ye, zb]) - ax * DD_OUTPUT
    yc = o[1] - ax[1] * 0.5 * SERVO_WIDTH + n[1] * 0.5 * (DD_BODY_AFT - DD_BODY_FWD)
    inc = pf_at(pf, jnp.clip(yc / (0.5 * pf.span), 0.0, 1.0)).inc
    return o, ax, n, -jnp.tan(jnp.radians(inc))


def direct_drive_station(g, pf):
    """The direct-drive servo body's centre, m: (span station, x aft of the
    root LE, height above the root chord plane).  The middle of the box
    SERVO_WIDTH (gearbox included) along the hinge from the output face and
    DD_BODY_FWD ahead of it to DD_BODY_AFT behind, square to it."""
    o, ax, n, slope = direct_drive_frame(g, pf)
    along, aft = 0.5 * SERVO_WIDTH, 0.5 * (DD_BODY_AFT - DD_BODY_FWD)
    return (o[1] - along * ax[1] + aft * n[1], o[0] - along * ax[0] + aft * n[0],
            o[2] - along * ax[2] + aft * slope)


def direct_drive_slack(g, pf, ny=5, nx=7):
    """How far the direct-drive servo's box clears the skins, m: the least
    of (upper surface - top - roof) and (bottom - lower surface - cover) over
    its footprint.  Placed as sim.wing_cad.dd_servo_T places it: the output
    face DD_OUTPUT inboard of the elevon's end *along the hinge axis*, the
    body DD_SERVO_BODY inboard of that along the axis and DD_BODY_FWD ahead
    of it to DD_BODY_AFT behind, square to the hinge in plan, with the
    gearbox (DD_SERVO_GEARBOX) on past the body's forward end; centred on
    the axis in depth and turned about it to the chord line of the section
    at its middle (like the linkage servo's pocket, which pitches with its
    section).  Its pocket opens to the belly behind a cover, as that one's
    does.  This used to be a streamwise box across SERVO_WIDTH of span,
    which on a hinge swept 40 deg samples other parts of the section than
    the servo fills (FPV v5: 1.3 mm of the printed servo out of the belly
    where this passed)."""
    semi = 0.5 * pf.span
    o, ax, n, slope = direct_drive_frame(g, pf)
    boxes = ((0.0, DD_SERVO_BODY, -DD_BODY_FWD, DD_BODY_AFT),
             (DD_SERVO_BODY, SERVO_WIDTH) + DD_SERVO_GEARBOX)
    import numpy as np
    out = []
    for s0, s1, d0, d1 in boxes:
        S, D = np.meshgrid(np.linspace(s0, s1, ny), np.linspace(d0, d1, nx), indexing="ij")
        S, D = jnp.asarray(S.ravel()), jnp.asarray(D.ravel())
        x = o[0] - S * ax[0] + D * n[0]
        y = o[1] - S * ax[1] + D * n[1]
        zc = o[2] - S * ax[2] + slope * D
        s = pf_at(pf, jnp.clip(y / semi, 0.0, 1.0))
        c = jnp.maximum(s.chord, 1e-9)
        u = (x - s.le) / c
        uc = jnp.clip(u, 0.0, 1.0)
        mid = section_height(s, uc) + camber_line(uc, s.a1, s.a2) * c
        half = 0.5 * thickness_at(uc, s.thick)
        # off the section's chord (ahead of the LE or past the TE) there is no wing
        half = jnp.where((u < 0.0) | (u > 1.0), -1.0, half)
        hd = 0.5 * SERVO_DEPTH
        top = (mid + half) - (zc + hd) - (SKIN_MIN + POCKET_CLEAR)
        bottom = (zc - hd) - (mid - half) - SERVO_COVER
        out.append(jnp.minimum(jnp.min(top), jnp.min(bottom)))
    return jnp.minimum(*out)


# The direct-drive servo's panel in plan (sim.wing_cad DD_COVER_XY, whose x
# is from the servo's middle, 4 mm ahead of its output axis): from the hinge
# axis this far ahead and this far aft, and this far inboard of the output face.
DD_COVER_PLAN = (0.0165, 0.0085, 0.025)    # m
DD_BAY_WALL = 0.001                # m, between its recess and the centreline bays


def convex_gap(a, b):
    """How far apart two convex outlines are, m (negative: how far they
    overlap): the widest gap along any of their edges' normals.  Corner to
    corner it understates the distance.  (n, 2) corners, in order."""
    def along(p, q):
        e = jnp.roll(p, -1, axis=0) - p
        n = jnp.stack([e[:, 1], -e[:, 0]], 1) / jnp.maximum(jnp.linalg.norm(e, axis=1), 1e-9)[:, None]
        mid = jnp.sum((p - jnp.mean(p, axis=0)) * n, axis=1)
        n = n * jnp.where(mid < 0.0, -1.0, 1.0)[:, None]          # outward
        return jnp.max(jnp.min(q @ n.T, axis=0) - jnp.max(p @ n.T, axis=0))
    return jnp.maximum(along(a, b), along(b, a))


def direct_drive_bay_slack(g, pf, battery_station, fc_station_frac, vtx_station_frac):
    """How far the direct-drive servo's panel (DD_COVER_PLAN, turned with the
    hinge) keeps clear of the centreline bays in plan, m, past DD_BAY_WALL:
    the cell's (BATTERY_BAY_FWD/AFT past it, its side clearance), each arm of
    the board's plus (fc_plus) and the VTX's pocket; the least over them.  With an unswept hinge near the root the servos land
    beside the bay, which the packaging checks never saw."""
    c = pf.chord[0]
    o, ax, n, _ = direct_drive_frame(g, pf)
    fwd, aft, inboard = DD_COVER_PLAN
    panel = jnp.stack([o[:2] - s * ax[:2] + d * n for s, d in
                       ((0.0, -fwd), (0.0, aft), (inboard, aft), (inboard, -fwd))])
    rect = lambda x0, x1, half: jnp.stack([jnp.stack([x, jnp.asarray(y)]) for x, y in
                                           ((x0, -half), (x0, half), (x1, half), (x1, -half))])
    xb = battery_station * c
    bays = [rect(xb - BATTERY_BAY_FWD, xb + BATTERY_LENGTH + BATTERY_BAY_AFT,
                 0.5 * BATTERY_WIDTH + BATTERY_SIDE_CLEARANCE),
            *fc_plus(fc_station(c, fc_station_frac), FC_PLATE_CLEAR)]
    if VTX_MASS:
        bays.append(rect(*_vtx_x(pf, vtx_station_frac), 0.5 * VTX_SIZE[1]))
    return jnp.min(jnp.stack([convex_gap(panel, b) for b in bays])) - DD_BAY_WALL


def servo_slack(chord, thickness, servo_chord_frac, x_hinge, a1=0.0, a2=0.0):
    """Room around the servo at its chordwise station, in m.

    ``servo_chord_frac`` is the chord fraction where the servo body is centred, and
    ``chord``/``thickness`` are the section it sits in -- which is its own
    spanwise station, not the root.  Positive return means it fits.

    Two things are checked: the section is deep enough for the servo where it
    actually sits, and the servo body fits between that station and the hinge.

    Depth is the straight-slot depth over the body's whole footprint, for the
    same reason as the battery: the servo is a rigid box, it cannot follow the
    camber line, and it is long enough relative to this chord that the section
    changes noticeably across it.  Checking only the centre station -- which is
    what this did before there was any camber to worry about -- overstates the
    room at both ends.

    Moving the servo forward relaxes the depth constraint quickly, because
    section thickness aft of maximum falls off quadratically.  It does not come
    free -- the pushrod gets longer and drives the horn increasingly off-axis,
    which shows up as varying mechanical advantage over the stroke -- but that
    cost belongs to the linkage model, not here.  What this function reports is
    the packaging half of the trade.
    """
    half_len = 0.5 * SERVO_LENGTH / jnp.maximum(chord, 1e-9)
    depth_slack = box_depth(chord, thickness,
                            servo_chord_frac - half_len,
                            servo_chord_frac + half_len,
                            a1, a2) - SERVO_DEPTH - SKIN_MIN - POCKET_CLEAR

    # The servo body occupies chord centred on its station; the hinge must be
    # far enough aft that the body does not run into it.
    body_aft_edge = servo_chord_frac + half_len
    clearance_slack = (x_hinge - body_aft_edge) * chord

    return jnp.minimum(depth_slack, clearance_slack)


def pushrod_length(chord, servo_chord_frac, x_hinge):
    """Chordwise distance from the servo output to the hinge line, in m.

    The quantity the linkage model needs: a longer run means the horn is driven
    further off-axis, so mechanical advantage varies more across the stroke.
    """
    return (x_hinge - servo_chord_frac) * chord


def box_depth(chord, thickness, x0, x1, a1, a2, n=9):
    """Depth of the largest straight slot between ``x0`` and ``x1``, in m.

    The quantity a rigid box actually needs, which is *not* the section's
    thickness.  Thickness is measured perpendicular to the camber line and each
    station has its own; a battery or a servo is a straight box that has to fit
    between one flat plane above and another below, across its whole length.
    So the usable depth is the overlap of the surfaces over the box's footprint:
    the lowest upper surface minus the highest lower surface.

    On a symmetric section the two are the same thing, which is why this did not
    exist before camber did.  Once the section is cambered they diverge, and the
    difference is not small: at the optimum the section reports 11.0 mm of
    thickness under the battery while the straight slot is 10.8 mm, which is the
    difference between the battery fitting and not.

    Sampled over the footprint rather than evaluated at the two ends.  With
    camber the extremes of the two surfaces need not be at the ends -- the upper
    surface peaks in the middle while the lower one is still falling -- so the
    two-point check that was correct for a symmetric section is not correct here.
    """
    floor, ceiling = surfaces_over(chord, thickness, x0, x1, a1, a2, n)
    return ceiling - floor


def battery_slack(root_chord, root_thickness, battery_station, a1=0.0, a2=0.0,
                  fc_station_frac=FC_STATION_DEFAULT, pf=None):
    """Room in the centreline bay, in m: the least of the battery's and the
    flight controller's.

    The battery must fit between its station and the trailing edge, which
    wants it forward; and the section must be deep enough over its whole
    length, which wants it centred on the thickest part.  The board must fit
    the depth over its own footprint as well -- on top of the cell, if it
    lands on it, which is the stack that sets the root thickness as built.
    See bay_layout.

    Depth is the straight slot over each footprint, not the section thickness
    at its faces -- see :func:`box_depth`.  A battery is a rigid box and
    cannot follow the camber line, so on a cambered section the slot is
    always shallower than the thickness, and checking thickness alone reports
    a battery fitting when it does not.
    """
    length_slack = (1.0 - battery_station) * root_chord - BATTERY_LENGTH
    bay = bay_layout(root_chord, root_thickness, battery_station, fc_station_frac,
                     a1, a2, None if pf is None else battery_edge_bounds(battery_station, pf),
                     None if pf is None else lid_ceiling(fc_station_frac, pf))
    return jnp.minimum(length_slack,
                       jnp.minimum(bay["battery_slack"], bay["fc_slack"]))


def _edge_slack(pf, y, x0, length, height):
    """Room for a box at |y| = ``y``, chordwise from ``x0`` (m aft of the root
    LE) for ``length``, ``height`` deep: behind the local leading edge, ahead
    of the trailing edge, and with straight-slot depth for it, m (positive
    fits)."""
    semi = 0.5 * pf.span
    sec = pf_at(pf, jnp.clip(y / semi, 0.0, 1.0))
    c = jnp.maximum(sec.chord, 1e-9)
    u0, u1 = (x0 - sec.le) / c, (x0 + length - sec.le) / c
    ahead = u0 * c                        # box nose behind the local LE
    behind = (1.0 - u1) * c               # box tail ahead of the TE
    depth = box_depth(c, sec.thick, jnp.clip(u0, 0.0, 1.0), jnp.clip(u1, 0.0, 1.0),
                      sec.a1, sec.a2) - height
    return jnp.minimum(jnp.minimum(ahead, behind), depth)


def battery_edge_slack(battery_station, pf):
    """Room for the battery in the section at its own edge, m (positive
    fits): BATTERY_WIDTH/2 plus the side wall out from the centreline.

    The battery's chordwise footprint is fixed by the root (its forward face
    at battery_station of the root chord), and at its edge it has to lie
    inside that station's section -- behind the local leading edge, ahead of
    the trailing edge, and with straight-slot depth for its thickness.  On a
    wing whose centre strip is the battery bay, or a pod at least as wide as
    the cell, that is the root section again; on a narrow nose spike ahead
    of the wing it is the wing's section, well aft of the battery.
    """
    return _edge_slack(pf, 0.5 * BATTERY_WIDTH + BATTERY_SIDE_CLEARANCE,
                       battery_station * pf.chord[0], BATTERY_LENGTH,
                       BATTERY_THICKNESS)


def fc_edge_slack(fc_station_frac, pf):
    """Room for the board's side arms, m (positive fits): the grommet at
    each arm tip, FC_ARM_SPAN/2 out at the board's own station, has to be in
    the wing there.  The populated core is narrower than the cell, so on the
    centreline it is bay_layout's; it is the arms that reach into the inner
    panel, where a swept leading edge has already stepped aft."""
    ring = FC_ARM_HEIGHT                  # the grommet is as wide as it is tall
    x = fc_station(pf.chord[0], fc_station_frac)
    arms = _edge_slack(pf, 0.5 * FC_ARM_SPAN, x - 0.5 * ring, ring, FC_ARM_HEIGHT)
    # ...and the plate's edge, with its clearance and a wall past it
    ln, ht = FC_PLATE_EDGE
    plate = _edge_slack(pf, 0.5 * FC_ARM_SPAN + FC_PLATE_CLEAR + SKIN_MIN, x - 0.5 * ln, ln,
                        ht + FC_PLATE_CLEAR + SKIN_MIN)
    return jnp.minimum(arms, plate)


def _vtx_x(pf, vtx_station_frac):
    """The VTX's pocket fore and aft, m aft of the root LE."""
    xc = vtx_station_frac * pf.chord[0]
    return xc - 0.5 * VTX_SIZE[0], xc + 0.5 * VTX_SIZE[0]


def _vtx_stack(pf, vtx_station_frac, battery_station):
    """(the VTX's bottom face in the root's chord frame, m; how far it is on
    the cell, 0..1).  Off the cell it rests on its cover on the highest point
    of the belly under its footprint; with VTX_ON_CELL, where it is over the
    cell it rests on the cell's top instead, as the board does (bay_layout),
    the share ramping over FC_BATTERY_GAP as it comes off the cell's end."""
    root = pf_at(pf, 0.0)
    c = jnp.maximum(root.chord, 1e-9)
    x0, x1 = _vtx_x(pf, vtx_station_frac)
    lo, _ = surfaces_over(c, root.thick, jnp.clip(x0 / c, 0.0, 1.0),
                          jnp.clip(x1 / c, 0.0, 1.0), root.a1, root.a2)
    belly = lo + VTX_COVER
    if not VTX_ON_CELL:
        return belly, jnp.zeros(())
    b0, b1 = battery_station, battery_station + BATTERY_LENGTH / c
    b_floor, _ = surfaces_over(c, root.thick, b0, b1, root.a1, root.a2)
    b_floor = jnp.maximum(b_floor, battery_edge_bounds(battery_station, pf)[0]) + BATTERY_COVER
    gap = jnp.maximum(x0 - b1 * c, b0 * c - x1)
    on = jnp.clip(1.0 - gap / FC_BATTERY_GAP, 0.0, 1.0)
    top = b_floor + BATTERY_THICKNESS + POCKET_CLEAR
    return belly + on * jnp.maximum(top - belly, 0.0), on


def vtx_floor(pf, vtx_station_frac, battery_station=BATTERY_STATION_DEFAULT):
    """The VTX's bottom face, m above the root chord plane (_vtx_stack)."""
    root = pf_at(pf, 0.0)
    return section_height(root, vtx_station_frac) + _vtx_stack(pf, vtx_station_frac,
                                                               battery_station)[0]


def vtx_slack(pf, vtx_station_frac, battery_station, fc_station_frac):
    """Room for the VTX in its own pocket, m (positive fits), by what limits
    it: ``depth`` under the roof on the centreline, ``width`` in the section
    at its side edges (with the cell's side wall), and its pocket clear of
    the cell's bay (VTX_CELL_GAP; not with VTX_ON_CELL, which stacks it there
    instead), of the board (its arms reach FC_ARM_SPAN/2 fore and
    aft of the board's centre) and of the camera at the nose (VTX_GAP)."""
    root = pf_at(pf, 0.0)
    c = jnp.maximum(root.chord, 1e-9)
    x0, x1 = _vtx_x(pf, vtx_station_frac)
    lo, hi = surfaces_over(c, root.thick, jnp.clip(x0 / c, 0.0, 1.0),
                           jnp.clip(x1 / c, 0.0, 1.0), root.a1, root.a2)
    floor, on = _vtx_stack(pf, vtx_station_frac, battery_station)
    roof = SKIN_MIN + POCKET_CLEAR
    depth = hi - roof - (floor + VTX_SIZE[2])
    # at its side edges: off the cell, a box on that section's own belly; on
    # it, its top under that section's upper surface
    resting = _edge_slack(pf, 0.5 * VTX_SIZE[1] + BATTERY_SIDE_CLEARANCE, x0, VTX_SIZE[0],
                          VTX_COVER + VTX_SIZE[2] + roof)
    import numpy as np
    xs = x0 + jnp.asarray(np.linspace(0.0, 1.0, 7)) * VTX_SIZE[0]
    _, up_e = _surfaces_at(pf, 0.5 * VTX_SIZE[1] + BATTERY_SIDE_CLEARANCE, xs)
    top = section_height(root, vtx_station_frac) + floor + VTX_SIZE[2]
    stacked = jnp.min(up_e) - roof - top
    width = (1.0 - on) * resting + on * stacked
    b0 = battery_station * c - BATTERY_BAY_FWD
    b1 = battery_station * c + BATTERY_LENGTH + BATTERY_BAY_AFT
    xf = fc_station(c, fc_station_frac)
    f0, f1 = xf - 0.5 * FC_ARM_SPAN, xf + 0.5 * FC_ARM_SPAN
    apart = lambda a0, a1, gap: jnp.maximum(x0 - a1, a0 - x1) - gap
    return {"depth": depth, "width": width,
            **({} if VTX_ON_CELL else {"cell": apart(b0, b1, VTX_CELL_GAP)}),
            "board": apart(f0, f1, VTX_GAP),
            # the camera's swept path, which reaches aft of its level length
            "camera": x0 - CAMERA_FACE_X - CAMERA_PIVOT - camera_reach_aft() - VTX_GAP}


def camera_outline():
    """The camera's side outline with CAMERA_CLEAR, level, in its own frame:
    (forward from the pivot, up from mid height), m -- the barrel ahead of the
    body, counter-clockwise."""
    ln, h, c = CAMERA_LENGTH, CAMERA_SIZE[1], CAMERA_CLEAR
    bl, br = CAMERA_BARREL
    fx, bx, hz = CAMERA_PIVOT + c, CAMERA_PIVOT - ln - c, 0.5 * h + c
    if bl <= 0.0:
        return [(fx, -hz), (fx, hz), (bx, hz), (bx, -hz)]
    sx, rz = CAMERA_PIVOT - bl, br + c                 # the body's front face
    return [(fx, -rz), (fx, rz), (sx, rz), (sx, hz), (bx, hz), (bx, -hz), (sx, -hz), (sx, -rz)]


def camera_sweep():
    """The camera's swept outline about its pivot, from level to straight
    down, with CAMERA_CLEAR: points (aft, up) in m, numpy (constants)."""
    import numpy as np
    edge = np.array(camera_outline())
    # densely along its sides
    edge = np.array([a + (b - a) * t for a, b in zip(edge, np.roll(edge, -1, 0))
                     for t in np.linspace(0.0, 1.0, 6)[:-1]])
    pts = []
    for deg in np.linspace(*CAMERA_TILT, 19):
        a = np.radians(deg)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        q = edge @ R.T
        pts.append(np.stack([-q[:, 0], q[:, 1]], 1))   # x forward -> aft
    return np.concatenate(pts)


def camera_reach_aft():
    """How far aft of its pivot the camera's swept path reaches, m (0 with
    no camera)."""
    return float(camera_sweep()[:, 0].max()) if CAMERA_LENGTH else -CAMERA_PIVOT


def _surfaces_at(pf, y, x):
    """(lower, upper) surface heights above the root chord plane, m, at
    stations ``x`` (m aft of the root LE) in the section at span ``y``;
    zero depth off its chord."""
    s = pf_at(pf, jnp.clip(y / (0.5 * pf.span), 0.0, 1.0))
    c = jnp.maximum(s.chord, 1e-9)
    u = jnp.clip((x - s.le) / c, 0.0, 1.0)
    mid = section_height(s, u) + camber_line(u, s.a1, s.a2) * c
    half = 0.5 * thickness_at(u, s.thick)
    return mid - half, mid + half


def camera_pivot(pf):
    """The camera's pivot: (m aft of the root LE, m above the root chord
    plane), CAMERA_PIVOT behind the lens face at the middle of the nose's
    depth there, on the centreline, so the nose wraps the circle the camera
    turns in."""
    xp = CAMERA_FACE_X + CAMERA_PIVOT
    lo, up = _surfaces_at(pf, 0.0, xp)
    return xp, 0.5 * (lo + up)


def camera_slack(pf):
    """How far the camera's swept path stays under the top skin (SKIN_MIN
    under the upper surface), m, the least over the path, on the centreline
    and at its sides: negative where it would break through."""
    sw = jnp.asarray(camera_sweep())
    xp, zp = camera_pivot(pf)
    out = jnp.inf
    for y in (0.0, 0.5 * CAMERA_SIZE[0] + CAMERA_CLEAR):
        _, up = _surfaces_at(pf, y, xp + sw[:, 0])
        out = jnp.minimum(out, jnp.min(up - SKIN_MIN - (zp + sw[:, 1])))
    return out


def volume_slack(span, root_chord, tip_chord, root_thickness, tip_thickness,
                 servo_chord_frac, servo_span_fraction, x_hinge, battery_station,
                 a1=0.0, a2=0.0, pf=None, fc_station_frac=FC_STATION_DEFAULT):
    """How much room the wing has beyond what it must hold, in m.

    Positive means everything fits.  The battery and the servos are checked at
    different spanwise stations because that is where they actually live: the
    battery occupies the centreline, and the servos sit outboard near the
    elevons they drive.  Checking both at the root would have them fighting for
    the same chord, which is a constraint that does not exist -- and one the
    model previously invented, making the design look infeasible when it was
    only badly drawn.
    """
    battery = battery_slack(root_chord, root_thickness, battery_station, a1, a2,
                            fc_station_frac, pf)
    thickness_slack = root_thickness - MIN_ROOT_THICKNESS

    chord, thickness = local_geometry(span, root_chord, tip_chord,
                                      root_thickness, tip_thickness,
                                      servo_span_fraction, pf=pf)
    # The servo has to clear the hinge in *its own* section: x_hinge is the
    # hinge's chord fraction there (unpack's x_hinge_servo).
    servo = servo_slack(chord, thickness, servo_chord_frac, x_hinge, a1, a2)
    if DIRECT_DRIVE:        # astride the hinge, not ahead of it: direct_drive_slack
        servo = jnp.inf

    # The servo must sit outboard of the battery, which occupies the centre
    # section out to half its own width and its side wall.
    span_slack = (servo_span_fraction * 0.5 * span - 0.5 * SERVO_WIDTH
                  - (0.5 * BATTERY_WIDTH + BATTERY_SIDE_CLEARANCE))

    return jnp.minimum(jnp.minimum(battery, thickness_slack),
                       jnp.minimum(servo, span_slack))


# --- Flight conditions --------------------------------------------------------


def stall_speed(mass_kg, area, cl_max):
    """Level-flight stall speed, in m/s."""
    weight = mass_kg * G
    return jnp.sqrt(2.0 * weight / (RHO * area * jnp.maximum(cl_max, 1e-6)))


def thrust_to_weight(mass_kg):
    """Static thrust-to-weight ratio.  Must exceed 1 to hover at all."""
    return 2.0 * THRUST_PER_MOTOR / jnp.maximum(mass_kg, 1e-9)


def cruise_lift_coefficient(mass_kg, area, v_inf):
    """Cl required for level flight at a given speed."""
    weight = mass_kg * G
    return 2.0 * weight / (RHO * jnp.maximum(v_inf ** 2, 1e-9) * area)


def max_lift_coefficient(camber, thickness_ratio, re):
    """Cl_max of the section, from an empirical correlation.

    This used to be a constant passed in as 0.8, which was defensible while
    nothing in the design could change it.  Camber can, and camber's entire
    payoff is here -- a cambered section reaches a higher Cl before it stalls,
    which is what lets the wing fly slower.  Leaving Cl_max constant while
    adding camber as a design variable would have made camber pure cost with no
    benefit, and the optimizer would have driven it to zero for the wrong
    reason.

    The correlation is deliberately crude and its form matters more than its
    coefficients:

      * camber helps, strongly, and it is the dominant term at this scale;
      * thickness helps a little near 8-9% and the band is already constrained
        elsewhere, so a linear term about a reference is enough;
      * Reynolds number helps logarithmically, which is the standard way the
        low-Re literature reports it.

    At Re ~ 40,000 none of this is better than +/- 0.15 absolute, and it is the
    single largest uncertainty in the stall speed the optimizer minimizes.  It
    is an imported bound of the same character as MIN_THICKNESS_RATIO: a
    statement about what published section data shows, not something this model
    derives.  Do not read the second decimal place.
    """
    cl = (CL_MAX_BASE
          + CL_MAX_CAMBER_GAIN * camber
          + CL_MAX_TC_GAIN * (thickness_ratio - CL_MAX_TC_REF)
          + CL_MAX_RE_GAIN * jnp.log(jnp.maximum(re, 1e3) / CL_MAX_RE_REF))
    # Floored well below anything the correlation should produce, purely so a
    # design the optimizer probes on its way somewhere else cannot return a
    # negative Cl_max and a NaN stall speed.
    return jnp.clip(cl, 0.2, CL_MAX_CEILING)


# --- Trim ---------------------------------------------------------------------
#
# A tailless aircraft has no separate surface to trim with, so the elevons do it
# and whatever they spend on trim is no longer available for control.  That is
# the coupling this section exists to make visible: before it, camber and sweep
# were free, and the elevon's whole throw was assumed available for manoeuvring.


def trim_deflection_deg(cm_c4, cl_cruise, margin, x_hinge, iterations=2):
    """Elevon deflection needed to trim in cruise, in degrees.

    Moment balance about the centre of gravity:

        Cm_cg = Cm_c/4 - Cl * static_margin + dCm/deta * eta = 0

    The middle term is the moment from carrying the lift behind the centre of
    gravity, which is what a positive static margin means.  It is *negative* --
    nose-down -- because lift acting aft of the CG pitches the nose down, and
    that sign is the whole reason a stable tailless wing needs up elevon to trim
    rather than down.  Getting it backwards inverts the trim direction, makes a
    stable aircraft appear to need down elevon, and rewards exactly the wrong
    camber; it is the single easiest sign to get wrong in this file.

    Strictly this is implicit, because dCm/deta depends on the deflection
    through the stall roll-off.  Rather than call a solver, it is iterated from
    zero a fixed number of times: below FLAP_STALL_DEG the roll-off is unity and
    the first pass is already exact, and above it the map is a strong
    contraction, so two passes are well converged.  A fixed number of passes
    also keeps the function trivially differentiable, which a while-loop would
    not -- and this quantity is differentiated twice over in ``sensitivity``.

    A positive result means trailing edge down.  A stable, cambered wing needs
    *up* elevon to trim, so the usual answer here is negative.
    """
    eta = 0.0
    for _ in range(iterations):
        dcm = effective_flap_moment_slope(x_hinge, eta)
        eta = -(cm_c4 - cl_cruise * margin) / jnp.where(
            jnp.abs(dcm) < 1e-9, 1e-9, dcm)
        eta = jnp.degrees(eta)
        # The balance is written per radian but reported in degrees, so convert
        # once here and feed the degree value back in, which is what the
        # roll-off expects.
        eta = jnp.clip(eta, -FLAP_SATURATION_DEG, FLAP_SATURATION_DEG)
    return eta


def trim_alpha_deg(cl_cruise, a1, a2):
    """Angle of attack in trimmed cruise, in degrees.

    Thin-airfoil lift-curve slope from the zero-lift angle the camber sets.  A
    cambered wing flies at a lower alpha for the same Cl, which slightly reduces
    the hinge moment -- a real second-order benefit of camber that the model
    would otherwise miss, since ``hinge_moment`` takes alpha as an argument and
    was previously always given zero.

    No aspect-ratio correction to the lift-curve slope.  At AR 2.8 the real
    slope is meaningfully below 2 pi, so this understates alpha; it is left
    simple because alpha enters only the hinge-moment correction, where the
    coefficient it multiplies is itself a representative value rather than a
    measured one.
    """
    return jnp.degrees(cl_cruise / (2.0 * jnp.pi) + alpha_zero_lift(a1, a2))


# --- Inertia and angular acceleration -----------------------------------------
#
# A control moment in N.m says nothing on its own about whether the aircraft
# responds usefully; what matters is the angular acceleration it produces, which
# is the moment divided by the relevant inertia.  Expressing authority that way
# also makes the three axes comparable, which they are not in raw moment terms.


def inertia(span, root_chord, tip_chord, root_thickness, tip_thickness,
            standoff, motor_y=0.0, pf=None):
    """Roll, pitch, and yaw moments of inertia about the CG, in kg.m^2.

    The wing skin is treated as a lamina with mass spread over the planform, and
    the fixed mass as a point at the centre.  Both are crude, but the ratios
    between axes -- which is what sets the relative difficulty of each -- come
    out about right for a flying wing, and roll inertia in particular is
    dominated by the span term, which is modelled honestly.

    Roll uses the span, pitch the chord, and yaw both, which is why a long-span
    low-chord wing is sluggish in roll and quick in pitch.
    """
    # Infill is lumped in with the skin.  It sits more inboard (it follows
    # chord times thickness, not chord), so b^2/12 overstates its roll share a
    # little, in the same direction as the taper error below.
    w_mass = (wing_mass(span, root_chord, tip_chord, root_thickness,
                        tip_thickness, pf=pf)
              + infill_mass(span, root_chord, tip_chord, root_thickness,
                            tip_thickness, pf=pf))
    _, mac = planform(span, root_chord, tip_chord, pf=pf)

    # Lamina about its own centroid: b^2/12 for roll, c^2/12 for pitch.  The
    # taper concentrates mass inboard, which the uniform assumption overstates
    # slightly; at this taper the error is a few percent.
    # Roll inertia goes as the square of the span, which is now a design
    # variable and the main thing charging for it: a wing stretched for stall
    # speed gets harder to roll in hover twice over, once through the extra skin
    # mass and once through the arm it sits on.
    i_roll = w_mass * span ** 2 / 12.0
    i_pitch = w_mass * mac ** 2 / 12.0

    # The fixed mass sits near the centreline, so it adds little to roll but
    # does add to pitch, spread over roughly the battery length.
    i_pitch = i_pitch + FIXED_MASS * (BATTERY_LENGTH ** 2) / 12.0

    # The motors and their booms sit ahead of the wing on the standoff, which is
    # a real pitch arm once the standoff is long: a point mass at radius r adds
    # m r^2, and unlike the battery term above this one grows with a design
    # variable.  Taken about the leading edge rather than the CG, which
    # overstates it slightly, in keeping with the rest of this function.
    i_pitch = i_pitch + MOTOR_MASS * motor_station(standoff) ** 2
    i_pitch = i_pitch + boom_mass(standoff) * (0.5 * boom_length(standoff)) ** 2

    # ...and they sit out on the span: the motors and their booms are point
    # masses at +-motor_y, m y^2 in roll (and so in yaw).  Without this an
    # outboard motor looked free in inertia.  (motor_y defaults to 0 for the
    # callers that predate it.)
    i_roll = i_roll + (MOTOR_MASS + boom_mass(standoff)) * motor_y ** 2

    # Perpendicular axis theorem for a lamina: yaw is the sum of the other two.
    i_yaw = i_roll + i_pitch

    # ...which holds for a flat wing.  Dihedral lifts the panels out of the
    # plane, and height adds to roll and pitch but not to yaw: m z^2 about the
    # wing's own mean height, for the skin and infill spread over the span
    # and for the motors on their sections.  Zero for a flat wing.
    if pf is not None:
        w = pf_integral(pf, lambda s: s.chord, along_surface=True)
        z_bar = pf_integral(pf, lambda s: s.chord * s.z, along_surface=True) / jnp.maximum(w, 1e-12)
        z2 = pf_integral(pf, lambda s: s.chord * (s.z - z_bar) ** 2,
                         along_surface=True) / jnp.maximum(w, 1e-12)
        semi = 0.5 * span
        z_motor = pf_le_point(pf, jnp.abs(motor_y) / jnp.maximum(semi, 1e-9))[1]
        i_z = w_mass * z2 + (MOTOR_MASS + boom_mass(standoff)) * (z_motor - z_bar) ** 2
        i_roll = i_roll + i_z
        i_pitch = i_pitch + i_z
        # the winglets, element by element: out at the tips, below (or above)
        # the wing, and aft of the middle of the root chord (about the CG)
        if pf.wl is not None:
            dm, x, y, z = winglet_mass(pf)
            dx, dz = x - 0.5 * pf.chord[0], z - z_bar
            i_roll = i_roll + 2.0 * jnp.sum(dm * (y ** 2 + dz ** 2))
            i_pitch = i_pitch + 2.0 * jnp.sum(dm * (dx ** 2 + dz ** 2))
            i_yaw = i_yaw + 2.0 * jnp.sum(dm * (y ** 2 + dx ** 2))
    return i_roll, i_pitch, i_yaw


def angular_acceleration(moment, inertia_value):
    """Angular acceleration in rad/s^2, the meaningful measure of authority."""
    return moment / jnp.maximum(inertia_value, 1e-12)


# --- Design point evaluation --------------------------------------------------


DESIGN_VARS = ["span",
               "root_chord", "tip_chord", "root_thickness", "tip_thickness",
               # The hinge, a straight line: its chord fraction at the
               # elevon's inboard end and at its outboard end.  Equal is the
               # constant-fraction elevon; a constant-chord one (the hinge
               # parallel to the trailing edge) or a hinge square to the span
               # are other pairs.  Each end is free: hinge_cover and the
               # elevon-chord and servo constraints say what can be built.
               "x_hinge", "x_hinge_out",
               "elevon_inboard_frac", "motor_frac", "servo_chord_frac",
               "servo_span_frac", "battery_station",
               # Centre of the flight controller, a fraction of the root chord.
               # On the cell it adds its height to the stack the root section
               # has to hold; beside it, it needs only its own (bay_layout).
               "fc_station",
               # Centre of the VTX's own pocket, a fraction of the root chord
               # (VTX_MASS; inert without one).
               "vtx_station",
               # Camber, as Birnbaum-Glauert coefficients rather than as a
               # geometric shape.  See the camber section for why: reflex is
               # exactly A2 = A1 in these coordinates, and everything past A2
               # would be invisible to both lift and moment.  Root and tip
               # each have their own pair (the break's is below); nothing
               # ties one to another.
               "camber_a1", "camber_a2", "tip_camber_a1", "tip_camber_a2",
               # Linkage geometry, in millimetres.  See airfoil.linkage_coupling
               # for why these live in the same vector as the wing: the servo's
               # stroke is a fixed budget spent on torque or throw, and only the
               # coupled problem knows which side to be on.
               #
               # Two things are absent deliberately.  servo_x is the pushrod run,
               # which the wing geometry already determines.  The control rod
               # length is solved for rather than chosen, because it is what sets
               # the throw symmetric about zero -- see linkage_model._solve_rod_length.
               "servo_height", "servo_rod_dy", "servo_travel_mm",
               "flap_x_mm", "flap_y_mm",
               # The break station (see make_planform): where the inner panel
               # ends along the tapered span, 0 at the centre strip, 1 at the
               # tip, and the section there -- chord and thickness in metres
               # and camber, each its own value rather than a blend of the
               # root's and the tip's.
               "break_frac", "break_chord", "break_thickness",
               "break_camber_a1", "break_camber_a2",
               # Where the break and tip sections sit: leading edge in metres
               # aft of the root's, and in metres above the root chord plane.
               # Positions rather than sweep and dihedral angles, so a short
               # inner panel can carry the nose well forward of the wing (a
               # steep inner sweep) without an angle running toward 90 deg.
               "break_le", "tip_le", "break_z", "tip_z",
               # Incidence of each section about its quarter chord, degrees,
               # nose-up positive (washout negative).  The root's is relative
               # to the thrust line, so it is the wing's rigging angle on the
               # motors; the other two are the twist.
               "root_incidence_deg", "break_incidence_deg", "tip_incidence_deg",
               # Full width of the centre strip, a prism of the root section,
               # m.  At its floor (ROOT_SECTION_WIDTH) it is the hardware bay;
               # wider, it is a fuselage pod -- a long, deep root carried
               # straight out to here, then a few millimetres of inner panel
               # swept past the lift cutoff down to the wing.
               "root_width",
               # The motor shaft's height above its section's leading edge
               # point, m, + toward the top surface.  The thrust line's offset
               # from the CG is what the elevons trim in hover (MAX_HOVER_TRIM_DEG),
               # and this is the variable that moves it directly; the boom
               # tapers from the motor back to the section's mid-depth.
               "motor_dz",
               # The blended winglets (winglet_stations), used when WINGLET.
               *WINGLET_VARS]


# Design variables that used to exist, and how an older design vector's
# values map onto the current ones.  See convert_legacy.
LEGACY_VARS = ("le_sweep_deg", "tip_camber_da1", "tip_camber_da2",
               "twist_tip_deg", "twist_exponent", "break_chord_frac",
               "break_thickness_frac", "break_camber_frac",
               "outer_sweep_delta_deg", "motor_standoff_mm")


def convert_legacy(design):
    """A design as ``name -> value`` from an older DESIGN_VARS, in current
    variables (a new dict; current names pass through).

    The sections it produces are the ones the older parameterization drew:
    the break on its fractions between root and tip, the leading edges from
    the two sweeps, the twist t^n sampled at the break and tip -- exact at the
    stations, and linear between them where the old twist was t^n.  A design
    already in current variables comes back unchanged.
    """
    d = dict(design)
    if not any(k in d for k in LEGACY_VARS):
        return d
    base = {k: float(BASELINE[i]) for i, k in enumerate(DESIGN_VARS)}
    get = lambda k, default: float(d.get(k, default))
    span = get("span", base["span"])
    rc, tc = get("root_chord", base["root_chord"]), get("tip_chord", base["tip_chord"])
    rt, tt = get("root_thickness", base["root_thickness"]), get("tip_thickness", base["tip_thickness"])
    a1, a2 = get("camber_a1", base["camber_a1"]), get("camber_a2", base["camber_a2"])
    ta1 = get("tip_camber_a1", a1 + get("tip_camber_da1", 0.0))
    ta2 = get("tip_camber_a2", a2 + get("tip_camber_da2", 0.0))
    tb = get("break_frac", 0.5)
    mix = lambda root, tip, k: tip + k * (root - tip)
    sweep = get("le_sweep_deg", 20.0)
    semi = 0.5 * span
    f0 = float(root_section_fraction(span))
    yb, yt = tb * (1.0 - f0) * semi, (1.0 - f0) * semi
    le_b = np.tan(np.radians(sweep)) * yb
    le_t = le_b + np.tan(np.radians(sweep + get("outer_sweep_delta_deg", 0.0))) * (yt - yb)
    tw, n = get("twist_tip_deg", 0.0), get("twist_exponent", 1.0)
    out = {k: v for k, v in d.items() if k not in LEGACY_VARS}
    out.update({
        "tip_camber_a1": ta1, "tip_camber_a2": ta2,
        "break_frac": tb,
        "break_chord": mix(rc, tc, get("break_chord_frac", 1.0 - tb)),
        "break_thickness": mix(rt, tt, get("break_thickness_frac", 1.0 - tb)),
        "break_camber_a1": mix(a1, ta1, get("break_camber_frac", 1.0 - tb)),
        "break_camber_a2": mix(a2, ta2, get("break_camber_frac", 1.0 - tb)),
        "break_le": le_b, "tip_le": le_t, "break_z": 0.0, "tip_z": 0.0,
        "root_incidence_deg": 0.0, "break_incidence_deg": tw * tb ** n,
        "tip_incidence_deg": tw,
    })
    return out


def design_vector(design):
    """``name -> value`` (current or legacy variables) as a design vector,
    BASELINE wherever the design does not say."""
    d = convert_legacy(design)
    # a design from before the hinge had two ends: one fraction, both ends
    if "x_hinge" in d and "x_hinge_out" not in d:
        d["x_hinge_out"] = d["x_hinge"]
    x = np.asarray(BASELINE, float).copy()
    for k, v in d.items():
        if k in DESIGN_VARS:
            x[DESIGN_VARS.index(k)] = v
    return x


def unpack(p):
    """Design vector to named geometry, with span fractions turned into metres.

    Indexed by name rather than destructured positionally, so that adding a
    design variable is a one-line change to DESIGN_VARS instead of a silent
    mis-assignment of every variable after the insertion point.
    """
    v = {name: p[i] for i, name in enumerate(DESIGN_VARS)}
    span = v["span"]
    semi = 0.5 * span
    servo_span_f = v["servo_span_frac"]
    g = dict(v)
    pf = planform_of(g)
    servo_chord, servo_thickness = local_geometry(
        span, v["root_chord"], v["tip_chord"], v["root_thickness"],
        v["tip_thickness"], servo_span_f, pf=pf)
    # The motor boom is derived, not chosen: the shortest standoff that clears
    # the swept prop disk for this design (see prop_disk_slack) -- the leading
    # edge's advance across the disk's inboard reach plus margin, floored at
    # the axial tip clearance.  Off the design vector because the optimizer
    # kept spending it on the forward CG lever instead.
    reach = (0.5 * PROP_DIAMETER + PROP_DISK_MARGIN) / jnp.maximum(semi, 1e-9)
    # ...and the bell: its rear edge ahead of the leading edge everywhere
    # across its own diameter (see MOTOR_BELL_CLEARANCE)
    bell = (0.5 * MOTOR_BELL_DIAMETER + MOTOR_BELL_CLEARANCE) / jnp.maximum(semi, 1e-9)
    # ...and the mount's radial screws: their heads on the nacelle's bare
    # cylinder, ahead of the leading edge across its width (MOTOR_RADIAL_SCREW_AFT)
    boom = 0.5 * BOOM_DIAMETER / jnp.maximum(semi, 1e-9)
    le_m = pf_le_point(pf, v["motor_frac"])[0]
    le_fwd = lambda w: jnp.minimum(pf_le_point(pf, jnp.clip(v["motor_frac"] - w, 0.0, 1.0))[0],
                                   pf_le_point(pf, jnp.clip(v["motor_frac"] + w, 0.0, 1.0))[0])
    standoff = jnp.maximum(
        jnp.maximum(PROP_TIP_CLEARANCE,
                    le_m - pf_le_point(pf, jnp.clip(v["motor_frac"] - reach, 0.0, 1.0))[0]),
        jnp.maximum(
            MOTOR_BODY_LENGTH - MOTOR_BELL_REAR + MOTOR_BELL_CLEARANCE + le_m - le_fwd(bell),
            MOTOR_BODY_LENGTH + MOTOR_RADIAL_SCREW_AFT + MOTOR_RADIAL_SCREW_CLEARANCE
            + le_m - le_fwd(boom)))
    sweep_in, sweep_out = pf_panel_sweeps(pf, 0.0)
    g.update({
        "elevon_inboard_y": v["elevon_inboard_frac"] * semi,
        # The elevon stops short of the tip so the hinge has structure to anchor
        # into at its outboard end instead of ending in mid-air.
        "elevon_outboard_y": semi - ELEVON_TIP_MARGIN,
        "motor_y": v["motor_frac"] * semi,
        "servo_y": servo_span_f * semi,
        "servo_chord": servo_chord,
        "servo_thickness": servo_thickness,
        # Leading-edge sweep of each panel, derived from the section
        # positions.  The inner one stands in where a single sweep is asked
        # for (le_sweep_deg arguments, which every function given the
        # planform ignores).
        "le_sweep_deg": sweep_in,
        "le_sweep_outer_deg": sweep_out,
        # Derived, not chosen (see above): the shortest standoff that clears
        # the swept prop disk, in metres and millimetres.
        "motor_standoff_mm": standoff * linkage_coupling.MM_PER_M,
        "motor_standoff": standoff,
        # Where the control rod actually attaches on the servo end, which is the
        # linkage model's servo_y.  The servo body sits at servo_height; the rod
        # picks up at an offset from it, so the two are separate quantities tied
        # together rather than one number doing both jobs.
        "servo_rod_y": v["servo_height"] + v["servo_rod_dy"],
    })
    if DIRECT_DRIVE:
        # the servo is where the hinge and the elevon put it, not where
        # servo_span_frac and servo_chord_frac say
        y, x, z = direct_drive_station(g, pf)
        f = jnp.clip(y / semi, 0.0, 1.0)
        s = pf_at(pf, f)
        g.update({"servo_span_frac": f,
                  "servo_chord_frac": (x - s.le) / jnp.maximum(s.chord, 1e-9),
                  "servo_y": y, "servo_z": z, "servo_chord": s.chord, "servo_thickness": s.thick})
    # The hinge's chord fraction where the lumped section models want one:
    # the mean of its two ends for the elevon as a whole (flap derivatives,
    # trim, hinge moment -- the strip model, lateral.strip_wing, takes each
    # strip's own), and the servo's section for its clearance and pushrod.
    g["x_hinge_mid"] = 0.5 * (v["x_hinge"] + v["x_hinge_out"])
    g["x_hinge_servo"] = hinge_fraction_on_line(g, pf, g["servo_y"])
    return g


def required_deflection_deg(unit_alpha, floor):
    """Deflection needed to reach an angular acceleration floor, in degrees.

    A division rather than a root find, because authority is *exactly* linear in
    deflection below FLAP_STALL_DEG: flap_deflection_efficiency is identically
    one there, so the moment is proportional to the deflection and
    ``unit_alpha`` -- the acceleration at one degree -- is the whole slope.

    That linearity is load-bearing.  If flap_deflection_efficiency is ever
    changed to roll off gradually from zero deflection instead of staying flat
    to FLAP_STALL_DEG, this inversion silently under-predicts and has to become
    a real solve.  There is a test pinning the flat region for that reason.

    Past FLAP_STALL_DEG each degree buys less, so a result past it means the
    surface is undersized for the linear range, not that more throw is useless.
    Returned unclamped so the deflection_reachable constraint can report that
    honestly.
    """
    return floor / jnp.maximum(jnp.abs(unit_alpha), 1e-9)


def evaluate(p, v_cruise=12.0, cl_max=None, deflection_deg=None):
    """Everything the elevon sizing decision needs, at one design point.

    Authority is reported at four conditions because the binding one is not
    obvious in advance and is usually not cruise.  Hover and transition are
    fed almost entirely by prop wash; idle descent is the case where the wash
    goes away while the aircraft still needs to be controllable, which is the
    condition most likely to be missed.

    ``deflection_deg`` of None -- the default -- means derive it, which is the
    design intent: the deflection the aircraft flies at is a consequence of the
    authority floors and of what the linkage can deliver, not a number chosen up
    front.  An explicit value is still honoured, because the plots and the
    roll-off table need to ask what would happen at a deflection this design
    does not actually use.

    ``cl_max`` of None means the same thing for the same reason: it is derived
    from the camber, thickness, and Reynolds number the design actually has.  It
    used to be a constant 0.8 passed in from outside, which was the only honest
    choice while nothing in the design could move it, and is now the override
    rather than the default.
    """
    g = unpack(p)
    pf = planform_of(g)
    span = g["span"]
    area, mac = planform(span, g["root_chord"], g["tip_chord"], pf=pf)
    mass = total_mass(span, g["root_chord"], g["tip_chord"],
                      g["root_thickness"], g["tip_thickness"],
                      g["motor_standoff"], pf=pf)

    camber, camber_x = camber_max(g["camber_a1"], g["camber_a2"])
    tip_camber, tip_camber_x = camber_max(g["tip_camber_a1"], g["tip_camber_a2"])

    # Pitching moment of the wing, not of the root section.  With the tip free
    # to carry a different camber the two sections no longer agree, and it is
    # the area-weighted average that the aircraft actually trims against --
    # weighting by chord because a section's moment scales with its own chord
    # squared while its area scales with the chord.  Sampled across the
    # semi-span rather than averaged between root and tip, since chord and
    # camber both vary and their product is not linear.
    _spans = jnp.linspace(0.0, 1.0, 9)
    _chords = jnp.stack([local_geometry(span, g["root_chord"], g["tip_chord"],
                                        g["root_thickness"], g["tip_thickness"],
                                        s, pf=pf)[0] for s in _spans])
    _cms = jnp.stack([
        cm_quarter_chord(*local_camber(span, g["camber_a1"], g["camber_a2"],
                                       g["tip_camber_a1"], g["tip_camber_a2"], s, pf=pf))
        for s in _spans])
    cm_c4 = (jnp.sum(_cms * _chords ** 2) / jnp.maximum(
        jnp.sum(_chords ** 2), 1e-12))

    # Cl_max, and with it the stall speed, now depends on the design.  There is
    # a circularity to break: Cl_max wants the Reynolds number, which wants the
    # stall speed, which wants Cl_max.  Broken by evaluating Reynolds at the
    # stall speed the *base* Cl_max implies, which is within a few percent and
    # feeds a correlation whose logarithmic Reynolds term is far less sensitive
    # than that.
    if cl_max is None:
        v_stall_seed = stall_speed(mass, area, CL_MAX_BASE)
        tc_mean = 0.5 * (g["root_thickness"] / jnp.maximum(g["root_chord"], 1e-9)
                         + g["tip_thickness"] / jnp.maximum(g["tip_chord"], 1e-9))
        # At the mean aerodynamic chord and at the tip, taking the worse.  The
        # tip runs at a lower Reynolds number and stalls first, and tip stall on
        # a swept tailless wing is the departure mode that actually hurts.
        # The tip is evaluated with its *own* camber, which is what makes
        # washout cost something: a tip decambered to stall late also makes less
        # lift, so the wing's usable Cl_max falls with it.  Without this the
        # optimizer would decamber the tip for free.
        cl_max = jnp.minimum(
            max_lift_coefficient(camber, tc_mean, reynolds(v_stall_seed, mac)),
            max_lift_coefficient(tip_camber, g["tip_thickness"]
                                 / jnp.maximum(g["tip_chord"], 1e-9),
                                 reynolds(v_stall_seed, g["tip_chord"])))

    thrust_hover = THRUST_PER_MOTOR * G
    v_stall = stall_speed(mass, area, cl_max)

    # Balance, and the trim the balance demands.  Cruise is the trim condition:
    # it is where the aircraft spends its time and where the freestream, rather
    # than the prop wash, is what the elevon has to work against.
    margin = static_margin(
        span, g["root_chord"], g["tip_chord"], g["root_thickness"],
        g["tip_thickness"], g["le_sweep_deg"], g["battery_station"],
        g["servo_chord_frac"], g["servo_span_frac"], g["motor_standoff"],
        g["motor_y"], mac, pf=pf, fc_station_frac=g["fc_station"],
        vtx_station_frac=g["vtx_station"])
    cl_cruise = cruise_lift_coefficient(mass, area, v_cruise)
    eta_trim = trim_deflection_deg(cm_c4, cl_cruise, margin, g["x_hinge_mid"])
    alpha_trim = trim_alpha_deg(cl_cruise, g["camber_a1"], g["camber_a2"])

    # Thrust required in cruise is a small fraction of hover thrust, so the
    # wash contribution there is correspondingly weaker.
    conditions = {
        "hover": (0.0, thrust_hover),
        "transition": (0.5 * v_stall, thrust_hover),
        "cruise": (v_cruise, 0.3 * thrust_hover),
        "idle_descent": (v_cruise, 0.05 * thrust_hover),
    }

    i_roll, i_pitch, i_yaw = inertia(
        span, g["root_chord"], g["tip_chord"],
        g["root_thickness"], g["tip_thickness"], g["motor_standoff"],
        g["motor_y"], pf=pf)

    # Throttle needed in each regime, which is what limits differential thrust
    # and so yaw authority.  Hover sits near the thrust required to hold the
    # aircraft up; cruise needs far less.
    throttles = {"hover": 1.0 / jnp.maximum(thrust_to_weight(mass), 1e-9),
                 "transition": 0.8, "cruise": 0.3, "idle_descent": 0.05}

    # The pushrod run, which is the linkage model's servo_x.  Measured against
    # the hinge fraction at the servo's *own* section rather than at the MAC,
    # because that is the section the pushrod physically lies in.
    pushrod = pushrod_length(
        g["servo_chord"], g["servo_chord_frac"], g["x_hinge_servo"])

    if DIRECT_DRIVE:
        z = jnp.zeros(())
        lk = {"advantage": DD_ARM + z, "delta_max_deg": DD_THROW_DEG + z, "violation": z,
              "valid_fraction": 1.0 + z, "deadness": z, "rod_length": z}
    else:
        lk = linkage_coupling.linkage_metrics(
            pushrod, g["servo_rod_y"], g["servo_travel_mm"],
            g["flap_x_mm"], g["flap_y_mm"])
    advantage = lk["advantage"]

    # Deflection and incidence the elevon already carries before any control
    # input, which is zero everywhere except in forward flight.  In hover there
    # is no freestream to trim against and the wing is not making lift, so the
    # elevon starts from neutral; in cruise and idle descent it starts from the
    # trim deflection and the section sits at the trim angle of attack.
    trim_bias = {"hover": 0.0, "transition": 0.5 * eta_trim,
                 "cruise": eta_trim, "idle_descent": eta_trim}
    alpha_bias = {"hover": 0.0, "transition": 0.5 * alpha_trim,
                  "cruise": alpha_trim, "idle_descent": alpha_trim}

    def moments(cond, thrust, v, delta_deg):
        """Control moments at one condition and deflection.

        The hinge moment is taken at the *total* deflection -- trim plus control
        -- because that is what the servo physically holds, while the control
        moments are taken at the control deflection alone, because trim by
        definition produces no net moment.  Conflating the two would have the
        servo sized for control alone and stalling the moment it is asked to
        trim as well, which is the failure this whole section exists to catch.
        """
        total_deg = delta_deg + trim_bias[cond]
        return (
            pitch_moment(delta_deg, g["x_hinge_mid"], thrust, v, g["motor_y"],
                         g["elevon_inboard_y"], g["elevon_outboard_y"],
                         area, mac),
            roll_moment(delta_deg, g["x_hinge_mid"], thrust, v, g["motor_y"],
                        g["elevon_inboard_y"], g["elevon_outboard_y"], mac),
            yaw_moment(available_differential_thrust(),
                       g["motor_y"]),
            hinge_moment(total_deg, g["x_hinge_mid"], thrust, v, g["motor_y"],
                         g["elevon_inboard_y"], g["elevon_outboard_y"], mac,
                         alpha_deg=alpha_bias[cond]),
        )

    # --- Derive the deflection, unless one was asked for explicitly.
    #
    # Hover sets the requirement: it is the condition with the least dynamic
    # pressure that still has to hold the aircraft up.  Evaluating at one degree
    # gives the slope directly, which is all the inversion needs.
    v_hov, thrust_hov = conditions["hover"]
    unit_pitch, unit_roll, _, unit_hinge = moments("hover", thrust_hov, v_hov, 1.0)
    delta_req = jnp.maximum(
        required_deflection_deg(angular_acceleration(unit_pitch, i_pitch),
                                MIN_ALPHA_PITCH_HOVER),
        required_deflection_deg(angular_acceleration(unit_roll, i_roll),
                                MIN_ALPHA_ROLL_HOVER))

    # What the mechanism can actually deliver, whichever of the two limits is
    # tighter.  Both are divisions for the same reason delta_req is: the hinge
    # moment is linear in deflection, so the deflection at which the servo
    # stalls is just the force limit scaled by the force at one degree.
    force_limit = SERVO_MAX_FORCE / SERVO_FORCE_MARGIN
    unit_force = servo_force(unit_hinge, advantage)
    # Worst case across conditions, not hover: hover has no freestream, so it is
    # not where the hinge moment peaks.  Scale by the ratio of peak dynamic
    # pressure to hover's, which is exactly how the hinge moment scales.
    q_hover = elevon_dynamic_pressure(
        thrust_hov, v_hov, g["motor_y"],
        g["elevon_inboard_y"], g["elevon_outboard_y"])
    q_peak = functools.reduce(jnp.maximum, [
        elevon_dynamic_pressure(thrust, v, g["motor_y"],
                                g["elevon_inboard_y"], g["elevon_outboard_y"])
        for v, thrust in conditions.values()])
    unit_force_peak = unit_force * q_peak / jnp.maximum(q_hover, 1e-12)
    delta_force = force_limit / jnp.maximum(unit_force_peak, 1e-12)
    # What the mechanism can give, less what trim has already spent.  A surface
    # held at its trim deflection can only travel the rest of the way to its
    # stop before it runs out, so the throw available for control is the
    # geometric throw minus the trim bias -- which is exactly how a tailless
    # aircraft's control authority degrades as it is asked to trim harder.
    delta_geom_net = jnp.maximum(lk["delta_max_deg"] - jnp.abs(eta_trim), 0.0)
    delta_max = jnp.minimum(delta_geom_net, delta_force)

    if deflection_deg is None:
        deflection_deg = delta_req

    authority = {}
    for name, (v, thrust) in conditions.items():
        m_pitch, m_roll, m_yaw, m_hinge = moments(name, thrust, v, deflection_deg)
        authority[name] = {
            "q": elevon_dynamic_pressure(
                thrust, v, g["motor_y"],
                g["elevon_inboard_y"], g["elevon_outboard_y"]),
            "pitch": m_pitch,
            "roll": m_roll,
            "yaw": m_yaw,
            "hinge": m_hinge,
            "servo_force": servo_force(m_hinge, advantage),
            # Angular accelerations, which is what "enough authority" means.
            "alpha_pitch": angular_acceleration(m_pitch, i_pitch),
            "alpha_roll": angular_acceleration(m_roll, i_roll),
            "alpha_yaw": angular_acceleration(m_yaw, i_yaw),
        }

    # The servo has to cope with the worst condition, not an average one, and
    # which condition that is moves with the design: hover has the most prop
    # wash but no freestream, cruise the reverse.  Reduced here rather than in
    # constraints so the reporting and the constraint see the same number.
    peak_servo_force = functools.reduce(
        jnp.maximum, [a["servo_force"] for a in authority.values()])

    return {
        "span": span,
        "area": area,
        "mac": mac,
        # On the whole planform, not the lifting area: a panel the model
        # stops counting as wing is still wing as far as the flow is
        # concerned (see MAX_FADED_SPAN).
        "aspect_ratio": span ** 2 / jnp.maximum(2.0 * pf_integral(pf, lambda s: s.chord), 1e-9),
        "faded_span": faded_span(pf),
        "peak_servo_force": peak_servo_force,
        "servo_force_limit": force_limit,
        # Deflection, derived.  delta_req is what the authority floors demand,
        # delta_max what the mechanism can give, and the gap between them is the
        # margin the design is carrying.
        "deflection_deg": deflection_deg,
        "delta_req": delta_req,
        "delta_max": delta_max,
        "delta_geom": lk["delta_max_deg"],
        # Balance and trim.  eta_trim is what cruise costs before any control
        # input; delta_geom_net is what is left of the mechanism's throw after
        # paying it.
        "cl_max": cl_max,
        "camber": camber,
        "camber_station": camber_x,
        "tip_camber": tip_camber,
        "tip_camber_station": tip_camber_x,
        # Aerodynamic washout, as the camber the tip gives up relative to the
        # root.  Positive means the tip is decambered, which is what makes the
        # root stall first.  This is the quantity the tip-stall constraint acts
        # on, and it is reported because it is the shape difference between the
        # two sections stated as one number.
        "washout": camber - tip_camber,
        "cm_c4": cm_c4,
        "cm_c4_root": cm_quarter_chord(g["camber_a1"], g["camber_a2"]),
        "cm_c4_tip": cm_quarter_chord(g["tip_camber_a1"], g["tip_camber_a2"]),
        "static_margin": margin,
        "cg_station": cg_station(
            span, g["root_chord"], g["tip_chord"], g["root_thickness"],
            g["tip_thickness"], g["le_sweep_deg"], g["battery_station"],
            g["servo_chord_frac"], g["servo_span_frac"], g["motor_standoff"],
            g["motor_y"], pf=pf, fc_station_frac=g["fc_station"],
            vtx_station_frac=g["vtx_station"]),
        "cg_height": cg_height(
            span, g["root_chord"], g["tip_chord"], g["root_thickness"],
            g["tip_thickness"], g["battery_station"], g["servo_chord_frac"],
            g["servo_span_frac"], g["motor_standoff"], g["motor_y"], pf,
            fc_station_frac=g["fc_station"], vtx_station_frac=g["vtx_station"],
            motor_dz=g["motor_dz"], servo_z=g.get("servo_z")),
        "ac_station": aerodynamic_centre_x(
            span, g["root_chord"], g["tip_chord"], g["le_sweep_deg"], pf=pf),
        "cl_cruise": cl_cruise,
        "eta_trim": eta_trim,
        "alpha_trim": alpha_trim,
        "delta_geom_net": delta_geom_net,
        "prop_clearance": prop_clearance_slack(g["motor_standoff"]),
        "prop_disk_slack": prop_disk_slack(g["motor_y"], g["motor_standoff"], pf),
        # Harness runs from the flight controller, which is what the reach
        # constraints are really about.  Reported so the binding one is visible
        # rather than hidden behind a spanwise station that no longer describes
        # where the hardware sits.
        "motor_wire": motor_wire_length(
            span, g["root_chord"], g["le_sweep_deg"], g["motor_y"],
            g["motor_standoff"], pf=pf, fc_station_frac=g["fc_station"]),
        "motor_lead": motor_lead_route(pf, fc_station(g["root_chord"], g["fc_station"]),
                                       g["motor_y"], g["motor_standoff"],
                                       fc_side(g["root_chord"], g["battery_station"],
                                               fc_station(g["root_chord"], g["fc_station"]))),
        "battery_lead": battery_lead_gap(g["root_chord"], g["battery_station"],
                                         fc_station(g["root_chord"], g["fc_station"])),
        "servo_wire": servo_wire_length(
            span, g["root_chord"], g["tip_chord"], g["root_thickness"],
            g["tip_thickness"], g["le_sweep_deg"], g["servo_span_frac"],
            g["servo_chord_frac"], pf=pf, fc_station_frac=g["fc_station"]),
        "fc_station": fc_station(g["root_chord"], g["fc_station"]),
        # The centreline bay: where the cell and the board sit, whether the
        # board is on the cell, and the room each has (see bay_layout).
        "bay": bay_layout(g["root_chord"], g["root_thickness"],
                          g["battery_station"], g["fc_station"],
                          g["camber_a1"], g["camber_a2"],
                          battery_edge_bounds(g["battery_station"], pf),
                          lid_ceiling(g["fc_station"], pf)),
        "fc_edge_slack": fc_edge_slack(g["fc_station"], pf),
        **({"gps_belly_slack": gps_belly_slack(pf, g["battery_station"], g["fc_station"])}
           if GPS_BELLY is not None else {}),
        **({"vtx_slack": vtx_slack(pf, g["vtx_station"], g["battery_station"],
                                   g["fc_station"])} if VTX_MASS else {}),
        "hinge_cover": hinge_cover(g, pf),
        # the servo seated across its span, middle to outboard edge
        "servo_fit_slack": hardware_floors(
            pf, g["battery_station"], g["fc_station"], g["servo_chord_frac"],
            g["servo_span_frac"])["servo_slack"],
        "motor_standoff": g["motor_standoff"],
        "boom_mass": boom_mass(g["motor_standoff"]),
        "motor_station": motor_station(g["motor_standoff"]),
        "delta_force": delta_force,
        "delta_req_pitch": required_deflection_deg(
            angular_acceleration(unit_pitch, i_pitch), MIN_ALPHA_PITCH_HOVER),
        "delta_req_roll": required_deflection_deg(
            angular_acceleration(unit_roll, i_roll), MIN_ALPHA_ROLL_HOVER),
        # Linkage.
        "linkage_advantage": advantage,
        "linkage_rod_length": lk["rod_length"],
        "linkage_violation": lk["violation"],
        "linkage_valid_fraction": lk["valid_fraction"],
        "linkage_deadness": lk["deadness"],
        "mass": mass,
        "twr": thrust_to_weight(mass),
        "wing_loading": mass * G / jnp.maximum(area, 1e-9),
        "v_stall": v_stall,
        "re_mac": reynolds(v_stall, mac),
        "re_tip": reynolds(v_stall, g["tip_chord"]),
        "root_tc": g["root_thickness"] / jnp.maximum(g["root_chord"], 1e-9),
        "tip_tc": g["tip_thickness"] / jnp.maximum(g["tip_chord"], 1e-9),
        "volume_slack": volume_slack(
            span, g["root_chord"], g["tip_chord"],
            g["root_thickness"], g["tip_thickness"],
            g["servo_chord_frac"], g["servo_span_frac"], g["x_hinge_servo"],
            g["battery_station"], g["camber_a1"], g["camber_a2"], pf=pf,
            fc_station_frac=g["fc_station"]),
        # Straight-slot depths, not section thicknesses: both items are rigid
        # boxes and neither can follow the camber line.  See box_depth.
        "servo_depth_available": box_depth(
            g["servo_chord"], g["servo_thickness"],
            g["servo_chord_frac"] - 0.5 * SERVO_LENGTH
            / jnp.maximum(g["servo_chord"], 1e-9),
            g["servo_chord_frac"] + 0.5 * SERVO_LENGTH
            / jnp.maximum(g["servo_chord"], 1e-9),
            g["camber_a1"], g["camber_a2"]),
        "battery_depth_available": box_depth(
            g["root_chord"], g["root_thickness"], g["battery_station"],
            g["battery_station"]
            + BATTERY_LENGTH / jnp.maximum(g["root_chord"], 1e-9),
            g["camber_a1"], g["camber_a2"]),
        "battery_station": g["battery_station"],
        "battery_edge_slack": battery_edge_slack(g["battery_station"], pf),
        # Measured against the hinge fraction in the servo's own section, not
        # the design variable: with a constant-chord elevon x_hinge is the
        # fraction at the mean aerodynamic chord only, and the servo sits
        # outboard of that in shorter chord where the hinge lies a larger
        # fraction aft.  Using x_hinge there overstates the run.
        "pushrod_length": pushrod_length(
            g["servo_chord"], g["servo_chord_frac"], g["x_hinge_servo"]),
        "yaw_moment": yaw_moment(0.5 * thrust_hover, g["motor_y"]),
        "wash_fraction": washed_span_fraction(
            g["motor_y"], g["elevon_inboard_y"], g["elevon_outboard_y"]),
        "flap_effectiveness": flap_effectiveness_ratio(g["x_hinge_mid"]),
        "le_sweep_deg": g["le_sweep_deg"],
        "c4_sweep_deg": quarter_chord_sweep_deg(
            span, g["root_chord"], g["tip_chord"], g["le_sweep_deg"], pf=pf),
        "te_sweep_deg": trailing_edge_sweep_deg(
            span, g["root_chord"], g["tip_chord"], g["le_sweep_deg"], pf=pf),
        # Thickness ratio at both ends.  Both are needed because chord and
        # thickness taper at different rates, so the extremes of t/c are not
        # necessarily at the extremes of either one.
        # The break section has its own pair, so it is checked too.
        "min_tc": jnp.min(pf.thick / jnp.maximum(pf.chord, 1e-9)),
        # the ceiling from the break outward (see MAX_THICKNESS_RATIO)
        "max_tc": jnp.max(pf.thick[2:] / jnp.maximum(pf.chord[2:], 1e-9)),
        # Elevon chord at the inboard and outboard ends of the surface, which is
        # what decides whether it can be hinged and horned at all: behind the
        # hinge's own fraction at each end.
        "elevon_chord_inboard": (1.0 - g["x_hinge"]) * local_geometry(
            span, g["root_chord"], g["tip_chord"],
            g["root_thickness"], g["tip_thickness"],
            g["elevon_inboard_y"] / (0.5 * span), pf=pf)[0],
        "elevon_chord_outboard": (1.0 - g["x_hinge_out"]) * local_geometry(
            span, g["root_chord"], g["tip_chord"],
            g["root_thickness"], g["tip_thickness"],
            g["elevon_outboard_y"] / (0.5 * span), pf=pf)[0],
        "i_roll": i_roll,
        "i_pitch": i_pitch,
        "i_yaw": i_yaw,
        "authority": authority,
    }


evaluate_jit = jax.jit(evaluate, static_argnames=())


# --- Objective ----------------------------------------------------------------
#
# Minimize stall speed subject to floors on hover control authority and on
# thrust-to-weight, with the packaging constraints enforced throughout.
#
# Stall speed is the right thing to minimize because it is what makes the
# aircraft launchable, landable, and forgiving in transition, and because it is
# a single honest scalar rather than a weighted blend of incommensurable terms.
# Everything else enters as a constraint, which is where the real design
# knowledge lives: a constraint says "this must be true", which is a statement
# you can defend, whereas a weight says "this is worth 0.3 of that", which
# usually is not.
#
# The authority floors are set in hover for pitch and roll, because with no
# freestream those axes have only prop wash to work with.  Yaw is floored in
# cruise instead: its authority does not change with the throttle
# (available_differential_thrust), but in cruise it fights the wing's
# weathercock stability too.

# Minimum angular accelerations, rad/s^2.  These decide the whole design, so
# they are derived rather than guessed: each is the acceleration that swings the
# aircraft 30 degrees in a stated time, from theta = a t^2 / 2, which is the
# form a pilot or a rate controller actually cares about.
#
#     30 deg in 150 ms  ->  47 rad/s^2      crisp, quad-like
#     30 deg in 250 ms  ->  17 rad/s^2      adequate for attitude hold
#     30 deg in 400 ms  ->   6.5 rad/s^2    sluggish but flyable
#
# Pitch and roll are floored for crisp response in hover, where a tailsitter is
# balancing and has to reject gusts. Yaw gets the sluggish floor: it is the weak
# axis on a twin without a rudder, it matters least for stability, and holding
# it to the same standard would drive the motors outboard for no real gain.
#
# Worth knowing that at the current geometry every one of these is satisfied
# with an order of magnitude to spare, because a 42 g aircraft has very little
# inertia.  They are floors that keep a shrinking design honest, not targets.
MIN_ALPHA_PITCH_HOVER = 47.0
MIN_ALPHA_ROLL_HOVER = 47.0
MIN_ALPHA_YAW_CRUISE = 6.5
# pod_abs_65 as built: 76.9 g on two 65 mm props at 60 g each (PROPS["65mm_bi"]),
# 2 x 0.060 / 0.0769 = 1.56.  (The optimizer's static-thrust definition; the
# flight-log fit in sim/bbl_analysis.py gives 2.04.)
MIN_TWR = 1.56

# Static margin floor, as a fraction of the mean aerodynamic chord.
#
# 5% is the low end of what is normally built.  A tailless aircraft is usually
# flown between 5% and 15%: below about 5% the pitch damping is weak enough that
# a gust response takes a long time to settle, and above about 15% the elevon
# spends so much of its throw trimming that little is left to manoeuvre with.
# The floor rather than a target, because the optimizer has every incentive to
# sit right at it -- margin costs trim deflection, which costs authority.
#
# Worth stating plainly: at the geometry this model started from, the static
# margin is slightly *negative*.  This constraint is what fixes that, and it
# does so mostly by sweeping the wing further aft.
MIN_STATIC_MARGIN = 0.05

# Largest trim deflection considered acceptable, in degrees.
#
# Trim eats the elevon twice over: once directly, since a surface held at trim
# has less travel left before its stop, and once through drag, since a
# permanently deflected surface is a permanently separated one at this Reynolds
# number.  5 degrees is about where a flying wing stops being efficient -- but
# that was set at FLAP_EFFECTIVENESS_FACTOR 0.65.  Halved to the flight logs'
# 0.325, the same trim moment takes twice the deflection, and pod_abs (flown,
# and satisfactory) needs 9.98 deg; the ceiling is no stricter than that.
MAX_TRIM_DEFLECTION = 10.0

# Largest elevon deflection the hover may need to hold pitch, degrees.
#
# In hover the elevons sit in the prop wash and nothing else holds pitch, so
# whatever moment the wing and the thrust line make at zero deflection is
# trimmed out of the throw the attitude loop recovers with.  The as-built
# wing needed ~17 deg (thrust line ~2.7 mm off the CG; flight-log pitch
# I-term -220 against the simulator's -215), and in the hover MPC that
# doubled the pitch-90 recovery time.  Computed on the strip model
# (lateral.evaluate's eta_hover), the model the simulator flies.
MAX_HOVER_TRIM_DEG = 2.0

# Minimum aerodynamic washout, as camber given up between root and tip.
#
# A swept wing stalls at the tip first: the tip runs at a lower Reynolds number
# because its chord is shorter, and sweep drives the boundary layer outboard.
# On a tailless aircraft the elevons are at the tip, so a tip stall takes the
# pitch control with it at the moment it is most needed, and because the tip is
# behind the centre of gravity the nose pitches *up* as it goes -- the classic
# swept-wing departure.
#
# Taking camber out of the tip makes the root reach its stall angle first, so
# the aircraft drops its nose and recovers instead.  0.5% of chord is a modest
# amount, chosen to be clearly better than nothing without demanding a tip so
# decambered that it stops carrying its share of the lift.
#
# This constraint is what gives the tip section a reason to differ from the root
# at all.  Without it the two would be identical, since matching them costs
# nothing and washout costs Cl_max.
MIN_WASHOUT = 0.005

# Lateral departure constraints from the strip aerodynamics (airfoil.lateral).
# False restores the old problem -- camber-washout floor, no sideslip, twist
# invisible -- so the two optima can be compared.
LATERAL_CONSTRAINTS = True

# What the optimizer minimizes.
#   "aero3d"       uncommanded moments over a real flight's envelope, relative
#                  to the control authority there (airfoil.aero3d).  The
#                  blown-elevon tailsitter can fly at any airspeed, so stall
#                  speed stops being the limit; 3D flight is.
#   "stall_speed"  the original objective, kept for comparison.
OBJECTIVE = "aero3d"
# With "aero3d": stall speed only has to stay hand-launchable, the FC flies
# pitch so the static margin may go to zero, and of the lateral constraints
# only the nose-down stall break is kept (the objective covers the rest).
MAX_V_STALL = 10.0                # m/s
AERO3D_MIN_STATIC_MARGIN = 0.0
AERO3D_LATERAL_KEEP = ("stall_break", "closed_loop_rate", "closed_loop_damping",
                       "closed_loop_lateral", "env_lateral", "env_pitch",
                       "outer_stall", "roll_margin_sideslip")
# The aero3d objective is
#   uncommanded-moment score
#   + AGILITY_WEIGHT * agility      (time to rotate 30 deg with the authority
#                                    left after the disturbance, over inertia,
#                                    vs 150 ms; airfoil.aero3d)
#   + EFFICIENCY_WEIGHT * cruise power in W (trimmed level flight at
#                                    aero3d.CRUISE_SPEED; airfoil.aero3d.cruise)
# Sweeping EFFICIENCY_WEIGHT traces the acro-vs-efficiency Pareto frontier
# (airfoil/pareto.py).
SCORE_WEIGHT = 0.1
# The roll axis of the score again, on its own: how hard the airframe rolls in
# sideslip against the elevons' roll authority (aero3d "roll").  The worst-axis
# score lets roll ride with pitch and yaw; flown, rolling in sideslip is what
# a wing is judged by.
ROLL_WEIGHT = 10.0
AGILITY_WEIGHT = 0.001
# Departure growth: how fast a small kick grows under Betaflight-like loops
# with the actuators' lags and limits, over the flight, its departures and a
# sweep past the stall (lateral.envelope_growth, aero3d.growth_states).
GROWTH_WEIGHT = 0.1
# 0.1 / 9 W: about 0.1 of the cost at the current designs' cruise power, enough
# to price what the acro terms cannot see (a tall root, a heavy pod)
EFFICIENCY_WEIGHT = 0.01 / 9.0
# ...+ DEPARTURE_WEIGHT * departure term: how far past their controls the
# states a logged flight departed from leave the airframe, uncapped
# (airfoil/departures.json, airfoil.aero3d.departure_term).  The envelope
# score caps each state, so the few milliseconds that lost the aircraft
# counted no more than a hard-but-held state.  2: the term spans ~0.2 (a pod
# and straight wing) to ~0.4 (the pod the optimizer had chosen), as the acro
# score spans ~0.3 over the same designs.  0 turns it off.
DEPARTURE_WEIGHT = 0.2
# Cruise power only means something for a trim the Newton solve found: a
# residual above this (fraction of weight / of a 0.1-chord moment) is priced
# like a constraint, or the optimizer shapes the wing so it fails to converge
# and reports the drag of whatever state it stopped in (it found L/D 30).
CRUISE_TRIM_TOL = 0.01

# Quarter-chord sweep past which a panel stops counting as wing, degrees
# either way.  Sweep theory (and the strip model built on it) stops
# describing the flow well before a panel turns side-on, so rather than
# forbidding such a panel -- this used to be a constraint -- it is made not
# to lift: lift, circulation and section moment fade to zero across +-5 deg
# of this sweep (sim/wing_jax.lift_scale) while its drag and mass stay.  So
# the optimizer may still use one as a fairing, a nose or a rounded tip, at
# its real cost and with none of the lift sweep theory would invent for it.
MAX_PANEL_SWEEP_DEG = 45.0

# Profile drag grows with thickness: each strip's cd0 (0.02, quoted for a
# 10% section) times the section's form factor over a 10% section's
# (Torenbeek, 1 + 2.7 t/c + 100 (t/c)^4; sim/wing_jax.cd0_for) -- 12% more
# at 14%, 69% more at 26%.  Without it a thicker section cost only skin and
# infill mass, and the optimizer built 31 mm-deep pods to put the battery in
# the nose.  On in the optimizer and the variants it writes; the as-built
# config leaves it off, as it was flown.
CD0_FORM_FACTOR = 1.0
CD0_TC_REF = 0.10
# The share of that cd0 which is skin friction, acting on the whole surface
# velocity rather than on the flow normal to the quarter chord (see
# sim/wing_jax._forces): with 0, as the simulator flies, sweep cuts a panel's
# profile drag by cos^3 + sin^3/2 of its quarter-chord sweep (0.58 at 40 deg),
# which no friction does.  ASSUMED ~0.5 where set: two faces of a flat plate
# at Re 1e5, laminar to turbulent, are cf ~0.008-0.015 of the 0.02.  Off
# here so the optimizer stays the simulator's model; fpv_cruiser --friction.
CD0_FRICTION_SHARE = 0.0
# ...but only a little of the wing may be like that.  A short, steep panel
# -- a pod's nose, a side-on step, a raked tip -- is a fuselage or a
# fairing, and leaving out its lift is fair.  A panel swept past the fade
# across much of the span is a delta wing: it does lift, with leading-edge
# vortex lift on top, and it breaks down at high angle of attack into
# pitch-up and roll-off -- uncommanded moments the objective exists to
# count, which this model does not represent.  Left free, the optimizer
# found exactly that: a 58-degree inner panel over 35% of the semi-span,
# aspect ratio 0.95, scored as well-behaved because two-thirds of its span
# lifted nothing.  So the share of the semi-span whose lift is faded out
# (weighted by how much is lost) is capped.  Pods and steps come to under
# 10%, a raked tip fairing under 20%.
MAX_FADED_SPAN = 0.20

# Reynolds number below which the section data underpinning this model stops
# meaning much.  Not a hard physical limit, but a statement that the model
# should not be trusted to rank designs past it.
MIN_RE_TIP = 25000.0

# Chord is capped by the printer bed the same way span is.  Without this the
# optimizer drives the chord up without limit, because in this model area is
# almost free: it lowers stall speed and the only thing pushing back is skin
# mass.  That is a real gap -- a very low aspect ratio wing has poor lift curve
# slope, high induced drag, and in a tailsitter presents a large sail area to
# gusts in hover -- but the printer bound is the honest constraint to state
# here, rather than inventing an aerodynamic penalty the model cannot compute.
MAX_CHORD = 0.256

# Span is capped the same way and for the same kind of reason -- see MAX_SPAN.
# Both caps are box bounds in optimize.BOUNDS rather than penalty constraints,
# because a printer bed is a hard limit the optimizer should never be allowed to
# cross even transiently, not a shortfall to be traded against stall speed.

# Aspect ratio floor.  Below roughly 2.5 the lifting-line and thin-airfoil
# assumptions behind every lift number in this model break down: a low aspect
# ratio wing carries much of its lift through nonlinear vortex effects that
# nothing here represents, and Cl_max in particular would be badly overstated.
# So this is a validity bound on the model, not a claim about what flies well.
MIN_ASPECT_RATIO = 2.5

# Large enough that a violated constraint always costs more than the stall speed
# it could buy.  Stall speed is order 5 m/s and a 1% shortfall squares to 1e-4,
# so the weight has to be big for the penalty to bite at all near the boundary;
# at 5000 a 1% violation costs 0.5 m/s of equivalent stall speed, which is more
# than the optimizer can usually gain by cheating.
CONSTRAINT_WEIGHT = 25000.0

# Yaw authority beyond its floor is worth something, and the objective says so
# rather than a tie-break pretending to.
#
# Motor spanwise position used to be invisible here: stall speed does not depend
# on it, every authority floor is met several times over at any reachable
# station, so the cost was exactly flat and a tie-break picked the answer.  That
# was arbitrary.  The real statement is simpler and is a fact about the
# aircraft: yaw is the weakest axis on a twin with no rudder, its only control
# is differential thrust, and that authority grows linearly with the moment arm.
# All else equal the motors should sit further apart, and "all else equal" is
# exactly the flat direction the tie-break was papering over.
#
# So yaw acceleration in cruise enters the objective directly, as a *reward*
# rather than a floor.  Cruise is the binding case for yaw: the same
# differential thrust (available_differential_thrust) against weathercock
# stability as well as inertia.
#
# The weight sets what a rad/s^2 of yaw is worth in m/s of stall speed, which is
# a real engineering judgement rather than a numerical convenience.  At 0.002 a
# design buying 10 rad/s^2 of extra yaw pays about 0.02 m/s of stall speed for
# it -- enough to decide a direction the objective would otherwise not see, small
# enough that it never outbids a constraint or a meaningful amount of stall
# speed.  The floor in MIN_ALPHA_YAW_CRUISE still applies underneath: this makes
# more yaw preferable, it does not make less of it permissible.
YAW_AUTHORITY_WEIGHT = 0.002

# Sweep needs no tie-break either, now that the motor booms are modelled.
#
# It used to have one, for the same reason motor position did: the static margin
# constraint is a floor, so once the margin cleared it, stall speed did not care
# how much sweep produced it and any sweep from about 30 degrees up was rated
# identically.  A pull toward less sweep picked a point out of that plateau.
#
# The plateau is gone.  Sweep carries the leading edge aft, the motors mount on
# the leading edge, and the flight controller does not move -- so sweeping the
# wing lengthens the wire run to the motors and pushes it against MAX_MOTOR_WIRE,
# a hard limit set by a harness that exists.  Sweep also drags the skin centroid
# aft, which eats the very static margin it was bought for, and the motors then
# need longer booms to keep their arm, which costs boom mass against TWR.  Those
# are all real terms the model computes.  Sweep is priced now, so whatever the
# optimizer returns for it is an answer rather than a preference.

# The motor standoff had a tie-break here for a while, and it should not have.
#
# It looked like the third member of this family: flat objective, pinned at
# whichever bound the start left, static margin sitting far above its floor with
# nothing charging for the pylon that bought it.  The real problem was that the
# boom had no mass.  A strut carrying a motor ahead of the leading edge is
# printed structure, and once it weighs something the standoff is priced by the
# same TWR constraint that binds everything else -- cost rises monotonically
# with it, and no artificial pull is needed or wanted.  Adding one now would
# double-charge a variable the objective can already see.
#
# Worth keeping as a worked example of the distinction this file keeps drawing:
# a flat cost is sometimes a variable the objective genuinely cannot see, and
# sometimes a term missing from the mass budget.  A tie-break is right for the
# first and papers over the second.  See boom_mass.


def _shortfall(value, floor):
    """Fractional shortfall below a floor, zero when satisfied.

    Normalized by the floor so constraints in different units contribute
    comparably, and squared by the caller so the penalty is smooth at the
    boundary rather than kinked.
    """
    return jnp.maximum(0.0, floor - value) / jnp.maximum(jnp.abs(floor), 1e-9)


def _excess(value, ceiling):
    """Fractional overshoot above a ceiling, zero when satisfied."""
    return jnp.maximum(0.0, value - ceiling) / jnp.maximum(jnp.abs(ceiling), 1e-9)


# An unswept platform (constraints "outer_sweep", "pod_width"), off unless set:
# the outer panel's quarter-chord sweep at most this, deg, and the centre at
# most this share of the semi-span (fpv_cruiser --max-sweep).
MAX_OUTER_C4_SWEEP_DEG = None
MAX_POD_FRAC = 0.3


def constraints(p, cl_max=None, deflection_deg=None, _r=None, _lat=None):
    """Each constraint's fractional shortfall.  All zero means feasible.

    ``_r`` and ``_lat`` let cost() pass in the evaluation it already has, so
    the (large) model is traced once per cost rather than twice."""
    g = unpack(p)
    pf = planform_of(g)
    r = evaluate(p, cl_max=cl_max, deflection_deg=deflection_deg) if _r is None else _r
    cruise = r["authority"]["cruise"]
    if LATERAL_CONSTRAINTS:
        lat = lateral_evaluate(p, r) if _lat is None else _lat
        lateral_terms = {
            # Lateral departure: where the stall starts, whether the outboard
            # elevons outlive it, and whether they can hold a wing up in
            # gust-level sideslip at the edge of stall.  See airfoil.lateral.
            **{k: v for k, v in lateral.constraints(_this_module(), lat).items()
               if OBJECTIVE != "aero3d" or k in AERO3D_LATERAL_KEEP},
            # The tip's own section is not allowed negative camber: washout
            # by decambering is fine, an upside-down tip that carries negative
            # lift (which the optimizer found as a loophole) is not.  Per 0.02
            # of A1, about 0.6 deg of zero-lift angle.
            "tip_camber_floor": jnp.maximum(0.0, -g["tip_camber_a1"]) / 0.02,
            # Twist shifts the trim too, which the analytic Cm cannot see; the
            # strip model adds it.
            "trim_deflection": _excess(jnp.abs(r["eta_trim"] + lat["d_eta_twist"]),
                                       MAX_TRIM_DEFLECTION),
            # ...and the hover's, from the thrust line and the washed wing
            "hover_trim": _excess(jnp.abs(lat["eta_hover"]), MAX_HOVER_TRIM_DEG),
        }
    else:
        lateral_terms = {
            "trim_deflection": _excess(jnp.abs(r["eta_trim"]), MAX_TRIM_DEFLECTION),
            "washout": _shortfall(r["washout"], MIN_WASHOUT),
        }

    out = {
        **lateral_terms,
        # Hover pitch and roll authority are not checked at an assumed
        # deflection any more.  The floors are inverted for the deflection they
        # need and the mechanism is asked whether it can reach it, which is the
        # same requirement stated in terms of something the design controls.
        "deflection_authority": _shortfall(r["delta_max"], r["delta_req"]),
        # The required deflection has to land in the linear range.  Past
        # FLAP_STALL_DEG each degree buys less, so a requirement beyond it is
        # a surface too small for its job, met only by leaning on the stall.
        "deflection_reachable": _excess(r["delta_req"], FLAP_STALL_DEG),
        # ...and the linkage has to reach the deflection the envelope's
        # authority is credited at (aero3d, lateral): ELEVON_THROW_DEG.
        "full_throw": _shortfall(r["delta_max"], ELEVON_THROW_DEG),
        # Yaw comes from differential thrust alone and does not depend on
        # deflection at all, so it stays a plain floor.
        "alpha_yaw_cruise": _shortfall(
            jnp.abs(cruise["alpha_yaw"]), MIN_ALPHA_YAW_CRUISE),
        # The linkage has to close, and has to keep moving through its whole
        # stroke.  Both matter because an unclosable or dead linkage reports a
        # *larger* mechanical advantage, so without these the optimizer is
        # actively rewarded for choosing mechanisms that cannot be built.
        "linkage_closes": r["linkage_violation"],
        "linkage_valid": _shortfall(r["linkage_valid_fraction"], 1.0),
        "linkage_dead": r["linkage_deadness"],
        # The servo rail sits inside the wing, so its offset from the hinge axis
        # is capped by the section depth there.  The horn is deliberately not
        # checked against this: it is a control horn, and standing proud of the
        # surface is what control horns do.
        "servo_rail_depth": _excess(
            g["servo_height"] / linkage_coupling.MM_PER_M,
            0.5 * r["servo_depth_available"]),
        # No open-loop static margin floor any more: pitch stability is
        # judged on the closed loop -- elevon, rate PID, servo lag -- in
        # lateral.constraints (closed_loop_rate / closed_loop_damping).
        # r["static_margin"] stays reported for reference; the CG may sit aft
        # of the neutral point as long as the elevons can hold the poles.
        # Trim is not free.  A design that needs a large trim deflection has
        # spent its elevon before any control input arrives, and it also flies
        # with a permanently deflected surface, which is draggy and stalls
        # earlier than the section data assumes.
        # (trim_deflection is in lateral_terms above.)  Tip stall protection
        # used to be a floor on camber washout (MIN_WASHOUT).  The strip
        # aerodynamics showed it barely moves the stall -- a decambered tip
        # loses Cl_max about as fast as lift -- so with the lateral
        # constraints on, the requirement is stated directly by stall_break
        # and outer_stall instead.
        # The prop has to miss the wing.  Only binds once the motors are pulled
        # inboard, which the wiring reach and the packaging both encourage.
        # Each half prints flat on one bed, so its fore-and-aft extent --
        # foremost leading edge to aftmost trailing edge, which the free
        # section positions can stretch well past any one chord -- has to
        # fit the same MAX_CHORD the chords are bounded by.
        "print_bed": _excess(jnp.max(pf.le + pf.chord) - jnp.min(pf.le), MAX_CHORD),
        # The battery is a box 17 mm wide: it has to fit at its own edge as
        # well as on the centreline, or a 10 mm-wide nose carries it.  Per mm.
        "battery_width": jnp.maximum(0.0, -r["battery_edge_slack"]) / 0.001,
        # ...and the board's side arms, 20 mm out, at the board's station.
        "fc_width": jnp.maximum(0.0, -r["fc_edge_slack"]) / 0.001,
        # ...and the VTX in its own pocket: deep enough, wide enough at its
        # edges, and clear of the cell, the board and the camera.  Per mm.
        **({"gps_belly_fit": jnp.maximum(0.0, -r["gps_belly_slack"]) / 0.001}
           if GPS_BELLY is not None else {}),
        **({"vtx_fit": sum(jnp.maximum(0.0, -v) for v in r["vtx_slack"].values()) / 0.001}
           if VTX_MASS else {}),
        # ...and the servo across its own span: the section under its
        # outboard edge is thinner than under its middle.
        "servo_width": jnp.maximum(0.0, -r["servo_fit_slack"]) / 0.001,
        # The straight hinge has to stay inside the elevon all along it,
        # with room for its pivots.  Per mm.
        # The winglets: a fin tip thick enough for two walls and a web, and
        # nowhere past the span the printer allows (a flat one is span).
        # Per mm.
        **(winglet_constraints(pf) if WINGLET else {}),
        # The horn's hole has to stand clear of the elevon's nose, or the rod
        # runs through it: the nose is one round knuckle the whole elevon long,
        # its radius the half depth at the hinge where the elevon is thickest
        # (sim.wing_cad.knuckle_radius), and the rod has its clearance past
        # it.  A thick section at the hinge wants a longer horn, which costs
        # throw.  Per mm.
        "horn_reach": jnp.maximum(0.0, knuckle_half_depth(g, pf) + HORN_ROD_CLEAR
                                  - 1e-3 * g["flap_y_mm"]) / 0.001,
        "hinge_inside": (jnp.maximum(0.0, HINGE_COVER - r["hinge_cover"][0])
                         + jnp.maximum(0.0, HINGE_COVER_SPAN - r["hinge_cover"][1])) / 0.001,
        # The elevon starts on the wing, not on the pod: outboard of the
        # centre strip, and of the inner panel too when that is swept past
        # the lift cutoff -- a fairing from the pod into the wing, not wing.
        # Per mm.
        # An unswept platform, when asked for (MAX_OUTER_C4_SWEEP_DEG): the
        # outer panel's quarter chord no further back than that, per 5 deg,
        # and the centre (pod and fairing, which may sweep) no wider than
        # MAX_POD_FRAC of the semi-span, per 0.05.  Off (None) for every
        # design not searched for that.
        **({} if MAX_OUTER_C4_SWEEP_DEG is None else {
            "outer_sweep": jnp.maximum(0.0, pf_panel_sweeps(pf, 0.25)[1]
                                       - MAX_OUTER_C4_SWEEP_DEG) / 5.0,
            "pod_width": jnp.maximum(0.0, g["break_frac"] - MAX_POD_FRAC) / 0.05}),
        "elevon_outside_pod": jnp.maximum(
            0.0, elevon_root_y(pf) - g["elevon_inboard_y"]) / 0.001,
        # ...and its inboard end, square to an aft-swept hinge, gets out of
        # the wing through the trailing edge before the centreline.  Per mm.
        "elevon_end_clear": jnp.maximum(0.0, -elevon_end_slack(g, pf)) / 0.001,
        "prop_clearance": jnp.maximum(0.0, -r["prop_clearance"]) / 0.001,
        # ...and the swept disk has to miss the wing's leading edge inboard
        # of the motor.  The axial check above cannot see that strike.
        "prop_disk": jnp.maximum(
            0.0, PROP_DISK_MARGIN - r["prop_disk_slack"]) / 0.001,
        # ...and the two props have to miss each other: discs at least the tip
        # clearance apart across the centreline.  Nothing checked this until
        # the aero3d objective pulled the motors inboard to the box bound,
        # where 51 mm props at +-22.8 mm overlap.
        "prop_separation": _shortfall(
            g["motor_y"], 0.5 * (PROP_DIAMETER + PROP_TIP_CLEARANCE)),
        "twr": _shortfall(r["twr"], MIN_TWR),
        "re_tip": _shortfall(r["re_tip"], MIN_RE_TIP),
        "aspect_ratio": _shortfall(r["aspect_ratio"], MIN_ASPECT_RATIO),
        # Most of the span has to be wing the model can describe: panels past
        # the sweep cutoff only as noses, pods and tip fairings.
        "lift_free_span": _excess(r["faded_span"], MAX_FADED_SPAN),
        # Packaging: volume_slack is already a signed distance in metres, so a
        # floor of zero with a millimetre-scale normalization keeps it on the
        # same footing as the others.
        "packaging": jnp.maximum(0.0, -r["volume_slack"]) / 0.001,
        # Harness reach.  Both push against what the optimizer wants, so
        # without them it happily places hardware the wiring cannot reach.
        # Measured as the actual wire run from the flight controller -- which
        # sits on the battery, not at the origin -- so sweep and the motor boom
        # both count against the harness the way they really do.
        **({} if MOTOR_LEAD is None else {"motor_reach": _excess(r["motor_lead"], MOTOR_LEAD)}),
        "battery_reach": _excess(r["battery_lead"], BATTERY_LEAD_REACH),
        "servo_reach": _excess(r["servo_wire"], MAX_SERVO_WIRE),
        # The servo must sit within the span of the elevon it drives, or the
        # pushrod would have to run diagonally across the wing to reach a horn
        # it does not line up with.  Both edges of the servo body are checked,
        # not just its centre, so the whole box lands inside the elevon.
        "servo_inboard_of_elevon": _shortfall(
            g["servo_y"] - 0.5 * SERVO_WIDTH, g["elevon_inboard_y"]),
        "servo_outboard_of_elevon": _excess(
            g["servo_y"] + 0.5 * SERVO_WIDTH, g["elevon_outboard_y"]),
        # The narrow end of the elevon still has to fit a hinge, a horn, and a
        # pushrod attachment.  Binding mainly when the elevon tapers, since a
        # constant-chord one is the same width everywhere.
        "elevon_chord": _shortfall(
            jnp.minimum(r["elevon_chord_inboard"], r["elevon_chord_outboard"]),
            MIN_ELEVON_CHORD),
        # The servo has to actually be able to hold the deflection the
        # authority constraints above assume it can reach.  Without this the
        # optimizer sees an elevon as pure upside: authority grows with its
        # chord and nothing charges for the hinge moment, which grows with the
        # square of it.  This is the term that makes elevon size a trade.
        "servo_force": _excess(r["peak_servo_force"], r["servo_force_limit"]),
        # Thickness ratio band.  The lower bound is what keeps the optimizer
        # from thinning the tip into an abrupt-stalling section to save a
        # fraction of a gram of skin.
        "min_thickness_ratio": _shortfall(r["min_tc"], MIN_THICKNESS_RATIO),
        "max_thickness_ratio": _excess(r["max_tc"], MAX_THICKNESS_RATIO),
    }
    if DIRECT_DRIVE:
        # No rod and no horn, and the servo is inboard of its elevon, not
        # within it: those checks go, and the box astride the hinge has to
        # fit between the skins instead.  Per mm.
        for k in ("servo_rail_depth", "horn_reach", "servo_width",
                  "servo_inboard_of_elevon", "servo_outboard_of_elevon"):
            out.pop(k)
        out["direct_drive_fit"] = jnp.maximum(0.0, -direct_drive_slack(g, pf)) / 0.001
        # ...and its panel clear of the centreline bays.  Per mm.
        out["direct_drive_bay"] = jnp.maximum(0.0, -direct_drive_bay_slack(
            g, pf, g["battery_station"], g["fc_station"], g["vtx_station"])) / 0.001
    return out


def cost(p, cl_max=None, deflection_deg=None):
    """Stall speed, less the yaw authority earned, plus constraint penalties.

    A penalty method rather than a projection: the constraints couple through
    the geometry (thickness feeds mass feeds stall speed feeds Reynolds number),
    so there is no cheap feasible set to project onto, and squared shortfalls
    keep the whole thing differentiable for the same reason the linkage model
    smooths its dead-point penalty.

    There are no tie-breaks in here.  Every direction the objective used to be
    flat in is now priced by something real: motor position by the yaw authority
    it buys, sweep and the motor standoff by the wire run and the boom mass they
    cost.  A tie-break is an admission that the model cannot see a variable, and
    the answer is to make it see, not to nudge it.
    """
    r = evaluate(p, cl_max=cl_max, deflection_deg=deflection_deg)
    lat = lateral_evaluate(p, r) if LATERAL_CONSTRAINTS else None
    violations = constraints(p, cl_max=cl_max, deflection_deg=deflection_deg,
                             _r=r, _lat=lat)
    penalty = sum(v ** 2 for v in violations.values())
    # Twist changes the wing's lift at first stall, which the analytic Cl_max
    # cannot see; scale the stall speed by the strip model's ratio.
    v_stall = r["v_stall"]
    if LATERAL_CONSTRAINTS:
        v_stall = v_stall / jnp.sqrt(jnp.maximum(lat["cl_max_twist_ratio"], 1e-3))
    if OBJECTIVE == "range_time":
        # time to fly a set distance on the battery (airfoil.fpv_cruiser)
        from airfoil import fpv_cruiser
        # twist may cost Cl_max but is not credited with adding any: the
        # ratio's denominator, the untwisted wing's lift at its own first
        # stall, can fall to ~0 and the ratio blow up (a 254 mm wing read 0 m/s)
        v_stall = r["v_stall"] / jnp.sqrt(jnp.clip(lat["cl_max_twist_ratio"], 1e-3, 1.0))
        ceiling = jnp.maximum(0.0, v_stall / MAX_V_STALL - 1.0)
        terms = fpv_cruiser.speed_terms(_this_module(), p, r)
        return terms["cost"] + CONSTRAINT_WEIGHT * (penalty + ceiling ** 2 + terms["penalty"])
    if OBJECTIVE == "aero3d":
        # stall speed is only a ceiling now; the airframe's own moments over
        # the flight envelope are what is minimized
        ceiling = jnp.maximum(0.0, v_stall / MAX_V_STALL - 1.0)
        a3 = aero3d_evaluate(p, r)
        if EFFICIENCY_WEIGHT:
            trim = jnp.maximum(0.0, a3["cruise"]["trim_residual"] - CRUISE_TRIM_TOL) / CRUISE_TRIM_TOL
            penalty = penalty + trim ** 2
        return (SCORE_WEIGHT * a3["score"] + ROLL_WEIGHT * a3["roll"]
                + AGILITY_WEIGHT * a3["agility"]
                + DEPARTURE_WEIGHT * a3["departure"]
                + GROWTH_WEIGHT * a3["growth"]
                + EFFICIENCY_WEIGHT * a3["cruise"]["power"]
                + CONSTRAINT_WEIGHT * (penalty + ceiling ** 2))

    # Yaw authority beyond the floor is worth having, so it is subtracted rather
    # than merely permitted.  See YAW_AUTHORITY_WEIGHT: this is what makes the
    # motors want to sit apart, in place of the tie-break that used to say so.
    yaw_reward = jnp.abs(r["authority"]["cruise"]["alpha_yaw"])

    return (v_stall + CONSTRAINT_WEIGHT * penalty
            - YAW_AUTHORITY_WEIGHT * yaw_reward)


def _this_module():
    return sys.modules[__name__]


def aero3d_evaluate(p, r=None):
    """airfoil.aero3d's envelope score for a design vector."""
    from sim import wing_jax
    r = evaluate(p) if r is None else r
    w = lateral.strip_wing(_this_module(), unpack(p), r)
    s = wing_jax.strips(w)
    # the elevons at the authority peak, or as far as the linkage goes if it
    # is short of it (the full_throw constraint keeps designs from that)
    out = aero3d.evaluate(_this_module(), w, s,
                          deflection=jnp.minimum(ELEVON_THROW_DEG, r["delta_geom"]),
                          inertia=jnp.stack([r["i_roll"], r["i_pitch"], r["i_yaw"]]))
    out["cruise"] = aero3d.cruise(_this_module(), w, s, r["mass"])
    out["departure"] = (aero3d.departure_term(_this_module(), w, s, aero3d.departures(),
                                              jnp.minimum(ELEVON_THROW_DEG, r["delta_geom"]))
                        if DEPARTURE_WEIGHT else jnp.zeros(()))
    if GROWTH_WEIGHT:
        st = aero3d.growth_states()
        out["growth_rates"] = lateral.envelope_growth(
            _this_module(), unpack(p), r, st, jnp.minimum(ELEVON_THROW_DEG, r["delta_geom"]))
        out["growth"] = lateral.growth_penalty(out["growth_rates"], st["weight"])
    else:
        out["growth"] = jnp.zeros(())
    return out


def lateral_evaluate(p, r=None):
    """airfoil.lateral's quantities for a design vector."""
    r = evaluate(p) if r is None else r
    lat = lateral.evaluate(_this_module(), unpack(p), r)
    if OBJECTIVE == "aero3d":
        # departure is judged at every envelope state, not just cruise trim:
        # the flight-time-weighted mass of the unstable-mode margins
        env = aero3d.envelope()
        m = lateral.envelope_lateral(_this_module(), unpack(p), r, env)
        mp = lateral.envelope_pitch(_this_module(), unpack(p), r, env)
        lat = dict(lat,
                   env_lat_margin=jnp.min(m),
                   env_lat_mass=jnp.sum(env["weight"] * jnp.maximum(-m, 0.0)),
                   env_pitch_margin=jnp.min(mp),
                   env_pitch_mass=jnp.sum(env["weight"] * jnp.maximum(-mp, 0.0)))
    return lat


# Traced once and kept on disk (airfoil.export_cache), re-exported whenever the
# model code, a constant or the envelope changes, so these are safe to call
# without thinking about staleness.  ``cost_and_grad`` is the one the
# optimizers want: the gradient is where nearly all the trace and compile time is.
cost_jit = export_cache.cached(cost, "am.cost")
constraints_jit = export_cache.cached(constraints, "am.constraints")
cost_and_grad = export_cache.cached(jax.value_and_grad(cost), "am.cost_and_grad")


def stall_only(p, cl_max=None):
    """The objective without any penalty, for sensitivity reporting."""
    return evaluate(p, cl_max=cl_max)["v_stall"]


def active_constraints(p, cl_max=None, deflection_deg=None, tol=1e-3):
    """Constraints sitting at their limit rather than comfortably satisfied.

    A penalty method never drives a shortfall to exactly zero -- it settles
    where the penalty gradient balances the objective's -- so "active" means
    within a small tolerance of the boundary, including slightly past it.
    """
    return [name
            for name, value in constraints(
                p, cl_max=cl_max, deflection_deg=deflection_deg).items()
            if float(value) > tol * tol]


def sensitivity(p, bounds, cl_max=None, deflection_deg=None):
    """Per-variable gradients and bound status at a design point.

    Two gradients are reported because they answer different questions.
    d(stall)/dx is what the variable is actually worth: how much stall speed it
    would buy if nothing else pushed back.  d(cost)/dx is what the optimizer
    felt, penalties included, and near a boundary it is dominated by whichever
    constraint is active rather than by the objective.

    A variable with a near-zero d(stall)/dx is invisible to the objective, and
    whatever value it holds was decided by a constraint, a tie-break, or the
    starting scatter -- not by optimization.  That distinction is the whole
    point of the table.
    """
    p = jnp.asarray(p)
    d_stall = jax.grad(lambda q: stall_only(q, cl_max=cl_max))(p)
    d_cost = jax.grad(lambda q: cost(q, cl_max=cl_max,
                                     deflection_deg=deflection_deg))(p)

    # Which constraints are active, i.e. sitting at zero slack rather than
    # comfortably satisfied.  A variable pinned by one of these is just as
    # constrained as one sitting on a box bound, but nothing about its value
    # shows that, so the two are reported together.
    active = active_constraints(p, cl_max=cl_max,
                                deflection_deg=deflection_deg)

    # Which active constraint each variable actually moves.  Taking the
    # gradient of every constraint with respect to every variable is what
    # distinguishes "this variable is pinned by the tip Reynolds floor" from
    # "some unrelated constraint happens to be active".
    def constraint_vector(q):
        return jnp.stack([v for v in constraints(
            q, cl_max=cl_max, deflection_deg=deflection_deg).values()])

    names = list(constraints(p, cl_max=cl_max,
                             deflection_deg=deflection_deg).keys())
    jac = jax.jacobian(constraint_vector)(p)

    rows = []
    for i, name in enumerate(DESIGN_VARS):
        lo, hi = bounds[name]
        value = float(p[i])
        span = max(hi - lo, 1e-12)
        # Proximity as a fraction of the box, so "at a bound" means the same
        # thing for a chord in metres and a sweep angle in degrees.
        at_lower = (value - lo) / span < 1e-3
        at_upper = (hi - value) / span < 1e-3

        pinned = [names[k] for k in range(len(names))
                  if names[k] in active and abs(float(jac[k, i])) > 1e-9]

        rows.append({
            "name": name,
            "value": value,
            "lower": lo,
            "upper": hi,
            "d_stall": float(d_stall[i]),
            "d_cost": float(d_cost[i]),
            "at_bound": "lower" if at_lower else ("upper" if at_upper else ""),
            "pinned_by": pinned,
        })
    return rows


# Current best guess at the configuration, in DESIGN_VARS order.  Root chord is
# above the 65 mm the battery alone would need, mostly to keep the thickness
# ratio sane at this Reynolds number once the section is deep enough to hold
# everything.
def _baseline():
    """BASELINE, built by name from the as-built two-section wing."""
    span, rc, tc, sweep, tb = 0.256, 0.105, 0.074, 20.0, 0.5
    semi = 0.5 * span
    f0 = 0.5 * ROOT_SECTION_WIDTH / semi
    le_t = np.tan(np.radians(sweep)) * (1.0 - f0) * semi
    d = {
        # span, m.  The old fixed value, one printer bed, so that a baseline
        # evaluation still describes the aircraft this model was built around
        # and any stretch in the answer was optimized for rather than assumed.
        "span": span,
        "root_chord": rc,
        "tip_chord": tc,           # taper 0.70; less taper keeps tip Re up
        "root_thickness": 0.016,
        "tip_thickness": 0.006,
        "x_hinge": 0.75,           # 25% chord elevon, where dCm/deta peaks
        "x_hinge_out": 0.75,       # ...at both ends
        "elevon_inboard_frac": 0.30,
        "motor_frac": 0.47,
        "servo_chord_frac": 0.45,  # chord fraction where the servo body sits
        "servo_span_frac": 0.40,   # outboard of the battery, near its elevon
        "battery_station": BATTERY_STATION_DEFAULT,
        "fc_station": FC_STATION_DEFAULT,
        "vtx_station": VTX_STATION_DEFAULT,
        # Camber, as Glauert coefficients.  Started at A2 = A1, which is
        # exactly zero pitching moment: a neutral point that presupposes
        # neither camber for lift nor reflex for trim, and the same section
        # at root, break and tip, so any washout in the answer was chosen.
        "camber_a1": 0.08, "camber_a2": 0.08,
        "tip_camber_a1": 0.08, "tip_camber_a2": 0.08,
        # Linkage, mm.  Taken from the sliders the interactive linkage tool
        # was left on, except servo_x, which is now derived from the wing.
        "servo_height": 3.55,      # servo body depth off the hinge axis
        "servo_rod_dy": 0.0,       # rod pickup offset from the body
        "servo_travel_mm": 9.0,    # the servo's stroke
        "flap_x_mm": 0.0,          # horn offset along the flap
        "flap_y_mm": 10.0,         # horn radius.  8.19 mm advantage at +/-26.7 deg.
        # The break halfway along the straight 20 deg taper, flat and
        # untwisted: the two-section wing as built.
        "break_frac": tb,
        "break_chord": rc + tb * (tc - rc),
        "break_thickness": 0.016 + tb * (0.006 - 0.016),
        "break_camber_a1": 0.08, "break_camber_a2": 0.08,
        "break_le": tb * le_t, "tip_le": le_t,
        "break_z": 0.0, "tip_z": 0.0,
        "root_incidence_deg": 0.0, "break_incidence_deg": 0.0,
        "tip_incidence_deg": 0.0,
        "root_width": ROOT_SECTION_WIDTH,
        "motor_dz": 0.0,           # motor on the leading edge, as built
        # a fin hanging straight down, half the tip's chord, untoed: where
        # a search with WINGLET on starts when its seed had none
        "winglet_cant_deg": 90.0, "winglet_radius": 0.012, "winglet_height": 0.02,
        "winglet_chord_frac": 0.6, "winglet_sweep_deg": 30.0, "winglet_toe_deg": 0.0,
        "winglet_tc": 0.09, "winglet_camber": 0.0,
    }
    assert set(d) == set(DESIGN_VARS)
    return jnp.array([d[k] for k in DESIGN_VARS])


# Current best guess at the configuration, in DESIGN_VARS order.  Root chord is
# above the 65 mm the battery alone would need, mostly to keep the thickness
# ratio sane at this Reynolds number once the section is deep enough to hold
# everything.
BASELINE = _baseline()


def report(p=None, v_cruise=12.0, cl_max=None, deflection_deg=None):
    """Print a readable summary of one design point."""
    p = BASELINE if p is None else p
    g = unpack(p)
    r = evaluate(p, v_cruise=v_cruise, cl_max=cl_max,
                 deflection_deg=deflection_deg)

    print("=== Geometry ===")
    print(f"  span            {float(g['span']) * 1e3:8.1f} mm"
          f"   (cap {MAX_SPAN * 1e3:.0f} mm)")
    print(f"  root chord      {float(g['root_chord']) * 1e3:8.1f} mm")
    print(f"  tip chord       {float(g['tip_chord']) * 1e3:8.1f} mm"
          f"   (taper {float(g['tip_chord'] / g['root_chord']):.2f})")
    print(f"  root t/c        {float(r['root_tc']) * 100:8.1f} %"
          f"   ({float(g['root_thickness']) * 1e3:.1f} mm)")
    print(f"  tip t/c         {float(r['tip_tc']) * 100:8.1f} %"
          f"   ({float(g['tip_thickness']) * 1e3:.1f} mm)")
    print(f"  area            {float(r['area']) * 1e4:8.1f} cm^2")
    print(f"  aspect ratio    {float(r['aspect_ratio']):8.2f}")
    print(f"  MAC             {float(r['mac']) * 1e3:8.1f} mm")

    print("\n=== Section and balance ===")
    print(f"  camber          {float(r['camber']) * 100:8.2f} %"
          f"   (at {float(r['camber_station']) * 100:.0f}% chord,"
          f" A1 {float(g['camber_a1']):+.3f} A2 {float(g['camber_a2']):+.3f})")
    print(f"  tip camber      {float(r['tip_camber']) * 100:8.2f} %"
          f"   (washout {float(r['washout']) * 100:+.2f}%,"
          f" floor {MIN_WASHOUT * 100:.1f}%)")
    reflex = "reflexed" if float(g["camber_a2"]) > float(g["camber_a1"]) else "plain"
    print(f"  Cm about c/4    {float(r['cm_c4']):+8.4f}     ({reflex},"
          f" root {float(r['cm_c4_root']):+.4f} tip {float(r['cm_c4_tip']):+.4f})")
    print(f"  Cl_max          {float(r['cl_max']):8.2f}     (was a constant 0.80)")
    print(f"  CG              {float(r['cg_station']) * 1e3:8.1f} mm aft of root LE")
    print(f"  AC              {float(r['ac_station']) * 1e3:8.1f} mm aft of root LE")
    sm = float(r["static_margin"])
    verdict = "STABLE" if sm >= MIN_STATIC_MARGIN else (
        "marginal" if sm > 0 else "DIVERGENT")
    print(f"  static margin   {sm * 100:+8.1f} %      {verdict}")
    print(f"  trim deflection {float(r['eta_trim']):+8.2f} deg"
          f"   (alpha {float(r['alpha_trim']):+.2f} deg at cruise)")
    print(f"  throw after trim{float(r['delta_geom_net']):8.1f} deg"
          f"   (of {float(r['delta_geom']):.1f} deg geometric)")
    print(f"  motor wire      {float(r['motor_wire']) * 1e3:8.1f} mm"
          f"   of {MAX_MOTOR_WIRE * 1e3:.0f} mm harness"
          f" (FC at {float(r['fc_station']) * 1e3:.0f} mm aft of root LE)")
    print(f"  servo wire      {float(r['servo_wire']) * 1e3:8.1f} mm"
          f"   of {MAX_SERVO_WIRE * 1e3:.0f} mm harness")
    print(f"  prop clearance  {float(r['prop_clearance']) * 1e3:+8.1f} mm"
          f"   (standoff {float(g['motor_standoff_mm']):.1f} mm,"
          f" motor at {float(r['motor_station']) * 1e3:+.1f} mm)")

    print("\n=== Mass and performance ===")
    print(f"  all-up mass     {float(r['mass']) * 1e3:8.1f} g"
          f"   (booms {float(r['boom_mass']) * 1e3:.1f} g of it)")
    print(f"  thrust/weight   {float(r['twr']):8.2f}"
          f"   {'OK' if float(r['twr']) > 1.0 else 'CANNOT HOVER'}")
    print(f"  wing loading    {float(r['wing_loading']):8.1f} N/m^2")
    print(f"  stall speed     {float(r['v_stall']):8.1f} m/s"
          f"   (at Cl_max {float(r['cl_max']):.2f})")
    print(f"  Re at MAC       {float(r['re_mac']):8,.0f}")
    print(f"  Re at tip       {float(r['re_tip']):8,.0f}"
          f"   {'-- very low' if float(r['re_tip']) < 30000 else ''}")

    print("\n=== Packaging ===")
    slack = float(r['volume_slack']) * 1e3
    print(f"  volume slack    {slack:+8.1f} mm"
          f"   {'FITS' if slack >= 0 else 'DOES NOT FIT'}")

    # Report every packaging constraint with its own slack, so the binding one
    # is visible rather than hidden inside a single minimum.  Which one binds
    # moves around as the servo station and root chord change, and knowing
    # which is what tells you what to go fix.
    rc = float(g["root_chord"])
    rt = float(g["root_thickness"])
    sc = float(g["servo_chord"])
    bs = float(g["battery_station"])
    terms = {
        "battery length": (1.0 - bs) * rc - BATTERY_LENGTH,
        "battery depth": float(r["bay"]["battery_slack"]),
        "FC depth" + (" (on the cell)" if float(r["bay"]["stacked"]) >= 1.0 else
                      " (beside the cell)" if float(r["bay"]["stacked"]) <= 0.0 else
                      " (against the cell)"): float(r["bay"]["fc_slack"]),
        "FC arms in the wing": float(r["fc_edge_slack"]),
        "battery at its edge": float(r["battery_edge_slack"]),
        "min thickness": rt - MIN_ROOT_THICKNESS,
        "servo depth": float(r["servo_depth_available"]) - SERVO_DEPTH,
        "servo depth, outboard edge too": float(r["servo_fit_slack"]),
        # Local hinge fraction, matching what volume_slack enforces.  Reporting
        # this against the design variable instead would print a slack the
        # constraint does not agree with, which is worse than not printing it.
        "servo/hinge clearance": (
            float(g["x_hinge_servo"])
            - float(g["servo_chord_frac"]) - 0.5 * SERVO_LENGTH / sc) * sc,
        "servo outboard of battery": (
            float(g["servo_y"]) - 0.5 * SERVO_WIDTH
            - (0.5 * BATTERY_WIDTH + BATTERY_SIDE_CLEARANCE)),
        "motor wiring reach": MAX_MOTOR_WIRE - float(r["motor_wire"]),
        "servo wiring reach": MAX_SERVO_WIRE - float(r["servo_wire"]),
        "servo inside elevon (in)": (
            float(g["servo_y"]) - 0.5 * SERVO_WIDTH
            - float(g["elevon_inboard_y"])),
        "servo inside elevon (out)": (
            float(g["elevon_outboard_y"])
            - float(g["servo_y"]) - 0.5 * SERVO_WIDTH),
        "elevon tip anchor": 0.5 * float(g["span"]) - float(g["elevon_outboard_y"]),
        **({f"VTX {k}": float(v) for k, v in r["vtx_slack"].items()} if VTX_MASS else {}),
    }
    binding = min(terms, key=terms.get)
    for name, value in terms.items():
        mark = "  <-- binding" if name == binding else ""
        print(f"    {name:<26}{value * 1e3:+7.1f} mm{mark}")
    fx0, fx1 = (float(v) * 1e3 for v in r["bay"]["fc_x"])
    bx0, bx1 = (float(v) * 1e3 for v in r["bay"]["battery_x"])
    print(f"    battery {bx0:.0f}..{bx1:.0f} mm aft of the root LE, FC {fx0:.0f}..{fx1:.0f} mm"
          + ("" if not VTX_MASS else ", VTX {:.0f}..{:.0f} mm".format(
              *(float(v) * 1e3 for v in _vtx_x(planform_of(g), g["vtx_station"])))))
    print(f"    servo at {float(g['servo_chord_frac']) * 100:.0f}% chord,"
          f" {float(g['servo_span_frac']) * 100:.0f}% semi-span"
          f" ({sc * 1e3:.0f} mm local chord),"
          f" pushrod {float(r['pushrod_length']) * 1e3:.1f} mm")

    print("\n=== Sections ===")
    pf = planform_of(g)
    print(f"  {'':8}{'y mm':>8}{'chord':>8}{'t/c %':>8}{'LE x':>8}{'LE z':>8}"
          f"{'inc':>7}{'A1':>8}{'A2':>8}")
    semi = 0.5 * float(g["span"])
    for name, k in (("root", 0), ("break", 2), ("tip", 3)):
        print(f"  {name:<8}{float(pf.f[k]) * semi * 1e3:8.1f}"
              f"{float(pf.chord[k]) * 1e3:8.1f}"
              f"{float(pf.thick[k] / pf.chord[k]) * 100:8.1f}"
              f"{float(pf.le[k]) * 1e3:8.1f}{float(pf.z[k]) * 1e3:8.1f}"
              f"{float(pf.inc[k]):7.2f}{float(pf.a1[k]):8.3f}{float(pf.a2[k]):8.3f}")
    d_in, d_out = (float(v) for v in pf_panel_dihedrals(pf))
    print(f"  dihedral        {d_in:+8.1f} deg inner, {d_out:+.1f} deg outer"
          f"   (CG {float(r['cg_height']) * 1e3:+.1f} mm above the root plane)")

    print("\n=== Sweep ===")
    c4 = float(r["c4_sweep_deg"])
    print(f"  leading edge    {float(r['le_sweep_deg']):+8.1f} deg inner,"
          f" {float(g['le_sweep_outer_deg']):+.1f} deg outer")
    print(f"  quarter chord   {c4:+8.1f} deg"
          f"   {'aft' if c4 > 0 else 'FORWARD -- destabilising for a tailless wing'}")
    print(f"  trailing edge   {float(r['te_sweep_deg']):+8.1f} deg")
    print("  (no stability model: sweep is reported, not chosen)")

    print("\n=== Elevon and motors ===")
    print(f"  hinge at        {float(g['x_hinge']) * 100:8.0f} % chord inboard,"
          f" {float(g['x_hinge_out']) * 100:.0f} % outboard"
          f"   ({(1 - float(g['x_hinge'])) * 100:.0f}-{(1 - float(g['x_hinge_out'])) * 100:.0f}%"
          f" chord elevon)")
    print(f"  effectiveness   {float(r['flap_effectiveness']):8.3f}"
          f"   deg alpha per deg elevon")
    print(f"  elevon span     {float(g['elevon_inboard_y']) * 1e3:.0f}"
          f" to {float(g['elevon_outboard_y']) * 1e3:.0f} mm from centreline")
    print(f"  motor at        {float(g['motor_y']) * 1e3:8.1f} mm"
          f"   ({float(g['motor_y']) / (0.5 * float(g['span'])) * 100:.0f}%"
          f" semi-span)")
    print(f"  wash fraction   {float(r['wash_fraction']):8.2f}"
          f"   of elevon span in the slipstream")
    print(f"  yaw moment      {float(r['yaw_moment']) * 1e3:8.2f} mN.m"
          f"   at 50% differential thrust")

    delta = float(r["deflection_deg"])
    d_req, d_max = float(r["delta_req"]), float(r["delta_max"])
    d_geom, d_force = float(r["delta_geom"]), float(r["delta_force"])

    print("\n=== Linkage and deflection ===")
    print(f"  pushrod run     {float(r['pushrod_length']) * 1e3:8.1f} mm"
          f"   (the linkage model's servo_x, derived from the wing)")
    print(f"  horn radius     {float(g['flap_y_mm']):8.2f} mm"
          f"   offset {float(g['flap_x_mm']):+.2f} mm")
    print(f"  servo body      {float(g['servo_height']):8.2f} mm"
          f"   off the hinge axis, stroke {float(g['servo_travel_mm']):.1f} mm")
    print(f"  rod pickup      {float(g['servo_rod_y']):8.2f} mm"
          f"   ({float(g['servo_rod_dy']):+.2f} mm from the body)")
    print(f"  rod length      {float(r['linkage_rod_length']) * 1e3:8.1f} mm")
    print(f"  advantage       {float(r['linkage_advantage']) * 1e3:8.2f} mm"
          f"   worst case over the stroke")
    print(f"  validity        violation {float(r['linkage_violation']):.3g},"
          f" valid {float(r['linkage_valid_fraction']):.3f},"
          f" deadness {float(r['linkage_deadness']):.3g}")

    binds = "geometry" if d_geom <= d_force else "servo force"
    print(f"\n  throw          +/-{d_geom:6.1f} deg   geometric")
    print(f"  stall at        {d_force:8.1f} deg   where the servo gives out")
    print(f"  delta_max       {d_max:8.1f} deg   <-- {binds} binds")

    dp, dr = float(r["delta_req_pitch"]), float(r["delta_req_roll"])
    print("\n  required deflection")
    print(f"    pitch hover   {dp:8.2f} deg"
          f"{'   <-- binding' if dp >= dr else ''}")
    print(f"    roll hover    {dr:8.2f} deg"
          f"{'   <-- binding' if dr > dp else ''}")
    print(f"  delta_req       {d_req:8.2f} deg")
    print(f"  margin          {d_max / max(d_req, 1e-9):8.1f}x"
          f"   {'OK' if d_max >= d_req else 'CANNOT REACH'}")
    print(f"  headroom        {FLAP_STALL_DEG - d_req:8.2f} deg"
          f"   before the flap starts to stall at {FLAP_STALL_DEG:.0f} deg")

    print(f"\n=== Control authority at {delta:.2f} deg deflection (derived) ===")
    print(f"  {'condition':<14}{'q [Pa]':>9}{'pitch':>10}{'roll':>10}"
          f"{'hinge':>10}   (mN.m)")
    for name, a in r["authority"].items():
        print(f"  {name:<14}{float(a['q']):9.1f}{float(a['pitch']) * 1e3:10.3f}"
              f"{float(a['roll']) * 1e3:10.3f}{float(a['hinge']) * 1e3:10.3f}")

    h_max = max(float(a["hinge"]) for a in r["authority"].values())
    print(f"\n  peak hinge moment {h_max * 1e3:.3f} mN.m"
          f" = {h_max * 1e4 / G:.2f} g.cm"
          f"  ({3 * h_max * 1e4 / G:.2f} g.cm with 3x margin)")

    f_peak = float(r["peak_servo_force"])
    f_limit = float(r["servo_force_limit"])
    print(f"  through a {float(r['linkage_advantage']) * 1e3:.2f} mm advantage"
          f" that is {f_peak:.3f} N at the servo,")
    print(f"  against {f_limit:.2f} N available"
          f" ({SERVO_MAX_FORCE:.1f} N stall / {SERVO_FORCE_MARGIN:.1f} margin)"
          f"   {'OK' if f_peak <= f_limit else 'SERVO STALLS'}"
          f"   [{f_limit / max(f_peak, 1e-9):.0f}x margin]")

    print("\n=== Deflection roll-off ===")
    for d in (5, 10, 15, 20, 25, 30):
        eff = float(flap_deflection_efficiency(float(d)))
        print(f"  {d:2d} deg   efficiency {eff:.3f}"
              f"   worth {d * eff:5.1f} deg of ideal deflection")

    return r


if __name__ == "__main__":
    report()
