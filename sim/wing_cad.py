"""The airframe as real CAD, generated from a wing config (sim/as_built.json
or a sim/wings/*.json variant): solids you can print or import into Onshape,
with the hardware it carries placed in it and checked for fit.

    uv run --with build123d python -m sim.wing_cad sim/as_built.json [out_dir]

(default out_dir: sim/cad_out/<config name>/, not committed)

Writes, CAD frame (mm, x forward, y left, z up, origin at the root leading
edge -- the frame the Onshape model uses):

  airframe.step  every printed part, placed
  fuselage.stl, wing_left.stl, wing_right.stl, elevon_left.stl, elevon_right.stl
                 the printed airframe in the as-built pieces: a centre piece
                 out to the motor nacelles, and a wing panel either side
                 joined to it by two tongues
  motor_mount_left/right.stl, fc_plate.stl, battery_clip.stl
                 the as-built printed hardware (sim.components), moved to
                 this design's stations
  reference/     what goes in it, where the layout puts it: battery, fc,
                 servo_*, and the motors (built from their drawing) with
                 their prop disks; reference.step has the lot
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
                   65.5 mm), each wing panel's two 13.4 x 6.5 x 4.3 mm
                   tongues into slots in the centre piece, at 20% and 80% of
                   the joint's chord, at mid depth
  hinge            the elevon split off along the physics' hinge line: its
                   nose an arc about the hinge axis covering the whole depth
                   (5.25 mm as built), in a socket 0.43 mm clear; it turns on
                   two conical pivots on the axis -- the inboard one on the
                   body into the elevon, the outboard one on the elevon into
                   the wing panel
  horn             a 2 mm tab under the elevon where the pushrod meets it,
                   its hole along the hinge at the linkage's horn point
  battery bay      a slot from the belly for the cell, open underneath, with
                   slots in its sides for the clip strap's flanges, and a
                   pocket above the cell's lead end with a channel along its
                   side to the FC pocket
  FC pocket        the board's 45-degree square, open to the belly and closed
                   above, with the recess for the lid it hangs from in its
                   ceiling; on the cell it opens into the battery bay
  motor nacelles   11 mm, from the mount's flange to the leading edge, then
                   faired into the wing over 30 mm; the keyed socket for the
                   mount's spigot, pockets for the motor screws' heads behind
                   the flange, and the three radial screw holes into the
                   spigot, counterbored so their heads sit flush
  servo pockets    from the belly, turned with the stroke square to the
                   hinge: body, gearbox end, flange slot, and room beyond the
                   output face for the slider's arm and the rod's Z-bend
                   across its travel; the rod leaves through the open belly
                   and runs in the open to the horn
  wire channels    a slot in the belly from the FC pocket straight toward each
                   motor's base, out through the leading edge (the leads run
                   in the open from there, not through the nacelle), and a
                   slot in the belly from the FC pocket to each servo
Not reproduced: chamfers and fillets.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- feature dimensions, mm (as-built Onshape parts, sim/assets/components) ------
KNUCKLE_R = 5.25          # elevon nose radius as built; generated wings size theirs
HINGE_GAP = 0.43          # socket clearance (STL)
SPAN_GAP = 0.4            # elevon end gaps
PIVOT = (2.5, 0.5, 2.2)   # hinge cone: base radius, tip radius, length past the gap
PIVOT_CLEAR = 0.15
TE_THICKNESS = 0.15       # printable trailing edge
CLEAR = 0.3               # pocket clearance round each component
BOOM_D = 11.0             # airfoil_model.BOOM_DIAMETER
SPIGOT_CLEAR = 0.15       # round the motor mount's keyed spigot
SCREW_HEAD = (1.45, 1.2)  # motor screw head pockets behind the flange: radius, depth
RADIAL_HOLE = (0.9, 2.9, (0.0, 120.0, 240.0))   # radius, behind the flange,
                          # angles from inboard toward up (right motor)
RADIAL_CBORE = (1.3, 1.0) # counterbore for the radial screws' heads: radius, depth
FAIRING = 30.0            # nacelle fairing: how far aft of the leading edge it
                          # tapers into the wing
MOTOR_SLOT = (5.0, 5.0)   # motor lead slot in the belly: width, depth (as built ~6 x 5)
SERVO_SLOT = (3.0, 4.0)   # servo lead slot in the belly: width, depth
LEAD_CHANNEL_W = 4.0      # battery lead channel along the bay's side
GROOVE_SEG = 8.0          # channel segment length: the floor follows the belly
FLANGE_SLOT = 1.0         # servo flange slot, for the 0.5 mm flange
HORN = {"plate": 2.0, "tip_r": 2.3, "hole_r": 0.7,
        "fwd": 3.3, "aft": 4.1, "embed": 1.5}   # the tab, about its hole
# Room beyond the servo's output face for the arm on its slider and the rod's
# Z-bend, in the servo's frame (mm): across the slider's whole travel and
# toward the elevon, where the rod leaves through the open belly.  As built
# it was 28 x 7 mm, more than needed.
SERVO_OUTPUT_SPACE = ((-12.0, 12.0), (0.0, 5.0))
TONGUE = (13.4, 6.5, 4.3) # wing panel tongues: along x, into the centre piece, tall
TONGUE_AT = (0.2, 0.8)    # along the joint's chord, leading edge to hinge socket
TONGUE_CLEAR = 0.15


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


def _section_wire(d, ay):
    bd = _bd()
    up, lo = _section_points(d, ay)
    pts = [tuple(p) for p in np.vstack([up, lo])]
    spline = bd.Spline(*pts)
    return bd.Wire([spline, bd.Line(pts[-1], pts[0])])


def wing_solid(d):
    """Both halves, lofted through stations (root section, root-section edge,
    then along the taper -- each panel on its own when there is a break, so
    the loft keeps the kink), and mirrored."""
    bd = _bd()
    semi, rhw = 0.5 * d["span"], d["rootHalfWidth"]
    wire = lambda ays: [_section_wire(d, ay) for ay in ays]
    right = bd.Solid.make_loft(wire([0.0, rhw]), ruled=True)
    if "break" in d:
        yb = rhw + d["break"]["t"] * (semi - rhw)
        right = (right + bd.Solid.make_loft(wire(np.linspace(rhw, yb, 4)))
                 + bd.Solid.make_loft(wire(np.linspace(yb, semi, 5))))
    else:
        ays = [rhw] + list(rhw + (semi - rhw) * np.linspace(0.12, 1.0, 7))
        right = right + bd.Solid.make_loft(wire(ays))
    return right + right.mirror(bd.Plane.XZ)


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


def knuckle_radius(d):
    """The elevon nose's radius about the hinge axis: enough to reach both
    surfaces everywhere along the elevon, so the rounded nose covers its
    whole depth (as built: 5.25 mm on a ~10 mm section)."""
    p, a, _, s0, s1 = hinge_frame(d, 1)
    pts = p + np.outer(np.linspace(s0, s1, 25), a)
    lo, up = surface_z(d, pts[:, 0], pts[:, 1])
    return float(max(np.max(up - pts[:, 2]), np.max(pts[:, 2] - lo))) + 0.25


def elevon_tools(d, side, R=None):
    """(elevon region, socket region) for the right (side=+1 -> y<0 in CAD)
    or left elevon: aft of the hinge plane or within the knuckle, between the
    elevon's span ends."""
    bd = _bd()
    R = knuckle_radius(d) if R is None else R
    p, a, aft, e0, e1 = hinge_frame(d, side)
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

    return region(R, 0.0), region(R + HINGE_GAP, SPAN_GAP)


def _cone(bd, base, axis, r0, r1, h):
    cone = bd.Cone(r0, r1, h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    return bd.Location(bd.Plane(origin=tuple(base), z_dir=tuple(axis))) * cone


def pivots(d, side):
    """The hinge's two conical pivots on the axis, as built: (on the body,
    recess in the elevon) at the inboard end, (on the elevon, recess in the
    wing panel) at the outboard end.  Each reaches across the end gap and
    PIVOT[2] into the other part."""
    bd = _bd()
    p, a, _, e0, e1 = hinge_frame(d, side)
    r0, r1, h = PIVOT
    c = PIVOT_CLEAR
    base_in = p + a * (e0 - SPAN_GAP)                   # the body's end face
    base_out = p + a * e1                               # the elevon's end face
    return {
        "body_add": _cone(bd, base_in, a, r0, r1, SPAN_GAP + h),
        "elevon_cut": _cone(bd, base_in, a, r0 + c, r1 + c, SPAN_GAP + h + c),
        "elevon_add": _cone(bd, base_out, a, r0, r1, SPAN_GAP + h),
        "body_cut": _cone(bd, base_out, a, r0 + c, r1 + c, SPAN_GAP + h + c),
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
    lo, _ = surface_z(d, [(o + aft * hole_aft)[0]], [(o + aft * hole_aft)[1]])
    v_lo = float(lo[0]) - o[2]                          # lower surface, from the axis
    top = v_lo + HORN["embed"]
    t = np.linspace(0, 2 * np.pi, 33)[:-1]
    prof = [(hole_aft - HORN["fwd"], top), (hole_aft + HORN["aft"], top)]
    prof += [(hole_aft + HORN["tip_r"] * np.cos(q), -hole_down + HORN["tip_r"] * np.sin(q)) for q in t]
    prof = _hull(prof)
    # the profile lives in the plane square to the hinge: (aft, up) there
    half = 0.5 * HORN["plate"]
    plane = bd.Plane(origin=tuple(o - a * half), x_dir=tuple(aft), z_dir=tuple(a))
    ydir = np.cross(a, aft)                             # the plane's own y
    sy = 1.0 if ydir[2] > 0 else -1.0
    loc = lambda pts: [(u, sy * v) for u, v in pts]
    solid = _prism(bd, plane, loc(prof), 2 * half)
    hole = o + aft * hole_aft - np.array([0.0, 0.0, hole_down])
    solid = solid - _between(bd, hole - a * (half + 1), hole + a * (half + 1), HORN["hole_r"])
    return solid, hole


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
    return L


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
    # the clip moves with the cell, its strap just under the cell's bottom
    prof = comp.profiles()
    strap_top = max(z for y, z in prof["clip"]["yz"] if abs(y) < 10.0)   # its flat, under the cell
    T["battery_clip"] = moved("battery_clip", dbx, 0.0, b["zFloor"] - CLEAR - strap_top)
    dfc = (fc["x"] - ab["fc"]["x"], 0.0, fc["zFloor"] - ab["fc"]["zFloor"])
    T["fc"] = moved("fc", *dfc)
    T["fc_plate"] = moved("fc_plate", *dfc)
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
    # each lies along its own section's chord line
    pv = _pivots(L)
    T["servo_level"] = T["servo"].copy()
    for k, item in (("battery", "battery"), ("battery_clip", "battery"),
                    ("fc", "fc"), ("fc_plate", "fc"), ("servo", "servo")):
        T[k] = _pitch(pv[item], L[item]["pitchDeg"]) @ T[k]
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


def _segments(p0, p1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / GROOVE_SEG)))
    return [(p0 + (p1 - p0) * i / n, p0 + (p1 - p0) * (i + 1) / n) for i in range(n)]


def _slot(bd, d, p0, p1, zb, width, depth):
    """A channel in the belly from (x, y) p0 to p1, ``width`` wide, in
    segments whose roof stands ``depth`` above the lower surface under it."""
    ang = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))
    out = []
    for a, b in _segments(p0, p1):
        mid = 0.5 * (a + b)
        lo, _ = surface_z(d, [a[0], b[0], mid[0]], [a[1], b[1], mid[1]])
        top = float(lo.max()) + depth
        seg = bd.Box(float(np.linalg.norm(b - a)) + width, width, top - zb,
                     align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        out.append(bd.Pos(mid[0], mid[1], zb) * bd.Rot(0, 0, ang) * seg)
    return out


def _nacelle(bd, d, x_front, x_le, y, z):
    """A motor nacelle: BOOM_D from its front (the mount flange's seat) to the
    leading edge, then tapering into the wing over FAIRING, its radius
    falling smoothly to nothing as its axis bends to the wing's mid depth --
    instead of a cylinder stopping dead in the wing's surface."""
    r = 0.5 * BOOM_D
    ts = np.linspace(0.0, 1.0, 6)
    xs = x_le - FAIRING * ts
    lo, up = surface_z(d, xs, np.full_like(xs, y))
    mid = 0.5 * (lo + up)
    wires = []
    for t, x, zm in zip(ts, xs, mid):
        rr = max(r * (1.0 - t ** 2) ** 1.5, 0.4)
        zc = z + (zm - z) * t ** 2
        wires.append(bd.Wire(bd.Edge.make_circle(rr, bd.Plane(origin=(x, y, zc), z_dir=(-1, 0, 0)))))
    fairing = bd.Solid.make_loft(wires)
    if x_front > x_le:
        fairing = fairing + _between(bd, (x_front, y, z), (x_le - 0.01, y, z), r)
    return fairing


def _leading_edge_crossing(d, p0, p1):
    """Where the straight run from p0 (inside the wing) toward p1 leaves it
    through the leading edge, (x, y) mm."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    for t in np.linspace(0.0, 1.0, 400):
        q = p0 + (p1 - p0) * t
        if q[0] > -surface_le(d, abs(q[1])):
            return q
    return p1


def linkage(d, L, T, side):
    """The servo end and horn end of one side's pushrod: the slider, the
    station along the hinge where its stroke line meets the hinge line (the
    horn's), and the stroke direction."""
    from sim import components as comp
    sgn = 1.0 if side > 0 else -1.0
    mirror = np.diag([1.0, sgn, 1.0, 1.0])
    Ts = mirror @ T["servo"]
    start = _servo_point(Ts, (0.5 * sum(comp.SERVO_BOXES["slider"][0]), 1.5, 0.0))
    stroke = _servo_point(Ts, (1.0, 0.0, 0.0)) - _servo_point(Ts, (0.0, 0.0, 0.0))
    stroke[2] = 0.0
    stroke /= np.linalg.norm(stroke)
    p, a, *_ = hinge_frame(d, side)
    A = np.array([[stroke[0], -a[0]], [stroke[1], -a[1]]])
    _, s_h = np.linalg.solve(A, (p - start)[:2])
    return start, float(s_h), stroke


def body_cuts_and_adds(d, L, T):
    """(cuts, adds) for the airframe before it is split, CAD mm."""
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
    bw = 0.5 * am.BATTERY_WIDTH * 1e3 + CLEAR
    top_b = b["zFloor"] + am.BATTERY_THICKNESS * 1e3 + CLEAR
    bay = bd.Pos(0.5 * (b["xFwd"] + b["xAft"]), 0.0, deep) * bd.Box(
        b["xFwd"] - b["xAft"] + 2 * CLEAR, 2 * bw, top_b - deep,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    # the lead leaves the end nearer the board, up into a pocket over the
    # cell, and along the bay's side to the board's pocket (as built: aft)
    lead_h = am.BATTERY_LEAD_HEIGHT * 1e3
    lead_l = am.BATTERY_LEAD_LENGTH * 1e3
    fwd = fc["x"] > b["xFwd"]
    x_end = b["xFwd"] if fwd else b["xAft"]
    x_in = x_end - lead_l if fwd else x_end + lead_l
    bay = bay + bd.Pos(0.5 * (x_end + x_in), 0.0, top_b) * bd.Box(
        lead_l + CLEAR, 2 * bw, lead_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    x0, x1 = sorted((x_in, fc["x"]))
    bay = bay + bd.Pos(0.5 * (x0 + x1), bw - 0.5 * LEAD_CHANNEL_W, top_b) * bd.Box(
        x1 - x0, LEAD_CHANNEL_W, lead_h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    cuts.append(_pitched(bd, bay, pv["battery"], b["pitchDeg"]))
    # slots for the clip strap's flanges: its own outline, moved with it
    tc = np.linalg.inv(_pitch(pv["battery"], b["pitchDeg"])) @ T["battery_clip"]
    yz = [(y + tc[1, 3], z + tc[2, 3]) for y, z in prof["clip"]["yz"]]
    cx0, cx1 = (x + tc[0, 3] for x in prof["clip"]["x"])
    cuts.append(_pitched(bd, _prism(bd, bd.Plane.YZ.offset(cx0 - 0.2), yz, cx1 - cx0 + 0.4, grow=0.2),
                         pv["battery"], b["pitchDeg"]))

    # FC pocket: the board's square at 45 degrees, open to the belly (the board
    # goes in from below) up to the lid it hangs from, the lid's recess over
    # it, and above that only the window the board's tallest parts stand
    # through -- closed under the top skin everywhere
    half = 0.5 * am.FC_ARM_SPAN * 1e3 + CLEAR
    tp = np.linalg.inv(_pitch(pv["fc"], fc["pitchDeg"])) @ T["fc_plate"]
    lid_top = prof["lid"]["top_z"] + tp[2, 3]
    lid_bottom = lid_top - prof["lid"]["thickness"]
    side = half * np.sqrt(2.0)
    pocket = (bd.Pos(fc["x"], 0.0, deep) * bd.Rot(0, 0, 45) *
              bd.Box(side, side, lid_bottom - deep + 0.01,
                     align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)))
    lid = [(x + tp[0, 3], y + tp[1, 3]) for x, y in prof["lid"]["xy"]]
    pocket = pocket + _prism(bd, bd.Plane.XY.offset(lid_bottom - 0.1), lid,
                             lid_top + CLEAR - lid_bottom + 0.1, grow=0.2)
    tall_top = fc["zFloor"] + am.FC_HEIGHT * 1e3 + CLEAR
    pocket = pocket + bd.Pos(fc["x"] - am.FC_TALL_AFT * 1e3, 0.0, lid_bottom) * bd.Box(
        am.FC_TALL_LENGTH * 1e3 + 2 * CLEAR, am.FC_TALL_WIDTH * 1e3 + 2 * CLEAR,
        tall_top - lid_bottom, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    cuts.append(_pitched(bd, pocket, pv["fc"], fc["pitchDeg"]))

    sp = prof["spigot"]
    for sgn in (1.0, -1.0):                        # 1 = right (y < 0), -1 = left
        side_ = 1 if sgn > 0 else -1
        flip = np.array([1.0, sgn, 1.0])
        # motor nacelle, the mount's keyed spigot socket, the screw heads'
        # pockets behind the flange and the radial screws into the spigot
        y = sgn * m["y"]
        face = m["mountX"]
        boom_front = face - sp["flange"]
        le = -surface_le(d, abs(m["y"]))
        adds.append(_nacelle(bd, d, boom_front, le, y, m["z"]))
        sh = sp["shaft"]
        # the key as built is the right motor's; the left one is its mirror
        yz = [(y + sgn * (yy - sh[0]), m["z"] + (zz - sh[1])) for yy, zz in sp["yz"]]
        depth = sp["depth"] + 0.3
        cuts.append(_prism(bd, bd.Plane.YZ.offset(boom_front - depth), yz, depth + 0.01,
                           grow=SPIGOT_CLEAR))
        for dy, dz in sp["screws"]:
            c = (boom_front + 0.01, y + sgn * dy, m["z"] + dz)
            cuts.append(_between(bd, c, (c[0] - SCREW_HEAD[1], c[1], c[2]), SCREW_HEAD[0]))
        r_h, back, angles = RADIAL_HOLE
        for ang in angles:
            # inboard is +y on the right, -y on the left
            u = np.array([0.0, -sgn * np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            c = np.array([boom_front - back, y, m["z"]])
            cuts.append(_between(bd, c + u * 1.0, c + u * (0.5 * BOOM_D + 1.0), r_h))
            # the head's counterbore, so it sits flush
            rc, dc = RADIAL_CBORE
            cuts.append(_between(bd, c + u * (0.5 * BOOM_D - dc), c + u * (0.5 * BOOM_D + 2.0), rc))

        # servo pocket: body, gearbox end, flange slot and the slider's travel
        mirror = np.diag([1.0, sgn, 1.0, 1.0])
        Ts, Tl = mirror @ T["servo"], mirror @ T["servo_level"]
        pivot = np.array(pv["servo"]) * flip
        top_s = s["zFloor"] + 2 * comp.SERVO_HALF_DEPTH + CLEAR
        for name, ((lx0, lx1), (ly0, ly1)) in {**comp.SERVO_BOXES,
                                                "output": SERVO_OUTPUT_SPACE}.items():
            if name == "flange":
                ly0, ly1 = 0.5 * (ly0 + ly1) - 0.5 * FLANGE_SLOT, 0.5 * (ly0 + ly1) + 0.5 * FLANGE_SLOT
            if name == "slider":
                lx0, lx1 = lx0 - 0.5 * comp.SERVO_STROKE, lx1 + 0.5 * comp.SERVO_STROKE
            corners = np.array([[lx0 - CLEAR, ly0 - CLEAR, 0.0], [lx1 + CLEAR, ly0 - CLEAR, 0.0],
                                [lx1 + CLEAR, ly1 + CLEAR, 0.0], [lx0 - CLEAR, ly1 + CLEAR, 0.0]])
            w = np.array([_servo_point(Tl, c) for c in corners])
            cuts.append(_pitched(bd, _prism(bd, bd.Plane.XY.offset(deep), w[:, :2],
                                            top_s - deep), pivot, s["pitchDeg"]))
        # (the pushrod leaves through the pocket's open belly and runs in
        # the open to the horn, as built: no channel)

        # lead channels from the FC pocket: a slot in the belly straight
        # toward the motor's base, out through the leading edge, and a tunnel
        # at mid depth to the servo's gearbox end
        base = (face, y)
        out = _leading_edge_crossing(d, (fc["x"], 0.0), base)
        out = out + (out - np.array([fc["x"], 0.0])) / np.linalg.norm(out - [fc["x"], 0.0]) * 3.0
        cuts += _slot(bd, d, np.array([fc["x"], 0.0]), out, deep, *MOTOR_SLOT)
        exit_ = _servo_point(Ts, (*comp.SERVO_WIRE_EXIT, 0.0))
        cuts += _slot(bd, d, np.array([fc["x"], 0.0]), exit_[:2], deep, *SERVO_SLOT)
    return cuts, adds


def surface_le(d, ay_mm):
    """Leading edge at |y| = ay_mm, mm aft of the root's."""
    from sim import wing_mesh
    *_, le, _ = wing_mesh.section_geom(d, ay_mm / 1e3)
    return le * 1e3


def joint_y(L):
    """|y| of the joint between the centre piece and the wing panels, mm: the
    outboard side of the motor nacelle, as built (60 + 5.5)."""
    return abs(L["motor"]["y"]) + 0.5 * BOOM_D


def _tongues(bd, d, L, side, R):
    """One wing panel's two tongues (and the slots they need, with
    clearance), at TONGUE_AT of the joint's chord from the leading edge to
    the front of the hinge socket, centred at mid depth."""
    yj = joint_y(L)
    sgn = 1.0 if side > 0 else -1.0
    y = -sgn * yj
    x_le = -surface_le(d, yj)
    p, a, aft, *_ = hinge_frame(d, side)
    s = (y - p[1]) / a[1]
    x_socket = (p + a * s)[0] + (R + HINGE_GAP)       # the socket's forward reach
    ln, dp, ht = TONGUE
    tongues, slots = [], []
    for f in TONGUE_AT:
        xc = x_le + f * (x_socket - x_le)
        lo, up = surface_z(d, [xc - 0.5 * ln, xc, xc + 0.5 * ln], [y] * 3)
        zc = float(np.mean(0.5 * (lo + up)))
        h = min(ht, float(np.min(up - lo)) - 2.0)
        if h < 1.0:
            continue
        # from 0.5 mm inside the panel to dp inboard of the joint
        yc = y + sgn * 0.5 * (dp - 0.5)
        box = lambda c: bd.Pos(xc, yc, zc) * bd.Box(ln + 2 * c, dp + 0.5 + 2 * c, h + 2 * c)
        tongues.append(box(0.0))
        slots.append(box(TONGUE_CLEAR))
    return tongues, slots


def build(d, L=None, R=None):
    """{part name: solid}, CAD frame, mm: the centre piece, the two wing
    panels and the two elevons."""
    bd = _bd()
    L = layout(d) if L is None else L
    T = placements(d, L)
    R = knuckle_radius(d) if R is None else R
    wing = wing_solid(d)
    cuts, adds = body_cuts_and_adds(d, L, T)
    body = wing
    for a in adds:
        body = body + a
    parts = {}
    for name, side in (("elevon_right", 1), ("elevon_left", -1)):
        el, socket = elevon_tools(d, side, R)
        pv = pivots(d, side)
        start, s_h, _ = linkage(d, L, T, side)
        hrn, _ = horn(d, side, s_h, L["horn"]["x"], L["horn"]["y"])
        parts[name] = (wing & el) + pv["elevon_add"] + hrn - pv["elevon_cut"]
        body = body - socket + pv["body_add"] - pv["body_cut"]
    for c in cuts:
        body = body - c
    # the pieces: the centre out to the nacelles, a panel either side
    yj = joint_y(L)
    big = 1000.0
    parts["fuselage"] = body & bd.Box(big, 2 * yj, big)
    for name, side in (("wing_right", 1), ("wing_left", -1)):
        sgn = 1.0 if side > 0 else -1.0
        panel = body & (bd.Pos(0, -sgn * (yj + 0.5 * big), 0) * bd.Box(big, big, big))
        tongues, slots = _tongues(bd, d, L, side, R)
        for t_, s_ in zip(tongues, slots):
            panel = panel + t_
            parts["fuselage"] = parts["fuselage"] - s_
        parts[name] = panel
    return parts


def motor_solid(side=1):
    """The motor from its drawing, mount face at the origin, shaft along +x
    (mm), and its prop disk: {"motor": solid, "bell": the spinning bell,
    "prop": the disk swept by the blades, at its mid-plane}.  The right
    motor's; side=-1 for the left, its mirror."""
    import airfoil.airfoil_model as am
    from sim import components as comp
    bd = _bd()
    sp = comp.profiles()["spigot"]
    ax = bd.Plane.YZ                                   # normal +x
    cyl = lambda r, x0, x1: bd.Pos(x0, 0, 0) * bd.Rot(0, 90, 0) * bd.Cylinder(
        r, x1 - x0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    bell_r = 0.5 * am.MOTOR_BELL_DIAMETER * 1e3
    length = am.MOTOR_LENGTH * 1e3
    rear = am.MOTOR_BELL_REAR * 1e3
    proud = am.MOTOR_SHAFT_PROUD * 1e3
    # base: a 1 mm triangle with a lobe round each screw, and the lead pads' tab
    base = cyl(3.6, 0.0, 1.0)
    for dy, dz in sp["screws"]:
        y = -dy if side < 0 else dy
        base = base + bd.Pos(0, y, dz) * cyl(1.5, 0.0, 1.0) - bd.Pos(0, y, dz) * cyl(0.7, -0.1, 1.1)
    base = base + bd.Pos(0.5, 0.0, -4.5) * bd.Box(1.0, 4.5, 3.6)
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
    for name in ("battery", "battery_clip", "fc", "fc_plate"):
        out[name] = comp.transform(comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), T[name])
    for name in ("motor_mount", "servo"):
        right = comp.transform(comp.read_stl(os.path.join(comp.DIR, f"{name}.stl")), T[name])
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
    # the board's lid, the whole diamond of it, and the window over its
    # tallest parts
    rd = 0.5 * am.FC_ARM_SPAN * 1e3
    xy = np.array([(fc["x"] + u, v) for u in np.linspace(-rd, rd, 9) for v in np.linspace(-rd, rd, 9)
                   if abs(u) + abs(v) <= rd + 1e-9])
    room("fc", xy, fc["zFloor"], fc["zFloor"] + am.FC_LID_TOP * 1e3)
    xt, lt, wt = fc["x"] - am.FC_TALL_AFT * 1e3, 0.5 * am.FC_TALL_LENGTH * 1e3, 0.5 * am.FC_TALL_WIDTH * 1e3
    xy = np.array([(xt + u, v) for u in np.linspace(-lt, lt, 5) for v in (-wt, 0.0, wt)])
    room("fc", xy, fc["zFloor"], fc["zFloor"] + am.FC_HEIGHT * 1e3)
    (bx0, bx1), (by0, by1) = comp.SERVO_BOXES["body"]
    xy = np.array([_servo_point(T["servo_level"], (bx0 + u * (bx1 - bx0), by0 + v * (by1 - by0), 0.0))[:2]
                   for u in g for v in g])
    room("servo", xy, s["zFloor"], s["zFloor"] + 2 * comp.SERVO_HALF_DEPTH)
    rep["fc"]["stacked"] = bool(fc.get("stacked", 1.0) >= 0.5)
    rep["layout"] = L["source"]
    return rep


def export(parts, out_dir, hardware=None, fit=None, L=None):
    bd = _bd()
    from sim import components as comp
    os.makedirs(out_dir, exist_ok=True)
    for name, solid in parts.items():
        bd.export_stl(solid, os.path.join(out_dir, f"{name}.stl"))
    bd.export_step(bd.Compound(children=list(parts.values())),
                   os.path.join(out_dir, "airframe.step"))
    ref = os.path.join(out_dir, "reference")
    if hardware:
        os.makedirs(ref, exist_ok=True)
        printed = {"battery_clip", "fc_plate", "motor_mount_left", "motor_mount_right"}
        for name, tris in hardware.items():
            sub = "" if name in printed else "reference"
            comp.write_stl(os.path.join(out_dir, sub, f"{name}.stl"), tris)
    if L is not None:
        os.makedirs(ref, exist_ok=True)
        solids = []
        for side, m in motors(L).items():
            bd.export_stl(m["motor"], os.path.join(ref, f"motor_{side}.stl"))
            bd.export_stl(m["prop"], os.path.join(ref, f"prop_disk_{side}.stl"))
            solids += [m["motor"], m["prop"]]
        bd.export_step(bd.Compound(children=solids), os.path.join(ref, "motors.step"))
    if fit is not None:
        with open(os.path.join(out_dir, "fit.json"), "w") as f:
            json.dump(fit, f, indent=1)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "sim", "as_built.json")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        ROOT, "sim", "cad_out", os.path.splitext(os.path.basename(src))[0])
    with open(src) as f:
        d = json.load(f)
    L = layout(d)
    R = knuckle_radius(d)
    parts = build(d, L, R)
    fit = fit_report(d, L)
    fit["knuckle_radius"] = round(R, 2)
    fit["motors"] = motor_clearance(d, L)
    export(parts, out, hardware_meshes(d, L), fit, L)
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
              f"({r['prop_disk_ahead_of_le']:.1f} mm ahead of the leading edge at the motor)")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
