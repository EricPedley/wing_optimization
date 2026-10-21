"""The airframe as real CAD, generated from a wing config (sim/as_built.json
or a sim/wings/*.json variant): solids you can print or import into Onshape.

    uv run --with build123d python -m sim.wing_cad sim/as_built.json [out_dir]

(default out_dir: sim/cad_out/<config name>/, not committed)

writes airframe.step (every part, placed) and one STL per part: body (the
wing with the centre bay, motor booms, servo pockets and wire channels),
elevon_left, elevon_right.  Units mm, CAD frame: x forward, y left, z up,
origin at the root leading edge -- the same frame the Onshape model uses.

Features follow the Onshape "Flying Wing" part studio, feature by feature:
  Loft 1              wing loft through the root/tip sections (here through
                      several stations so twist and the camber blend shapes
                      carry over; the section is the optimizer's own --
                      airfoil_model.thickness_at / camber_line)
  hinge / split       the elevon is split off along the physics' hinge line
                      with the knuckle joint measured from the as-built STL:
                      a 5.25 mm radius nose turning in a 5.68 mm socket
                      (0.43 mm gap), and span gaps at both ends
  FCU cavity          pocket from the belly for the AIO board, a 45-degree
                      square on the FC mount-hole diamond, leaving a top skin,
                      with the 4 mm rib across it (Extrude 4)
  battery cavity      slot from the belly along the centreline
  Extrude 8 / Sketch 1  motor boom, 11 mm diameter, 32 mm aft from the mount
                      face, with the 3-hole mount pattern and shaft clearance
  component layout    servo pockets turned to the hinge line, with their
                      screw holes; wire grooves from the bay to the motors
                      and servos; the pushrod channel from servo to elevon
Positions come from the config (motor station, hinge line, planform) and the
"component layout" sketch where the config has nothing; sizes are the
Onshape feature dimensions.  Chamfers, fillets, the FC plate and battery
clip are not reproduced.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- feature dimensions, mm (Onshape "Flying Wing" part studio) ------------------
KNUCKLE_R = 5.25          # elevon nose radius about the hinge axis (STL)
HINGE_GAP = 0.43          # socket clearance (STL)
SPAN_GAP = 0.4            # elevon end gaps
TE_THICKNESS = 0.15       # printable trailing edge
FC_SQUARE = 38.0          # FCU cavity, a square at 45 deg (STL: x -74.4..-20.8)
FC_CENTRE_X = -47.6
FC_CEILING = 11.5         # cavity roof height, z mm (a 2.2 mm top skin, STL)
FC_HOLE_R = 0.7           # board mount holes
FC_RIB = (-48.0, 4.0)     # rib across the FCU cavity: centre x, width (Extrude 4, 4 mm)
FC_HOLES = ((-25.0, 0.0), (-61.06, 0.0), (-43.03, 18.03), (-43.03, -18.03))
BATT_X = (-71.2, -7.2)    # battery cavity slot (STL)
BATT_HALF_W = 8.6
BATT_CEILING = 5.5        # slot roof height, z mm (STL)
BOOM_D = 11.0             # Sketch 1 / airfoil_model.BOOM_DIAMETER
BOOM_LEN = 32.0           # Extrude 8
MOTOR_BODY = 4.0          # airfoil_model.MOTOR_BODY_LENGTH: prop disk to mount face
MOUNT_HOLE_R = 0.8        # Sketch 1: 1.6 mm holes, 3 of them (Circular pattern 1)
MOUNT_PCD = 6.6
SHAFT_R = 1.75            # 3.5 mm shaft / bearing clearance
MOUNT_HOLE_DEPTH = 3.0
SERVO_POCKET = (17.0, 24.0)   # along / across the hinge line (STL footprint)
SERVO_CENTRE = (-94.0, -63.0)  # right servo pocket centre (STL)
SERVO_CEILING = 6.0       # pocket roof height, z mm (STL)
SERVO_HOLES = ((-78.08, -46.42), (-82.42, -57.61), (-96.77, -52.04), (-92.43, -40.85))
SERVO_HOLE_R = 0.65
GROOVE_W, GROOVE_D = 2.5, 3.0     # wire channels (STL: ~2.5 x 3 mm)
PUSHROD_R = 0.75          # pushrod channel (STL: ~1.5 mm)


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


def _aero_to_cad_mm(v, cgX):
    """as_built.json hinge (aero, m: x fwd from CG, y right, z down) -> CAD mm."""
    return np.array([(v["x"] - cgX), -v["y"], -v["z"]]) * 1e3


def _halfspace_box(bd, origin, along, across, up, size=600.0):
    """A big box on the +across side of the plane through origin spanned by
    along and up (a half-space, clipped to the model's neighbourhood)."""
    loc = bd.Location(bd.Plane(origin=tuple(origin), x_dir=tuple(along), z_dir=tuple(up)))
    # the plane's own y is up x along; put the box on whichever side `across` is
    side = bd.Align.MIN if np.dot(np.cross(up, along), across) > 0 else bd.Align.MAX
    box = bd.Box(size, size, size, align=(bd.Align.CENTER, side, bd.Align.CENTER))
    return loc * box


def elevon_tools(d, side):
    """(elevon region, socket region) for the right (side=+1 -> y<0 in CAD)
    or left elevon: aft of the hinge plane or within the knuckle, between the
    elevon's span ends."""
    bd = _bd()
    h = d["hinge"]
    p = _aero_to_cad_mm(h["pointR"], d["cgX"])
    a = _aero_to_cad_mm(h["axisR"], 0.0) / 1e3          # direction only
    a = a / np.linalg.norm(a)                           # points outboard right (-y)
    if side < 0:                                        # left: mirror in y
        p = p * np.array([1, -1, 1]); a = a * np.array([1, -1, 1])
    up = np.array([0.0, 0.0, 1.0])
    aft = np.cross(up, a)                               # perpendicular, in plan
    if aft[0] > 0: aft = -aft                           # pointing aft (-x)
    e_in, e_out = d["elevonInboardY"] * 1e3, d["elevonOutboardY"] * 1e3

    def region(r, gap):
        # infinite-ish cylinder along the hinge axis, and the aft half-space
        cyl = bd.Cylinder(r, 600.0)
        cyl = bd.Location(bd.Plane(origin=tuple(p), z_dir=tuple(a))) * cyl
        half = _halfspace_box(bd, p, a, aft, up)
        # between the elevon's end planes, square to the hinge line (Onshape
        # "elevon inboard/outboard plane"), through the hinge line where it
        # crosses |y| = elevonInboardY / elevonOutboardY; the axis points
        # outboard, so s grows from the inboard end to the outboard end
        sgn = -1.0 if side > 0 else 1.0
        s_at = lambda e: (sgn * e - p[1]) / a[1]
        s0, s1 = s_at(e_in) - gap, s_at(e_out) + gap
        slab = bd.Box(600.0, 600.0, s1 - s0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        slab = bd.Location(bd.Plane(origin=tuple(p + a * s0), z_dir=tuple(a))) * slab
        return (cyl + half) & slab

    return region(KNUCKLE_R, 0.0), region(KNUCKLE_R + HINGE_GAP, SPAN_GAP)


def _belly_z(d):
    from sim import wing_mesh
    th, cb = wing_mesh._section_fns()
    _, lo = wing_mesh.station(d, 0.0, np.linspace(0, 1, 200), th, cb)
    return float(lo[:, 2].min() * 1e3)


def body_cuts_and_adds(d):
    bd = _bd()
    zb = _belly_z(d) - 1.0                      # just below the belly
    cuts, adds = [], []

    # FCU cavity: a 45-degree square on the mount-hole diamond, from the belly
    fc = bd.Box(FC_SQUARE, FC_SQUARE, FC_CEILING - zb,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    cuts.append(bd.Pos(FC_CENTRE_X, 0.0, zb) * bd.Rot(0, 0, 45) * fc)
    for x, y in FC_HOLES:
        cuts.append(bd.Pos(x, y, zb) * bd.Cylinder(FC_HOLE_R, 60.0))
    # (the rib across the cavity is added back after the cuts, in build())

    # battery slot along the centreline, from the belly
    bl = BATT_X[1] - BATT_X[0]
    cuts.append(bd.Pos(0.5 * sum(BATT_X), 0.0, zb) *
                bd.Box(bl, 2 * BATT_HALF_W, BATT_CEILING - zb,
                       align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)))

    # motor booms: mount face behind the prop disk, boom running aft
    face_x = -(d["motorXAft"] * 1e3) - MOTOR_BODY
    zc = -d["motorZ"] * 1e3
    for sy in (1.0, -1.0):
        y = sy * d["motorY"] * 1e3
        boom = bd.Cylinder(BOOM_D / 2, BOOM_LEN,
                           align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MAX))
        adds.append(bd.Pos(face_x, y, zc) * bd.Rot(0, 90, 0) * boom)
        cuts.append(bd.Pos(face_x, y, zc) * bd.Rot(0, 90, 0) *
                    bd.Cylinder(SHAFT_R, 2 * MOUNT_HOLE_DEPTH))
        for k in range(3):
            ang = 2 * np.pi * k / 3 + np.pi / 2
            hy, hz = 0.5 * MOUNT_PCD * np.cos(ang), 0.5 * MOUNT_PCD * np.sin(ang)
            cuts.append(bd.Pos(face_x, y + hy, zc + hz) * bd.Rot(0, 90, 0) *
                        bd.Cylinder(MOUNT_HOLE_R, 2 * MOUNT_HOLE_DEPTH))

    # servo pockets, long side along the hinge line, from the belly.  The
    # layout sketch places the right servo (y < 0); the left is its mirror.
    a = _aero_to_cad_mm(d["hinge"]["axisR"], 0.0)
    a = a / np.linalg.norm(a)                      # right hinge axis, CAD frame
    ang = float(np.degrees(np.arctan2(a[1], a[0])))
    aft_r = np.cross([0.0, 0.0, 1.0], a)
    if aft_r[0] > 0: aft_r = -aft_r                # in plan, square to the hinge, aft
    hinge_pt = _aero_to_cad_mm(d["hinge"]["pointR"], d["cgX"])
    for m in (1.0, -1.0):                          # 1 = right as sketched, -1 = mirrored
        flip = np.array([1.0, m, 1.0])
        cx, cy = SERVO_CENTRE[0], m * SERVO_CENTRE[1]
        pocket = bd.Box(SERVO_POCKET[0], SERVO_POCKET[1], SERVO_CEILING - zb,
                        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        cuts.append(bd.Pos(cx, cy, zb) * bd.Rot(0, 0, m * ang) * pocket)
        for hx, hy in SERVO_HOLES:
            cuts.append(bd.Pos(hx, m * hy, zb) * bd.Cylinder(SERVO_HOLE_R, 60.0))
        # pushrod: from the pocket's aft side to the elevon socket, square to
        # the hinge line, at hinge height
        aft = aft_r * flip
        start = np.array([cx, cy, hinge_pt[2]]) + aft * (0.5 * SERVO_POCKET[1] - 1.0)
        hp = hinge_pt * flip
        L = float((hp - start) @ aft) + 2.0
        rod = bd.Cylinder(PUSHROD_R, L, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        cuts.append(bd.Location(bd.Plane(origin=tuple(start), z_dir=tuple(aft))) * rod)

    # wire grooves in the belly, from the bay to each motor boom and servo
    def groove(p0, p1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        v = p1 - p0
        g = bd.Box(float(np.hypot(*v)), GROOVE_W, GROOVE_D + 1.0,
                   align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.MIN))
        return bd.Pos(p0[0], p0[1], zb) * bd.Rot(0, 0, np.degrees(np.arctan2(v[1], v[0]))) * g
    for m in (1.0, -1.0):
        cuts.append(groove((FC_CENTRE_X - 10, 0.0),
                           (face_x - BOOM_LEN + 4, m * d["motorY"] * 1e3)))
        cuts.append(groove((FC_CENTRE_X - 15, 0.0), (SERVO_CENTRE[0], m * SERVO_CENTRE[1])))
    return cuts, adds


def build(d):
    """{part name: solid}, CAD frame, mm."""
    bd = _bd()
    wing = wing_solid(d)
    cuts, adds = body_cuts_and_adds(d)
    body = wing
    for a in adds:
        body = body + a
    parts = {}
    for name, side in (("elevon_right", 1), ("elevon_left", -1)):
        el, socket = elevon_tools(d, side)
        parts[name] = wing & el
        body = body - socket
    for c in cuts:
        body = body - c
    # rib across the FCU cavity, back inside the wing's own outline
    rib = bd.Pos(FC_RIB[0], 0.0, 0.0) * bd.Box(FC_RIB[1], FC_SQUARE * 1.42, 80.0)
    body = body + (rib & wing)
    parts["body"] = body
    return parts


def export(parts, out_dir):
    bd = _bd()
    os.makedirs(out_dir, exist_ok=True)
    for name, solid in parts.items():
        bd.export_stl(solid, os.path.join(out_dir, f"{name}.stl"))
    bd.export_step(bd.Compound(children=list(parts.values())),
                   os.path.join(out_dir, "airframe.step"))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "sim", "as_built.json")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        ROOT, "sim", "cad_out", os.path.splitext(os.path.basename(src))[0])
    with open(src) as f:
        d = json.load(f)
    parts = build(d)
    export(parts, out)
    for name, s in parts.items():
        print(f"{name:13s} volume {s.volume / 1e3:7.1f} cm3  valid {s.is_valid}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
