"""The FPV payload's antennas and GPS as they are, their mounts and the ways
their coaxes take, for a wing whose config has "components": "antennas"
(sim.wing_cad.payload; wings without it keep the older alcove and grooves).

  VTX antenna   a TrueRC stub on a coax, in the left wing root with its axis
                across the span: its nulls point along the wings, where the
                VTX and the cell stand on one side of it anyway.  The coax is
                straight from the head past the end of its heat-shrink, and
                turns only in the bare part.  The top half is in the body, the
                lower half in a cover (antenna_cover) let into the belly,
                split on its axis, that clamps head and coax: a screw beside
                the coax, the inboard end over the bay's cover.  All of it
                inboard of the panels' joint, where the root is deepest, so
                the cover is all but flush: the left motor's leads go round
                ahead of it ("motorViaLeft") and cross the cover's neck.
  dipole        the receiver's T, across the span behind the board and cell,
                its arms pressed up past a slight neck into a straight seat,
                its middle in a pocket.  Off centre to the right, so its leg
                points past the latch.  Its coax leaves the board's right end
                (the user: turned so the VTX's cables reach it), straight
                out to starboard, and turns in a pocket punched out beside
                the board at the height of its ventral face (COAX_POCKET),
                closed below, open to the board's all along; the way from
                there into the T's slot is cut the full height to the skin,
                nothing to thread.  One plug (dipole_plug) closes both.
  GPS           in the right wing root, under the skin, its pads inboard and
                their wires straight into the room beside the VTX; held up by
                a cover (gps_cover) with one screw ahead of it and its inboard
                end over the bay's cover.
  VTX           its antenna's edge aft and its power's to the right, label
                up; room round it for both and for the camera cable's slack.
                The bay's cover is widened over it.

CAD frame, mm.  Dimensions as measured by the user (2026-12-26), or off their
photo of the VTX antenna scaled on its 11.8 mm head (the VTX's 23.5 mm edge
agrees to 1%); the ones marked ASSUMED are neither."""

import numpy as np

# the VTX antenna, from its tip back to the VTX (photo; the head's diameter
# Onshape "Tinywhoop" / VTX Antenna, the coax's measured)
HEAD = (11.8, 9.2)        # diameter, length of the cylinder
TAPER = 4.4               # length of the shoulder down to the boot
SHOULDER = 2.2            # of it to clear at the head's full diameter (it is domed)
BOOT = (4.5, 4.8)         # diameter at its fat end, length
SHRINK = (2.4, 10.1)      # the heat-shrink: diameter, length
COAX = 1.7                # the bare coax, diameter
COAX_BARE = 18.9          # its length, the heat-shrink's end to the VTX's edge
STRAIGHT_PAST = 2.0       # kept straight past the heat-shrink's end
# the receiver's T (measured)
DIPOLE_HALF = 28.35       # its arms, out from its middle: 56.7 end to end
DIPOLE_ARM = 1.2          # their diameter
DIPOLE_TEE = (16.0, 3.65) # the moulded middle: along the arms, diameter
DIPOLE_LEG = (7.9 - 0.5 * 3.65, 3.65)   # its leg: length from the arms' axis (7.9 over all), diameter
DIPOLE_COAX = (1.05, 60.0) # the coax: diameter, length to the board
CAMERA_CABLE = 2.6        # ASSUMED: the camera's cable, diameter

CLEAR = 0.2               # round the head and its coax (the cover clamps them)
WALL = 0.8                # skin over the head
WALL_BELLY = 0.6          # ...and the cover's under it
SIDES = 0.4               # ...and beside it, at the split (none left edges of no thickness)
ENDS = (1.2, 0.6)         # the cover's walls past its head's pocket: inboard, outboard
GAP = 0.15                # round the cover and the plug
NECK = (0.1, 0.6)         # the dipole's seat: its mouth narrower than an arm by, height
ARM_CLEAR = (0.2, 0.35)   # round an arm in its seat, and in the slot up to it (0.1 in
                          # both, the neck 0.4 narrower, would not take it: 2026-12-29)
TEE_CLEAR = 0.25          # round the T's middle and its leg
GALLERY = 10.5            # the room aft of the VTX for its coax to turn in
CABLE_ROOM = 11.5         # half width of the room between camera and VTX
POWER_ROOM = 4.0          # sideways past the VTX's right edge for its power plug's wires
LIP = 1.3                 # the cover's inboard lip, over the bay cover's edge
SCREW_AT = (11.0, -5.6)   # the antenna cover's screw: inboard of the head's middle, aft of the coax
SCREW_PAD = 2.4           # cover round a screw
JOINT_WALL = 1.0          # the least left between a pocket and the panels' joint
GPS_SCREW = 2.6           # the GPS cover's screw, ahead of its pocket
GPS_WIRES = 9.0           # width of the way its wires take inboard (wing_cad.GPS_PAD_GAP)
# the receiver's coax beside the board: the pocket in plan (x, y), its floor
# and roof (the board's ventral face is at 2.6), and the straight out past the
# board's end and the bend it has room for.  On the T's own side (dipoleY's
# sign), y outboard
COAX_POCKET = ((-79.5, 14.0), (-82.2, 26.3), (-84.2, 28.3), (-92.5, 28.3), (-96.5, 24.0),
               (-104.5, 10.2), (-104.5, 8.0), (-95.0, 8.0))
COAX_POCKET_Z = (1.1, 5.4)
COAX_OUT, COAX_BEND = 2.0, 4.0

def config(d):
    return d.get("components", {}).get("antennas")


def move_cg(d, cgX):
    """A sim config with its CG moved to cgX, m aft of the root LE.  The
    hinge's points are from the CG, so they move the other way: changing cgX
    alone moves the hinge, and with it the servo's fit and the leads' route."""
    dx = cgX - d["cgX"]
    h = {k: dict(v, x=v["x"] + dx) if k.startswith("point") else v for k, v in d["hinge"].items()}
    return dict(d, cgX=cgX, hinge=h)


def _wc():
    from sim import wing_cad as wc
    return wc


def vtx_y(d):
    """The VTX's middle, off the centreline: to the right, for the antenna's
    straight end to fit inboard of the left panel's joint."""
    a = config(d)
    return float(a.get("vtxY", 0.0)) if a else 0.0


def straight():
    """The VTX antenna's length kept straight behind the head's cylinder."""
    return TAPER + BOOT[1] + SHRINK[1] + STRAIGHT_PAST


def bay_room(d, L):
    """[(x0, x1, y0, y1)] of the cavity opened to the belly round the
    VTX, which the bay cover is widened over."""
    wc = _wc()
    v = L["vtx"]
    vy, y = 0.5 * wc.vtx_size_mm()[1] + wc.VTX_CLEAR, vtx_y(d)
    x0, x1 = v["xAft"] - wc.VTX_CLEAR, v["xFwd"] + wc.VTX_CLEAR
    return [(x0 - GALLERY, x1, y - vy, y + vy), (x1 - 0.5, L["battery"]["xFwd"], -CABLE_ROOM, CABLE_ROOM)]


def head_pose(d, a=None):
    """The head's (centre, axis outboard, square to it forward), its height
    set by WALL under the upper skin; and how far its fairing stands proud
    of the belly."""
    wc = _wc()
    a = config(d)["vtxHead"] if a is None else a
    yaw = np.radians(a["yawDeg"])
    dip = np.radians(a.get("dipDeg", 0.0))              # its tip down, for the coax to clear the cell
    u = np.array([np.sin(yaw) * np.cos(dip), np.cos(yaw) * np.cos(dip), -np.sin(dip)])
    n = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    r, hl = 0.5 * HEAD[0] + CLEAR, 0.5 * HEAD[1] + CLEAR
    ph = np.linspace(0.0, np.pi, 19)
    s, p = (v.ravel() for v in np.meshgrid([-hl, 0.0, hl], ph))
    c = np.array([a["x"], a["y"], 0.0])
    q = c + s[:, None] * u + (r * np.cos(p))[:, None] * n
    lo, up = wc.surface_z(d, q[:, 0], q[:, 1])
    z = float(np.min(up - WALL - r * np.sin(p) - s * u[2]))
    proud = float(np.max(lo - (z + s * u[2] - (r + WALL_BELLY) * np.sin(p))))
    return c + (0.0, 0.0, z), u, n, proud


def coax_path(d, L):
    """The VTX antenna's coax, from the VTX's aft edge to the head: an arc
    aft and round to the left, then straight().  (points, the
    arc's radius)."""
    wc = _wc()
    c, u, _, _ = head_pose(d)
    face = c - u * 0.5 * HEAD[1]
    p1 = face - u * straight()                         # the straight's inboard end
    v = L["vtx"]
    x0 = v["xAft"]
    # leaving straight aft, meeting p1 along u: a run aft, then the arc
    t = np.arctan2(u[1], u[0])                          # u's heading; aft is pi
    turn = np.pi - t
    zc = lambda k: (1 - k) * (v["zFloor"] + 2.5) + k * p1[2]
    r = config(d)["vtxHead"]["bend"]
    k = np.linspace(0.0, 1.0, 25)
    left = np.array([np.sin(turn * k), 1.0 - np.cos(turn * k)]).T * r
    start = p1[:2] - (-left[-1, 0], left[-1, 1])
    arc = np.column_stack([start[0] - left[:, 0], start[1] + left[:, 1], zc(k)])
    return np.vstack([[x0, start[1], zc(0.0)], arc, face]), float(r)


def cover_outline(d, L, grow=0.0):
    """The antenna cover in plan (shapely): round the head's pocket and its
    screw, and along the coax in to the bay."""
    from shapely.geometry import LineString, Polygon, box
    from shapely.ops import unary_union
    wc = _wc()
    c, u, n, _ = head_pose(d)
    r, hl = 0.5 * HEAD[0] + CLEAR, 0.5 * HEAD[1] + CLEAR
    r += SIDES
    vy = bay_room(d, L)[0][3]
    at = lambda s, t_: tuple((c + s * u + t_ * n)[:2])
    head = Polygon([at(s, t_) for s, t_ in ((-hl - 0.8, -r), (-hl - SHOULDER - ENDS[0], -0.7 * r),
                                            (-hl - SHOULDER - ENDS[0], 0.7 * r), (-hl - 0.8, r),
                                            (hl + ENDS[1], r), (hl + ENDS[1], -r))])
    b, e = 0.5 * HEAD[1] + TAPER + BOOT[1], 0.5 * HEAD[1] + straight()
    run = unary_union([
        LineString([at(-b - 0.5, 0.0), at(0.0, 0.0)]).buffer(0.5 * BOOT[0] + CLEAR + 1.6, cap_style=2),
        LineString([at(-e - 6.0, 0.0), at(0.0, 0.0)]).buffer(0.5 * SHRINK[0] + CLEAR + 1.6, cap_style=2),
        LineString([at(-SCREW_AT[0], 0.0), at(-SCREW_AT[0], SCREW_AT[1])]).buffer(SCREW_PAD)])
    g = unary_union([head, run]).intersection(box(-300.0, vy, 0.0, 300.0))
    return g.buffer(grow, join_style=2) if grow else g


def _plan(bd, poly, z0, z1):
    wc = _wc()
    return wc._prism(bd, bd.Plane.XY.offset(z0), np.asarray(poly.exterior.coords)[:-1], z1 - z0)


def _tube(bd, pts, r):
    """Cylinders along pts with balls at the turns."""
    wc = _wc()
    out = None
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        s = wc._between(bd, tuple(map(float, a)), tuple(map(float, b)), r)
        if i:
            s = s + bd.Pos(*map(float, a)) * bd.Sphere(r)
        out = s if out is None else out + s
    return out


def dipole_axis(d):
    """(x, z, skin over them) of the dipole's arms: as low as leaves the neck
    and a line of belly under them at their ends."""
    wc = _wc()
    x, y0 = config(d)["dipoleX"], dipole_y(d)
    y = np.linspace(-DIPOLE_HALF - 0.6, DIPOLE_HALF + 0.6, 41)
    y = y0 + y[np.abs(y) > 0.5 * DIPOLE_TEE[0]]
    lo, up = wc.surface_z(d, [x] * len(y), y)
    z = float(lo.max()) + 0.5 * DIPOLE_ARM + NECK[1] + 0.1
    return x, z, float(np.min(up)) - z - 0.5 * DIPOLE_ARM - 0.1


def dipole_y(d):
    return float(config(d).get("dipoleY", 0.0))


def coax_side(d):
    """The side the receiver's coax leaves the board on: 1 left, -1 right."""
    return 1.0 if dipole_y(d) > 0 else -1.0


def coax_pocket(d):
    """COAX_POCKET on its side, in plan (shapely)."""
    from shapely.geometry import Polygon
    return Polygon([(x, coax_side(d) * y) for x, y in COAX_POCKET])


def coax_route(d, L):
    """The receiver's coax in plan by the shortest way it can lie, from the
    board's end by its u.FL: straight out to that side, round and across to
    the T's leg."""
    wc = _wc()
    s = coax_side(d)
    x, y = dipole_axis(d)[0] + DIPOLE_LEG[0], dipole_y(d)
    b = wc.fc_pocket_plan(L, wc.placements(d, L)).bounds
    y0 = max(s * b[1], s * b[3])
    xf, y1 = L["fc"]["x"], y0 + COAX_OUT + COAX_BEND
    p = [np.array(q, float) for q in ((xf, s * (y0 - 3.5)), (xf, s * y1), (xf - 6.5, s * y1), (x + 7.0, y), (x, y))]
    out = [p[0]]
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        out += wc._fillet(a, b, c, COAX_BEND, 10.0)
    return np.array(out + [p[-1]])


def coax_slack(d, L):
    """The receiver coax beyond its route, mm."""
    return DIPOLE_COAX[1] - float(np.linalg.norm(np.diff(coax_route(d, L), axis=0), axis=1).sum())


def gps_pose(d):
    """The GPS's (x, y), its recess's roof, its module's top and the level its
    cover comes up to."""
    wc = _wc()
    g = config(d)["gps"]
    x, y = g["x"], g["y"]
    gx, gy, gz = wc.GPS
    px, py, ph = wc.GPS_PATCH
    k = wc.BELLY_CLEAR
    def under(hx, hy):
        X, Y = np.meshgrid(x + np.linspace(-hx, hx, 5), y + np.linspace(-hy, hy, 5))
        return float(wc.surface_z(d, X.ravel(), Y.ravel())[1].min()) - wc.SKIN_MIN_MM
    roof = min(under(0.5 * px + k, 0.5 * py + k), under(0.5 * gx + k, 0.5 * gy + k) + ph + k)
    top = roof - ph - k
    return x, y, roof, top, top - gz - k


def gps_outline(d, L, grow=0.0):
    """The GPS cover in plan (shapely): the module's recess, the screw's pad
    ahead of it and the way inboard to the bay."""
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union
    wc = _wc()
    x, y, *_ = gps_pose(d)
    hx, hy = 0.5 * wc.GPS[0] + wc.BELLY_CLEAR, 0.5 * wc.GPS[1] + wc.BELLY_CLEAR
    xs, ys = gps_screw(d)
    g = unary_union([box(x - hx, y - hy, x + hx, y + hy),
                     box(x - 0.5 * GPS_WIRES, y, x + 0.5 * GPS_WIRES, bay_room(d, L)[0][2]),
                     LineString([(x, ys), (xs, ys)]).buffer(SCREW_PAD)])
    return g.buffer(grow, join_style=2) if grow else g


def gps_screw(d):
    wc = _wc()
    x, y, *_ = gps_pose(d)
    return x + 0.5 * wc.GPS[0] + wc.BELLY_CLEAR + GPS_SCREW, y + 3.0


def mounts(bd, d, L, wing, up=None):
    """{"cuts", "parts", "reference", "report", "tests"} for wing_cad.payload."""
    from shapely.geometry import Polygon
    wc = _wc()
    cuts, parts, ref, tests = [], {}, {}, {}
    belly = wc._belly_z(d) - 2.0
    box = lambda x0, x1, y0, y1, z0, z1: bd.Pos(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)) * bd.Box(
        x1 - x0, y1 - y0, z1 - z0)
    v, vs = L["vtx"], wc.vtx_size_mm()
    # --- room round the VTX
    top = v["zFloor"] + vs[2] + wc.VTX_CLEAR
    for x0, x1, y0, y1 in bay_room(d, L):
        cuts.append(box(x0, x1, y0, y1, belly, top))
    x0, _, yr, vy = bay_room(d, L)[0]                       # yr, vy: its right and left sides
    cuts.append(box(x0, v["xFwd"] - 5.0, yr - POWER_ROOM, yr + 0.5, v["zFloor"], top))
    # a cover's inboard end over the bay cover's plate, and its screw
    def lip(x_, y_, s_):
        z_ = float(np.max(wc.surface_z(d, [x_ - 2.0, x_ + 2.0], [y_] * 2)[0])) + wc.COVER_T + 0.3
        return box(x_ - 1.8, x_ + 1.8, *sorted((y_ - s_ * LIP, y_ + s_ * 0.6)), z_, z_ + 1.6)
    def screw(x_, y_, z_):
        lo_ = float(wc.surface_z(d, x_, y_)[0][0])
        at = lambda z0, z1, r_: wc._between(bd, (x_, y_, z0), (x_, y_, z1), r_)
        cuts.append(at(z_ - 0.1, z_ + wc.PILOT[1], wc.PILOT[0]))
        return at(belly, z_ + 1.0, wc.RADIAL_HOLE[0]) + at(belly, lo_ + wc.RADIAL_CBORE[1], wc.RADIAL_CBORE[0])

    # --- the VTX's antenna
    c, u, n, proud = head_pose(d)
    r, hl = 0.5 * HEAD[0] + CLEAR, 0.5 * HEAD[1] + CLEAR
    path, bend = coax_path(d, L)
    head = wc._between(bd, tuple(c - u * hl), tuple(c + u * hl), r)
    # its shoulder, boot, heat-shrink and the straight past it, stepped
    back = lambda s_: tuple(c - u * s_)
    s1, s2, s3 = 0.5 * HEAD[1] + TAPER, 0.5 * HEAD[1] + TAPER + BOOT[1], 0.5 * HEAD[1] + straight()
    neck = (wc._between(bd, back(hl + SHOULDER), back(0.0), r)
            + wc._between(bd, back(s1), back(0.0), 0.25 * (HEAD[0] + BOOT[0]) + CLEAR))
    run = (neck + wc._between(bd, back(s2), back(0.0), 0.5 * BOOT[0] + CLEAR)
           + wc._between(bd, back(s3 + 1.0), back(0.0), 0.5 * SHRINK[0] + CLEAR))
    cuts += [head, run, _plan(bd, cover_outline(d, L, GAP), belly, c[2])]
    region = _plan(bd, cover_outline(d, L), belly, c[2] - 0.05)
    # the fairing under the head: round it, ramped down to the belly fore and aft
    ph = np.linspace(np.pi, 2 * np.pi, 25)
    sec = [(np.cos(p) * (r + WALL_BELLY), np.sin(p) * (r + WALL_BELLY)) for p in ph]
    lo0 = float(wc.surface_z(d, c[0], c[1])[0][0]) - c[2]
    sec = np.asarray(Polygon(sec + [(-r - 3.0, lo0 + 1.0), (r + 3.0, lo0 + 1.0)]).convex_hull.exterior.coords)[:-1]
    plane = bd.Plane(origin=back(hl + SHOULDER + ENDS[0]), x_dir=tuple(n), z_dir=tuple(u))
    sg = float(np.sign(plane.y_dir.Z))
    fair = wc._prism(bd, plane, [(a, sg * b) for a, b in sec], 2 * hl + SHOULDER + sum(ENDS))
    cover = (wing + fair) & region
    s = c - u * SCREW_AT[0] + n * SCREW_AT[1]
    cover = cover - head - run - screw(s[0], s[1], c[2])
    xm = float(path[-2][0] + (vy - path[-2][1]) * u[0] / u[1])   # where the coax crosses the bay's side
    cover = cover + (lip(xm, vy, 1.0) - run)
    parts["antenna_cover"] = cover
    ref["lollipop"] = wc._between(bd, tuple(c - u * 0.5 * HEAD[1]), tuple(c + u * 0.5 * HEAD[1]), 0.5 * HEAD[0]) + wc._between(
        bd, back(s2), back(0.0), 0.5 * BOOT[0]) + wc._between(bd, back(s1), back(0.0), 0.25 * (HEAD[0] + BOOT[0]))
    ref["vtx_coax"] = _tube(bd, path[:-1:5], 0.5 * COAX) + wc._between(
        bd, tuple(path[-2]), back(s2), 0.5 * COAX) + wc._between(bd, back(s2 + SHRINK[1]), back(s2), 0.5 * SHRINK[0])
    g = cover_outline(d, L).bounds
    tests["antenna"] = (g[0] - 4.0, g[2] + 4.0, vy - 2.0, g[3] + 4.0)

    # --- the receiver's dipole
    x, z, skin = dipole_axis(d)
    yd = dipole_y(d)
    y0, y1 = yd - DIPOLE_HALF - 0.6, yd + DIPOLE_HALF + 0.6
    ra, rs = (0.5 * DIPOLE_ARM + c_ for c_ in ARM_CLEAR)
    cuts.append(wc._between(bd, (x, y0, z), (x, y1, z), ra))
    nk = 0.5 * (DIPOLE_ARM - NECK[0])
    cuts.append(box(x - nk, x + nk, y0, y1, belly, z))
    # below the neck wide enough to pass an arm: the centre section is deep there
    cuts.append(box(x - rs, x + rs, y0, y1, belly, z - 0.5 * DIPOLE_ARM - NECK[1] + 0.25))
    tl, td = DIPOLE_TEE
    ht = 0.5 * td + TEE_CLEAR
    t0, t1 = yd - 0.5 * tl, yd + 0.5 * tl
    lx, lh = x + DIPOLE_LEG[0] + 0.3, 0.5 * DIPOLE_LEG[1] + TEE_CLEAR
    cuts.append(box(x - ht, x + ht, t0 - 0.3, t1 + 0.3, belly, z + ht))
    cuts.append(box(x, lx, yd - lh, yd + lh, belly, z + ht))
    # the coax's pocket beside the board, and the way from it into the T's
    # slot, full height
    cuts.append(_plan(bd, coax_pocket(d), *COAX_POCKET_Z))
    x_way = -96.0
    cuts.append(box(lx - 0.5, x_way, yd - lh, yd + lh, belly, z + ht))
    zt = z - ht - 0.1                                   # under the T's middle
    # blades up the arms' grooves as far as the centre section is deep
    yb, zb = 1e3 * d["rootHalfWidth"] + 6.0, z - 0.5 * DIPOLE_ARM - NECK[1]
    bl = rs - GAP
    plug = (box(x - ht + GAP, x + ht - GAP, t0, t1, belly, zt)
            + box(x, lx - GAP, yd - lh + GAP, yd + lh - GAP, belly, zt)
            + box(x - bl, x + bl, -yb, t0 - 0.3, belly, zb)
            + box(x - bl, x + bl, t1 + 0.3, yb, belly, zb)
            # joined to the middle under the T
            + box(x - bl, x + bl, t0 - 1.0, t1 + 1.0, belly, zt))
    # ...and on under the way, beside the bay's cover to the board's
    xb = L["battery"]["xAft"] - wc.BAY_AFT
    zw = COAX_POCKET_Z[0] + 1.0
    plug = (plug + box(lx - 0.5, xb - GAP, yd - lh + GAP, yd + lh - GAP, belly, zw)
            + box(lx - 0.5, x_way, *sorted(coax_side(d) * q for q in (0.5 * wc.BAY_W + GAP, abs(yd) + lh - GAP)), belly, zw))
    plug = plug - _plan(bd, wc.fc_pocket_plan(L, wc.placements(d, L)).buffer(wc.CLEAR + GAP), belly - 1.0, 20.0)
    parts["dipole_plug"] = wing & plug
    ref["dipole"] = (wc._between(bd, (x, yd - DIPOLE_HALF, z), (x, yd + DIPOLE_HALF, z), 0.5 * DIPOLE_ARM)
                     + wc._between(bd, (x, t0, z), (x, t1, z), 0.5 * td)
                     + wc._between(bd, (x, yd, z), (x + DIPOLE_LEG[0], yd, z), 0.5 * DIPOLE_LEG[1]))
    route = coax_route(d, L)
    s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    zr = 1.9 + (z - 1.9) * np.clip((s_ - 12.0) / (s_[-1] - 18.0), 0.0, 1.0)   # under the board's face, up to the leg
    ref["rx_coax"] = _tube(bd, np.c_[route, zr], 0.5 * DIPOLE_COAX[0])
    tests["dipole"] = (x - 6.0, L["fc"]["x"] + 4.0, y0 - 3.4, y1 + 1.2)

    # --- the GPS, its pads inboard
    xg, yg, roof, tg, zc = gps_pose(d)
    gx, gy, gz = wc.GPS
    px, py, ph_ = wc.GPS_PATCH
    k = wc.BELLY_CLEAR
    cuts += [box(xg - 0.5 * px - k, xg + 0.5 * px + k, yg - 0.5 * py - k, yg + 0.5 * py + k, tg - 0.01, roof),
             box(xg - 0.5 * gx - k, xg + 0.5 * gx + k, yg - 0.5 * gy - k, yg + 0.5 * gy + k, zc - 0.01, tg),
             # past the pads, full height, and on into the VTX's room
             box(xg - 0.5 * GPS_WIRES, xg + 0.5 * GPS_WIRES, yg + 0.5 * py, yr + 0.5, zc - 0.01, tg + 1.0),
             _plan(bd, gps_outline(d, L, GAP), belly, zc)]
    xs, ys = gps_screw(d)
    parts["gps_cover"] = ((wing & _plan(bd, gps_outline(d, L), belly, zc - 0.05)) - screw(xs, ys, zc)
                          + lip(xg, yr, -1.0))
    ref["gps"] = (bd.Pos(xg, yg, tg - k - 0.5 * gz) * bd.Box(gx, gy, gz)
                  + bd.Pos(xg, yg, tg + 0.5 * ph_) * bd.Box(px, py, ph_))
    b = gps_outline(d, L).bounds
    tests["gps"] = (b[0] - 3.0, b[2] + 3.0, b[1] - JOINT_WALL, yr + 2.0)

    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    report = {"antennas": {
        "vtx_head": np.round(c, 2).tolist(), "vtx_head_proud_mm": round(proud, 2),
        "vtx_head_to_vtx_mm": round(float((c - u * 0.5 * HEAD[1])[1] - vy + wc.VTX_CLEAR), 1),
        "vtx_coax_slack_mm": round(straight() - STRAIGHT_PAST + COAX_BARE - length, 1),
        "vtx_coax_bend_mm": round(bend, 1), "vtx_connector_off_mm": round(float(path[0][1] - vtx_y(d)), 2),
        "dipole": [round(x, 2), round(yd, 2), round(z, 2)], "dipole_skin_over_mm": round(skin, 2),
        "receiver_coax_slack_mm": round(coax_slack(d, L), 1)},
        "gps": [round(xg, 2), round(yg, 2)], "gps_to_vtx_mm": round(yr + wc.VTX_CLEAR - yg - 0.5 * gy, 1),
        "tests": tests}
    return {"cuts": cuts, "parts": parts, "reference": ref, "report": report}
