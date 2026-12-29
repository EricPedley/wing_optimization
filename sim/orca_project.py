"""An OrcaSlicer project (.3mf) for a wing's printed parts, ready to slice:

    uv run python -m sim.orca_project sim/wings/pod_neutral2.json [--out x.3mf]

from the STLs sim.wing_cad wrote to sim/cad_out/<name>/, written beside them as
<name>.3mf.  It sets up:

  plates      1: the centre piece.  2: the elevons.  3: the wing panels.  4:
              the small hardware.  The LW-PLA plates print one part at a time,
              left to right: the gantry's rod runs along Y and the toolheads
              park on the right, so each part is done before the toolheads
              come near it.  Their parts stand in one row along X, narrow side
              across it, as far apart as OrcaSlicer's toolhead clearance asks
              (extruder_clearance_radius and the brim), and the object list,
              which sets the order, runs left to right.  The hardware prints
              layer by layer (closer together than one at a time allows).
              An ABS airframe (the config's "material") is all on plate 1 with
              its hardware, in ABS too, layer by layer, both brims and 10 mm
              apart (PLATING).
  orientation every airframe part stands span-vertical, its sections in the
              bed's plane: the centre piece on a joint face, the wing panels on
              their joint face (winglet up; the hinge's outboard pivot is a
              recess in the panel, opening down), the elevons on their inboard
              end, the servo's side (square to the hinge, so the hinge axis
              vertical; the outboard pivot cone up), with plenty of tree
              support (SUPPORT).  Where the panel is cut again at the
              elevon's outboard end (direct drive), the tip stands on that
              face, square to the hinge like the elevon's inboard end, the
              recess opening on the bed.  With the nose split ("printSplit":
              "nose") the nose stands on its aft face and the rest on the
              same cut, nose down, and on the nacelles' fronts, turned about
              the vertical as little as fits it across the bed.
  support     an ABS airframe's support interface (top and bottom) in the
              PETG on extruder 4 (SUPPORT_INTERFACE), the trees' body in ABS.
  no support  a support blocker over each cavity wing_cad lists in
              cavities.json: the joint keys' slots, the elevon's horn pocket,
              the motor mount's socket and the cones' recesses print bridged
              or as the cone's own overhang.
              The small parts lie on their biggest flat face.
  infill      the honeycomb the mass model assumes runs through each section's
              thickness (airfoil_model.INFILL_VOLUME_FRACTION: webs the local
              depth): the lateral honeycomb, whose prisms lie flat, along its
              lines, which in OrcaSlicer run square to the infill direction
              (90 deg puts them along X: checked in the sliced G-code).  Each
              volume's direction is set from its own thickness, as the part
              lies: the wing's, and a winglet fin's (a modifier over the fin)
              which is near the span.  Where a section's thickness stands
              nearer vertical than flat (a winglet fin lying at the foot), the
              plain honeycomb's vertical prisms follow it better and it gets
              those instead; the report gives how far the prisms are off the
              thickness either way.  "Align infill
              direction to model" is on, so a part turned on the plate keeps
              it.  The hardware is PETG on extruder 4 with a solid infill.

  layout      a plate arranged by hand in OrcaSlicer can be learned and
              reused: --learn SAVED.3mf finds each part's turn and bed position
              in the saved project (its mesh against the one generated here)
              and keeps them in sim/orca_layouts/<material>.json, which every
              later run for that material applies -- the turns always (so the
              infill and blockers follow the part), the positions and the
              prime tower's where every part still fits where it was, the
              packing otherwise.  --no-layout ignores it.

The settings are your presets, resolved through their inheritance from the
OrcaSlicer configuration directory (the printer, the LW-PLA process and the
four filaments, as your last wing project had them); everything they do not
set takes OrcaSlicer's defaults when it opens the project.
"""

import argparse
import glob
import json
import os
import re
import uuid
import zipfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import numpy as np
from scipy.spatial import ConvexHull

from sim import components as comp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORCA = os.path.expanduser("~/.config/OrcaSlicer")
MACHINE = "Flashforge Creator 5 Pro 0.4 nozzle - Copy"
PROCESS = "0.20mm LWPLA Standard @FF C5 - Copy"
FILAMENTS = ["Polymaker LW PLA @FF C5P", "Bambu Support For PLA @System",
             "Flashforge PETG Pro @FF C5P - Copy", "Flashforge PETG Pro @FF C5P"]
# The airframe's process, filament and extruder by the config's "material"
# (airfoil_model.MATERIALS).  The ABS process is the LW-PLA one's structure
# (the single wall, two top and bottom layers and 2% honeycomb the mass model
# assumes) at Flashforge's own 0.20mm Standard speeds and accelerations: the
# LW-PLA's 40 mm/s is for its foaming, and the filament's 12 mm3/s caps the
# ABS's walls near 140 mm/s.  The filament is PolyLite ABS on Flashforge's
# ABS (the chamber at 60 C, the exhaust fan) with Polymaker's datasheet
# temperatures.  The toolheads as loaded: LW-PLA on 1, PETG on 3, and the
# ABS on 4 in place of the second PETG.
AIRFRAME = {"lwpla": (PROCESS, FILAMENTS[0], 1),
            "abs": ("0.20mm ABS Airframe @FF C5", "Polymaker PolyLite ABS @FF C5P", 4)}


def presets(material):
    """(process, filaments, the airframe's extruder) for an airframe printed
    in ``material``: its filament in its extruder's place."""
    process, airframe, k = AIRFRAME[material or "lwpla"]
    filaments = list(FILAMENTS)
    filaments[k - 1] = airframe
    return process, filaments, k
HARDWARE_EXTRUDER, PETG_EXTRUDER = 4, 3
# The support's interface by the airframe's material: an ABS airframe's in
# the PETG on extruder 3, which hardly bonds to ABS, so the trees come off
# clean.  Under the support (where it stands on the part) too, both with no
# gap: a dissimilar interface does not need one.  The trees' body stays ABS.
SUPPORT_INTERFACE = {"abs": {"support_interface_filament": str(PETG_EXTRUDER),
                             "support_interface_top_layers": "2", "support_top_z_distance": "0",
                             "support_interface_bottom_layers": "2", "support_bottom_z_distance": "0"}}
# A prime tower by the airframe's material: the ABS plate changes toolhead
# on every layer with support interface (PETG), and the tower primes the
# PETG after its standby.  The packer keeps PRIME_TOWER_ROOM clear for it
# (mm, x by y, centred on the tower), between the parts like any other.
# Sliced, the pod_abs tower is the process's 28 mm wide by 23.3 deep at the
# base (PRIME_TOWER_DEPTH), with its 5 mm brim round it; wipe_tower_x/y are
# the tower's front left corner, inside the brim.
PRIME_TOWER = {"abs": {"enable_prime_tower": "1"}}
PRIME_TOWER_ROOM = (40.0, 36.0)
PRIME_TOWER_DEPTH = 23.3
BED_TYPE = "Textured PEI Plate"     # PETG will not go on the default cool plate

BED = (256.0, 256.0)
PLATE_GAP = 1.0 / 5.0       # OrcaSlicer's LOGICAL_PART_PLATE_GAP: plates sit a fifth apart
SPACING = 14.0              # between parts on a plate: brim ears (10 mm) and room
AIRFRAME_GAP = 10.0         # beyond both brims, between airframe parts printed layer by layer

# Per-object settings; the lateral honeycomb's infill direction is set per
# volume from its thickness (parts)
# ...and the airframe's support: tree, from the part as well as the plate,
# under anything overhanging more than 50 deg from vertical (the process's 5
# left the standing parts' overhangs bare)
SUPPORT = {"enable_support": "1", "support_type": "tree(auto)", "support_threshold_angle": "50",
           "support_on_build_plate_only": "0"}
LATERAL = {"sparse_infill_pattern": "lateral-honeycomb", "align_infill_direction_to_model": "1",
           **SUPPORT}
HARDWARE = {"sparse_infill_pattern": "gyroid", "sparse_infill_density": "25%", "wall_loops": "3"}


def _frame(x_to, y_to):
    """The rotation taking the CAD frame's x and y (forward, left) to the
    given bed directions; z follows."""
    ex, ey = np.asarray(x_to, float), np.asarray(y_to, float)
    return np.array([ex, ey, np.cross(ex, ey)]).T


# span-vertical, chord along X, thickness along Y: the CAD frame's left (+y)
# up, which puts the right wing's joint face up and its tip down; or its right
# up, which puts the right wing's joint face down
LEFT_UP = _frame((1, 0, 0), (0, 0, 1))
RIGHT_UP = _frame((1, 0, 0), (0, 0, -1))
# (the nose split) the rest standing on its cut face and the nacelles'
# fronts, nose down; the nose on that face, its aft one
NOSE_DOWN = _frame((0, 0, -1), (1, 0, 0))
AFT_DOWN = _frame((0, 0, 1), (1, 0, 0))
INBOARD_DOWN = "inboard down"     # an elevon: its inboard end face, square to the hinge, on the bed
SIDEWAYS = "sideways"             # a key on a long side: its faces stand as walls, not top and bottom

# part: (plate, rotation (or None to lay it on its biggest face, or
# INBOARD_DOWN), its infill, whether a winglet fin gets its own)
PARTS = {
    "fuselage": (1, LEFT_UP, LATERAL, False),
    "elevon_right": (2, INBOARD_DOWN, LATERAL, False),
    "elevon_left": (2, INBOARD_DOWN, LATERAL, False),
    "wing_right": (3, RIGHT_UP, LATERAL, True),
    "wing_left": (3, LEFT_UP, LATERAL, True),
    # (direct drive) the tips beyond the elevons, on the face their outboard
    # ends turn against, square to the hinge as an elevon's inboard end is:
    # the cone's recess opens on the bed
    "wingtip_right": (3, INBOARD_DOWN, LATERAL, True),
    "wingtip_left": (3, INBOARD_DOWN, LATERAL, True),
    # (the config's "printSplit": "nose") the nose and the rest, each on the
    # face between them, the rest on its nacelles' fronts too
    "nose": (1, AFT_DOWN, LATERAL, False),
    "body": (1, NOSE_DOWN, LATERAL, False),
    "servo_cover_right": (4, None, HARDWARE, False), "servo_cover_left": (4, None, HARDWARE, False),
    "fc_plate": (4, None, HARDWARE, False),
    # span-up as the centre piece is: the latch's block and tab lie in the layers
    "bay_cover": (4, LEFT_UP, HARDWARE, False),
    "motor_mount_right": (4, None, HARDWARE, False), "motor_mount_left": (4, None, HARDWARE, False),
    "motor_spigot_right": (4, None, HARDWARE, False), "motor_spigot_left": (4, None, HARDWARE, False),
    # the keys only line the parts up: the process's own settings
    "joint_key_right": (4, SIDEWAYS, {}, False), "joint_key_left": (4, SIDEWAYS, {}, False),
    "tip_key_right": (4, SIDEWAYS, {}, False), "tip_key_left": (4, SIDEWAYS, {}, False),
    "nose_pin_right": (4, None, HARDWARE, False), "nose_pin_left": (4, None, HARDWARE, False),
    # the FPV payload's (sim.wing_cad payload)
    "vtx_cover": (4, None, HARDWARE, False),
    "antenna_cover": (4, None, HARDWARE, False), "dipole_plug": (4, None, HARDWARE, False),
    "gps_cover": (4, None, HARDWARE, False),
}
# Support blockers over the cavities sim.wing_cad lists in cavities.json (the
# joint keys' slots, the elevon's horn pocket, the motor mount's socket, the
# hinge cones' recesses): each prints bridged, or as a cone's own overhang,
# and support there could not be got out.  Grown this much past the cavity.
BLOCKER_GROW = 0.5
# Round the elevon's horn pocket ("kind": "horn" in cavities.json) the
# infill is denser, HORN_INFILL_GROW past the pocket every way: at the
# airframe's 2% the lateral honeycomb's webs are ~40 mm apart, so none
# reached the pocket and its walls and roof stood free in the hollow,
# held only at the bed.  OrcaSlicer has no way to shift that pattern's
# phase, so the webs are packed closer there instead.
HORN_INFILL_GROW = 3.0
HORN_INFILL = {"sparse_infill_density": "8%"}
# Round each motor nacelle ("kind": "nacelle" in cavities.json, sim.wing_cad
# NACELLE_REINFORCE; pod_abs_v4) two walls and denser infill, as a modifier
# and not a support blocker: the airframe's single wall and 2% honeycomb left
# the nacelle a hollow shell carrying the motor on its end.
NACELLE_SETTINGS = {"wall_loops": "2", "sparse_infill_density": "15%"}
PLATE_NAMES = {1: "centre piece", 2: "elevons", 3: "wing panels", 4: "hardware (PETG)"}
# one part at a time, left to right (the LW-PLA); the rest layer by layer
BY_OBJECT = {1, 2, 3}
# How each material's airframe is plated: (PARTS' plate -> its plate, the
# plates printed one part at a time, the plates' names, the hardware's
# extruder, the airframe's).  The LW-PLA prints one part at a time on three plates, as above,
# and the hardware in PETG.  The ABS prints everything, the hardware in ABS
# too, on one plate layer by layer: each layer gets the time the other parts
# take to cool, and nothing has to clear the toolheads.
PLATING = {"lwpla": ({}, BY_OBJECT, PLATE_NAMES, HARDWARE_EXTRUDER, AIRFRAME["lwpla"][2]),
           "abs": ({1: 1, 2: 1, 3: 1, 4: 1}, set(), {1: "airframe and hardware (ABS)"},
                   AIRFRAME["abs"][2], AIRFRAME["abs"][2])}


# --- presets -------------------------------------------------------------------


def _preset_path(kind, name, datadir):
    for p in ([os.path.join(datadir, "user", "default", kind, f"{name}.json")]
              + glob.glob(os.path.join(datadir, "system", "*", kind, f"{name}.json"))
              + glob.glob(os.path.join(datadir, "system", "*", kind, "*", f"{name}.json"))):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no {kind} preset {name!r} under {datadir}")


def resolve(kind, name, datadir=ORCA):
    """A preset with everything it inherits, the nearest value winning."""
    chain = []
    while name:
        x = json.load(open(_preset_path(kind, name, datadir)))
        chain.append(x)
        name = x.get("inherits", "")
    out = {}
    for x in reversed(chain):
        out.update(x)
    return out


# a preset's own bookkeeping, and what a project does not carry (the printer's
# network host and key stay in the preset; filament_id is per preset)
META = {"type", "instantiation", "setting_id", "renamed_from", "description", "inherits", "from",
        "compatible_printers", "compatible_printers_condition", "compatible_prints",
        "compatible_prints_condition", "is_custom_defined", "version", "name",
        "print_host", "printhost_apikey", "filament_id", "bed_type", "wall_infill_order"}


# What a filament that does not set these has, OrcaSlicer's defaults, rather
# than another filament's: the ABS heats the chamber, the PETG and PLA do not.
UNSET = {"activate_chamber_temp_control": ["0"], "chamber_temperature": ["0"]}


def project_settings(machine=MACHINE, process=PROCESS, filaments=FILAMENTS, datadir=ORCA):
    """The project's settings: the printer's and the process's, and each
    filament's per-filament lists side by side, as OrcaSlicer saves them."""
    m, p = resolve("machine", machine, datadir), resolve("process", process, datadir)
    fs = [resolve("filament", f, datadir) for f in filaments]
    out = {k: v for k, v in {**m, **p}.items() if k not in META}
    for k in sorted(set().union(*fs) - META):
        vals = []
        for f in fs:
            v = f.get(k, UNSET.get(k) or next(g[k] for g in fs if k in g))
            vals += v if isinstance(v, list) else [v]
        out[k] = vals
    # a project keeps its own filament colours, one per filament (a preset
    # only suggests one): left out, OrcaSlicer's single default overruns
    # with four filaments and the slicer crashes
    out["filament_colour"] = [(f.get("default_filament_colour") or ["#FFFFFF"])[0] or "#FFFFFF"
                              for f in fs]
    # ...and the multi-extruder bookkeeping OrcaSlicer works out when it saves
    # (its loader refuses a project without it, "Invalid configuration
    # file"): each filament's extruder variants, which filament each of those
    # belongs to, the printer's variant per extruder, and every filament on
    # the first nozzle group, as a saved project has them
    n_ext = len(m.get("nozzle_diameter", ["0.4"]))
    variants, owner = [], []
    for i, f in enumerate(fs):
        v = f.get("filament_extruder_variant") or ["Direct Drive Standard"]
        v = v if isinstance(v, list) else [v]
        variants += v
        owner += [str(i + 1)] * len(v)
    out["filament_extruder_variant"] = variants
    out["filament_self_index"] = owner
    pev = m.get("printer_extruder_variant") or ["Direct Drive Standard"] * n_ext
    out.setdefault("printer_extruder_variant", pev)
    out["extruder_variant_list"] = list(pev)
    out.setdefault("printer_extruder_id", [str(i + 1) for i in range(n_ext)])
    out.setdefault("extruder_type", ["Direct Drive"] * n_ext)
    out.setdefault("nozzle_volume_type", ["Standard"] * n_ext)
    out.setdefault("default_nozzle_volume_type", ["Standard"] * n_ext)
    out["filament_map"] = ["1"] * len(fs)
    out["filament_map_mode"] = "Auto For Flush"
    out.update({"printer_settings_id": machine, "print_settings_id": process,
                "filament_settings_id": list(filaments), "from": "project",
                "curr_bed_type": BED_TYPE,
                # the process preset's own parent, as OrcaSlicer saves it
                "inherits": json.load(open(_preset_path("process", process, datadir))).get("inherits", "")})
    return out


# --- meshes and orientation -------------------------------------------------------


def _indexed(tris):
    """Triangles (n, 3, 3) -> (vertices, faces), shared vertices merged."""
    v = tris.reshape(-1, 3)
    key = np.round(v, 5)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def _to_down(n):
    """The rotation taking the unit vector n to -z."""
    n = n / np.linalg.norm(n)
    t = np.array([0.0, 0.0, -1.0])
    v, c = np.cross(n, t), float(np.dot(n, t))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _faces(tris):
    """The convex hull's facets merged by plane: [(outward normal, how much
    of the part's own surface lies in it)]."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(tris.reshape(-1, 3))
    a = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    out = []
    for eq in np.unique(np.round(hull.equations, 3), axis=0):
        n, off = eq[:3] / np.linalg.norm(eq[:3]), eq[3]
        on = (np.abs(tris @ n + off).max(axis=1) < 0.05) & (nrm @ n > 0.99)
        out.append((n, float(a[on].sum())))
    return out


def _side_face_down(tris):
    """A flat part on its side: of the flat faces square to its biggest, the
    biggest down, so the biggest stands as a wall."""
    f = _faces(tris)
    n1 = max(f, key=lambda t: t[1])[0]
    return _to_down(max((t for t in f if abs(float(n1 @ t[0])) < 0.1), key=lambda t: t[1])[0])


def _flat_face_down(tris):
    """The rotation that puts the part's biggest flat face on the bed: the
    convex hull's facets merged by plane, the one with the most of the
    part's own surface in it face down (the hardware is placed tilted in the
    airframe, so its flat faces are not on an axis)."""
    from scipy.spatial import ConvexHull
    v = tris.reshape(-1, 3)
    hull = ConvexHull(v)
    a = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    best, score = None, -1.0
    for eq in np.unique(np.round(hull.equations, 3), axis=0):
        n, off = eq[:3] / np.linalg.norm(eq[:3]), eq[3]
        # the part's own faces lying in that plane, facing out of it
        on = (np.abs(tris @ n + off).max(axis=1) < 0.05) & (nrm @ n > 0.99)
        s_ = float(a[on].sum())
        if s_ > score:
            best, score = n, s_
    return _to_down(best)


def _box(lo, hi):
    """A box's triangles, outward-facing."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(f)]


def fin_box(d, side):
    """The winglet's straight fin in the CAD frame (mm, x forward, y left, z
    up), as a box with a little margin, or None: from where the blend ends to
    the fin's tip (the config's winglet stations)."""
    from sim import wing_mesh
    st = wing_mesh.winglet_stations(d)
    if st is None:
        return None
    k = slice(len(st["u"]) - 2, None)               # blend end and the fin's tip
    half_t = 0.5 * float(np.max(st["tc"][k] * st["chord"][k])) * 1e3 + 1.0
    y = st["y"][k] * 1e3
    x0 = -float(np.max(st["le"][k] + st["chord"][k])) * 1e3 - 1.0
    x1 = -float(np.min(st["le"][k])) * 1e3 + 1.0
    z0 = float(np.min(st["z"][k])) * 1e3 - 3.0
    z1 = float(np.max(st["z"][k])) * 1e3 - 1.0
    ya, yb = float(np.min(y)) - half_t, float(np.max(y)) + half_t
    sgn = -1.0 if side > 0 else 1.0                  # the right wing is -y
    ys = sorted((sgn * ya, sgn * yb))
    return _box((x0, ys[0], z0), (x1, ys[1], z1))


def _obb_box(b, grow=BLOCKER_GROW):
    """An oriented box from cavities.json (wing_cad._obb), its triangles,
    CAD frame."""
    c, ax, h = (np.asarray(b[k], float) for k in ("center", "axes", "half"))
    h = h + grow
    t = _box(-h, h).reshape(-1, 3)
    return (c + t @ ax).reshape(-1, 3, 3)


def _rz(deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])


def inboard_down(d, side):
    """An elevon on its inboard end face (the servo's side): the face is
    square to the hinge axis, so the axis goes vertical, outboard up, and the
    chord (square to the axis in plan, forward) along X."""
    from sim.wing_cad import hinge_frame
    _, a, aft, *_ = hinge_frame(d, side)
    R = _to_down(-a)
    c = R @ -aft
    return _rz(-np.degrees(np.arctan2(c[1], c[0]))) @ R


def fin_thickness(d, side):
    """The winglet fin's thickness direction, CAD frame: square to its
    curve in the y-z plane (wing_mesh.winglet_station's "up")."""
    from sim import wing_mesh
    st = wing_mesh.winglet_stations(d)
    ty, tz = st["y"][-1] - st["y"][-2], st["z"][-1] - st["z"][-2]
    up = np.array([-tz, ty]) / np.hypot(ty, tz)            # (out, up)
    return np.array([0.0, -up[0] if side > 0 else up[0], up[1]])


def honeycomb_for(R, thickness):
    """The infill for a volume whose thickness R turns to the bed: the
    lateral honeycomb along it across the bed, or, where it stands nearer
    vertical than flat, the plain honeycomb's vertical prisms.  Returns
    (settings, how far the prisms are off the thickness, deg)."""
    a, tilt = lateral_direction(R, thickness)
    if tilt > 45.0:
        return {"sparse_infill_pattern": "honeycomb"}, 90.0 - tilt
    return {"sparse_infill_pattern": "lateral-honeycomb", "infill_direction": f"{a:.1f}"}, tilt


def lateral_direction(R, thickness):
    """(infill direction, deg, and how far the prisms tilt off the
    thickness, deg) for a volume whose thickness, CAD frame, R turns to the
    bed: the lateral honeycomb's prisms lie along its lines, square to the
    infill direction, so the direction is the thickness's across the bed,
    less 90."""
    t = R @ (thickness / np.linalg.norm(thickness))
    a = np.degrees(np.arctan2(t[1], t[0]))
    return (a - 90.0) % 180.0, float(np.degrees(np.arcsin(min(1.0, abs(t[2])))))


LAYOUTS = os.path.join(ROOT, "sim", "orca_layouts")
_NS3 = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
        "p": "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"}


def _xform(s):
    """A 3MF transform attribute (row-vector 3x4) as a 4x4 acting on columns."""
    v = [float(x) for x in s.split()]
    M = np.eye(4)
    M[:3, :3] = np.array(v[:9]).reshape(3, 3).T
    M[:3, 3] = v[9:12]
    return M


def read_saved(path):
    """A project as OrcaSlicer saved it: {part name: (its own mesh's vertices
    on the bed, in its file's order; its plate)}, and the prime towers'
    positions."""
    z = zipfile.ZipFile(path)
    root = ET.fromstring(z.read("3D/3dmodel.model"))
    m_, p_ = "{%s}" % _NS3["m"], "{%s}" % _NS3["p"]
    files = {}

    def verts(sub, oid):
        if sub not in files:
            files[sub] = {o.get("id"): o for o in ET.fromstring(z.read(sub.lstrip("/"))).iter(m_ + "object")}
        return np.array([[float(v.get(a)) for a in "xyz"] for v in files[sub][oid].iter(m_ + "vertex")])
    objs = {o.get("id"): o for o in root.iter(m_ + "object")}
    cfg = z.read("Metadata/model_settings.config").decode()
    names, plates = {}, {}
    for m in re.finditer(r'<object id="(\d+)">(.*?)</object>', cfg, re.S):
        n = re.search(r'key="name" value="([^"]*)"', m.group(2))
        names[m.group(1)] = n.group(1) if n else m.group(1)
    for m in re.finditer(r'<plate>(.*?)</plate>', cfg, re.S):
        pid = int(re.search(r'key="plater_id" value="(\d+)"', m.group(1)).group(1))
        for oid in re.findall(r'key="object_id" value="(\d+)"', m.group(1)):
            plates[oid] = pid
    out = {}
    for it in root.iter(m_ + "item"):
        oid = it.get("objectid")
        Mi = _xform(it.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0"))
        c = next(objs[oid].iter(m_ + "component"))     # the part itself comes first
        M = Mi @ _xform(c.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0"))
        v = verts(c.get(p_ + "path"), c.get("objectid"))
        out[names.get(oid, oid)] = (v @ M[:3, :3].T + M[:3, 3], plates.get(oid, 1))
    st = json.loads(z.read("Metadata/project_settings.config"))
    tower = list(zip(*(map(float, st.get(k, [])) for k in ("wipe_tower_x", "wipe_tower_y"))))
    return out, tower


def learn(saved, items, material, source):
    """The layout of a hand-arranged project: each part's turn from how this
    module lays it (Kabsch on the same mesh: OrcaSlicer keeps its vertices
    in the order written), its box's centre on the bed and its plate, and
    the prime towers.  Written to sim/orca_layouts/<material>.json."""
    placed, tower = read_saved(saved)
    out = {"source": os.path.basename(source), "parts": {}, "tower": tower}
    for it in items:
        if it["name"] not in placed:
            continue
        a = _indexed(it["volumes"][0][1])[0]
        b, plate = placed[it["name"]]
        if len(a) != len(b):
            print(f"{it['name']}: the saved mesh is not this one ({len(b)} vertices, {len(a)} here); skipped")
            continue
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        err = float(np.abs((a - ca) @ R.T - (b - cb)).max())
        if err > 0.05:
            print(f"{it['name']}: the saved part is not a turn of this one (off by {err:.2f} mm); skipped")
            continue
        lo, hi = b.min(0), b.max(0)
        out["parts"][it["name"]] = {"R": np.round(R, 9).tolist(),
                                    "xy": [float(0.5 * (lo[0] + hi[0])), float(0.5 * (lo[1] + hi[1]))],
                                    "plate": int(plate)}
    os.makedirs(LAYOUTS, exist_ok=True)
    path = os.path.join(LAYOUTS, f"{material}.json")
    json.dump(out, open(path, "w"), indent=1)
    return path, out


def parts(d, cad_dir, plating=PLATING["lwpla"], layout=None):
    """[{name, plate, volumes: [(subtype, triangles, settings)], settings,
    extruder}], each turned to how it prints and centred on its own box, on
    its plate by ``plating`` (a PLATING entry)."""
    out = []
    renumber, by_object, _, hw_extruder, airframe_extruder = plating
    path = os.path.join(cad_dir, "cavities.json")
    cavities = json.load(open(path)) if os.path.exists(path) else {}
    tips = os.path.exists(os.path.join(cad_dir, "wingtip_right.stl"))
    for name, (plate, R, infill, has_fin) in PARTS.items():
        # the winglet is on the tip, where the panel is cut there
        has_fin = has_fin and (name.startswith("wingtip") or not tips)
        plate = renumber.get(plate, plate)
        path = os.path.join(cad_dir, f"{name}.stl")
        if not os.path.exists(path):
            continue
        tris = comp.read_stl(path)
        hardware = R is None or (isinstance(R, str) and R == SIDEWAYS)
        side = 1 if name.endswith("right") else -1
        if isinstance(R, str) and R == SIDEWAYS:
            R = _side_face_down(tris)
        elif hardware:
            R = _flat_face_down(tris)
        elif isinstance(R, str):
            R = inboard_down(d, side)
        fixed = (layout or {}).get("parts", {}).get(name)
        if fixed is not None:
            # turned as it was by hand (learn); the plate's row turn is not added
            R = np.asarray(fixed["R"]) @ R
        part = tris @ R.T
        lo, hi = part.reshape(-1, 3).min(0), part.reshape(-1, 3).max(0)
        if fixed is None and plate in by_object and hi[0] - lo[0] > hi[1] - lo[1]:
            # narrow side along X: the one-at-a-time row runs along X
            R = _rz(90.0) @ R
            part = tris @ R.T
            lo, hi = part.reshape(-1, 3).min(0), part.reshape(-1, 3).max(0)
        if fixed is None:
            turn = _fit_bed(part)
            if turn is not None:
                R = turn @ R
                part = tris @ R.T
                lo, hi = part.reshape(-1, 3).min(0), part.reshape(-1, 3).max(0)
        settings, tilt = dict(infill), {}
        if not hardware:
            s_, tl = honeycomb_for(R, np.array([0.0, 0.0, 1.0]))
            settings.update(s_)
            tilt["wing"] = (s_, tl)
        vols = [("normal_part", part, {})]
        if has_fin:
            b = fin_box(d, side)
            if b is not None:
                s_, tl = honeycomb_for(R, fin_thickness(d, side))
                tilt["fin"] = (s_, tl)
                # inside the part's own box: a modifier reaching past it (below
                # the bed, say) has OrcaSlicer call the part off the plate
                b = np.clip(b @ R.T, lo, hi)
                vols.append(("modifier_part", b, {**s_}))
        for b in cavities.get(name, []):
            if b.get("kind") == "nacelle":
                vols.append(("modifier_part", np.clip(_obb_box(b, 0.0) @ R.T, lo, hi),
                             {**tilt.get("wing", ({}, 0))[0], **NACELLE_SETTINGS}))
                continue
            vols.append(("support_blocker", np.clip(_obb_box(b) @ R.T, lo, hi), {}))
            if b.get("kind") == "horn":
                vols.append(("modifier_part", np.clip(_obb_box(b, HORN_INFILL_GROW) @ R.T, lo, hi),
                             {**tilt["wing"][0], **HORN_INFILL}))
        # centred on its own box, as OrcaSlicer keeps its objects (the
        # instance carries it up to the bed)
        shift = -0.5 * (lo + hi)
        vols = [(t, tr + shift, s) for t, tr, s in vols]
        out.append({"name": name, "plate": plate, "volumes": vols, "size": hi - lo,
                    "blockers": sum(t == "support_blocker" for t, _, _ in vols),
                    "settings": settings, "tilt": tilt,
                    "extruder": hw_extruder if hardware else airframe_extruder,
                    **({"fixed": fixed} if fixed is not None else {})})
    return out


BED_FIT_MARGIN = 10.0     # mm, left round a part that only fits the bed turned


def _fit_bed(part):
    """The least turn about the vertical that fits a part longer than the bed
    on it (the nose split's rest spans more than the bed's side, and fits
    across its diagonal), or None if it fits as it is or nowhere."""
    xy = part.reshape(-1, 3)[:, :2]
    xy = xy[ConvexHull(xy).vertices]
    room = np.asarray(BED) - BED_FIT_MARGIN
    fits = lambda p: np.all(p.max(0) - p.min(0) <= room)
    if fits(xy):
        return None
    for deg in np.arange(0.5, 90.0, 0.5):
        if fits(xy @ _rz(deg)[:2, :2].T):
            return _rz(deg)
    return None


def arrange(items, spacing=SPACING):
    """Positions on one plate (bed mm) and whether each part is turned 90 deg
    about the vertical, {i: (x, y, turned)}: shelves along x, ``spacing``
    apart, each part into the first shelf it fits, turned if that fits it
    lower; the longest first, the whole block centred on the bed.  (A turn is
    the instance's, so the infill, aligned to the model, turns with it.)"""
    def pack(order, prefer_low):
        shelves, pos = [], {}               # shelf: [y, height, x used]
        for i in order:
            w0, h0 = items[i]["size"][:2]
            opts = [(w0, h0, False), (h0, w0, True)]
            if prefer_low:
                opts.sort(key=lambda o: o[1])
            done = False
            for sh in shelves:
                for w, h, t in opts:
                    if h <= sh[1] and sh[2] + w <= BED[0]:
                        pos[i] = (sh[2] + 0.5 * w, sh[0] + 0.5 * h, t, w, h)
                        sh[2] += w + spacing
                        done = True
                        break
                if done:
                    break
            if not done:
                y = shelves[-1][0] + shelves[-1][1] + spacing if shelves else 0.0
                w, h, t = opts[0]
                pos[i] = (0.5 * w, y + 0.5 * h, t, w, h)
                shelves.append([y, h, w + spacing])
        xs = [p[0] + s * 0.5 * p[3] for p in pos.values() for s in (-1, 1)]
        ys = [p[1] + s * 0.5 * p[4] for p in pos.values() for s in (-1, 1)]
        if max(xs) - min(xs) > BED[0] or max(ys) - min(ys) > BED[1]:
            return None
        cx, cy = 0.5 * (BED[0] - (max(xs) + min(xs))), 0.5 * (BED[1] - (max(ys) + min(ys)))
        return {i: (p[0] + cx, p[1] + cy, p[2]) for i, p in pos.items()}

    n = range(len(items))
    for key in (lambda i: -items[i]["size"][0], lambda i: -max(items[i]["size"][:2]),
                lambda i: -min(items[i]["size"][:2])):
        for prefer_low in (False, True):
            out = pack(sorted(n, key=key), prefer_low)
            if out is not None:
                return out
    raise ValueError("the parts do not fit one plate")


def arrange_row(items, gap):
    """Positions on one plate (bed mm) for parts printed one at a time: in a
    row along X in the order given, gap apart, centred on the bed."""
    w = [it["size"][0] for it in items]
    total = sum(w) + gap * (len(items) - 1)
    if total > BED[0] or max(it["size"][1] for it in items) > BED[1]:
        raise ValueError(f"one at a time, {[it['name'] for it in items]} need {total:.0f} mm of the "
                         f"{BED[0]:.0f} mm bed")
    x, out = 0.5 * (BED[0] - total), {}
    for i, wi in enumerate(w):
        out[i] = (x + 0.5 * wi, 0.5 * BED[1])
        x += wi + gap
    return out


def _columns(n):
    """OrcaSlicer's compute_colum_count."""
    v = np.sqrt(n)
    r = round(v)
    return int(r + 1 if v > r else r)


# --- the 3mf ------------------------------------------------------------------------


NS = ('xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
      'xmlns:BambuStudio="http://schemas.bambulab.com/package/2021" '
      'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" requiredextensions="p"')
MODEL_REL = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"


def _mesh_xml(oid, tris):
    v, f = _indexed(tris)
    vs = "".join(f'     <vertex x="{a:.6f}" y="{b:.6f}" z="{c:.6f}"/>\n' for a, b, c in v)
    fs = "".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in f)
    return (f'  <object id="{oid}" p:UUID="{uuid.uuid4()}" type="model">\n   <mesh>\n    <vertices>\n{vs}'
            f'    </vertices>\n    <triangles>\n{fs}    </triangles>\n   </mesh>\n  </object>\n')


def _orca_version(datadir=ORCA):
    """The version of the OrcaSlicer that last ran on this configuration (it
    tags the project as its own, not a BambuStudio one)."""
    import re
    try:
        m = re.search(r'"version":\s*"([^"]+)"', open(os.path.join(datadir, "OrcaSlicer.conf")).read())
        return m.group(1) if m else "2.4.2"
    except OSError:
        return "2.4.2"


def _overflow(items, by_object, names, airframe_extruder, brim, tower=False):
    """A layer-by-layer plate whose parts do not pack (the ABS airframe's one
    plate, once the panels were split at the tip) spills onto more plates:
    the smallest parts move first, to a new plate each time the one before
    is full, so the big airframe parts stay together.  Returns the items with
    their plates reassigned and the plate names extended."""
    items = [dict(it) for it in items]
    names = dict(names)

    def fits(group):
        if tower:                        # the prime tower's room, as write packs it
            group = group + [{"name": "prime tower", "size": np.array([*PRIME_TOWER_ROOM, 0.0]),
                              "extruder": airframe_extruder}]
        spacing = (2.0 * brim + AIRFRAME_GAP if all(it["extruder"] == airframe_extruder for it in group)
                   else SPACING)
        try:
            arrange(group, spacing)
            return True
        except ValueError:
            return False
    for pl in sorted({it["plate"] for it in items}):
        if pl in by_object:
            continue
        on = [it for it in items if it["plate"] == pl]
        if fits(on):
            continue
        base = names.get(pl, f"plate {pl}")
        moved = []                       # (the dicts hold arrays: by identity)
        for it in sorted(on, key=lambda it: float(it["size"][0] * it["size"][1])):
            if fits([x for x in on if all(x is not m for m in moved)]):
                break
            moved.append(it)
        nxt, n = max(it["plate"] for it in items) + 1, 2
        while moved:
            spill, rest = [], []
            for it in moved:
                if fits(spill + [it]):
                    spill.append(it)
                else:
                    rest.append(it)
            if not spill:
                raise ValueError(f"{moved[0]['name']} does not fit a plate on its own")
            for it in spill:
                it["plate"] = nxt
            names[nxt] = f"{base} ({n})"
            nxt, n, moved = nxt + 1, n + 1, rest
    return items, names


def _fixed_fits(items, gap):
    """Every part has a learned position, inside the bed and no nearer
    another's box than ``gap``."""
    if not items or any("fixed" not in it for it in items):
        return False
    boxes = []
    for it in items:
        (x, y), (w, h) = it["fixed"]["xy"], it["size"][:2]
        if x - 0.5 * w < -1e-6 or y - 0.5 * h < -1e-6 or x + 0.5 * w > BED[0] + 1e-6 or y + 0.5 * h > BED[1] + 1e-6:
            return False
        boxes.append((it["fixed"].get("plate", 1), x - 0.5 * w, y - 0.5 * h, x + 0.5 * w, y + 0.5 * h))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] == b[0] and a[1] < b[3] + gap and b[1] < a[3] + gap and a[2] < b[4] + gap and b[2] < a[4] + gap:
                return False
    return True


def write(path, items, settings, name, orca_version="2.4.2", plating=PLATING["lwpla"], layout=None):
    _, by_object, names, _, airframe_extruder = plating
    # one at a time, OrcaSlicer wants each part's outline grown by half the
    # toolhead's clearance radius and its brim clear of the others'
    brim = float(settings.get("brim_width", 0) or 0) if settings.get("brim_type", "no_brim") != "no_brim" else 0.0
    gap = float(settings.get("extruder_clearance_radius", 0) or 0) + 2.0 * brim + 2.0
    # as arranged by hand (learn), if every part still fits where it was:
    # boxes as close as one brim's width (the hand layout had its two joint
    # keys 14.8 mm apart, their brims run together), not closer
    as_learned = _fixed_fits(items, brim)
    if as_learned:
        items = [dict(it, plate=it["fixed"].get("plate", 1)) for it in items]
        names = dict(names)
        for pl in {it["plate"] for it in items}:
            names.setdefault(pl, f"plate {pl}")
    else:
        if layout and layout.get("parts"):
            print("the learned positions do not fit these parts: packed instead (the learned turns kept)")
        items, names = _overflow(items, by_object, names, airframe_extruder, brim,
                                 str(settings.get("enable_prime_tower", "0")) == "1")
    plates = sorted({it["plate"] for it in items})
    cols = _columns(len(plates))
    stride = (BED[0] * (1 + PLATE_GAP), BED[1] * (1 + PLATE_GAP))
    placed = {}
    tower = str(settings.get("enable_prime_tower", "0")) == "1"
    tower_xy = []
    for k, pl in enumerate(plates):
        on = [i for i, it in enumerate(items) if it["plate"] == pl]
        on_ = [items[i] for i in on]
        if tower and pl not in by_object:
            # its room, packed like a part (the last one in on_)
            on_ = on_ + [{"name": "prime tower", "size": np.array([*PRIME_TOWER_ROOM, 0.0]),
                          "extruder": airframe_extruder}]
        if as_learned:
            xy = [(*it["fixed"]["xy"], False) for it in on_[:len(on)]]
            tw_ = (layout.get("tower") or [])
            if tower and pl not in by_object:
                # the tower where it was (its corner, as wipe_tower_x/y keep it)
                t = tw_[k] if k < len(tw_) else (tw_[0] if tw_ else (7.5, 86.0))
                tw = float(settings.get("prime_tower_width", 35))
                xy.append((t[0] + 0.5 * tw, t[1] + 0.5 * PRIME_TOWER_DEPTH, False))
        elif pl in by_object:
            xy = arrange_row(on_, gap)
        elif all(it["extruder"] == airframe_extruder for it in on_):
            # one material layer by layer: both parts' brims and their tree
            # support's spread between them, or OrcaSlicer finds their paths
            # in conflict and will not slice
            xy = arrange(on_, 2.0 * brim + AIRFRAME_GAP)
        else:
            xy = arrange(on_)
        ox, oy = (k % cols) * stride[0], -(k // cols) * stride[1]
        if tower and pl not in by_object:
            tx, ty, turned = xy[len(on)]      # the room's centre, plate frame
            tw = float(settings.get("prime_tower_width", 35))
            if turned:                        # the room turned: the tower does not
                raise ValueError("the prime tower's room was turned on the plate")
            tower_xy.append((tx - 0.5 * tw, ty - 0.5 * PRIME_TOWER_DEPTH))
        elif tower:
            tower_xy.append((0.5 * BED[0], 0.5 * BED[1]))
        for j, i in enumerate(on):
            placed[i] = (ox + xy[j][0], oy + xy[j][1], len(xy[j]) > 2 and xy[j][2])
    # the object list in plate order and, within a plate, left to right: one
    # at a time, OrcaSlicer prints in the list's order
    order = sorted(range(len(items)), key=lambda i: (items[i]["plate"], placed[i][0]))
    items = [items[i] for i in order]
    placed = {j: placed[i] for j, i in enumerate(order)}

    if tower:
        settings = {**settings, "wipe_tower_x": [f"{x:.2f}" for x, _ in tower_xy],
                    "wipe_tower_y": [f"{y:.2f}" for _, y in tower_xy]}

    z = zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED)
    z.writestr("[Content_Types].xml",
               '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
               ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
               ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
               ' <Default Extension="png" ContentType="image/png"/>\n'
               ' <Default Extension="gcode" ContentType="text/x.gcode"/>\n</Types>\n')
    z.writestr("_rels/.rels",
               '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
               f' <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="{MODEL_REL}"/>\n</Relationships>\n')
    objs, build, rels, cfg, oids = [], [], [], [], []
    # every id in the package is one namespace: each volume's mesh gets its
    # own, then its object the next (as OrcaSlicer numbers them)
    nid = 0
    for i, it in enumerate(items):
        vids = list(range(nid + 1, nid + 1 + len(it["volumes"])))
        oid = nid = vids[-1] + 1
        oids.append(oid)
        sub = f"3D/Objects/{it['name']}_{oid}.model"
        meshes = "".join(_mesh_xml(vid, tr) for vid, (_, tr, _) in zip(vids, it["volumes"]))
        z.writestr(sub, f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {NS}>\n'
                        f' <metadata name="BambuStudio:3mfVersion">1</metadata>\n <resources>\n{meshes} </resources>\n'
                        ' <build/>\n</model>\n')
        rels.append(f' <Relationship Target="/{sub}" Id="rel-{i + 1}" Type="{MODEL_REL}"/>\n')
        comps = "".join(f'    <component p:path="/{sub}" objectid="{vid}" p:UUID="{uuid.uuid4()}" '
                        f'transform="1 0 0 0 1 0 0 0 1 0 0 0"/>\n' for vid in vids)
        objs.append(f'  <object id="{oid}" p:UUID="{uuid.uuid4()}" type="model">\n   <components>\n{comps}'
                    '   </components>\n  </object>\n')
        x, y, turned = placed[i]
        rot = "0 1 0 -1 0 0 0 0 1" if turned else "1 0 0 0 1 0 0 0 1"
        build.append(f'  <item objectid="{oid}" p:UUID="{uuid.uuid4()}" transform="{rot} '
                     f'{x:.4f} {y:.4f} {0.5 * it["size"][2]:.4f}" printable="1"/>\n')
        meta = "".join(f'    <metadata key="{k}" value="{escape(str(v))}"/>\n' for k, v in it["settings"].items())
        partx = ""
        for vid, (sub_t, _, s) in zip(vids, it["volumes"]):
            pname = {"normal_part": it["name"], "support_blocker": f"{it['name']} no support"}.get(
                sub_t, f"{it['name']} " + ("nacelle" if s.get("wall_loops")
                                          else "horn infill" if s.get("sparse_infill_density") else "fin"))
            pmeta = "".join(f'      <metadata key="{k}" value="{escape(str(val))}"/>\n' for k, val in s.items())
            partx += (f'    <part id="{vid}" subtype="{sub_t}">\n      <metadata key="name" value="{pname}"/>\n'
                      '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
                      f'{pmeta}      <mesh_stat edges_fixed="0" degenerate_facets="0" facets_removed="0" '
                      'facets_reversed="0" backwards_edges="0"/>\n    </part>\n')
        cfg.append(f'  <object id="{oid}">\n    <metadata key="name" value="{it["name"]}"/>\n'
                   f'    <metadata key="extruder" value="{it["extruder"]}"/>\n{meta}{partx}  </object>\n')
    z.writestr("3D/3dmodel.model",
               f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" {NS}>\n'
               ' <metadata name="Application">BambuStudio-02.08.01.55</metadata>\n'
               f' <metadata name="OrcaSlicer">{orca_version}</metadata>\n'
               ' <metadata name="BambuStudio:3mfVersion">1</metadata>\n'
               f' <metadata name="Title">{escape(name)}</metadata>\n'
               f' <resources>\n{"".join(objs)} </resources>\n <build p:UUID="{uuid.uuid4()}">\n{"".join(build)} </build>\n</model>\n')
    z.writestr("3D/_rels/3dmodel.model.rels",
               '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
               + "".join(rels) + '</Relationships>\n')
    for k, pl in enumerate(plates):
        inst = "".join(f'    <model_instance>\n      <metadata key="object_id" value="{oids[i]}"/>\n'
                       f'      <metadata key="instance_id" value="0"/>\n'
                       f'      <metadata key="identify_id" value="{100 + i}"/>\n    </model_instance>\n'
                       for i, it in enumerate(items) if it["plate"] == pl)
        seq = '    <metadata key="print_sequence" value="{}"/>\n'.format("by object" if pl in by_object else "by layer")
        label = names.get(pl, "")
        cfg.append(f'  <plate>\n    <metadata key="plater_id" value="{k + 1}"/>\n'
                   f'    <metadata key="plater_name" value="{label}"/>\n'
                   f'    <metadata key="locked" value="false"/>\n{seq}{inst}  </plate>\n')
    z.writestr("Metadata/model_settings.config",
               '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n' + "".join(cfg) + '</config>\n')
    z.writestr("Metadata/project_settings.config", json.dumps(settings, indent=4))
    z.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wing", help="the sim config the CAD was made from, sim/wings/<name>.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--datadir", default=ORCA, help="OrcaSlicer's configuration directory")
    ap.add_argument("--learn", metavar="SAVED.3mf", default=None,
                    help="learn the layout of a project arranged by hand, for this material, then write")
    ap.add_argument("--no-layout", action="store_true", help="ignore the material's learned layout")
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.wing))[0]
    d = json.load(open(args.wing))
    cad = os.path.join(ROOT, "sim", "cad_out", name)
    material = d.get("material") or "lwpla"
    plating = PLATING[material]
    if args.learn:
        path, lay = learn(args.learn, parts(d, cad, plating), material, args.learn)
        print(f"learned {len(lay['parts'])} parts' turns and places from {args.learn}: {os.path.relpath(path, ROOT)}")
    lp = os.path.join(LAYOUTS, f"{material}.json")
    layout = None if args.no_layout or not os.path.exists(lp) else json.load(open(lp))
    items = parts(d, cad, plating, layout)
    out = args.out or os.path.join(cad, f"{name}.3mf")
    process, filaments, k_air = presets(d.get("material"))
    settings = project_settings(process=process, filaments=filaments, datadir=args.datadir)
    settings.update(SUPPORT_INTERFACE.get(d.get("material"), {}))
    settings.update(PRIME_TOWER.get(d.get("material"), {}))
    write(out, items, settings, name, _orca_version(args.datadir), plating, layout)
    for it in items:
        sx, sy, sz = it["size"]
        tl = "".join(f"  {k}: {s_['sparse_infill_pattern']}"
                     + (f" at {float(s_['infill_direction']):.0f} deg" if "infill_direction" in s_ else "")
                     + f" (prisms {t_:.0f} deg off its thickness)"
                     for k, (s_, t_) in it["tilt"].items())
        print(f"plate {it['plate']}  {it['name']:18s} {sx:6.1f} x {sy:6.1f} x {sz:6.1f} mm  "
              f"{tl if tl else it['settings'].get('sparse_infill_pattern') or 'the process defaults'}"
              + (f"  {it['blockers']} support blocker(s)" if it["blockers"] else ""))
    print(f"{process}, {filaments[k_air - 1]} on extruder {k_air}")
    if "support_interface_filament" in settings:
        k = int(settings["support_interface_filament"])
        print(f"support interface in {filaments[k - 1]} on extruder {k}")
    print(f"wrote {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
