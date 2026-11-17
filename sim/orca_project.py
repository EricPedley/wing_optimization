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
  orientation every airframe part stands span-vertical, its sections in the
              bed's plane: the centre piece on a joint face, the wing panels on
              their joint face (winglet up; the hinge's outboard pivot is a
              recess in the panel, opening down), the elevons on their inboard
              end, the servo's side (square to the hinge, so the hinge axis
              vertical; the outboard pivot cone up), with plenty of tree
              support (SUPPORT).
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

The settings are your presets, resolved through their inheritance from the
OrcaSlicer configuration directory (the printer, the LW-PLA process and the
four filaments, as your last wing project had them); everything they do not
set takes OrcaSlicer's defaults when it opens the project.
"""

import argparse
import glob
import json
import os
import uuid
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from sim import components as comp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORCA = os.path.expanduser("~/.config/OrcaSlicer")
MACHINE = "Flashforge Creator 5 Pro 0.4 nozzle - Copy"
PROCESS = "0.20mm LWPLA Standard @FF C5 - Copy"
FILAMENTS = ["Polymaker LW PLA @FF C5P", "Bambu Support For PLA @System",
             "Flashforge PETG Pro @FF C5P - Copy", "Flashforge PETG Pro @FF C5P"]
AIRFRAME_EXTRUDER, HARDWARE_EXTRUDER = 1, 4
BED_TYPE = "Textured PEI Plate"     # PETG will not go on the default cool plate

BED = (256.0, 256.0)
PLATE_GAP = 1.0 / 5.0       # OrcaSlicer's LOGICAL_PART_PLATE_GAP: plates sit a fifth apart
SPACING = 14.0              # between parts on a plate: brim ears (10 mm) and room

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
# A part printed in spiral vase mode (--vase): what OrcaSlicer's own vase-mode
# dialog sets on each object (PartPlate::set_vase_mode_related_object_config),
# and the gap closing off, or the slicer closes the slits the structure is
# modelled as (sim.vase)
VASE_OBJECT = {"wall_loops": "1", "top_shell_layers": "0", "sparse_infill_density": "0%",
               "enable_support": "0", "enforce_support_layers": "0", "detect_thin_wall": "0",
               "timelapse_type": "0", "overhang_reverse": "0", "slice_closing_radius": "0"}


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
INBOARD_DOWN = "inboard down"     # an elevon: its inboard end face, square to the hinge, on the bed

# part: (plate, rotation (or None to lay it on its biggest face, or
# INBOARD_DOWN), its infill, whether a winglet fin gets its own)
PARTS = {
    "fuselage": (1, LEFT_UP, LATERAL, False),
    "elevon_right": (2, INBOARD_DOWN, LATERAL, False),
    "elevon_left": (2, INBOARD_DOWN, LATERAL, False),
    "wing_right": (3, RIGHT_UP, LATERAL, True),
    "wing_left": (3, LEFT_UP, LATERAL, True),
    "servo_cover_right": (4, None, HARDWARE, False), "servo_cover_left": (4, None, HARDWARE, False),
    "fc_plate": (4, None, HARDWARE, False), "battery_clip": (4, None, HARDWARE, False),
    "motor_mount_right": (4, None, HARDWARE, False), "motor_mount_left": (4, None, HARDWARE, False),
    "joint_key_right": (4, None, HARDWARE, False), "joint_key_left": (4, None, HARDWARE, False),
}
PLATE_NAMES = {1: "centre piece", 2: "elevons", 3: "wing panels", 4: "hardware (PETG)"}
# one part at a time, left to right (the LW-PLA); the rest layer by layer
BY_OBJECT = {1, 2, 3}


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


def project_settings(machine=MACHINE, process=PROCESS, filaments=FILAMENTS, datadir=ORCA):
    """The project's settings: the printer's and the process's, and each
    filament's per-filament lists side by side, as OrcaSlicer saves them."""
    m, p = resolve("machine", machine, datadir), resolve("process", process, datadir)
    fs = [resolve("filament", f, datadir) for f in filaments]
    out = {k: v for k, v in {**m, **p}.items() if k not in META}
    for k in sorted(set().union(*fs) - META):
        vals = []
        for f in fs:
            v = f.get(k, next(g[k] for g in fs if k in g))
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


def parts(d, cad_dir, vase_parts=(), settings=None):
    """[{name, plate, volumes: [(subtype, triangles, settings)], settings,
    extruder}], each turned to how it prints and centred on its own box.
    Each of ``vase_parts`` is worked by sim.vase into the layer stack spiral
    vase mode prints, on a plate of its own (spiral mode prints one object
    at a time, and an elevon standing is taller than the gantry's rod
    clears)."""
    out = []
    n_vase = 0
    for name, (plate, R, infill, has_fin) in PARTS.items():
        path = os.path.join(cad_dir, f"{name}.stl")
        if not os.path.exists(path):
            continue
        tris = comp.read_stl(path)
        hardware = R is None
        side = 1 if name.endswith("right") else -1
        if hardware:
            R = _flat_face_down(tris)
        elif isinstance(R, str):
            R = inboard_down(d, side)
        part = tris @ R.T
        lo, hi = part.reshape(-1, 3).min(0), part.reshape(-1, 3).max(0)
        if plate in BY_OBJECT and hi[0] - lo[0] > hi[1] - lo[1]:
            # narrow side along X: the one-at-a-time row runs along X
            R = _rz(90.0) @ R
            part = tris @ R.T
            lo, hi = part.reshape(-1, 3).min(0), part.reshape(-1, 3).max(0)
        if name in vase_parts:
            out.append(_vase_item(name, part, plate + 0.1 * (n_vase + 1), settings or {}))
            n_vase += 1
            continue
        settings_, tilt = dict(infill), {}
        if not hardware:
            s_, tl = honeycomb_for(R, np.array([0.0, 0.0, 1.0]))
            settings_.update(s_)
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
        # centred on its own box, as OrcaSlicer keeps its objects (the
        # instance carries it up to the bed)
        shift = -0.5 * (lo + hi)
        vols = [(t, tr + shift, s) for t, tr, s in vols]
        out.append({"name": name, "plate": plate, "volumes": vols, "size": hi - lo,
                    "settings": settings_, "tilt": tilt,
                    "extruder": HARDWARE_EXTRUDER if hardware else AIRFRAME_EXTRUDER})
    return out


def _first(v, default):
    v = v[0] if isinstance(v, list) else v
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _vase_item(name, part, plate, settings):
    """One part as sim.vase's layer stack, cut at the process's own layers."""
    from sim import vase
    lw = _first(settings.get("outer_wall_line_width"), 0.42)
    b, regions, rep = vase.prepare(part, line_w=lw, layer_h=_first(settings.get("layer_height"), 0.2),
                                   first_h=_first(settings.get("initial_layer_print_height"), 0.2),
                                   bottom_layers=int(_first(settings.get("bottom_shell_layers"), 2)))
    tris = vase.stack_mesh(b, regions)
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    return {"name": name, "plate": plate, "plate_name": f"{name} (spiral vase)", "spiral": True,
            "volumes": [("normal_part", tris - 0.5 * (lo + hi), {})], "size": hi - lo,
            "settings": dict(VASE_OBJECT), "tilt": {}, "vase": rep, "extruder": AIRFRAME_EXTRUDER}


def arrange(items):
    """Positions on one plate (bed mm): shelves along x, longest first,
    the whole block centred on the bed."""
    order = sorted(range(len(items)), key=lambda i: -items[i]["size"][0])
    pos, x, y, row_h, rows = {}, 0.0, 0.0, 0.0, []
    for i in order:
        w, h = items[i]["size"][:2]
        if x > 0 and x + w > BED[0]:
            x, y, row_h = 0.0, y + row_h + SPACING, 0.0
        pos[i] = (x + 0.5 * w, y + 0.5 * h)
        x += w + SPACING
        row_h = max(row_h, h)
    xs = [pos[i][0] + s * 0.5 * items[i]["size"][0] for i in pos for s in (-1, 1)]
    ys = [pos[i][1] + s * 0.5 * items[i]["size"][1] for i in pos for s in (-1, 1)]
    cx, cy = 0.5 * (BED[0] - (max(xs) + min(xs))), 0.5 * (BED[1] - (max(ys) + min(ys)))
    if max(xs) - min(xs) > BED[0] or max(ys) - min(ys) > BED[1]:
        raise ValueError("the parts do not fit one plate")
    return {i: (p[0] + cx, p[1] + cy) for i, p in pos.items()}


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


def write(path, items, settings, name, orca_version="2.4.2"):
    plates = sorted({it["plate"] for it in items})
    cols = _columns(len(plates))
    stride = (BED[0] * (1 + PLATE_GAP), BED[1] * (1 + PLATE_GAP))
    # one at a time, OrcaSlicer wants each part's outline grown by half the
    # toolhead's clearance radius and its brim clear of the others'
    brim = float(settings.get("brim_width", 0) or 0) if settings.get("brim_type", "no_brim") != "no_brim" else 0.0
    gap = float(settings.get("extruder_clearance_radius", 0) or 0) + 2.0 * brim + 2.0
    placed = {}
    for k, pl in enumerate(plates):
        on = [i for i, it in enumerate(items) if it["plate"] == pl]
        one = pl in BY_OBJECT or any(items[i].get("spiral") for i in on)
        xy = (arrange_row if one else arrange)([items[i] for i in on], *((gap,) if one else ()))
        ox, oy = (k % cols) * stride[0], -(k // cols) * stride[1]
        for j, i in enumerate(on):
            placed[i] = (ox + xy[j][0], oy + xy[j][1])
    # the object list in plate order and, within a plate, left to right: one
    # at a time, OrcaSlicer prints in the list's order
    order = sorted(range(len(items)), key=lambda i: (items[i]["plate"], placed[i][0]))
    items = [items[i] for i in order]
    placed = {j: placed[i] for j, i in enumerate(order)}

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
        x, y = placed[i]
        build.append(f'  <item objectid="{oid}" p:UUID="{uuid.uuid4()}" transform="1 0 0 0 1 0 0 0 1 '
                     f'{x:.4f} {y:.4f} {0.5 * it["size"][2]:.4f}" printable="1"/>\n')
        meta = "".join(f'    <metadata key="{k}" value="{escape(str(v))}"/>\n' for k, v in it["settings"].items())
        partx = ""
        for vid, (sub_t, _, s) in zip(vids, it["volumes"]):
            pname = it["name"] if sub_t == "normal_part" else f"{it['name']} fin"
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
        on = [it for it in items if it["plate"] == pl]
        spiral = any(it.get("spiral") for it in on)
        seq = '    <metadata key="print_sequence" value="{}"/>\n'.format(
            "by object" if pl in BY_OBJECT or spiral else "by layer")
        if spiral:
            seq += '    <metadata key="spiral_mode" value="true"/>\n'
        label = PLATE_NAMES.get(pl) or next((it.get("plate_name") for it in on if it.get("plate_name")), "")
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
    ap.add_argument("--vase", default="", help="parts to print in spiral vase mode, comma separated "
                                               "(sim.vase), e.g. elevon_right,elevon_left")
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.wing))[0]
    d = json.load(open(args.wing))
    cad = os.path.join(ROOT, "sim", "cad_out", name)
    settings = project_settings(datadir=args.datadir)
    vase_parts = [v for v in args.vase.split(",") if v]
    unknown = set(vase_parts) - set(PARTS)
    if unknown:
        raise SystemExit(f"--vase: no such part {', '.join(sorted(unknown))}")
    items = parts(d, cad, vase_parts, settings)
    out = args.out or os.path.join(cad, f"{name}.3mf")
    write(out, items, settings, name, _orca_version(args.datadir))
    for it in items:
        if it.get("vase"):
            from sim import vase
            sx, sy, sz = it["size"]
            print(f"plate {it['plate']:.1f}  {it['name']:18s} {sx:6.1f} x {sy:6.1f} x {sz:6.1f} mm  "
                  f"spiral vase: {vase.summary(it['vase'])}")
            continue
        sx, sy, sz = it["size"]
        tl = "".join(f"  {k}: {s_['sparse_infill_pattern']}"
                     + (f" at {float(s_['infill_direction']):.0f} deg" if "infill_direction" in s_ else "")
                     + f" (prisms {t_:.0f} deg off its thickness)"
                     for k, (s_, t_) in it["tilt"].items())
        print(f"plate {it['plate']}  {it['name']:18s} {sx:6.1f} x {sy:6.1f} x {sz:6.1f} mm  "
              f"{tl if tl else it['settings'].get('sparse_infill_pattern')}")
    print(f"wrote {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
