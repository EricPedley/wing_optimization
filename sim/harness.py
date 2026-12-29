"""Every lead in an FPV wing, routed through the room the CAD leaves for it,
so placement and routing problems show before anything is printed.

    uv run --with build123d --with trimesh --with pyvista --with shapely --with rtree \
        --with networkx --with scikit-image python -m sim.harness sim/wings/fpv_lipo680_abs_v4.json [cad_dir]

Reads the parts sim.wing_cad wrote (cad_dir, default sim/cad_out/<name>/):
the printed structure, the covers and plates, and reference/ (what goes in
it).  The free space is what is inside the wing's skin (the uncut loft with
its nacelles) and outside every part and component, voxelized at PITCH.  Each
lead in LEADS, in turn, is a shortest path through it (scikit-image's MCP)
that keeps its own radius clear of everything, the leads routed before it
too, drawn a little toward the walls, where a lead lies, and kept out of
squeezes where there is a roomier way.  The motor leads are not routed: they are wing_cad's own,
in their channels (motor_wires), and only drawn.

Writes cad_dir/harness/:
  harness.png   the airframe ghosted with the components and every lead
  report.json   per lead: found or not, routed length, the room round it
                (the free radius it never gets below, past its own), the
                tight spots (where it has under TIGHT of room), its path; the
                largest free sphere along the battery lead, for the
                connector; and the crossings: where two leads (the motor
                leads too) run into each other
  voxels.png    the voxels in cuts across the cavity and in plan: what is
                free, printed, or a component

Where a lead starts and ends on a component is in ENDS, on the faces of the
component's box: the board's pads for the VTX, camera, GPS and receiver are
ASSUMED (the board's sketch has only the motor and battery pads,
airfoil_model.FC_MOTOR_PAD / FC_BATTERY_PAD); so are the leads' diameters.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PITCH = 0.35              # mm, the voxels
MARGIN = 6.0              # mm round the components, the routing box
TIGHT = 0.3               # mm of room past a lead's radius, under which it is tight
HUG = 0.6                 # the cost of a voxel this much higher where it is far from walls
SQUEEZE = 6.0             # ...and this much higher where its lead has no room past TIGHT
SNAP = 3.0                # mm a point end may move to find room for its lead
REACH = 0.8               # mm from a component's surface a lead may leave it
STRUCTURE = ("body", "nose", "fuselage", "wing_left", "wing_right", "bay_cover", "fc_plate",
             "servo_cover_left", "servo_cover_right", "vtx_cover", "antenna_cover", "dipole_plug", "gps_cover")
COMPONENTS = ("battery", "fc", "vtx", "camera", "camera_down", "gps", "lollipop",
              "vtx_coax", "dipole",
              "servo_left", "servo_right", "servo_horn_left", "servo_horn_right")
COLORS = {"battery": "#F5B041", "fc": "#1E8449", "vtx": "#8E44AD", "camera": "#2C3E50",
          "gps": "#C0392B", "lollipop": "#E74C3C", "vtx_coax": "#7B241C", "dipole": "#D35400", "servo_left": "#2471A3",
          "servo_right": "#2471A3", "motor_left": "#333333", "motor_right": "#333333"}
# The leads: (name, from, to, diameter mm).  An end is a point named in
# ends(), or (component, face): anywhere on that component (on that face of
# its box, "-x" etc., if given) -- where on the board or the VTX its pads are
# is not known, so a lead may leave them wherever it has room.
# ASSUMED diameters: silicone 28 AWG ~0.6 mm a wire, bundled; a 1.13 mm coax;
# the cell's two 22 AWG leads ~1.3 mm each.  A flat lead (the servo's ribbon,
# the cell's pair laid side by side) is routed by its thickness: what it
# needs to pass, not where it lies flat.
LEADS = (
    ("camera", ("camera", "-x"), ("fc", None), 1.4),        # 3 wires: 5 V, ground, video (to the OSD)
    ("vtx", ("vtx", None), ("fc", None), 1.6),               # 4 wires: power, ground, video, SmartAudio
    ("vtx antenna", ("vtx", None), ("lollipop", None), 1.13),   # the lollipop's coax
    ("receiver antenna", "dipole.centre", ("fc", None), 1.13),  # the T dipole's coax
    ("gps", ("gps", None), ("fc", None), 1.6),               # 4 wires
    ("battery", "battery.lead", "fc.battery", 1.3),          # two 22 AWG, side by side
    ("servo right", "servo_right.exit", ("fc", None), 0.7),   # a flat ribbon (wing_cad.SERVO_SLOT)
    ("servo left", "servo_left.exit", ("fc", None), 0.7),
)
# With the antennas as they are (sim.antenna_cad): a digital VTX, whose camera
# plugs into it; the VTX antenna's coax is modelled in the CAD, not routed.
# The board's u.FL is on its left arm, across from the battery's pads (the photo).
LEADS_ANTENNAS = (
    ("camera", ("camera", "-x"), ("vtx", "+x"), 2.6),
    ("vtx", ("vtx", "-y"), ("fc", None), 2.2),               # 4 wires: 5 V, ground, serial both ways
    ("gps", ("gps", None), ("fc", None), 1.6),
    ("receiver antenna", "dipole.leg", ("fc", "+y"), 1.05),
) + tuple(l for l in LEADS if l[0] in ("battery", "servo right", "servo left"))


def _box(m):
    return np.asarray(m.bounds, float)


def ends(d, L, meshes):
    """Every lead end the LEADS name, CAD mm."""
    from sim import wing_cad as wc
    import airfoil.airfoil_model as am
    from sim import components as comp
    b = {k: _box(m) for k, m in meshes.items()}
    mid = lambda k: 0.5 * (b[k][0] + b[k][1])
    e = {}
    fc, fm = b["fc"], mid("fc")
    e["fc.front"] = np.array([fc[1, 0], 0.0, fm[2]])
    e["fc.back"] = np.array([fc[0, 0], 0.0, fm[2]])
    e["fc.left"] = np.array([fm[0], fc[1, 1], fm[2]])
    e["fc.right"] = np.array([fm[0], fc[0, 1], fm[2]])
    e["fc.rx"] = np.array([fc[1, 0], 0.5 * fc[1, 1], fm[2]])    # ASSUMED: the u.FL by the front, left
    side = am.FC_PLUG_SIDE if L["fc"].get("plugSide") is None else L["fc"]["plugSide"]
    px, py = am.fc_pad(-L["fc"]["x"] / 1e3, am.FC_BATTERY_PAD, side)   # m aft, m left
    e["fc.battery"] = np.array([-1e3 * px, 1e3 * py, fm[2]])
    v, vm = b["vtx"], mid("vtx")
    e["vtx.back"] = np.array([v[0, 0], 0.0, vm[2]])
    e["vtx.left"] = np.array([vm[0], v[1, 1], vm[2]])
    lo = mid("lollipop")
    e["lollipop.near"] = np.array([lo[0], b["lollipop"][0, 1], lo[2]])
    c = b["camera"]
    e["camera.back"] = np.array([c[0, 0], 0.0, mid("camera")[2]])
    if "gps" in b:
        g, gm = b["gps"], mid("gps")
        e["gps.near"] = np.array([g[1, 0], gm[1], gm[2]])
    # the dipole's middle, where its arms' grooves leave the cavity
    from sim import antenna_cad as ac
    if ac.config(d):
        x, z, _ = ac.dipole_axis(d)
        e["dipole.leg"] = np.array([x + ac.DIPOLE_LEG[0] + 0.7, ac.dipole_y(d), z])
    xd = L["vtx"]["xAft"] - wc.VTX_CLEAR + wc.DIPOLE_AFT
    e["dipole.centre"] = np.array([xd, 0.0, wc._belly_z(d) + 1.0])
    bt, bm = b["battery"], mid("battery")
    # the cell's lead leaves the end nearer the board's pad
    fwd = abs(bt[1, 0] - e["fc.battery"][0]) < abs(bt[0, 0] - e["fc.battery"][0])
    e["battery.lead"] = np.array([bt[1, 0] if fwd else bt[0, 0], 0.0, bm[2]])
    T = wc.placements(d, L)
    for name, sgn in (("servo_right", 1.0), ("servo_left", -1.0)):
        Ts = np.diag([1.0, sgn, 1.0, 1.0]) @ T["servo"]
        ex, ey = comp.SERVO_WIRE_EXIT
        e[f"{name}.exit"] = wc._servo_point(Ts, (ex, ey - 1.0, 0.0))
    return e


def _grid(lo, hi):
    n = np.ceil((hi - lo) / PITCH).astype(int) + 1
    return n


def _fill(mesh, lo, shape, inside):
    """Mark the voxels whose centres are inside the closed mesh: a ray up
    each column of voxels, inside between each pair of its hits."""
    hi = lo + PITCH * (np.array(shape) - 1)
    b = mesh.bounds
    if np.any(b[1] < lo) or np.any(b[0] > hi):
        return
    i0 = np.clip(np.floor((b[0, :2] - lo[:2]) / PITCH).astype(int), 0, np.array(shape[:2]) - 1)
    i1 = np.clip(np.ceil((b[1, :2] - lo[:2]) / PITCH).astype(int), 0, np.array(shape[:2]) - 1)
    ii, jj = np.meshgrid(np.arange(i0[0], i1[0] + 1), np.arange(i0[1], i1[1] + 1), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    # a hair off the voxel centres, so no ray runs down an edge of the mesh
    org = np.c_[lo[0] + PITCH * ii + 1.3e-4, lo[1] + PITCH * jj + 0.7e-4,
                np.full(len(ii), b[0, 2] - 1.0)]
    zc = lo[2] + PITCH * np.arange(shape[2])
    step = 20000
    for k in range(0, len(org), step):
        o = org[k:k + step]
        loc, ray, _ = mesh.ray.intersects_location(o, np.tile([0.0, 0.0, 1.0], (len(o), 1)),
                                                   multiple_hits=True)
        if not len(ray):
            continue
        order = np.lexsort((loc[:, 2], ray))
        ray, z = ray[order], loc[order, 2]
        for r_ in np.unique(ray):
            hz = np.unique(np.round(z[ray == r_], 6))
            for z0, z1 in zip(hz[0::2], hz[1::2]):
                m = (zc >= z0) & (zc <= z1)
                if m.any():
                    inside[ii[k + r_], jj[k + r_], m] = True


def free_space(envelope, structure, comps, lo, hi):
    """(labels: 0 outside the skin, 1 structure, 2 a component, 3 free;
    distance from each free voxel to the nearest other, mm; each
    component's voxels, by name)."""
    from scipy import ndimage
    shape = tuple(_grid(lo, hi))
    lab = np.zeros(shape, np.uint8)
    env = np.zeros(shape, bool)
    _fill(envelope, lo, shape, env)
    lab[env] = 3
    m_ = np.zeros(shape, bool)
    for m in structure:
        _fill(m, lo, shape, m_)
    lab[m_ & env] = 1
    masks = {}
    for k, m in comps.items():
        c_ = np.zeros(shape, bool)
        _fill(m, lo, shape, c_)
        lab[c_ & env] = 2
        masks[k] = c_
    dist = ndimage.distance_transform_edt(lab == 3) * PITCH
    return lab, dist, masks


def slices(lab, lo, E, png):
    """The voxels in cuts across the cavity at the leads' ends, and in plan
    at the board's height: what is free, what is printed, what is in it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["white", "#AAB0B8", "#E59866", "#5DADE2"])
    xs = sorted({round(float(E[k][0]), 1) for k in ("camera.back", "vtx.back", "dipole.centre",
                                                     "fc.front", "fc.battery", "fc.back") if k in E})
    fig, axs = plt.subplots(2, (len(xs) + 2) // 2 + 1, figsize=(4.0 * ((len(xs) + 2) // 2 + 1), 7.5))
    axs = axs.ravel()
    ext_yz = (lo[1], lo[1] + PITCH * lab.shape[1], lo[2], lo[2] + PITCH * lab.shape[2])
    for ax, x in zip(axs, xs):
        i = int(np.clip(round((x - lo[0]) / PITCH), 0, lab.shape[0] - 1))
        ax.imshow(lab[i].T, origin="lower", extent=ext_yz, cmap=cmap, vmin=0, vmax=3,
                  interpolation="nearest")
        ax.set_xlim(-30, 30)
        ax.set_title(f"x = {x:.1f} mm (y across, z up)", fontsize=8)
    ax = axs[len(xs)]
    k = int(np.clip(round((E["fc.front"][2] - lo[2]) / PITCH), 0, lab.shape[2] - 1))
    ax.imshow(lab[:, :, k].T, origin="lower", cmap=cmap, vmin=0, vmax=3, interpolation="nearest",
              extent=(lo[0], lo[0] + PITCH * lab.shape[0], lo[1], lo[1] + PITCH * lab.shape[1]))
    ax.set_ylim(-35, 35)
    ax.set_title(f"plan at z = {E['fc.front'][2]:.1f} (the board's middle)", fontsize=8)
    for a_ in axs[len(xs) + 1:]:
        a_.axis("off")
    fig.suptitle("voxels: white outside the skin, grey printed, orange components, blue free", fontsize=10)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def _end_voxels(spec, ok, lo, E, masks, r):
    """The voxels a lead may start or end in: within SNAP of a named point,
    or within REACH of a component's surface (and past the named face of
    its box), where it has room (ok)."""
    from scipy import ndimage
    if isinstance(spec, str):
        p = np.asarray(E[spec], float)
        i = np.round((p - lo) / PITCH).astype(int)
        k = int(np.ceil(SNAP / PITCH))
        sl = tuple(slice(max(0, i[j] - k), min(ok.shape[j], i[j] + k + 1)) for j in range(3))
        sub = np.argwhere(ok[sl]) + [s_.start for s_ in sl]
        dd = np.linalg.norm(sub - i, axis=1) * PITCH
        return sub[dd <= SNAP], p
    name, face = spec
    c_ = masks[name]
    idx = np.argwhere(c_)
    i0, i1 = idx.min(0), idx.max(0)
    k = int(np.ceil((r + REACH) / PITCH)) + 1
    a0, a1 = np.maximum(i0 - k, 0), np.minimum(i1 + k + 1, ok.shape)
    sl = tuple(slice(int(u), int(v)) for u, v in zip(a0, a1))
    near = ndimage.distance_transform_edt(~c_[sl]) * PITCH <= r + REACH
    sub = np.argwhere(near & ok[sl]) + a0
    if face:
        ax, sgn = "xyz".index(face[1]), (1 if face[0] == "+" else -1)
        edge = (i1 if sgn > 0 else i0)[ax]
        sub = sub[sgn * (sub[:, ax] - edge) >= -1]
    return sub, None


def route(lab, dist, lo, E, masks, a, b, dia):
    """The shortest path from end a to end b keeping dia/2 clear: (CAD mm
    points, or None; notes)."""
    from skimage.graph import MCP_Geometric
    r = 0.5 * dia
    ok = (lab == 3) & (dist >= r)
    A, pa = _end_voxels(a, ok, lo, E, masks, r)
    B, pb = _end_voxels(b, ok, lo, E, masks, r)
    if not len(A) or not len(B):
        return None, {"why": "no room for it at " + ("its start" if not len(A) else "its end")}
    # a step costs its length, more far from walls (a lead lies on one) and
    # much more where it squeezes (under TIGHT of room): the roomy way if
    # there is one, the tight one only if it saves a lot
    room = dist - r
    cost = np.where(ok, 1.0 + HUG * np.clip((room - 0.5) / 2.0, 0.0, 1.0)
                    + SQUEEZE * np.clip((TIGHT - room) / TIGHT, 0.0, 1.0), -1.0)
    m = MCP_Geometric(cost, fully_connected=True)
    costs, _ = m.find_costs([tuple(v) for v in A])
    cb = costs[B[:, 0], B[:, 1], B[:, 2]]
    if pb is not None:                     # a point: nearest it, then cheapest
        cb = cb + 3.0 * np.linalg.norm(B * PITCH + lo - pb, axis=1) / PITCH
    if not np.isfinite(cb).any():
        return None, {"why": "no way through with its radius clear: its ends are in separate spaces"}
    j = int(np.argmin(cb))
    path = np.array(m.traceback(tuple(B[j])), float) * PITCH + lo
    if pa is not None:
        path = np.vstack([pa, path])
    if pb is not None:
        path = np.vstack([path, pb])
    return path, {}


def _smooth(p, n=3):
    q = p.copy()
    for _ in range(n):
        q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
    return q


def main(argv):
    import trimesh
    src = argv[0]
    d = json.load(open(src))
    name = os.path.splitext(os.path.basename(src))[0]
    cad = argv[1] if len(argv) > 1 else os.path.join(ROOT, "sim", "cad_out", name)
    out = os.path.join(cad, "harness")
    os.makedirs(out, exist_ok=True)
    from sim import wing_cad as wc
    import airfoil.airfoil_model as am
    am.PROP_DIAMETER = d.get("propDiameter", am.PROP_DIAMETER)
    wc.use_components(d)
    L = wc.layout(d)
    load = lambda p: trimesh.load(p) if os.path.exists(p) else None
    structure = {k: load(os.path.join(cad, f"{k}.stl")) for k in STRUCTURE}
    structure = {k: m for k, m in structure.items() if m is not None}
    comps = {k: load(os.path.join(cad, "reference", f"{k}.stl")) for k in COMPONENTS}
    comps = {k: m for k, m in comps.items() if m is not None}
    # the skin: the uncut wing with its nacelles
    wing = wc.with_nacelles(d, L, wc.wing_solid(d))
    env_path = os.path.join(out, "_envelope.stl")
    wc._bd().export_stl(wing, env_path)
    envelope = trimesh.load(env_path)
    os.remove(env_path)
    wc._SURF = (d, wing)
    E = ends(d, L, comps)
    from sim import antenna_cad as ac
    leads = LEADS_ANTENNAS if ac.config(d) else LEADS
    pts = np.array([E[e] for _, a, b, _ in leads for e in (a, b) if isinstance(e, str)])
    boxes = np.vstack([_box(m) for k, m in comps.items()] + [pts.min(0, keepdims=True),
                                                             pts.max(0, keepdims=True)])
    lo, hi = boxes.min(0) - MARGIN, boxes.max(0) + MARGIN
    print(f"routing box {np.round(lo, 1)} .. {np.round(hi, 1)} mm, {np.prod(_grid(lo, hi)) / 1e6:.1f} M voxels")
    lab, dist, masks = free_space(envelope, list(structure.values()), comps, lo, hi)
    slices(lab, lo, E, os.path.join(out, "voxels.png"))
    from scipy import ndimage
    report = {"pitch_mm": PITCH, "leads": []}
    paths = {}
    for lead, a, b, dia in leads:
        path, info = route(lab, dist, lo, E, masks, a, b, dia)
        row = {"lead": lead, "from": a if isinstance(a, str) else a[0],
               "to": b if isinstance(b, str) else b[0], "diameter_mm": dia, **(info or {})}
        if path is not None:
            # the room round it on its voxels (not the named points it was
            # snapped from at its ends), and its length smoothed as it lies
            inner = path[1:-1] if len(path) > 2 else path
            idx = np.clip(np.round((inner - lo) / PITCH).astype(int), 0, np.array(lab.shape) - 1)
            room = dist[idx[:, 0], idx[:, 1], idx[:, 2]] - 0.5 * dia
            tight = inner[room < TIGHT]
            path = _smooth(path)
            seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
            row.update(found=True, length_mm=round(float(seg.sum()), 1),
                       room_mm=round(float(room.min()), 2),
                       tight_at=[[round(float(v), 1) for v in p] for p in tight[:: max(1, len(tight) // 6)]])
            if lead == "battery":
                row["largest_free_radius_mm"] = round(float((room + 0.5 * dia).max()), 2)
            paths[lead] = (path, dia)
            # it takes its room: the next lead routes round it
            mark = _resample(path, 0.5 * PITCH)
            k = int(np.ceil(0.5 * dia / PITCH))
            ball = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1].reshape(3, -1).T
            for off in ball[np.linalg.norm(ball, axis=1) * PITCH <= 0.5 * dia]:
                ii = np.round((mark - lo) / PITCH).astype(int) + off
                ii = ii[np.all((ii >= 0) & (ii < np.array(lab.shape)), axis=1)]
                lab[ii[:, 0], ii[:, 1], ii[:, 2]] = np.where(lab[ii[:, 0], ii[:, 1], ii[:, 2]] == 3, 4,
                                                            lab[ii[:, 0], ii[:, 1], ii[:, 2]])
            dist = ndimage.distance_transform_edt(lab == 3) * PITCH
        else:
            row["found"] = False
        report["leads"].append(row)
        print(f"{lead:18s} " + (f"{row['length_mm']:6.1f} mm, room {row['room_mm']:+.2f} mm"
                                f"{', tight in ' + str(len(row['tight_at'])) + ' places' if row['tight_at'] else ''}"
                                if row.get("found") else f"NOT ROUTED: {row.get('why')}"))
    # the motor leads, wing_cad's own
    motors = []
    for sgn in (1.0, -1.0):
        motors += [np.asarray(w) for w in wc.motor_wires(d, L, sgn)]
    named = dict(paths)
    for i, m in enumerate(motors):
        named[f"motor {'right' if i < len(motors) // 2 else 'left'} {i % (len(motors) // 2)}"] = (
            m, wc.MOTOR_WIRE)
    report["crossings"] = crossings(named)
    for c in report["crossings"]:
        print(f"crossing: {c['leads'][0]} and {c['leads'][1]} at {c['at']}, "
              f"{c['overlap_mm']:.2f} mm into each other")
    for row in report["leads"]:
        if row["lead"] in paths:
            row["path"] = [[round(float(v), 2) for v in q] for q in _resample(paths[row["lead"]][0], 1.0)]
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    render(cad, structure, comps, paths, motors, E, os.path.join(out, "harness.png"))
    print(f"wrote {out}/ (harness.png, report.json)")


def _resample(p, step):
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.arange(0.0, s[-1] + 1e-9, step)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def crossings(named):
    """Where two leads (other than one motor's own three, and away from the
    ends they share at a component) come closer than their radii: they cross
    or lie on each other, in one channel or one space."""
    from scipy.spatial import cKDTree
    pts = {k: _resample(p, 0.3) for k, (p, _) in named.items() if len(p) > 1}
    out = []
    keys = sorted(pts)
    for i, a in enumerate(keys):
        ta = cKDTree(pts[a])
        for b in keys[i + 1:]:
            if a.startswith("motor") and b.startswith("motor") and a.split()[1] == b.split()[1]:
                continue
            gap = 0.5 * (named[a][1] + named[b][1])
            dd, j = ta.query(pts[b])
            hit = dd < gap - 0.05
            # not where both leave or reach the same component (the board)
            ends = np.r_[pts[a][[0, -1]], pts[b][[0, -1]]]
            far = np.min(np.linalg.norm(pts[b][:, None, :] - ends[None], axis=2), axis=1) > 4.0
            hit &= far
            if hit.any():
                k = int(np.argmin(np.where(hit, dd, np.inf)))
                out.append({"leads": [a, b], "at": [round(float(v), 1) for v in pts[b][k]],
                            "overlap_mm": round(float(gap - dd[k]), 2)})
    return out


LEAD_COLORS = ("#E67E22", "#16A085", "#C0392B", "#7D3C98", "#2E86C1", "#D4AC0D",
               "#1ABC9C", "#EC7063")


def render(cad, structure, comps, paths, motors, E, png):
    import pyvista as pv
    pv.OFF_SCREEN = True
    views = (("from below, ahead and right", (1, -0.8, -0.9), 1.0),
             ("from above, aft and left, skin ghosted", (-0.8, 0.7, 1.0), 0.15),
             ("side, skin ghosted", (0, -1, 0.05), 0.12),
             ("from below, skin ghosted", (0.0, 0.0, -1.0), 0.12),
             ("cavity from below, ahead and left, ghosted", (0.7, 0.6, -0.8), 0.12),
             ("top, ghosted", (0.0, 0.0, 1.0), 0.12))
    pl = pv.Plotter(shape=(2, 3), window_size=(2700, 1650))
    struct = {k: pv.wrap(m) for k, m in structure.items()}
    parts = {k: pv.wrap(m) for k, m in comps.items() if k != "camera_down"}
    for k in ("motor_left", "motor_right"):
        p = os.path.join(cad, "reference", f"{k}.stl")
        if os.path.exists(p):
            parts[k] = pv.read(p)
    tubes = [(pv.lines_from_points(p).tube(radius=0.5 * dia), LEAD_COLORS[i % len(LEAD_COLORS)], k)
             for i, (k, (p, dia)) in enumerate(paths.items()) if len(p) > 1
             and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > 0.1]
    mt = [pv.lines_from_points(m).tube(radius=0.42) for m in motors]
    focus = np.array([v for v in E.values()])
    for i, (label, v, op) in enumerate(views):
        pl.subplot(i // 3, i % 3)
        for k, m in struct.items():
            pl.add_mesh(m, color="#D5D8DC", opacity=op)
        for k, m in parts.items():
            pl.add_mesh(m, color=COLORS.get(k, "#7F8C8D"), opacity=1.0)
        for t, c, _ in tubes:
            pl.add_mesh(t, color=c)
        for t in mt:
            pl.add_mesh(t, color="#A04000")
        pl.add_text(label, font_size=10)
        up = (1, 0, 0) if abs(v[2]) > 0.95 else (0, 0, 1)
        pl.view_vector(v, viewup=up)
        pl.reset_camera(bounds=(*np.c_[focus.min(0) - 25, focus.max(0) + 25].ravel(),))
    pl.subplot(0, 0)
    pl.add_legend([(k, c) for _, c, k in tubes] + [("motor leads", "#A04000")], bcolor="white",
                  size=(0.3, 0.32), face="rectangle")
    pl.screenshot(png)


if __name__ == "__main__":
    main(sys.argv[1:])
