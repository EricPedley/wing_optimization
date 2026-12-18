"""The motor and servo leads as they lie in a built airframe, looked at in
3D: the wires modelled as tubes in the parts sim.wing_cad wrote to
sim/cad_out/<name>/, and views that are not the axis-aligned cuts of
sim.wing_sections.

    uv run --with build123d --with trimesh --with pyvista --with matplotlib --with shapely \\
        --with rtree --with networkx python -m sim.wire_views sim/wings/pod_abs_v4.json [--side right|left]

Writes, to sim/cad_out/<name>/wires/:

  oblique.png    the leads from angles off the axes: the motor's at the
                 nacelle (two ways), the turn, along the run and at the FC;
                 the servo's at the servo, where its slot leaves the bay's
                 wall, and along the bay's side channel
  sections.png   cuts square to the motor leads' path (normal along the
                 middle lead, tilted with it), the part grey, each lead a
                 circle: the lips that hold it show as the channel's mouth
                 narrower than the circle
  servo_sections.png  the same along the servo's lead, a flat ribbon of
                 three strands; the cell, which closes the side channel from
                 below once it is in, outlined
  report.json    at each cut, each lead's mouth (the widest gap it could
                 leave through: the part's outline nearest it on the open
                 side) against its diameter, or for the ribbon its width;
                 and the closest the servo's lead comes to the motor's

The leads are wing_cad.motor_wires and wing_cad.servo_wires, where the
design puts them (against each channel's roof, the skin the nacelled
wing's, which is rebuilt here); the sections cut the STLs as built, so a
channel that came out wrong shows as a lead in material or outside its
mouth.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCTURE = ("body", "nose", "fuselage", "wing_left", "wing_right")
WIRE_COLORS = ("#C0392B", "#F1C40F", "#2E86C1")
SERVO_COLORS = ("#6E2C00", "#E74C3C", "#F39C12")   # the servo's ribbon: brown, red, orange
WINDOW = 5.0              # mm either side of the middle lead in a section


def _meshes(cad, names):
    import trimesh
    return [trimesh.load(os.path.join(cad, f"{n}.stl")) for n in names
            if os.path.exists(os.path.join(cad, f"{n}.stl"))]


def _mesh(cad, names):
    import trimesh
    return trimesh.util.concatenate(_meshes(cad, names))


def _frame(t):
    """A section's in-plane axes for a path tangent t: across (level) and
    up (square to it and t)."""
    t = t / np.linalg.norm(t)
    across = np.cross([0.0, 0.0, 1.0], t)
    if np.linalg.norm(across) < 1e-6:
        across = np.array([0.0, 1.0, 0.0])
    across /= np.linalg.norm(across)
    up = np.cross(t, across)
    return across, up


def _plane_point(poly, o, n):
    """Where the polyline poly crosses the plane through o with normal n,
    nearest o; or None."""
    s = (poly - o) @ n
    best = None
    for k in np.nonzero(np.sign(s[:-1]) * np.sign(s[1:]) <= 0)[0]:
        if s[k] == s[k + 1]:
            continue
        f = s[k] / (s[k] - s[k + 1])
        p = poly[k] + f * (poly[k + 1] - poly[k])
        if best is None or np.linalg.norm(p - o) < np.linalg.norm(best - o):
            best = p
    return best


def _mouth(mat, c, wire_d, reach=2.5):
    """The widest way out for a lead of diameter wire_d centred at c in a
    section whose material is mat (shapely): over the directions a ray from
    c gets out along (no material within ``reach``), the narrowest free
    width across the ray on its way; 0 if it is shut in.  A lead is held if
    this is less than its diameter."""
    from shapely.geometry import Point
    from shapely.prepared import prep
    pm = prep(mat)
    r0 = 0.5 * wire_d
    best = 0.0
    for q in np.radians(np.arange(0.0, 360.0, 4.0)):
        u = np.array([np.cos(q), np.sin(q)])
        v = np.array([-u[1], u[0]])
        ds = np.arange(0.05, reach, 0.05)
        if any(pm.contains(Point(*(c + u * t_))) for t_ in ds):
            continue
        widths = []
        for t_ in np.arange(r0 * 0.5, r0 + 1.5, 0.1):
            p = c + u * t_
            span = []
            for sgn_ in (-1.0, 1.0):
                w_ = 0.0
                while w_ < 1.5 and not pm.contains(Point(*(p + sgn_ * v * (w_ + 0.02)))):
                    w_ += 0.02
                span.append(w_)
            widths.append(sum(span))
        best = max(best, min(widths))
    return best


def _ribbon_mouth(mat, c, across, reach=3.0):
    """The way out for a flat ribbon centred at c lying along ``across`` (in
    the section): of the two ways square to its face, those a ray from c
    gets out along (no material within ``reach``), the narrowest free width
    along ``across`` it passes on the way, the widest of them; 0 if it is
    shut in.  Held if that is narrower than the ribbon is wide (it cannot
    turn edge-on in a slot shallower than it is wide)."""
    from shapely.geometry import Point
    from shapely.prepared import prep
    pm = prep(mat)
    w = np.asarray(across, float)
    w /= np.linalg.norm(w)
    best = 0.0
    for u in (np.array([-w[1], w[0]]), np.array([w[1], -w[0]])):
        ts = np.arange(0.0, reach, 0.05)
        if any(pm.contains(Point(*(c + u * t_))) for t_ in ts):
            continue
        widths = []
        for t_ in ts:
            p = c + u * t_
            span = 0.0
            for sg in (-1.0, 1.0):
                w_ = 0.0
                while w_ < 2.0 and not pm.contains(Point(*(p + sg * w * (w_ + 0.02)))):
                    w_ += 0.02
                span += w_
            widths.append(span)
        best = max(best, min(widths))
    return best


def _even_odd(polys, o_box):
    """The material the outlines bound, by the same even-odd rule the plot
    fills them with: the faces the outlines' linework cuts the window into,
    kept where a point inside lies within an odd number of them.  (Each
    outline as a shapely Polygon, buffered, is not that: a section's outline
    can cross itself where the cut grazes a channel's wall, and buffer(0)
    then drops or flips a piece of it.)"""
    from matplotlib.path import Path
    from shapely.geometry import LineString, box
    from shapely.ops import polygonize, unary_union
    if not polys:
        return None
    win = box(-o_box, -o_box, o_box, o_box)
    lines = [LineString(np.vstack([q, q[:1]])) for q in polys]
    lines = unary_union([ln.intersection(win) for ln in lines] + [win.exterior])
    paths = [Path(q) for q in polys]
    keep = []
    for face in polygonize(lines):
        pt = face.representative_point()
        if sum(pa.contains_point((pt.x, pt.y)) for pa in paths) % 2:
            keep.append(face)
    return unary_union(keep) if keep else None


def sections(parts, wires, mid, stations, out_png, wire_d, colors=WIRE_COLORS, ribbon=None,
             title="cuts square to the motor leads (looking along them toward the motor; mm, "
                   "up = away from the belly)", ghosts=()):
    """Cuts square to the middle lead (mid, (N, 3)) through the printed parts
    (trimesh meshes) at the arc lengths in
    stations; each lead drawn as a circle.  ``ribbon``: the leads are the
    strands of a flat ribbon that wide, held if the middle strand's way out
    is narrower than it.  ``ghosts``: meshes outlined, not counted as
    material (what fills the cavity: the cell).  Returns the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path
    from shapely.geometry import Point
    from shapely.ops import unary_union
    seg = np.linalg.norm(np.diff(mid, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    n = len(stations)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows))
    axs = np.atleast_1d(axs).ravel()
    report = []
    for ax, (label, st) in zip(axs, stations):
        k = int(np.clip(np.searchsorted(s, st) - 1, 0, len(mid) - 2))
        f = (st - s[k]) / max(seg[k], 1e-9)
        o = mid[k] + f * (mid[k + 1] - mid[k])
        t = mid[k + 1] - mid[k]
        t /= np.linalg.norm(t)
        across, up = _frame(t)
        ax.set_aspect("equal")
        ax.set_title(f"{label}\n({o[0]:.1f}, {o[1]:.1f}, {o[2]:.1f})", fontsize=8)
        # each part's material by even-odd over its own outlines (holes are
        # cavities), then the parts together: the body and the nose overlap
        # in a cut across their split, which even-odd over both would empty
        mats = []
        for part in parts:
            sec = part.section(plane_origin=o, plane_normal=t)
            polys = []
            if sec is not None:
                for ent in sec.discrete:
                    q = np.c_[(ent - o) @ across, (ent - o) @ up]
                    if len(q) >= 3:
                        polys.append(q)
            m_ = _even_odd(polys, o_box=WINDOW * 2.0)
            if m_ is not None:
                mats.append(m_)
        mat = unary_union(mats) if mats else None
        for gm in ghosts:
            sec = gm.section(plane_origin=o, plane_normal=t)
            for ent in (sec.discrete if sec is not None else []):
                q = np.c_[(ent - o) @ across, (ent - o) @ up]
                ax.plot(q[:, 0], q[:, 1], color="#D68910", lw=0.8, ls="--")
        for g_ in (getattr(mat, "geoms", [mat]) if mat is not None else []):
            if g_.geom_type != "Polygon":
                continue
            rings = [np.asarray(g_.exterior.coords)] + [np.asarray(r.coords) for r in g_.interiors]
            verts = np.vstack(rings)
            codes = np.hstack([[Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY]
                               for r in rings])
            ax.add_patch(PathPatch(Path(verts, codes), facecolor="#C9CDD3", edgecolor="#555555",
                                   lw=0.6, fill=True))
        row = {"at": label, "s": round(float(st), 1), "point": [round(float(v), 2) for v in o],
               "wires": []}
        for j, w in enumerate(wires):
            p = _plane_point(w, o, t)
            if p is None or np.linalg.norm(p - o) > 3 * WINDOW:
                continue
            c = np.array([(p - o) @ across, (p - o) @ up])
            ax.add_patch(Circle(c, 0.5 * wire_d, facecolor=colors[j % len(colors)], edgecolor="k", lw=0.5,
                                alpha=0.9))
            entry = {"wire": j, "centre": [round(float(v), 2) for v in c]}
            if mat is not None and not mat.is_empty:
                circ = Point(*c).buffer(0.5 * wire_d, 32)
                entry["overlap_mm2"] = round(float(circ.intersection(mat).area), 3)
                if ribbon is None:
                    entry["mouth"] = round(_mouth(mat, c, wire_d), 2)
                    entry["held"] = bool(entry["mouth"] < wire_d - 0.05)
            row["wires"].append(entry)
        cs = [np.array(w_["centre"]) for w_ in row["wires"]]
        if ribbon is not None and len(cs) == len(wires) and mat is not None and not mat.is_empty:
            mid_ = row["wires"][len(wires) // 2]
            mid_["mouth"] = round(_ribbon_mouth(mat, cs[len(cs) // 2], cs[-1] - cs[0]), 2)
            mid_["held"] = bool(mid_["mouth"] < ribbon - 0.05)
        report.append(row)
        ax.plot([0], [0], "k+", ms=4)
        ax.set_xlim(-WINDOW, WINDOW)
        ax.set_ylim(-0.7 * WINDOW, 0.7 * WINDOW)
        ax.tick_params(labelsize=6)
        ax.grid(lw=0.2)
    for ax in axs[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return report


def oblique(cad, wires, L, sgn, out_png, servo=None, extra=()):
    """The motor leads at the nacelle end, the turn, the run and the FC end,
    and the servo's (``servo``: (strands, centreline, landmarks), as
    wing_cad.servo_wires) at the servo, where its slot leaves the bay's wall
    and along the bay's side, from off-axis angles."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    side = "right" if sgn > 0 else "left"
    meshes = [(_mesh(cad, STRUCTURE), "#D5D8DC", 1.0)]
    for name, col, op in ((f"motor_mount_{side}", "#D35400", 1.0), (f"motor_spigot_{side}", "#2471A3", 1.0),
                          (f"reference/motor_{side}", "#3B3B3B", 1.0), ("fc_plate", "#58D68D", 1.0),
                          ("reference/fc", "#1E8449", 1.0), ("reference/battery", "#F5B041", 0.35),
                          (f"reference/servo_{side}", "#5B2C6F", 1.0),
                          (f"reference/servo_horn_{side}", "#7D3C98", 1.0)) + tuple(extra):
        path = os.path.join(cad, f"{name}.stl")
        if os.path.exists(path):
            meshes.append((pv.read(path), col, op))
    m = L["motor"]
    y_m = -sgn * abs(m["y"])
    nac = np.array([m["mountX"] - 8.0, y_m, m["z"] - 3.0])
    mid = wires[len(wires) // 2]
    n = len(mid)
    turn = mid[int(0.85 * n)].copy()
    run = mid[n // 2].copy()
    fc = mid[2].copy()
    # (focus, camera direction from it, distance, label)
    views = [(nac, (-0.8, 0.9 * sgn, -0.7), 70, "nacelle: from below, inboard and aft"),
             (nac, (1.0, -0.7 * sgn, -0.6), 70, "nacelle: from below, outboard and ahead"),
             (turn, (-0.35, 0.25 * sgn, -1.0), 60, "motor leads' turn: from below"),
             (run, (-0.6, 0.9 * sgn, -0.8), 130, "motor leads' run: from below, aft and inboard"),
             (fc, (-0.4, 0.3 * sgn, -1.0), 70, "motor leads at the FC: from below")]
    if servo is not None:
        strands, C, at = servo
        s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        point = lambda v: C[int(np.clip(np.searchsorted(s_, v), 0, len(C) - 1))]
        views += [(point(at["exit"]), (-0.5, -0.5 * sgn, -1.0), 55, "servo lead at the servo: from below"),
                  (point(at["foot"]), (-0.6, 0.6 * sgn, -0.9), 55,
                   "servo lead leaving the bay's wall: from below, inboard"),
                  (point(0.5 * at["join"]), (0.3, 0.8 * sgn, -1.0), 60,
                   "servo lead along the bay's side: from below, cell ghosted")]
    pl = pv.Plotter(off_screen=True, shape=(3, 3), window_size=(2400, 2250))
    tubes = [(pv.lines_from_points(w).tube(radius=0.42, n_sides=12), WIRE_COLORS[j % 3])
             for j, w in enumerate(wires)]
    if servo is not None:
        tubes += [(pv.lines_from_points(w).tube(radius=0.35, n_sides=10), SERVO_COLORS[j % 3])
                  for j, w in enumerate(servo[0])]
    for i, (foc, v, dist, label) in enumerate(views):
        pl.subplot(i // 3, i % 3)
        for mesh, col, op in meshes:
            pl.add_mesh(mesh, color=col, opacity=op, smooth_shading=False, specular=0.3,
                        ambient=0.25, diffuse=0.8)
        for tube, col in tubes:
            pl.add_mesh(tube, color=col, smooth_shading=True, specular=0.5)
        v = np.asarray(v, float)
        v /= np.linalg.norm(v)
        pl.camera.focal_point = tuple(foc)
        pl.camera.position = tuple(foc + v * dist)
        pl.camera.up = (0.0, 0.0, 1.0) if abs(v[2]) < 0.95 else (1.0, 0.0, 0.0)
        pl.camera.view_angle = 30.0
        pl.add_text(label, font_size=10)
    pl.subplot(2, 2)
    pl.add_text("x forward, y left, z up (CAD frame)\nmotor leads red / yellow / blue\n"
                "servo ribbon brown / red / orange", font_size=10)
    pl.screenshot(out_png)
    pl.close()


def _s_at(C, xy):
    """Arc length along the 3D polyline C of its point nearest the plan
    point xy."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    return float(s[int(np.argmin(np.linalg.norm(C[:, :2] - np.asarray(xy, float), axis=1)))])


def main():
    args = sys.argv[1:]
    sgn = 1.0
    if "--side" in args:
        i = args.index("--side")
        sgn = 1.0 if args[i + 1] == "right" else -1.0
        del args[i:i + 2]
    src = args[0]
    d = json.load(open(src))
    name = os.path.splitext(os.path.basename(src))[0]
    cad = args[1] if len(args) > 1 else os.path.join(ROOT, "sim", "cad_out", name)
    out = os.path.join(cad, "wires")
    os.makedirs(out, exist_ok=True)
    from sim import wing_cad as wc
    import airfoil.airfoil_model as am
    am.PROP_DIAMETER = d.get("propDiameter", am.PROP_DIAMETER)
    wc.use_components(d)
    L = wc.layout(d)
    # the skin the channels follow: the wing with its nacelles, uncut
    wc._SURF = (d, wc.with_nacelles(d, L, wc.wing_solid(d)))
    wires = wc.motor_wires(d, L, sgn)
    mid = wires[len(wires) // 2]
    total = float(np.sum(np.linalg.norm(np.diff(mid, axis=0), axis=1)))
    # stations along the middle lead, by name, at plan points on its route
    # (|y| positive there: this side's y is -sgn |y|)
    pts, Cc, k, turn = wc.motor_route(d, L)
    R = wc.MOTOR_TURN_R
    on = lambda q: (q[0], -sgn * q[1])
    arc_at = lambda f: on(Cc + R * np.array([np.cos(0.5 * np.pi + f * turn), np.sin(0.5 * np.pi + f * turn)]))
    pad, tan = np.asarray(pts[0]), np.asarray(pts[1])
    along = lambda f: on(pad + f * (tan - pad))
    seg = np.linalg.norm(tan - pad)
    stations = [("keel, 1 mm in", on((wc.nacelle_front(L) - 1.0, abs(L["motor"]["y"])))),
                ("turn, a third round", arc_at(1.0 / 3.0)), ("turn, two thirds round", arc_at(2.0 / 3.0)),
                ("run, outboard", along(1.0 - 8.0 / seg)), ("run, mid", along(0.5)),
                ("run, inboard", along(12.0 / seg)), ("run, at the pocket", along(6.0 / seg))]
    stations = [(lb, _s_at(mid, q)) for lb, q in stations]
    stations.append(("in the FC pocket, under the cover", float(np.linalg.norm(mid[1] - mid[0])) + 3.0))
    rep = sections(_meshes(cad, STRUCTURE), wires, mid, stations, os.path.join(out, "sections.png"), wc.MOTOR_WIRE)
    # the servo's lead
    strands, Cs, at = wc.servo_wires(d, L, sgn)
    s_stations = [("side channel, leaving the FC pocket", 8.0), ("side channel, mid", 0.5 * at["join"]),
                  ("side channel, at the notch", at["join"] - 2.0),
                  ("notch, down the bay's wall", 0.5 * (at["join"] + at["foot"])),
                  ("slot, leaving the wall", at["foot"] + 1.5),
                  ("slot, a third along", at["side"] + (at["out"] - at["side"]) / 3.0),
                  ("slot, two thirds along", at["side"] + 2.0 * (at["out"] - at["side"]) / 3.0),
                  ("slot, before the run-out", at["out"] - 2.0), ("run-out", 0.5 * (at["out"] + at["exit"]))]
    cell = _meshes(cad, ["reference/battery", f"reference/servo_{'right' if sgn > 0 else 'left'}"])
    srep = sections(_meshes(cad, STRUCTURE + ("bay_cover", f"servo_cover_{'right' if sgn > 0 else 'left'}")),
                    strands, Cs, s_stations, os.path.join(out, "servo_sections.png"), wc.SERVO_SLOT[1],
                    colors=SERVO_COLORS, ribbon=wc.SERVO_SLOT[0], ghosts=cell,
                    title="cuts square to the servo's lead, a flat ribbon (looking along it toward the "
                          "servo; mm; the cell and the servo dashed)")
    oblique(cad, wires, L, sgn, os.path.join(out, "oblique.png"), servo=(strands, Cs, at))
    # the closest the two leads come, surface to surface
    gap = min(float(np.min(np.linalg.norm(a_[:, None, :] - b_[None, :, :], axis=2)))
              for a_ in wires for b_ in strands) - 0.5 * (wc.MOTOR_WIRE + wc.SERVO_SLOT[1])
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump({"wire_d": wc.MOTOR_WIRE, "motor_lead_routed_mm": round(total, 1),
                   "sections": rep, "servo_ribbon": list(wc.SERVO_SLOT), "servo_sections": srep,
                   "servo_to_motor_gap_mm": round(gap, 2)}, f, indent=1)
    for title, rows in (("motor leads", rep), ("servo lead (ribbon: held is the middle strand's way out "
                                                "against the ribbon's width)", srep)):
        print(title)
        for r in rows:
            print(f"  {r['at']:34s} " + "  ".join(
                (f"w{w['wire']}: mouth {w['mouth']:.2f}{' held' if w['held'] else ' FREE'}"
                 f" overlap {w['overlap_mm2']:.2f}" if "mouth" in w else
                 f"w{w['wire']}: overlap {w['overlap_mm2']:.2f}" if "overlap_mm2" in w else
                 f"w{w['wire']}: open (no part within {WINDOW:.0f} mm)")
                for w in r["wires"]))
    print(f"motor lead routed {total:.0f} mm; servo lead to motor leads {gap:.2f} mm at the closest")
    print(f"wrote {out}/ (oblique.png, sections.png, servo_sections.png, report.json)")


if __name__ == "__main__":
    main()
