"""The motor leads as they lie in a built airframe, looked at in 3D: the
wires modelled as tubes in the parts sim.wing_cad wrote to
sim/cad_out/<name>/, and views that are not the axis-aligned cuts of
sim.wing_sections.

    uv run --with build123d --with trimesh --with pyvista --with matplotlib --with shapely \\
        --with rtree --with networkx python -m sim.wire_views sim/wings/pod_abs_v4.json [--side right|left]

Writes, to sim/cad_out/<name>/wires/:

  oblique.png    the nacelle, the motor, its mount and the leads from four
                 angles off the axes (from below, inboard and aft; from below,
                 outboard and ahead; along the run from below; the FC end)
  sections.png   cuts square to the leads' path (normal along the middle
                 lead, tilted with it), the part grey, each lead a circle:
                 the lips that hold it show as the channel's mouth narrower
                 than the circle
  report.json    at each cut, each lead's mouth (the gap it would leave the
                 channel through: the part's outline nearest its circle on
                 the open side) against its diameter

The leads are wing_cad.motor_wires, where the design puts them (against
each channel's roof, square to the skin, the skin the nacelled wing's, which
is rebuilt here); the sections cut the STLs as built, so a channel that came
out wrong shows as a lead in material or outside its mouth.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCTURE = ("body", "nose", "fuselage", "wing_left", "wing_right")
WIRE_COLORS = ("#C0392B", "#F1C40F", "#2E86C1")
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


def sections(parts, wires, mid, stations, out_png, wire_d):
    """Cuts square to the middle lead (mid, (N, 3)) through the printed parts
    (trimesh meshes) at the arc lengths in
    stations; each lead drawn as a circle.  Returns the report."""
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
            ax.add_patch(Circle(c, 0.5 * wire_d, facecolor=WIRE_COLORS[j % 3], edgecolor="k", lw=0.5,
                                alpha=0.9))
            entry = {"wire": j, "centre": [round(float(v), 2) for v in c]}
            if mat is not None and not mat.is_empty:
                circ = Point(*c).buffer(0.5 * wire_d, 32)
                entry["overlap_mm2"] = round(float(circ.intersection(mat).area), 3)
                entry["mouth"] = round(_mouth(mat, c, wire_d), 2)
                entry["held"] = bool(entry["mouth"] < wire_d - 0.05)
            row["wires"].append(entry)
        report.append(row)
        ax.plot([0], [0], "k+", ms=4)
        ax.set_xlim(-WINDOW, WINDOW)
        ax.set_ylim(-0.7 * WINDOW, 0.7 * WINDOW)
        ax.tick_params(labelsize=6)
        ax.grid(lw=0.2)
    for ax in axs[n:]:
        ax.axis("off")
    fig.suptitle("cuts square to the motor leads (looking along them toward the motor; mm, up = away from the belly)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return report


def oblique(cad, wires, L, sgn, out_png, extra=()):
    """The nacelle end, the run and the FC end from off-axis angles."""
    import pyvista as pv
    pv.OFF_SCREEN = True
    side = "right" if sgn > 0 else "left"
    meshes = [(_mesh(cad, STRUCTURE), "#D5D8DC", 1.0)]
    for name, col in ((f"motor_mount_{side}", "#D35400"), (f"motor_spigot_{side}", "#2471A3"),
                      (f"reference/motor_{side}", "#3B3B3B"), ("fc_plate", "#58D68D"),
                      ("reference/fc", "#1E8449"), ("reference/battery", "#F5B041")) + tuple(extra):
        path = os.path.join(cad, f"{name}.stl")
        if os.path.exists(path):
            meshes.append((pv.read(path), col, 1.0))
    m = L["motor"]
    y_m = -sgn * abs(m["y"])
    nac = np.array([m["mountX"] - 8.0, y_m, m["z"] - 3.0])
    run = np.array([np.mean([w[len(w) // 2][0] for w in wires]), 0.5 * y_m, -2.0])
    fc = np.array([wires[1][1][0], wires[1][1][1], -2.0])
    # (focus, camera direction from it, distance, label)
    views = [(nac, (-0.8, -0.9 * sgn * -1, -0.7), 70, "nacelle: from below, inboard and aft"),
             (nac, (1.0, sgn * -0.7, -0.6), 70, "nacelle: from below, outboard and ahead"),
             (nac + np.array([-8.0, 0, 0]), (-0.25, 0.25 * sgn, -1.0), 55, "keel and turn: from below"),
             (run, (-0.5, -0.9 * sgn * -1, -0.8), 120, "the run: from below, aft and inboard"),
             (fc, (-0.4, 0.3 * sgn, -1.0), 70, "FC end: from below")]
    pl = pv.Plotter(off_screen=True, shape=(2, 3), window_size=(2400, 1500))
    for i, (foc, v, dist, label) in enumerate(views):
        pl.subplot(i // 3, i % 3)
        for mesh, col, op in meshes:
            pl.add_mesh(mesh, color=col, opacity=op, smooth_shading=False, specular=0.3,
                        ambient=0.25, diffuse=0.8)
        for j, w in enumerate(wires):
            tube = pv.lines_from_points(w).tube(radius=0.42, n_sides=12)
            pl.add_mesh(tube, color=WIRE_COLORS[j % 3], smooth_shading=True, specular=0.5)
        v = np.asarray(v, float)
        v /= np.linalg.norm(v)
        pl.camera.focal_point = tuple(foc)
        pl.camera.position = tuple(foc + v * dist)
        pl.camera.up = (0.0, 0.0, 1.0) if abs(v[2]) < 0.95 else (1.0, 0.0, 0.0)
        pl.camera.view_angle = 30.0
        pl.add_text(label, font_size=10)
    pl.subplot(1, 2)
    pl.add_text("x forward, y left, z up (CAD frame); leads red / yellow / blue", font_size=9)
    pl.screenshot(out_png)
    pl.close()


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
    # stations along the middle lead, by name, from the motor's end back
    seg = np.linalg.norm(np.diff(mid, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    total = s[-1]
    path = np.asarray(wc.motor_lead_path(d, L, sgn))
    plan = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keel = plan[-1]
    x_front = wc.nacelle_front(L)
    # arc length (along mid) of the nacelle's front: mid ends with 3 points
    # under the mount; its channel part ends at the front
    s_front = s[-4]
    stations = [("keel, 2 mm in", s_front - 2.0), ("keel, mid", s_front - 0.5 * keel),
                ("keel, end", s_front - keel + 1.0),
                ("turn", s_front - keel - 0.5 * wc.MOTOR_TURN_R * np.pi / 2),
                ("run, outboard", s_front - keel - wc.MOTOR_TURN_R * np.pi / 2 - 10.0),
                ("run, mid", 0.5 * s[1] + 0.5 * (s_front - keel)),
                ("run, inboard", s[1] + 12.0), ("in the FC pocket, under the cover", s[1] + 3.0)]
    rep = sections(_meshes(cad, STRUCTURE), wires, mid, stations, os.path.join(out, "sections.png"), wc.MOTOR_WIRE)
    oblique(cad, wires, L, sgn, os.path.join(out, "oblique.png"))
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump({"wire_d": wc.MOTOR_WIRE, "sections": rep}, f, indent=1)
    for r in rep:
        print(f"{r['at']:34s} " + "  ".join(
            (f"w{w['wire']}: mouth {w['mouth']:.2f}"
             f"{' held' if w['held'] else ' FREE'} overlap {w['overlap_mm2']:.2f}"
             if "mouth" in w else f"w{w['wire']}: open (no part within {WINDOW:.0f} mm)")
            for w in r["wires"]))
    print(f"wrote {out}/ (oblique.png, sections.png, report.json); lead routed {total:.0f} mm")


if __name__ == "__main__":
    main()
