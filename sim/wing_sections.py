"""Cross-sections of a built wing, with the components in place.

    uv run --with trimesh --with shapely --with networkx --with rtree --with matplotlib \\
        python -m sim.wing_sections sim/wings/pod_growth.json

Cuts the parts sim.wing_cad wrote to sim/cad_out/<name>/ (nose left, up up,
looking from the wing's right side; stations in mm in the CAD frame: x forward
from the root leading edge, so aft is negative, y left, z up) and writes
sections/<cut>.png there.  Anything a component shares with the structure
around it is filled red and listed: on a section a pocket that fits shows white
round the part, so a red patch is a part that does not fit.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import shapely
import trimesh
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STRUCTURE = ("fuselage", "wing_left", "wing_right", "wingtip_left", "wingtip_right",
             "elevon_left", "elevon_right")
PRINTED = ("fc_plate", "bay_cover", "motor_mount_left", "motor_mount_right",
           "motor_spigot_left", "motor_spigot_right",
           "vtx_cover",
           "servo_cover_left", "servo_cover_right", "joint_key_left", "joint_key_right",
           "tip_key_left", "tip_key_right")
PARTS = {
    "battery": ("reference/battery.stl", "#E0A030"),
    "fc": ("reference/fc.stl", "#2E9E5B"),
    "servo_left": ("reference/servo_left.stl", "#3B6FD4"),
    "servo_right": ("reference/servo_right.stl", "#3B6FD4"),
    "servo_horn_left": ("reference/servo_horn_left.stl", "#D04FA0"),
    "servo_horn_right": ("reference/servo_horn_right.stl", "#D04FA0"),
    "rod_left": ("reference/rod_left.stl", "#222222"),
    "rod_right": ("reference/rod_right.stl", "#222222"),
    "motor_left": ("reference/motor_left.stl", "#7A4FBF"),
    "motor_right": ("reference/motor_right.stl", "#7A4FBF"),
    # the FPV payload (sim.wing_cad payload)
    "camera": ("reference/camera.stl", "#C0392B"),
    "camera_down": ("reference/camera_down.stl", "#C0392B"),
    "vtx": ("reference/vtx.stl", "#16A085"),
    "gps": ("reference/gps.stl", "#D35400"),
    "lollipop": ("reference/lollipop.stl", "#8E44AD"),
}
PRINTED_COLOR = "#8FB8C8"
STRUCTURE_COLOR = "#C9CDD3"
ELEVON_COLOR = "#E3D9C6"
OVERLAP_MM2 = 0.05            # smaller than this on a section is tessellation
THIN_WALL = 0.8               # structure narrower than this, mm, is marked
THIN_MM2 = 0.3                # ...when a patch of it is at least this big
AXES = {"x": 0, "y": 1, "z": 2}


def rows(*a):
    return np.array(a, dtype=float)


# the plane's axis -> world to drawing coordinates (u, v, depth)
VIEW = {
    "y": rows([-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]),     # aft right, up up
    "x": rows([0, -1, 0, 0], [0, 0, 1, 0], [-1, 0, 0, 0], [0, 0, 0, 1]),    # from behind: left wing left... see label
    "z": rows([-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]),     # from above, aft right
}
LABEL = {"y": ("aft of the nose, mm", "z up, mm"),
         "x": ("span, mm (right wing + )", "z up, mm"),
         "z": ("aft of the nose, mm", "y (left wing +), mm")}


def section(mesh, axis, at):
    """The mesh cut at ``axis`` = at, as a shapely (Multi)Polygon in drawing
    coordinates, or None."""
    n = np.zeros(3)
    n[AXES[axis]] = 1.0
    o = n * at
    p = mesh.section(plane_origin=o, plane_normal=n)
    if p is None:
        return None
    M = VIEW[axis].copy()
    M[2, 3] = -at if axis == "z" else (-at if axis == "y" else at)
    planar, _ = p.to_2D(to_2D=M)
    polys = [q.buffer(0) for q in planar.polygons_full]
    polys = [q for q in polys if not q.is_empty]
    return unary_union(polys) if polys else None


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [q for q in getattr(g, "geoms", []) if isinstance(q, Polygon)]


def draw(ax, g, **kw):
    for q in polys_of(g):
        verts, codes = [], []
        for ring in [q.exterior, *q.interiors]:
            c = np.asarray(ring.coords)
            verts += list(c)
            codes += [Path.MOVETO] + [Path.LINETO] * (len(c) - 2) + [Path.CLOSEPOLY]
        ax.add_patch(PathPatch(Path(np.array(verts), codes), **kw))


def load(out):
    m = {n: trimesh.load(os.path.join(out, f"{n}.stl")) for n in STRUCTURE + PRINTED
         if os.path.exists(os.path.join(out, f"{n}.stl"))}
    for n, (f, _) in PARTS.items():
        if os.path.exists(os.path.join(out, f)):
            m[n] = trimesh.load(os.path.join(out, f))
    return m


def cut(m, axis, at, title, name, sdir, lim, cg=None):
    """One section's figure; returns its overlaps [(part, against, mm^2)]."""
    S = {n: section(m[n], axis, at) for n in m}
    S.update({n: None for n in STRUCTURE + PRINTED if n not in S})    # (no tips: linkage builds)
    fig, ax = plt.subplots(figsize=(13, 13 * (lim[3] - lim[2]) / (lim[1] - lim[0]) + 1.4))
    for n in STRUCTURE:
        draw(ax, S[n], fc=ELEVON_COLOR if "elevon" in n else STRUCTURE_COLOR, ec="#555", lw=0.7, zorder=1)
    for n in PRINTED:
        draw(ax, S[n], fc=PRINTED_COLOR, ec="#335", lw=0.6, zorder=2)
    seen = []
    for n, (_, col) in PARTS.items():
        if S.get(n) is not None:
            draw(ax, S[n], fc=col, ec="#222", lw=0.7, alpha=0.9, zorder=3)
            seen.append(n.split("_")[0])
    # interference: a component in the structure or a printed part, or a
    # printed part in the structure it mounts to
    hits = []
    bodies = [n for n in PARTS if S.get(n) is not None] + [n for n in PRINTED if S.get(n) is not None]
    for n in bodies:
        for k in STRUCTURE + PRINTED:
            if k == n or S[k] is None or (n in PRINTED and k in PRINTED):
                continue
            o = S[n].intersection(S[k])
            if o.area > OVERLAP_MM2:
                draw(ax, o, fc="#E0202A", ec="#900", lw=0.5, zorder=4)
                hits.append((n, k, float(o.area)))
    for a, b in (("battery", "fc"),):
        if S[a] is not None and S[b] is not None:
            o = S[a].intersection(S[b])
            if o.area > OVERLAP_MM2:
                draw(ax, o, fc="#E0202A", ec="#900", lw=0.5, zorder=4)
                hits.append((a, b, float(o.area)))
    # walls too thin to print well: what a disc of THIN_WALL cannot reach.
    # Elevons are left out, whose trailing edges are thin on purpose.
    thin = []
    for n in ("fuselage", "wing_left", "wing_right", "wingtip_left", "wingtip_right"):
        if S[n] is None:
            continue
        r = 0.5 * THIN_WALL
        open_ = S[n].buffer(-r, quad_segs=4).buffer(r * 1.05, quad_segs=4)
        for q in polys_of(S[n].difference(open_)):
            if q.area > THIN_MM2:
                draw(ax, q, fc="#F07F13", ec="#A85000", lw=0.4, zorder=4)
                thin.append((n, tuple(round(v, 1) for v in q.bounds), float(q.area)))
    if cg is not None:
        ax.plot(*cg, marker="+", ms=14, mew=2, color="k", zorder=5)
        ax.annotate("CG", cg, xytext=(7, 7), textcoords="offset points", fontsize=11, weight="bold", zorder=5)
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_aspect("equal")
    ax.grid(True, lw=0.3, color="#bbb", zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel(LABEL[axis][0])
    ax.set_ylabel(LABEL[axis][1])
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=26)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20 if lim[1] - lim[0] > 200 else 10))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
    h = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#222") for c in
         (STRUCTURE_COLOR, ELEVON_COLOR, PRINTED_COLOR, "#E0A030", "#2E9E5B", "#3B6FD4", "#7A4FBF", "#E0202A", "#F07F13")]
    ax.legend(h, ["airframe", "elevon", "printed mount", "battery", "FC", "servo", "motor", "OVERLAP", "THIN WALL"],
              ncol=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    fig.savefig(os.path.join(sdir, f"{name}.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    return hits, thin


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "sim", "wings", "pod_growth.json")
    name = os.path.splitext(os.path.basename(src))[0]
    with open(src) as f:
        d = json.load(f)
    out = os.path.join(ROOT, "sim", "cad_out", name)
    sdir = os.path.join(out, "sections")
    os.makedirs(sdir, exist_ok=True)
    m = load(out)
    L = d["layout"]
    cgx, cgz = -d["cgX"] * 1e3, d["cgZ"] * 1e3
    my, sy = abs(L["motor"]["y"]) * 1e3, abs(L["servo"]["y"]) * 1e3
    ry = float(np.mean(np.abs(m["rod_left"].vertices[:, 1]))) if "rod_left" in m else sy
    bx0, bx1 = L["battery"]["xFwd"] * 1e3, L["battery"]["xAft"] * 1e3
    fx = L["fc"]["x"] * 1e3
    sx = L["servo"]["x"] * 1e3
    side = (-5, 165, -24, 24)
    half = 0.5 * d["span"] * 1e3 + 10.0
    span = (-half, half, -24, 24)
    plan = (-5, 165, -half, half)
    cuts = [
        ("y", 0.05, f"A. Centreline, y = 0: battery, FC stack and CG", "A_centreline", side, (cgx * -1, cgz)),
        ("y", 10.0, "B. y = 10 mm, off centre: the FC's edge, battery side", "B_y10", side, None),
        ("y", sy, f"C. Through a servo, y = {sy:.0f} mm", "C_servo", side, None),
        ("y", my, f"D. Through a motor, y = {my:.0f} mm", "D_motor", side, None),
        ("y", ry, f"M. Along the control rod, y = {ry:.1f} mm", "M_rod", side, None),
        ("x", 0.5 * (bx0 + fx), f"E. x = {0.5 * (bx0 + fx):.0f} mm: battery and FC, forward", "E_fc_fwd", span, None),
        ("x", fx, f"F. x = {fx:.0f} mm: FC centre, on the cell", "F_fc", span, None),
        ("x", 0.5 * (fx + bx1), f"G. x = {0.5 * (fx + bx1):.0f} mm: battery aft of the FC", "G_battery_aft", span, None),
        ("x", sx, f"H. x = {sx:.0f} mm: servos", "H_servo", span, None),
        ("x", L["motor"]["mountX"] * 1e3 + 3.5, "I. Through the motor mounts", "I_motor_mount", span, None),
        ("z", -9.0, "J. Plan, z = -9 mm: the battery", "J_plan_battery", plan, None),
        ("z", -2.5, "K. Plan, z = -2.5 mm: the FC", "K_plan_fc", plan, None),
        ("z", 2.5, "L. Plan, z = +2.5 mm: servos and motors", "L_plan_servo", plan, None),
        ("x", fx, "N. Through the USB plug, beside the cell", "N_fc_plug", span, None),
    ]
    fit = os.path.join(out, "fit.json")
    pl = json.load(open(fit)).get("payload") if os.path.exists(fit) else None
    if pl:
        vx = 0.5e3 * (L["vtx"]["xFwd"] + L["vtx"]["xAft"])
        cuts += [
            ("x", pl["camera_pivot"][0], "P. Through the camera's pivot", "P_camera_pivot", span, None),
            ("x", vx, f"Q. x = {vx:.0f} mm: VTX", "Q_vtx", span, None),
            ("x", pl["dipole_x"], f"R. x = {pl['dipole_x']:.1f} mm: the dipole's groove", "R_dipole", span, None),
            ("x", pl["lollipop"][0], f"W. x = {pl['lollipop'][0]:.0f} mm: lollipop", "W_lollipop", span, None),
            ("y", pl["lollipop"][1], f"U. y = {pl['lollipop'][1]:.0f} mm: lollipop", "U_lollipop", side, None),
            *([("x", pl["gps"][0], f"S. x = {pl['gps'][0]:.0f} mm: GPS", "S_gps", span, None),
               ("y", pl["gps"][1], f"T. y = {pl['gps'][1]:.0f} mm: GPS", "T_gps", side, None)]
              if pl["gps"] else []),
            ("z", -6.0, "V. Plan, z = -6 mm: the belly's pockets", "V_plan_belly", plan, None),
        ]
    tot = 0
    for axis, at, title, nm, lim, cg in cuts:
        hits, thin = cut(m, axis, at, title, nm, sdir, lim, cg)
        for a, b, area in sorted(hits, key=lambda h: -h[2]):
            print(f"{nm:18s} OVERLAP {a:18s} in {b:14s} {area:7.2f} mm^2")
        for n, box, area in sorted(thin, key=lambda h: -h[2]):
            print(f"{nm:18s} THIN    {n:18s} {area:6.2f} mm^2 at {box}")
        tot += len(hits)
        if not hits and not thin:
            print(f"{nm:18s} clear")
    print(f"{tot} overlaps; wrote {os.path.relpath(sdir, ROOT)}/")


if __name__ == "__main__":
    main()
