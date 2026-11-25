"""Whether a built wing's linkage moves: the rod and both horns stepped through
the servo's stroke against the printed meshes.

    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \\
        python -m sim.wing_motion sim/wings/pod_build.json

Reads sim/cad_out/<name>/.  At each stroke position the right elevon is turned
about its hinge to the angle the rod gives, and the servo horn slid along the
stroke.  Printed is the least room, mm: negative is a collision.  The elevon's
horn against the wing is what the notch is for, the rod against the wing and the
elevon what the groove is for.

A direct-drive wing (wing_cad.direct_drive) has no rod: its elevon, pressed on
to the servo's horn, turns about the hinge through the config's throw, and the
room is between it and the centre piece, the wing panel and the servo, both
ways (each one's vertices against the other), so an edge through a face is
caught as well as a corner.
"""

import json
import os
import sys

import numpy as np
import trimesh

from sim import wing_cad as wc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def room(mesh, points, chunk=2000):
    """Least distance from points to outside a solid, mm: negative inside.
    In chunks: trimesh's candidate arrays grow with the points asked at once,
    and a winglet's fine mesh near the elevon took them past 18 GB."""
    points = np.asarray(points)
    return float(min(np.min(-trimesh.proximity.signed_distance(mesh, points[k:k + chunk]))
                     for k in range(0, len(points), chunk)))


def rod_points(a, b, r, n=60):
    """The rod's surface, sampled round its run."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    t = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
    ring = np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)
    return (a + np.outer(np.linspace(0.0, 1.0, n), b - a))[:, None, :] + r * ring[None, :, :]


NEAR = 5.0    # mm


def direct_drive(d, others, elevon, n=13):
    """The elevon turned about the hinge through its throw against the
    centre piece, the wing panel, the servo and the tip, if the panel is cut
    there (``others``)."""
    _, Rof = wc.elevon_turn(d, 1)
    names = ("centre", "panel", "servo", "tip")[:len(others)]
    print(f"{'elevon':>7} " + " ".join(f"{k:>8}" for k in names))
    worst = np.inf
    degs = np.linspace(-d["elevonMaxDeg"], d["elevonMaxDeg"], n)
    # only what the elevon sweeps near is tested: signed distance over the
    # centre piece's every vertex at every angle takes most of an hour
    swept = np.vstack([trimesh.transform_points(elevon.bounds, Rof(g)) for g in degs])
    lo, hi = swept.min(0) - 5.0, swept.max(0) + 5.0
    near = lambda v: v[np.all((v > lo) & (v < hi), axis=1)]
    pts = [near(o.vertices) for o in others]
    # each mesh is asked only about points within NEAR of its box: further
    # points cannot touch it, and trimesh's closest point gathers every
    # triangle within a far point's reach (a winglet's fine mesh: 57 M)
    within = lambda m, v: v[np.all((v > m.bounds[0] - NEAR) & (v < m.bounds[1] + NEAR), axis=1)]
    gap = lambda m, v: room(m, v) if len(v) else np.inf
    for deg in degs:
        e = elevon.copy().apply_transform(Rof(deg))
        r = [min(gap(o, within(o, near(e.vertices))), gap(e, within(e, q)))
             for o, q in zip(others, pts)]
        worst = min(worst, *r)
        print(f"{deg:7.1f} " + " ".join(f"{v:8.2f}" for v in r), flush=True)
    print(f"least room {worst:.2f} mm: " + ("clear" if worst > 0 else "COLLISION"))


def main():
    src = sys.argv[1]
    name = os.path.splitext(os.path.basename(src))[0]
    with open(src) as f:
        d = json.load(f)
    out = os.path.join(ROOT, "sim", "cad_out", name)
    L = wc.layout(d)
    T = wc.placements(d, L)
    load = lambda n: trimesh.load(os.path.join(out, n))
    body = [load("fuselage.stl"), load("wing_right.stl")]
    elevon = load("elevon_right.stl")
    if wc.direct_drive(L):
        tip = [load("wingtip_right.stl")] if os.path.exists(os.path.join(out, "wingtip_right.stl")) else []
        return direct_drive(d, body + [load("reference/servo_right.stl")] + tip, elevon)
    cover = load("servo_cover_right.stl")
    horn_s = load("reference/servo_horn_right.stl")
    p, a, *_ = wc.hinge_frame(d, 1)
    start, s_h, stroke, s_tab, s_hole = wc.linkage(d, L, T, 1)
    past = 0.5 * wc.HORN["plate"] + wc.ROD_STUB
    tip_s = s_hole - (start - s_hole) / np.linalg.norm(start - s_hole) * wc.ROD_STUB
    pos = wc.rod_positions(d, L, T, 1, n=9)
    _, Rof = wc.elevon_turn(d, 1)
    # the tab: the elevon's vertices below its surface near the tab's station
    v = elevon.vertices
    s_ = (v - p) @ a
    tab = v[np.abs(s_ - s_tab) < 0.5 * wc.HORN["plate"] + wc.HORN["chamfer"] + 0.01]
    print(f"{'stroke':>7} {'elevon':>7} {'rod-body':>9} {'rod-elevon':>10} {'tab-body':>9} {'horn-body':>10} "
          f"{'horn-cover':>10} {'stubs-body':>10} {'stub-cover':>10}")
    worst = np.inf
    for k, (q, h, deg) in enumerate(pos):
        t = float(np.dot(q - start, stroke))
        # the elevon turned the way the rod puts it (wing_cad.elevon_turn)
        R = Rof(deg)
        e = elevon.copy().apply_transform(R)
        pts = rod_points(q, h, wc.ROD_R).reshape(-1, 3)
        # the last 1.5 mm is at the tab, where it turns through the hole
        rb = min(room(b, pts) for b in body)
        re = room(e, rod_points(q, h - stroke * 1.2, wc.ROD_R).reshape(-1, 3))
        tb = min(room(b, trimesh.transform_points(tab, R)) for b in body)
        hs = horn_s.copy().apply_translation(stroke * t)
        hb = min(room(b, hs.vertices) for b in body)
        hc = room(cover, hs.vertices)
        # the Z-bends' ends: through the servo horn, moving with it, and through
        # the tab, whose hole is h carried across the run's offset
        back = a * np.sign(s_tab - s_h) * (abs(s_tab - s_h) + past)
        st_s = rod_points(q, tip_s + stroke * t, wc.ROD_R, 12).reshape(-1, 3)
        st_e = rod_points(h, h + back, wc.ROD_R, 12).reshape(-1, 3)
        sb = min(min(room(b, st_s), room(b, st_e)) for b in body)
        sc = room(cover, st_s)
        worst = min(worst, rb, re, tb, hb, hc, sb, sc)
        print(f"{t:7.2f} {deg:7.1f} {rb:9.2f} {re:10.2f} {tb:9.2f} {hb:10.2f} {hc:10.2f} {sb:10.2f} {sc:10.2f}", flush=True)
    print(f"least room {worst:.2f} mm: " + ("clear" if worst > 0 else "COLLISION"))


if __name__ == "__main__":
    main()
