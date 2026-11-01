"""Whether a built wing's linkage moves: the rod and both horns stepped through
the servo's stroke against the printed meshes.

    uv run --with trimesh --with shapely --with networkx --with rtree --with embreex \\
        python -m sim.wing_motion sim/wings/pod_build.json

Reads sim/cad_out/<name>/.  At each stroke position the right elevon is turned
about its hinge to the angle the rod gives, and the servo horn slid along the
stroke.  Printed is the least room, mm: negative is a collision.  The elevon's
horn against the wing is what the notch is for, the rod against the wing and the
elevon what the groove is for.
"""

import json
import os
import sys

import numpy as np
import trimesh

from sim import wing_cad as wc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def room(mesh, points):
    """Least distance from points to outside a solid, mm: negative inside."""
    return float(np.min(-trimesh.proximity.signed_distance(mesh, points)))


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
    cover = load("servo_cover_right.stl")
    horn_s = load("reference/servo_horn_right.stl")
    p, a, *_ = wc.hinge_frame(d, 1)
    start, s_h, stroke, s_tab, s_hole = wc.linkage(d, L, T, 1)
    past = 0.5 * wc.HORN["plate"] + wc.ROD_STUB
    tip_s = s_hole - (start - s_hole) / np.linalg.norm(start - s_hole) * wc.ROD_STUB
    pos = wc.rod_positions(d, L, T, 1, n=9)
    # the tab: the elevon's vertices below its surface near the tab's station
    v = elevon.vertices
    s_ = (v - p) @ a
    tab = v[np.abs(s_ - s_tab) < 0.5 * wc.HORN["plate"] + 0.01]
    print(f"{'stroke':>7} {'elevon':>7} {'rod-body':>9} {'rod-elevon':>10} {'tab-body':>9} {'horn-body':>10} "
          f"{'horn-cover':>10} {'stubs-body':>10} {'stub-cover':>10}")
    worst = np.inf
    for k, (q, h, deg) in enumerate(pos):
        t = float(np.dot(q - start, stroke))
        # the elevon is the sign of the rotation that takes down to forward
        turn = trimesh.transformations.rotation_matrix(np.radians(deg), wc.hinge_frame(d, 1)[2] * 0 + a, p)
        for sign in (1.0, -1.0):
            R = trimesh.transformations.rotation_matrix(sign * np.radians(deg), a, p)
            hole0 = p + a * s_h + wc.hinge_frame(d, 1)[2] * L["horn"]["x"] - np.array([0, 0, L["horn"]["y"]])
            if np.linalg.norm(trimesh.transform_points(hole0[None], R)[0] - h) < 0.05:
                break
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
