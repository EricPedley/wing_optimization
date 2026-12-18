"""The flown airframe's exterior as CFD surfaces, from its CAD (sim/wing_cad.py).

    uv run --with build123d --with shapely --with trimesh --with manifold3d \
        python -m sim.cfd.geometry sim/wings/pod_abs_trim.json OUT_DIR [--cad CAD_DIR] \
        [--defl=L,R ...]

Writes OUT_DIR/<case>/{body,elevonL,elevonR}.stl for each elevon setting (deg, positive =
trailing edge down, left then right; default 0,0), in the aero body frame about the config's CG
(m: x nose, y right wing, z belly -- sim/wing_jax.py's frame), so the forces OpenFOAM reports
about the origin are wing_jax's forces_moments.

body: nose, body, wingtips, the covers, motor mounts and motors, unioned into one closed
surface (props off).  Each elevon is turned about the config's hinge line (its "hinge" block, the
physics' hinge -- what wing_cad cuts the elevons on).
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import trimesh

BODY = ["nose", "body", "wingtip_left", "wingtip_right", "bay_cover", "servo_cover_left",
        "servo_cover_right", "motor_mount_left", "motor_mount_right", "reference/motor_left",
        "reference/motor_right"]


def cad_to_aero(cfg):
    """4x4: CAD mm (x fwd from the root LE, y left, z up) -> aero m about the CG."""
    cgX, cgZ = cfg["cgX"], cfg.get("cgZ", 0.0)
    T = np.diag([1e-3, -1e-3, -1e-3, 1.0])
    T[0, 3] = cgX
    T[2, 3] = cgZ
    return T


def hinge(cfg, side):
    """A point on the hinge and its unit axis (outboard), aero frame; side 'L' or 'R'."""
    h = cfg["hinge"]
    p = np.array([h["point" + side][k] for k in "xyz"])
    a = np.array([h["axis" + side][k] for k in "xyz"])
    return p, a / np.linalg.norm(a)


def deflect(mesh, cfg, side, deg):
    """Turn an elevon (aero frame) about its hinge, trailing edge down for deg > 0."""
    if deg == 0:
        return mesh
    p, a = hinge(cfg, side)
    m = mesh.copy()
    for sgn in (1.0, -1.0):
        R = trimesh.transformations.rotation_matrix(np.radians(sgn * deg), a, p)
        te = m.vertices[np.argmin(m.vertices[:, 0])]          # the aftmost point
        te2 = trimesh.transform_points([te], R)[0]
        if (te2[2] - te[2]) * np.sign(deg) > 0:               # z is down: TE down = z grows
            m.apply_transform(R)
            return m
    raise RuntimeError("no rotation sense moves the trailing edge down")


def build_cad(wing, cad_dir):
    if not os.path.exists(os.path.join(cad_dir, "body.stl")):
        subprocess.run([sys.executable, "-m", "sim.wing_cad", wing, cad_dir], check=True)


def export(wing, out_dir, cad_dir, defls):
    cfg = json.load(open(wing))
    build_cad(wing, cad_dir)
    T = cad_to_aero(cfg)
    parts = []
    for n in BODY:
        m = trimesh.load(os.path.join(cad_dir, n + ".stl"))
        m.apply_transform(T)
        m.fix_normals()
        parts.append(m)
    body = trimesh.boolean.union(parts, engine="manifold")
    elev = {}
    for side, n in (("L", "elevon_left"), ("R", "elevon_right")):
        m = trimesh.load(os.path.join(cad_dir, n + ".stl"))
        m.apply_transform(T)
        m.fix_normals()
        elev[side] = m
    # the CAD's left is y > 0 there, so after the flip the left elevon must be at y < 0
    assert elev["L"].centroid[1] < 0 < elev["R"].centroid[1], "left/right elevon swapped"
    info = {}
    for dl, dr in defls:
        case = f"dL{dl:+g}_dR{dr:+g}"
        d = os.path.join(out_dir, case)
        os.makedirs(d, exist_ok=True)
        body.export(os.path.join(d, "body.stl"))
        for side, deg in (("L", dl), ("R", dr)):
            deflect(elev[side], cfg, side, deg).export(os.path.join(d, f"elevon{side}.stl"))
        info[case] = dict(dL=dl, dR=dr)
    lo, hi = body.bounds
    ref = dict(S=float(cfg.get("wingArea") or 0.0), cgX=cfg["cgX"], cgZ=cfg.get("cgZ", 0.0),
               bounds=[lo.tolist(), hi.tolist()], body_watertight=bool(body.is_watertight),
               body_faces=len(body.faces))
    json.dump(dict(cases=info, ref=ref), open(os.path.join(out_dir, "geometry.json"), "w"), indent=1)
    return ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wing")
    ap.add_argument("out")
    ap.add_argument("--cad", help="wing_cad output (built if missing; default OUT/cad)")
    ap.add_argument("--defl", action="append", help="an elevon setting L,R (deg), repeatable: --defl=-10,-10")
    a = ap.parse_args()
    defls = [tuple(float(v) for v in s.split(",")) for s in (a.defl or ["0,0"])]
    print(export(a.wing, a.out, a.cad or os.path.join(a.out, "cad"), defls))
