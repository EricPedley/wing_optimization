"""The wing's CAD as GLB models for Foxglove's 3D panel (sim/bbl2mcap.py embeds them in the MCAP).

    uv run --with fast-simplification python -m sim.foxglove_model [pod_abs_trim]

Reads the parts sim.wing_cad wrote (sim/cad_out/<name>/, mm, x forward, y left, z up, origin at the
root leading edge) and the CG and hinges from sim/wings/<name>.json, and writes to
sim/foxglove/models/<name>/:

  body.glb                             everything fixed, origin at the CG
  elevon_left.glb, elevon_right.glb    origin on the hinge, so bbl2mcap can turn them

glTF is y up and Foxglove turns it to its own z up, so the vertices are written (x, z, -y) of the
FLU body axes (x nose, y left wing, z dorsal) and appear in FLU in the panel.
"""
import argparse
import json
import os
import struct

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "sim", "foxglove", "models")

# natural (undyed) ABS, a warm white: sRGB (240, 235, 220), in glTF's linear RGB
ABS = (0.871, 0.831, 0.716, 1.0)
DISK = ABS[:3] + (0.25,)        # the props' swept disks: the same, see-through
# part -> (color, most triangles kept)
BODY = {
    "body": (ABS, 30000), "nose": (ABS, 8000), "bay_cover": (ABS, 3000),
    "wingtip_left": (ABS, 10000), "wingtip_right": (ABS, 10000),
    "motor_mount_left": (ABS, 3000), "motor_mount_right": (ABS, 3000),
    "servo_cover_left": (ABS, 3000), "servo_cover_right": (ABS, 3000),
    "reference/motor_left": (ABS, 4000), "reference/motor_right": (ABS, 4000),
    "reference/battery": (ABS, 100),
    "reference/prop_disk_left": (DISK, 500), "reference/prop_disk_right": (DISK, 500),
}
ELEVON = (ABS, 6000)


def read_stl(path):
    """Binary STL -> (vertices, triangles), shared vertices merged."""
    with open(path, "rb") as f:
        b = f.read()
    n = struct.unpack_from("<I", b, 80)[0]
    if len(b) != 84 + 50 * n:
        raise ValueError(f"{path}: not a binary STL")
    soup = np.frombuffer(b, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                         n, 84)["v"].reshape(-1, 3)
    v, i = np.unique(soup.round(4), axis=0, return_inverse=True)
    return v, i.reshape(-1, 3)


def load_part(path, most):
    import fast_simplification
    v, f = read_stl(path)
    if len(f) > most:
        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32),
                                            target_count=most)
    return np.asarray(v, float) * 1e-3, np.asarray(f)


def write_glb(path, parts):
    """parts: [(vertices FLU m, triangles, rgba)].  No normals: the viewer shades each facet."""
    blob, views, accessors, prims, materials = bytearray(), [], [], [], []

    def add(a, target, **acc):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob.extend(a.tobytes())
        accessors.append({"bufferView": len(views) - 1, "count": len(a), **acc})
        return len(accessors) - 1

    for v, f, rgba in parts:
        p = np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1).astype("<f4")
        pos = add(p, 34962, componentType=5126, type="VEC3",
                  min=p.min(0).tolist(), max=p.max(0).tolist())
        idx = add(f.reshape(-1).astype("<u4"), 34963, componentType=5125, type="SCALAR")
        materials.append({"pbrMetallicRoughness": {"baseColorFactor": list(rgba), "metallicFactor": 0.0,
                                                   "roughnessFactor": 0.7},
                          "doubleSided": True, "alphaMode": "BLEND" if rgba[3] < 1 else "OPAQUE"})
        prims.append({"attributes": {"POSITION": pos}, "indices": idx, "material": len(materials) - 1})
    doc = {"asset": {"version": "2.0", "generator": "sim.foxglove_model"}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "meshes": [{"primitives": prims}],
           "materials": materials, "accessors": accessors, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}]}
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)))
        out.write(struct.pack("<I4s", len(j), b"JSON") + j)
        out.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def geometry(name):
    """The wing's config, its root leading edge from the CG, and {side: (hinge point, unit axis)},
    all FLU.  A positive turn about either axis is trailing edge down, as in as_built.json."""
    with open(os.path.join(ROOT, "sim", "wings", f"{name}.json")) as f:
        d = json.load(f)
    flu = lambda p: np.array([p["x"], -p["y"], -p["z"]])
    hinge = {}
    for side, s in (("left", "L"), ("right", "R")):
        ax = flu(d["hinge"][f"axis{s}"])
        hinge[side] = (flu(d["hinge"][f"point{s}"]), ax / np.linalg.norm(ax))
    return d, np.array([d["cgX"], 0.0, -d.get("cgZ", 0.0)]), hinge


def generate(name):
    _, le, hinge = geometry(name)
    cad, out = os.path.join(ROOT, "sim", "cad_out", name), os.path.join(MODELS, name)
    os.makedirs(out, exist_ok=True)
    parts = []
    for part, (rgba, most) in BODY.items():
        v, f = load_part(os.path.join(cad, f"{part}.stl"), most)
        parts.append((v + le, f, rgba))
    write_glb(os.path.join(out, "body.glb"), parts)
    for side, (point, _) in hinge.items():
        v, f = load_part(os.path.join(cad, f"elevon_{side}.stl"), ELEVON[1])
        write_glb(os.path.join(out, f"elevon_{side}.glb"), [(v + le - point, f, ELEVON[0])])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("name", nargs="?", default="pod_abs_trim")
    o = generate(ap.parse_args().name)
    for g in sorted(os.listdir(o)):
        print(os.path.join(o, g), os.path.getsize(os.path.join(o, g)), "bytes")
