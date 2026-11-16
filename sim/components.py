"""The hardware the airframe carries, as built: meshes and placements pulled
from the Onshape `Final Assembly`, cached in sim/assets/components/.

    uv run python -m sim.components --fetch    # refresh from Onshape
    uv run --with trimesh --with shapely python -m sim.components --profiles
    uv run python -m sim.components            # print what the meshes measure

(--fetch also re-slices the profiles, so it needs trimesh and shapely too.)

Two kinds of part, both in the `Flying Wing` part-studio frame (m, x forward,
y left, z up, origin at the root leading edge; the right-hand ones at y < 0):

  components   what goes *in* the wing, each its own part studio placed by
               the assembly: the AIO flight controller (a linked document),
               the 480 mAh 1S cell, the linear servo, and the motor with its
               prop.  Not printed.  airfoil_model sizes the packaging from
               these (BATTERY_*, FC_*, SERVO_*, MOTOR_BODY_LENGTH) and
               test_components checks the constants still match the meshes;
               sim.wing_cad drops them into a generated airframe to check
               they fit.
  hardware     the small printed parts that do not depend on the planform:
               the motor mount (flange and keyed spigot that plugs into the
               boom), the FC mount plate (the lid the board hangs from) and
               the battery clip (the strap under the belly).  Parts of the
               Flying Wing studio, so their placement is the identity.
               sim.wing_cad moves them to a generated design's stations and
               cuts the sockets they plug into.

placements.json holds each part's 4x4 transform (row-major, metres) into the
part-studio frame, and the mesh file it applies to.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "sim", "assets", "components")
PLACEMENTS = os.path.join(DIR, "placements.json")

# Onshape: the as-built document (airfoil.onshape) and the elements in it.
ASSEMBLY_ID = "8e364e94f22d49c4a15a2f6a"       # Final Assembly
FLYING_WING_ID = "b893633847e2c346141c4f25"    # Flying Wing part studio
# assembly instance -> part, by (element, part id); the FC is a linked
# document, pinned to the version the assembly references
COMPONENTS = {
    "fc": ("725039fa6d35a7137d0f2fb1", "JID"),
    "battery": ("5341144c0e4f055b7022abdc", "JHD"),     # 480mah 1s batt
    "servo": ("fa91fa7e7b4cd9909e4b79ea", "JHD"),       # right servo
    "motor": ("4560dfdd4185368926348b73", "JHD"),       # right motor + prop
}
HARDWARE = {                                            # Flying Wing parts
    "motor_mount": "JlD",
    "fc_plate": "RdCD",
    "battery_clip": "RoCD",
}
# The board in its mesh: its mid-plane above the mesh's lowest point, and how
# far its arm grommets reach below that plane once it is flipped.
FC_BOARD_MID = 2.96
FC_GROMMET_BELOW = 2.05
# The horn on the servo's slider, measured off the real one: a part of the
# servo's own studio, so its mesh is in the servo's frame.
SERVO_HORN = ("fa91fa7e7b4cd9909e4b79ea", "JVD")


# --- binary STL -----------------------------------------------------------------

_STL = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


def read_stl(path):
    """Triangles of a binary STL, (n, 3, 3) float64, in the file's units."""
    with open(path, "rb") as f:
        data = f.read()
    n = int.from_bytes(data[80:84], "little")
    return np.frombuffer(data[84:84 + n * _STL.itemsize], dtype=_STL)["v"].astype(float)


def write_stl(path, tris):
    tris = np.asarray(tris, float)
    rec = np.zeros(len(tris), dtype=_STL)
    rec["v"] = tris
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    rec["n"] = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(len(rec).to_bytes(4, "little"))
        f.write(rec.tobytes())


def transform(tris, T):
    """Triangles moved by a 4x4 transform."""
    T = np.asarray(T, float)
    return tris @ T[:3, :3].T + T[:3, 3]


def mirror_y(tris):
    """Mirror in the centre plane (right part -> left), winding kept outward."""
    m = tris * np.array([1.0, -1.0, 1.0])
    return m[:, ::-1]


# --- the catalogue ----------------------------------------------------------------


def load():
    """{name: {"mesh": file, "T": 4x4}} for every cached part."""
    with open(PLACEMENTS) as f:
        return {k: dict(v, T=np.array(v["T"], float)) for k, v in json.load(f)["parts"].items()}


def mesh(name, placed=True):
    """A part's triangles in metres -- in its own frame, or (placed) where the
    as-built assembly puts it in the part-studio frame."""
    p = load()[name]
    tris = read_stl(os.path.join(DIR, p["mesh"]))
    return transform(tris, p["T"]) if placed else tris


def bounds(name, placed=False):
    v = mesh(name, placed).reshape(-1, 3)
    return v.min(0), v.max(0)


def fetch():
    """Pull every component and hardware mesh, and the assembly placements."""
    import base64
    import urllib.parse
    import urllib.request

    from airfoil import onshape as osh

    doc, ws = osh.DOCUMENT_ID, osh.WORKSPACE_ID
    asm = osh._request("GET", f"/assemblies/d/{doc}/w/{ws}/e/{ASSEMBLY_ID}")
    ra = asm["rootAssembly"]
    inst = {i["id"]: i for i in ra["instances"]}
    access, secret = osh.credentials()
    token = base64.b64encode(f"{access}:{secret}".encode()).decode()

    def stl(i, out):
        wv = f"v/{i['documentVersion']}" if "documentVersion" in i else f"w/{ws}"
        query = urllib.parse.urlencode({"partIds": i["partId"], "units": "meter",
                                        "mode": "binary", "grouping": "true"})
        url = (f"{osh.BASE_URL}/api/{osh.API_VERSION}/partstudios/d/{i['documentId']}"
               f"/{wv}/e/{i['elementId']}/stl?{query}")
        req = urllib.request.Request(url, headers={
            "Authorization": f"Basic {token}", "Accept": "*/*"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        with open(os.path.join(DIR, out), "wb") as f:
            f.write(data)

    os.makedirs(DIR, exist_ok=True)
    parts = {}
    for occ in ra["occurrences"]:
        i = inst[occ["path"][0]]
        key = (i["elementId"], i["partId"])
        name = next((n for n, k in COMPONENTS.items() if k == key), None)
        if name is None and i["elementId"] == FLYING_WING_ID:
            name = next((n for n, pid in HARDWARE.items() if pid == i["partId"]), None)
        if name is None or name in parts:
            continue
        stl(i, f"{name}.stl")
        parts[name] = {"mesh": f"{name}.stl", "instance": i["name"],
                       "T": np.array(occ["transform"]).reshape(4, 4).tolist()}
    # hardware the assembly leaves out (the plate and the clip are only in
    # the part studio): already in the studio frame
    for name, pid in HARDWARE.items():
        if name not in parts:
            stl({"documentId": doc, "elementId": FLYING_WING_ID, "partId": pid},
                f"{name}.stl")
            parts[name] = {"mesh": f"{name}.stl", "instance": None,
                           "T": np.eye(4).tolist()}
    stl({"documentId": doc, "elementId": SERVO_HORN[0], "partId": SERVO_HORN[1]}, "servo_horn.stl")
    missing = (set(COMPONENTS) | set(HARDWARE)) - set(parts)
    if missing:
        raise RuntimeError(f"not in the assembly: {sorted(missing)}")
    with open(PLACEMENTS, "w") as f:
        json.dump({"_source": f"onshape d/{doc} w/{ws} assembly {ASSEMBLY_ID}",
                   "frame": "Flying Wing part studio: m, x fwd, y left, z up, "
                            "origin root LE; T maps each mesh into it",
                   "parts": parts}, f, indent=1)
    print(f"wrote {PLACEMENTS} and {len(parts)} meshes")


PROFILES = os.path.join(DIR, "profiles.json")


def extract_profiles():
    """The outlines sim.wing_cad cuts sockets from, sliced out of the meshes
    once (needs trimesh and shapely) and written to profiles.json, in mm, the
    part-studio frame:

      spigot   the motor mount's keyed spigot, across the motor axis (y, z
               about the shaft), and how far it reaches into the boom
      clip     the battery clip strap across the belly (y, z), and its
               fore-and-aft extent
      lid      the FC plate's top layer in plan (x, y), and its thickness

    plus the as-built references the CAD moves them from."""
    import trimesh
    from shapely.geometry import Polygon

    def tm(name):
        t = mesh(name)
        return trimesh.Trimesh(t.reshape(-1, 3), np.arange(t.size // 3).reshape(-1, 3))

    def loops(m, origin, normal, cols, tol=0.03):
        s = m.section(plane_origin=origin, plane_normal=normal)
        out = []
        for e in s.discrete:
            p = Polygon(e[:, cols] * 1e3).simplify(tol)
            out.append((p.area, np.round(np.array(p.exterior.coords)[:-1], 3).tolist()))
        return [pts for _, pts in sorted(out, reverse=True)]

    mm_lo, mm_hi = (v * 1e3 for v in bounds("motor_mount", True))
    shaft = [0.5 * (mm_lo[1] + mm_hi[1]), 0.5 * (mm_lo[2] + mm_hi[2])]
    m = tm("motor_mount")
    # the spigot is the part behind the flange: slice it near its end, clear
    # of the notches the radial screws bite into
    face = mm_hi[0]
    spigot = loops(m, [(mm_lo[0] + 0.5) / 1e3, 0, 0], [1, 0, 0], [1, 2])[0]
    # the motor's three screws through the flange: centres and radius
    holes = loops(m, [(face - 1.0) / 1e3, 0, 0], [1, 0, 0], [1, 2])
    holes = [np.array(h) for h in holes if Polygon(h).area < 3.0]
    screws = [[float(h[:, 0].mean() - shaft[0]), float(h[:, 1].mean() - shaft[1])] for h in holes]
    screw_r = float(np.mean([np.sqrt(Polygon(h).area / np.pi) for h in holes]))
    # the flange's own aft face: the first x behind the face where the
    # section stops being the full 11 mm disc
    xs = np.linspace(face - 0.05, mm_lo[0] + 0.05, 200)
    full = [max(np.ptp(np.array(l)[:, 0]) for l in loops(m, [x / 1e3, 0, 0], [1, 0, 0], [1, 2]))
            for x in xs]
    flange = float(face - xs[np.argmax(np.array(full) < 0.95 * (mm_hi[1] - mm_lo[1]))])

    cl_lo, cl_hi = (v * 1e3 for v in bounds("battery_clip", True))
    clip = loops(tm("battery_clip"), [0.5 * (cl_lo[0] + cl_hi[0]) / 1e3, 0, 0],
                 [1, 0, 0], [1, 2])[0]

    pl_lo, pl_hi = (v * 1e3 for v in bounds("fc_plate", True))
    pl = tm("fc_plate")
    lid = loops(pl, [0, 0, (pl_hi[2] - 0.2) / 1e3], [0, 0, 1], [0, 1])[0]
    zs = np.linspace(pl_hi[2] - 0.05, pl_lo[2] + 0.05, 200)
    area = [sum(Polygon(np.array(l)).area for l in loops(pl, [0, 0, z / 1e3], [0, 0, 1], [0, 1]))
            for z in zs]
    lid_t = float(pl_hi[2] - zs[np.argmax(np.array(area) < 0.5 * area[0])])

    prof = {
        "frame": "Flying Wing part studio, mm",
        "spigot": {"yz": spigot, "shaft": shaft, "face_x": float(face),
                   "flange": flange, "depth": float(face - flange - mm_lo[0]),
                   "screws": screws, "screw_r": screw_r},
        "clip": {"yz": clip, "x": [float(cl_lo[0]), float(cl_hi[0])]},
        "lid": {"xy": lid, "top_z": float(pl_hi[2]), "thickness": lid_t},
    }
    with open(PROFILES, "w") as f:
        json.dump(prof, f, indent=1)
    print(f"wrote {PROFILES}")


def profiles():
    with open(PROFILES) as f:
        return json.load(f)


# Servo envelope in its own mesh frame, mm: what the pocket is cut around.
# Measured off servo.stl: the body, its gearbox end, the mounting flange (a
# 0.5 mm plate across the body, 23 mm wide) and the output slider on the +y
# face, which strokes along x.  +x is the stroke toward the elevon.
SERVO_BOXES = {
    "body": ((-8.05, 7.94), (-18.0, 0.0)),
    "gearbox": ((1.51, 7.94), (-21.8, -18.0)),
    "flange": ((-11.58, 11.47), (-6.8, -6.3)),
    "slider": ((-6.09, -1.92), (0.0, 3.0)),
}
SERVO_HALF_DEPTH = 4.1
SERVO_STROKE = 9.0                        # linkage: servo_travel_mm
# where the lead leaves, x and y in the servo's frame: the body's end face (not
# the gearbox stub), at the corner on the output's side, as on the servo itself
SERVO_WIRE_EXIT = (-7.0, -18.0)
# The horn, in the servo's frame: the disc on the slider, and the arm along
# -z with two 0.8 mm holes, whose axes run along y through its plate.
HORN_AXIS = (-4.0, 0.0)                   # x, z of the disc on the slider
HORN_DISC_R = 2.6
HORN_PLATE = (3.0, 3.85)                  # y
HORN_ARM_TIP = -7.7                       # z
HORN_HOLES = (-4.3, -5.9)                 # z


def _placed_centre(name, local):
    T = load()[name]["T"]
    return T[:3, :3] @ (np.asarray(local, float) / 1e3) + T[:3, 3]


def as_built_layout():
    """The as-built hardware placement as a wing-config "layout" block (the
    CAD frame, m; the right-hand servo and motor), from the assembly."""
    blo, bhi = bounds("battery", True)
    flo, fhi = bounds("fc", True)
    T = load()["servo"]["T"]
    body = SERVO_BOXES["body"]
    c = _placed_centre("servo", (0.5 * sum(body[0]), -10.9, 0.0))
    mlo, mhi = bounds("motor_mount", True)
    return {
        "frame": "CAD: m, x forward from the root LE, y left, z up; the right "
                 "servo and motor (y < 0), the left ones are their mirror",
        "source": "as built (sim/assets/components/placements.json)",
        "battery": {"xFwd": float(bhi[0]), "xAft": float(blo[0]), "zFloor": float(blo[2])},
        "fc": {"x": float(0.5 * (flo[0] + fhi[0])), "zFloor": float(flo[2]),
               "stacked": float(flo[2] <= bhi[2] + 1e-4)},
        "servo": {"x": float(c[0]), "y": float(c[1]), "zFloor": float(c[2] - SERVO_HALF_DEPTH / 1e3),
                  "yawDeg": float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))},
        # the elevon horn's hole, behind and below the hinge axis (measured
        # off the control surface part)
        "horn": {"x": 0.0012, "y": 0.0100},
        "motor": {"mountX": float(mhi[0]), "y": float(0.5 * (mlo[1] + mhi[1])),
                  "z": float(0.5 * (mlo[2] + mhi[2]))},
    }


def main():
    if "--fetch" in sys.argv[1:]:
        fetch()
    if "--fetch" in sys.argv[1:] or "--profiles" in sys.argv[1:]:
        extract_profiles()
    for name, p in load().items():
        lo, hi = bounds(name)
        plo, phi = bounds(name, placed=True)
        print(f"{name:13s} size {np.round((hi - lo) * 1e3, 2)} mm   "
              f"placed {np.round(plo * 1e3, 1)} .. {np.round(phi * 1e3, 1)}")


if __name__ == "__main__":
    main()
