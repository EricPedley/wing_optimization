"""Build a flying site from sim/sites.py into sim/assets/sites/<name>/.

    uv run --no-project --with numpy --with pillow python -m sim.site_build cherry_chase

Writes, in sim coordinates (+x launch heading, +z pilot's right, +y up,
metres above the pilot's ground; see sim/terrain.py):
  local.bin      ground height grid (USGS 3DEP elevation)
  ground.png     the ground photo (USGS orthoimagery, public domain),
                 resampled onto the sim's x/z axes; site.json says where
  scenery.bin    school buildings (OpenStreetMap), fences, backstops, trees
                 (sim/scenery.py format; alpha < 255 = see-through mesh)
  obstacles.bin  what the aircraft crashes into (see read in obstacles.h)
  sky.png        the sky and distant skyline, ray-cast from the pilot's eye
  site.json      pilot spot, launch heading, ground photo placement
  osm.json, tiles/   caches of the downloads (rerun offline)

Data: elevation USGS 3DEP via AWS Terrain Tiles; ground photo USGS
National Map orthoimagery; buildings (c) OpenStreetMap contributors (ODbL).
"""

import json
import math
import os
import random
import struct
import sys
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

from sim import scenery as S
from sim import terrain as T
from sim.sites import SITES

UA = {"User-Agent": "wingsim-site-build"}
USGS_EXPORT = ("https://basemap.nationalmap.gov/arcgis/rest/services/"
               "USGSImageryOnly/MapServer/export?")
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]

WALL = (212, 200, 172)
ROOF = (150, 150, 146)
POST = (95, 95, 95)
RAIL = (120, 120, 118)
MESH = (150, 150, 146, 70)        # chain-link seen from a distance: a grey haze
BACKSTOP_MESH = (150, 150, 146, 100)
TRUNK = (92, 72, 52)


def configure(name):
    site = SITES[name]
    out = os.path.join(T.ROOT, "sim", "assets", "sites", name)
    os.makedirs(out, exist_ok=True)
    # sites.py traces its points from lat/lon; everything built is from the pilot
    pe, pn = site.get("pilot", (0.0, 0.0))
    T.PILOT_LAT = site["lat"] + pn / 111320.0
    T.PILOT_LON = site["lon"] + pe / (111320.0 * math.cos(math.radians(site["lat"])))
    site = dict(site, pilot=(pe, pn))
    for key in ("fences", "backstops", "tree_belts"):
        site[key] = [dict(o, pts=[(e - pe, n - pn) for e, n in o["pts"]]) for o in site[key]]
    T.LAUNCH_HEADING = site["launch_heading"]
    T.EYE_HEIGHT = site["eye_height"]
    T.TERRAIN_DIR = out
    T.TILE_DIR = os.path.join(out, "tiles")
    T.LOCAL_OUT = os.path.join(out, "local.bin")
    T.LOCAL_HALF = site["half"]
    T.LOCAL_STEP = site["step"]
    T.SKY_OUT = os.path.join(out, "sky.png")
    T.FEATURES_OUT = os.path.join(out, "features.json")
    return site, out


def en(lat, lon):
    return ((lon - T.PILOT_LON) * 111320.0 * math.cos(math.radians(T.PILOT_LAT)),
            (lat - T.PILOT_LAT) * 111320.0)


def sim(e, n):
    return np.array(T.en_to_sim(e, n))


def inside(poly, p):
    """Point in polygon (even-odd), both in the same 2D frame."""
    x, y = p
    hit = False
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i - 1], poly[i]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


# --- downloads ----------------------------------------------------------------------


def fetch_osm(site, out):
    path = os.path.join(out, "osm.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    r = site["half"] + 100.0
    query = (f"[out:json][timeout:90];(way[\"building\"](around:{r},{T.PILOT_LAT},{T.PILOT_LON});"
             f"way({site['osm_school_way']}););out body geom;")
    last = None
    for url in OVERPASS:           # the public servers are often at capacity
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                         headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
            break
        except Exception as ex:   # noqa: BLE001 - try the next mirror
            last = ex
            print(f"  {url}: {ex}")
    else:
        raise RuntimeError(f"no Overpass server answered: {last}")
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def ground_photo(site, out):
    """USGS orthophoto over the site, resampled onto the sim x/z grid."""
    half, res = site["half"], site["ground_res"]
    src = os.path.join(out, "tiles", "ortho_usgs.png")
    reach = half * 1.45                       # covers the square turned to any heading
    src_res = 0.25
    if not os.path.exists(src):
        lat, lon = site["lat"], site["lon"]   # (centred there, not on the pilot: the cache keeps)
        mlon = 111320.0 * math.cos(math.radians(lat))
        bbox = (f"{lon - reach / mlon},{lat - reach / 111320.0},"
                f"{lon + reach / mlon},{lat + reach / 111320.0}")
        px = int(round(2 * reach / src_res))
        q = dict(bbox=bbox, bboxSR=4326, imageSR=3857, size=f"{px},{px}",
                 format="png24", f="image")
        os.makedirs(os.path.dirname(src), exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(USGS_EXPORT + urllib.parse.urlencode(q),
                                                           headers=UA), timeout=180) as r:
            data = r.read()
        with open(src, "wb") as f:
            f.write(data)
    img = np.asarray(Image.open(src).convert("RGB"), np.float32)
    n_src = img.shape[0]
    src_res = 2 * reach / n_src
    n = int(round(2 * half / res))
    c = -half + (np.arange(n) + 0.5) * res
    zz, xx = np.meshgrid(c, c, indexing="ij")            # rows = z, cols = x
    e, nn = T.sim_to_en(xx, zz)
    e, nn = e + site["pilot"][0], nn + site["pilot"][1]
    col = (e + reach) / src_res - 0.5
    row = (reach - nn) / src_res - 0.5
    c0 = np.clip(np.floor(col).astype(int), 0, n_src - 2)
    r0 = np.clip(np.floor(row).astype(int), 0, n_src - 2)
    tc = np.clip(col - c0, 0, 1)[..., None]
    tr = np.clip(row - r0, 0, 1)[..., None]
    pix = ((img[r0, c0] * (1 - tc) + img[r0, c0 + 1] * tc) * (1 - tr)
           + (img[r0 + 1, c0] * (1 - tc) + img[r0 + 1, c0 + 1] * tc) * tr)
    Image.fromarray(np.clip(pix, 0, 255).astype(np.uint8)).save(
        os.path.join(out, "ground.png"), optimize=True)
    return {"groundImage": "ground.png", "groundX0": -half, "groundZ0": -half,
            "groundSize": 2 * half}


# --- obstacles (what the aircraft crashes into) ------------------------------------------


class Obstacles:
    def __init__(self):
        self.cyl, self.ell, self.walls, self.prisms = [], [], [], []

    def write(self, path):
        with open(path, "wb") as f:
            f.write(struct.pack("<4i", len(self.cyl), len(self.ell), len(self.walls),
                                len(self.prisms)))
            for c in self.cyl:          # x, z, y0, y1, r
                f.write(struct.pack("<5f", *c))
            for e in self.ell:          # x, y, z, horizontal radius, vertical radius
                f.write(struct.pack("<5f", *e))
            for w in self.walls:        # x0, z0, x1, z1, y0, y1, half thickness
                f.write(struct.pack("<7f", *w))
            for y0, y1, pts in self.prisms:   # n, y0, y1, n x (x, z)
                f.write(struct.pack("<i2f", len(pts), y0, y1))
                for p in pts:
                    f.write(struct.pack("<2f", *p))


# --- models ---------------------------------------------------------------------------


def box_post(b, x, z, y0, y1, r, rgb):
    c = [(x - r, z - r), (x + r, z - r), (x + r, z + r), (x - r, z + r)]
    for i in range(4):
        a, d = c[i], c[(i + 1) % 4]
        b.quad((a[0], y0, a[1]), (d[0], y0, d[1]), (d[0], y1, d[1]), (a[0], y1, a[1]), rgb)
    b.quad(*((p[0], y1, p[1]) for p in c), rgb)


def chain_link(b, obs, ground, pts_en, height, mesh_rgb, post_every=3.0, post_r=0.035):
    pts = [sim(*p) for p in pts_en]
    for a, c in zip(pts[:-1], pts[1:]):
        length = float(np.linalg.norm(c - a))
        n = max(1, int(math.ceil(length / post_every)))
        for i in range(n):
            p, q = a + (c - a) * i / n, a + (c - a) * (i + 1) / n
            gp, gq = float(ground.at(*p)), float(ground.at(*q))
            b.quad((p[0], gp, p[1]), (q[0], gq, q[1]), (q[0], gq + height, q[1]),
                   (p[0], gp + height, p[1]), mesh_rgb)
            b.line((p[0], gp + height, p[1]), (q[0], gq + height, q[1]), RAIL)
            box_post(b, p[0], p[1], gp - 0.2, gp + height + 0.05, post_r, POST)
        box_post(b, c[0], c[1], float(ground.at(*c)) - 0.2,
                 float(ground.at(*c)) + height + 0.05, post_r, POST)
        g = float(min(ground.at(*a), ground.at(*c)))
        obs.walls.append((a[0], a[1], c[0], c[1], g - 1.0, g + height, 0.1))


def tree(b, obs, ground, x, z, height, rng):
    g = float(ground.at(x, z))
    trunk_h = height * rng.uniform(0.25, 0.35)
    trunk_r = 0.12 + 0.02 * height
    crown_rv = (height - trunk_h) / 2 * 1.05
    crown_rh = height * rng.uniform(0.26, 0.34)
    cy = g + trunk_h + crown_rv * 0.9
    ring = [(x + trunk_r * math.cos(a), z + trunk_r * math.sin(a))
            for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
    for i in range(6):
        p, q = ring[i], ring[(i + 1) % 6]
        b.quad((p[0], g - 0.2, p[1]), (q[0], g - 0.2, q[1]), (q[0], cy, q[1]), (p[0], cy, p[1]), TRUNK)
    # crown: a lumpy low-poly ellipsoid, one green per tree
    green = (int(rng.uniform(55, 85)), int(rng.uniform(85, 115)), int(rng.uniform(45, 65)))
    nlon, nlat = 9, 5
    verts = {}
    for j in range(nlat + 1):
        phi = math.pi * j / nlat - math.pi / 2
        for i in range(nlon):
            th = 2 * math.pi * (i + 0.5 * (j % 2)) / nlon
            k = 1.0 if j in (0, nlat) else rng.uniform(0.85, 1.12)
            verts[j, i] = (x + crown_rh * k * math.cos(phi) * math.cos(th),
                           cy + crown_rv * math.sin(phi),
                           z + crown_rh * k * math.cos(phi) * math.sin(th))
    for j in range(nlat):
        for i in range(nlon):
            a, c = verts[j, i], verts[j, (i + 1) % nlon]
            d, e = verts[j + 1, (i + 1) % nlon], verts[j + 1, i]
            if j > 0:
                b.tri(a, c, e, green)
            if j < nlat - 1:
                b.tri(c, d, e, green)
    obs.cyl.append((x, z, g - 1.0, cy, trunk_r + 0.05))
    obs.ell.append((x, cy, z, crown_rh * 0.85, crown_rv * 0.85))


def scatter(poly_en, spacing, rng):
    """Seeded Poisson-disc points inside a polygon (east/north)."""
    xs, ys = [p[0] for p in poly_en], [p[1] for p in poly_en]
    pts = []
    for _ in range(4000):
        p = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if inside(poly_en, p) and all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= spacing ** 2
                                      for q in pts):
            pts.append(p)
    return pts


def school_buildings(b, obs, ground, site, data):
    school = next(e for e in data["elements"] if e.get("id") == site["osm_school_way"])
    school_en = [en(p["lat"], p["lon"]) for p in school["geometry"]]
    count = 0
    for e in data["elements"]:
        tags = e.get("tags", {})
        if "building" not in tags or not e.get("geometry"):
            continue
        ring = [en(p["lat"], p["lon"]) for p in e["geometry"]]
        if ring[0] == ring[-1]:
            ring = ring[:-1]
        cen = (sum(p[0] for p in ring) / len(ring), sum(p[1] for p in ring) / len(ring))
        if len(ring) < 3 or not inside(school_en, cen):
            continue                   # the houses round the school are not modelled
        levels = tags.get("building:levels")
        h = (3.2 * float(levels) + 0.8) if levels and levels.replace(".", "").isdigit() \
            else site["building_height"]
        pts = [tuple(sim(*p)) for p in ring]
        gh = [float(ground.at(*p)) for p in pts]
        base, top = min(gh) - 0.5, float(np.median(gh)) + h
        for i in range(len(pts)):
            a, c = pts[i], pts[(i + 1) % len(pts)]
            b.quad((a[0], base, a[1]), (c[0], base, c[1]), (c[0], top, c[1]), (a[0], top, a[1]), WALL)
        for i0, i1, i2 in S.ear_clip(pts):
            b.tri(*((pts[i][0], top, pts[i][1]) for i in (i0, i1, i2)), ROOF)
        obs.prisms.append((base, top, pts))
        count += 1
    return count


# --- main ---------------------------------------------------------------------------------


def main(argv):
    if len(argv) != 1 or argv[0] not in SITES:
        sys.exit(f"usage: python -m sim.site_build <{'|'.join(SITES)}>")
    site, out = configure(argv[0])
    print(f"site {argv[0]}: {site['title']} -> {out}")

    near, far = T.Dem(14, r=2), T.Dem(11)
    ground_elev = float(near.sample(0.0, 0.0))
    T.write_local(near, ground_elev)
    with open(T.FEATURES_OUT, "w") as f:
        json.dump({}, f)               # no runway here

    info = ground_photo(site, out)
    print(f"wrote ground.png ({info['groundSize']:.0f} m square)")

    ground = S.Ground(T.LOCAL_OUT)
    b, obs = S.Builder(), Obstacles()
    nb = school_buildings(b, obs, ground, site, fetch_osm(site, out))
    for fence in site["fences"]:
        chain_link(b, obs, ground, fence["pts"], fence["height"], MESH)
    for bs in site["backstops"]:
        chain_link(b, obs, ground, bs["pts"], bs["height"], BACKSTOP_MESH,
                   post_every=2.5, post_r=0.04)
    rng = random.Random(site["seed"])
    nt = 0
    for belt in site["tree_belts"]:
        for e, n in scatter(belt["pts"], belt["spacing"], rng):
            x, z = T.en_to_sim(e, n)
            tree(b, obs, ground, x, z, rng.uniform(*belt["height"]), rng)
            nt += 1
    b.write(os.path.join(out, "scenery.bin"))
    obs.write(os.path.join(out, "obstacles.bin"))
    print(f"wrote scenery.bin: {nb} school buildings, {len(site['fences'])} fences, "
          f"{len(site['backstops'])} backstops, {nt} trees; {len(b.tris) // 3} triangles")

    im = T.annotate(T.render_sky(near, far, ground_elev))
    im.save(T.SKY_OUT, optimize=True)
    print(f"wrote {T.SKY_OUT}")
    with open(os.path.join(out, "site.json"), "w") as f:
        json.dump({"title": site["title"], "lat": T.PILOT_LAT, "lon": T.PILOT_LON,
                   "groundElevation": ground_elev, "launchHeadingDeg": T.LAUNCH_HEADING,
                   "eyeHeight": T.EYE_HEIGHT, **info}, f, indent=2)
    print("wrote site.json")


if __name__ == "__main__":
    main(sys.argv[1:])
