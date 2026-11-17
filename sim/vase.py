"""Airframe parts made ready for spiral vase printing, layer by layer.

In spiral vase mode OrcaSlicer prints one perimeter per layer and nothing
inside it, and above the bottom shell it keeps only the largest contour of
each layer's slice, its holes dropped (PrintObjectSlice: PositiveLargestContour)
-- and only the largest loop, if the perimeter's inward offset splits it
(PerimeterGenerator).  So the structure inside has to be modelled as negative
space: near-zero-width slits cut into the solid, which the single perimeter
follows in and back out again, the two passes either side fusing into one
double wall (Tom Stanton's vase-mode wings; vorpal.se, "3D printing with
unconventional vase mode", 2025; Ben Eadie's slotted vase method).  The rules
that follow, for every layer above the bottom shell:

  one contour   the slice is one region with no holes: every slit and every
                pocket connects to the outside through exactly one opening,
                a tree of slits entered from one point
  slit ends     a slit stops 2 line widths short of the skin opposite, so the
                perimeter round its end and the skin's run side by side
  no necks      nowhere narrower than a line width, or the perimeter splits
  overhangs     each layer's perimeter rests on the one below: it may step
                out by about half a line width a layer and no more

The structure: each slice is an airfoil-like section, and a single slit
enters it at the trailing edge and zigzags between the skins (a Warren truss
in section) to the leading edge.  Its apexes stand at fixed fractions of the
chord, so from layer to layer the webs move smoothly and stand as spanwise
corrugations.  Pockets the slit does not reach are connected to it by a
short slit of their own.  Islands (a part that splits in a layer) are joined
by a bridge.  Where a layer reaches out past the one below by more than an
overhang allows, the layers below are grown out under it at 45 degrees
(a printed skirt: report["support"] says where and how much).

The part is handed to the slicer as a stack of prisms, one per layer, cut at
the slicer's own layer boundaries: it slices each through the middle, so it
sees exactly the regions worked out here.
"""

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

SLIT = 0.01            # mm: the slits' width, near zero (the slicer's gap closing must be off)
SKIN_GAP = 2.0         # line widths from a slit's end to the skin opposite
APEX_FROM = 0.06       # the truss's apexes, as fractions of the chord from the trailing edge
APEX_TO = 0.94
OVERHANG = 0.5         # line widths a perimeter may step out past the one below
BRIDGE = 6.0           # mm a wall may span over the hollow with nothing under it
SIMPLIFY = 0.004       # mm


# --- slicing -------------------------------------------------------------------------


def _indexed(tris):
    v, inv = np.unique(np.round(tris.reshape(-1, 3), 6), axis=0, return_inverse=True)
    return v, inv.reshape(-1, 3)


def slice_mesh(tris, zs):
    """The closed regions of the mesh (n, 3, 3) at heights zs: [shapely
    geometry or None], even-odd.  Each crossing is worked out once per edge,
    so neighbouring triangles' segments meet exactly and chain into rings."""
    v, f = _indexed(tris)
    tz = v[f][:, :, 2]
    lo, hi = tz.min(1), tz.max(1)
    order = np.argsort(lo)
    lo_s = lo[order]
    out = []
    for z in zs:
        cand = order[: np.searchsorted(lo_s, z)]
        cand = cand[hi[cand] > z]
        if len(cand) == 0:
            out.append(None)
            continue
        ff = f[cand]
        above = v[ff][:, :, 2] > z
        n_up = above.sum(1)
        ff, above = ff[(n_up == 1) | (n_up == 2)], above[(n_up == 1) | (n_up == 2)]
        segs = []
        for k in range(3):
            a, b = ff[:, k], ff[:, (k + 1) % 3]
            cross = above[:, k] != above[:, (k + 1) % 3]
            segs.append((np.where(cross, np.minimum(a, b), -1), np.where(cross, np.maximum(a, b), -1)))
        # each triangle crosses on two of its edges: an edge is its (lo, hi) vertex pair
        e = np.stack([np.stack(s, 1) for s in segs], 1)            # (n, 3 edges, 2)
        hit = e[:, :, 0] >= 0
        ends = [e[i][hit[i]] for i in range(len(e))]
        keys, pts = {}, []

        def key(pair):
            t = (int(pair[0]), int(pair[1]))
            if t not in keys:
                p, q = v[t[0]], v[t[1]]
                s = (z - p[2]) / (q[2] - p[2])
                keys[t] = len(pts)
                pts.append(p[:2] + s * (q[:2] - p[:2]))
            return keys[t]

        adj = {}
        for en in ends:
            if len(en) != 2:
                continue
            a, b = key(en[0]), key(en[1])
            if a == b:                                   # a degenerate triangle's
                continue
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        pts = np.array(pts)
        seen, rings = set(), []
        for s in adj:
            if s in seen:
                continue
            ring, prev, cur = [s], None, s
            seen.add(s)
            while True:
                nxt = [n for n in adj[cur] if n != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
                if cur == s or cur in seen:
                    break
                seen.add(cur)
                ring.append(cur)
            if len(ring) >= 3:
                rings.append(Polygon(pts[ring]).buffer(0))
        g = Polygon()
        for r in rings:
            g = g.symmetric_difference(r)
        out.append(g if not g.is_empty else None)
    return out


def _parts(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and not p.is_empty]


def _largest(g):
    ps = _parts(g)
    return max(ps, key=lambda p: p.area) if ps else None


# --- the truss ------------------------------------------------------------------------


def chord_frame(regions):
    """The parts's chord direction in the bed's plane and which way along it
    the trailing edge is: (origin, unit chord pointing from the trailing edge
    to the leading edge, unit normal).  The chord is the principal axis of
    all the layers' outlines; the trailing edge the end where the sections
    are thinner."""
    pts = np.concatenate([np.asarray(r.exterior.coords) for r in regions if r is not None])
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]
    nrm = np.array([-ax[1], ax[0]])
    u = (pts - c) @ ax
    vv = (pts - c) @ nrm
    span = np.ptp(u)
    lo_end = u < u.min() + 0.15 * span
    hi_end = u > u.max() - 0.15 * span
    thin_lo = np.ptp(vv[lo_end]) if lo_end.any() else 0.0
    thin_hi = np.ptp(vv[hi_end]) if hi_end.any() else 0.0
    if thin_hi < thin_lo:
        ax, nrm = -ax, -nrm
    return c, ax, nrm


def _across(region, c, ax, nrm, u):
    """The region's extent across the chord at station u: (lo, hi) of the
    longest run of the line there inside it, or None."""
    p = c + ax * u
    big = 1e3
    line = LineString([p - nrm * big, p + nrm * big])
    inter = region.intersection(line)
    segs = [s for s in getattr(inter, "geoms", [inter]) if isinstance(s, LineString) and not s.is_empty]
    if not segs:
        return None
    s = max(segs, key=lambda s: s.length)
    vv = (np.asarray(s.coords) - c) @ nrm
    return float(vv.min()), float(vv.max())


def truss_path(region, frame, line_w, n_apex):
    """The slit's centre line in one layer: in at the trailing edge, along
    the middle to the first apex, then zigzagging between the skins (SKIN_GAP
    line widths in from each) at n_apex fixed fractions of the chord.  An
    apex where the section is too thin for the gaps either side comes in to
    the middle, so the webs fade out smoothly rather than vanishing."""
    c, ax, nrm = frame
    u_all = (np.asarray(region.exterior.coords) - c) @ ax
    u0, u1 = float(u_all.min()), float(u_all.max())
    gap = SKIN_GAP * line_w
    fr = np.linspace(APEX_FROM, APEX_TO, n_apex)
    path = []
    te = _across(region, c, ax, nrm, u0 + 0.3)
    if te is None:
        return None
    mid_te = 0.5 * (te[0] + te[1])
    path.append(c + ax * (u0 - 1.0) + nrm * mid_te)
    for k, f in enumerate(fr):
        u = u0 + f * (u1 - u0)
        ext = _across(region, c, ax, nrm, u)
        if ext is None:
            continue
        lo, hi = ext
        mid = 0.5 * (lo + hi)
        reach = max(0.0, 0.5 * (hi - lo) - gap)
        v = mid + (reach if k % 2 == 0 else -reach)
        path.append(c + ax * u + nrm * v)
    return np.array(path) if len(path) >= 2 else None


def _to_first_hole(path, region):
    """The path up to just inside the first hole of the region it reaches."""
    holes = unary_union([Polygon(h) for h in region.interiors])
    line = LineString(path)
    hit = line.intersection(holes.buffer(SLIT))          # the first touch, however slight
    if hit.is_empty:
        return path
    d = min(line.project(Point(c)) for g in getattr(hit, "geoms", [hit]) for c in g.coords)
    run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    keep = path[run < d]
    end = np.asarray(line.interpolate(min(d + 0.1, line.length)).coords[0])
    return np.vstack([keep, end]) if len(keep) else None


def _slit(path):
    return LineString(path).buffer(0.5 * SLIT, cap_style="flat", join_style="mitre", mitre_limit=10.0)


# --- joining what spiral mode would drop ------------------------------------------------


def connect_holes(region, line_w):
    """Each hole joined to the outside (the slit network is outside) by a
    slit along the shortest way: [(region, connectors)]."""
    cons = []
    for _ in range(50):
        if not isinstance(region, Polygon) or not region.interiors:
            break
        hole = min(region.interiors, key=lambda r: Polygon(r).area)
        a, b = nearest_points(LineString(hole.coords), LineString(region.exterior.coords))
        d = np.array(b.coords[0]) - np.array(a.coords[0])
        n = np.linalg.norm(d)
        if n < 1e-9:
            break
        d /= n
        seg = np.array([np.array(a.coords[0]) - d * 0.05, np.array(b.coords[0]) + d * 0.05])
        cons.append(seg)
        region = _largest(region.difference(_slit(seg)))
        if region is None:
            break
    return region, cons


def join_islands(geom, line_w):
    """The pieces of one layer made one: each smaller island bridged to the
    biggest by a strip two line widths wide along the shortest way."""
    ps = sorted(_parts(geom), key=lambda p: -p.area)
    if len(ps) <= 1:
        return (ps[0] if ps else None), []
    main, bridges = ps[0], []
    for p in ps[1:]:
        if p.area < (line_w ** 2):
            continue                                  # a speck: let it go
        a, b = nearest_points(p, main)
        seg = LineString([a, b])
        strip = seg.buffer(line_w * 1.1, cap_style="round") if seg.length > 1e-6 else a.buffer(line_w)
        main = _largest(unary_union([main, p, strip]))
        bridges.append(strip)
    return main, bridges


# --- overhangs ----------------------------------------------------------------------------


def grow_under_overhangs(regions, line_w, first_spiral):
    """From the top down: each layer grown out to within OVERHANG line widths
    of the one above it, so no perimeter steps out over air by more than
    that.  [(layer, mm2 added)] says where the skirts went."""
    d = OVERHANG * line_w
    added = []
    for k in range(len(regions) - 1, first_spiral, -1):
        up, lo = regions[k], regions[k - 1]
        if up is None or lo is None:
            continue
        # only out into the open: under a pocket's end there is no
        # perimeter to hold up (the inside is not printed)
        outer = Polygon(lo.exterior)
        extra = up.buffer(-d).difference(outer)
        if extra.is_empty or extra.area < 0.05:
            continue
        grown = _largest(unary_union([lo, extra.buffer(1e-4)]))
        if grown is not None:
            added.append((k - 1, float(grown.area - lo.area)))
            regions[k - 1] = grown
    return added


# --- the whole part --------------------------------------------------------------------------


def layer_bounds(height, layer_h, first_h):
    """The slicer's layer boundaries from the bed up."""
    b = [0.0, first_h]
    while b[-1] < height - 1e-6:
        b.append(b[-1] + layer_h)
    return np.array(b)


def prepare(tris, line_w=0.42, layer_h=0.2, first_h=0.2, bottom_layers=2, structure=True):
    """The part (triangles, as it stands on the bed, z up from 0) worked
    into one region per layer: (bounds, regions, report)."""
    z0 = float(tris[:, :, 2].min())
    tris = tris - np.array([0.0, 0.0, z0])
    height = float(tris[:, :, 2].max())
    bounds = layer_bounds(height, layer_h, first_h)
    mids = 0.5 * (bounds[:-1] + bounds[1:])
    raw = slice_mesh(tris, mids)
    rep = {"layers": len(mids), "islands_joined": [], "holes_connected": [], "no_structure": [],
           "necks": [], "unsupported": []}
    regions = []
    for k, g in enumerate(raw):
        if g is None:
            regions.append(None)
            continue
        if k < bottom_layers:                         # the bottom shell: sliced as it is
            regions.append(g)
            continue
        main, br = join_islands(g, line_w)
        if br:
            rep["islands_joined"].append(k)
        regions.append(main)
    rep["support"] = grow_under_overhangs(regions, line_w, bottom_layers)
    spiral = [r for k, r in enumerate(regions) if k >= bottom_layers and r is not None]
    frame = chord_frame(spiral) if spiral else None
    n_apex = 0
    if structure and frame is not None:
        # webs at about 45 deg: apexes a section's depth (less the gaps) apart
        ref = max(spiral, key=lambda r: r.area)
        c, ax, nrm = frame
        u = (np.asarray(ref.exterior.coords) - c) @ ax
        chord = float(np.ptp(u))
        depth = ref.area / max(chord, 1e-9) * 1.4    # the mean depth, roughly its maximum
        pitch = max(depth - 2.0 * SKIN_GAP * line_w, 2.0)
        n_apex = max(2, int(round((APEX_TO - APEX_FROM) * chord / pitch)) + 1)
    rep["apexes"] = n_apex
    ref_chord = chord if n_apex else 0.0
    # the truss in every layer, and each layer one region
    out = []
    for k, r in enumerate(regions):
        if r is None or k < bottom_layers:
            out.append(r)
            continue
        if n_apex and _chord(r, frame) > 0.4 * ref_chord:     # not in a pin or a stub
            path = truss_path(r, frame, line_w, n_apex)
            cut = _parts(r.difference(_slit(path))) if path is not None else []
            if len(cut) > 1 and r.interiors:
                # two legs through one pocket cut off what lies between them:
                # the slit stops where it first reaches a pocket (which then
                # joins the outside through it)
                path = _to_first_hole(path, r)
                cut = _parts(r.difference(_slit(path))) if path is not None else []
            if len(cut) == 1:
                r = cut[0]
            else:
                rep["no_structure"].append(k)
        out.append(r)
    # from the top down: what each layer's perimeter needs under it, slit into
    # the layers below as walls flaring out at 45 deg until they reach a skin
    carried = None
    rep["internal_supports"] = []
    for k in range(len(out) - 1, bottom_layers - 1, -1):
        r = out[k]
        if r is None:
            carried = None
            continue
        if carried is not None:
            r, n = _support_walls(r, carried, line_w)
            if n:
                rep["internal_supports"].append(k)
        r, cons = connect_holes(orient(r, 1.0), line_w)
        if cons:
            rep["holes_connected"].append(k)
        r = r.simplify(SIMPLIFY, preserve_topology=True) if r is not None else None
        out[k] = r
        lower = out[k - 1] if k - 1 >= bottom_layers else None
        grown = carried.buffer(OVERHANG * line_w) if carried is not None else None
        need = _unheld(r, lower, line_w, grown) if lower is not None else None
        carried = unary_union([g for g in (need, grown) if g is not None and not g.is_empty]) \
            if (need is not None or grown is not None) else None
        if carried is not None and (carried.is_empty or lower is None):
            carried = None
        # ...each within the hollow cell it is in, between the webs and the
        # skin: a web or the skin holds it up where it meets one
        if carried is not None:
            cells = _parts(lower.buffer(-line_w))
            carried = unary_union([c.intersection(carried.buffer(0.0)) if c.intersects(carried) else Polygon()
                                   for c in cells] + [Polygon()])
            carried = carried if not carried.is_empty else None
        # once the walls have reached the skin all round they stop
        if carried is not None and lower is not None:
            zone = lower.buffer(-1.5 * line_w)
            if carried.boundary.intersection(zone).length < 0.2:
                carried = None
    for k, r in enumerate(out):
        # (slivers thinner than a line, as at the trailing edge, are only
        # dropped; a neck that cuts off more loses what is beyond it)
        if k >= bottom_layers and r is not None and \
                len([q for q in _parts(r.buffer(-0.5 * line_w)) if q.area > 2.0]) > 1:
            rep["necks"].append(k)
    rep["unsupported"] = unsupported(out, line_w, bottom_layers)
    return bounds, out, rep


def _chord(region, frame):
    c, ax, _ = frame
    return float(np.ptp((np.asarray(region.exterior.coords) - c) @ ax))


def _centre_line(region, line_w):
    """Where the perimeter runs: half a line in from the edge."""
    return region.buffer(-0.5 * line_w).boundary


def _unheld(upper, lower, line_w, walls=None):
    """The shapes whose edges are the upper layer's perimeter where nothing
    in the lower one holds it up, inside the lower one (out in the open is
    grow_under_overhangs' job): a closed run becomes the area it encloses,
    an open one a strip along it."""
    up = _centre_line(upper, line_w)
    held = _centre_line(lower, line_w)
    if walls is not None and not walls.is_empty:          # the support walls going on down
        held = held.union(walls.boundary)
    held = held.buffer(OVERHANG * line_w + 0.05)
    free = up.difference(held).intersection(lower.buffer(-1.5 * line_w))
    shapes = []
    for piece in getattr(free, "geoms", [free]):
        if not isinstance(piece, LineString) or piece.length < 2.0 * line_w:
            continue
        if piece.is_ring:
            shapes.append(Polygon(piece.coords))
        elif piece.length > BRIDGE or piece.length > 1.1 * Point(piece.coords[0]).distance(
                Point(piece.coords[-1])):
            # (a shorter straight run bridges, held at its ends; a curved one
            # does not)
            shapes.append(piece.buffer(0.5 * OVERHANG * line_w, cap_style="flat"))
    return unary_union(shapes) if shapes else None


def _support_walls(region, shape, line_w):
    """Slits along the edge of ``shape`` where it lies inside the region's
    hollow (clear of the skin), each closed loop opened by a gap so what it
    encloses stays joined on: (region, how many)."""
    zone = region.buffer(-1.5 * line_w)
    walls = shape.boundary.intersection(zone)
    n = 0
    for w in getattr(walls, "geoms", [walls]):
        if not isinstance(w, LineString) or w.length < line_w:
            continue
        coords = np.asarray(w.coords)
        if w.is_ring:
            # a gap of 2.5 lines where the loop comes nearest the outside
            ext = LineString(region.exterior.coords)
            dists = [ext.distance(Point(p)) for p in coords[:-1]]
            i0 = int(np.argmin(dists))
            coords = np.roll(coords[:-1], -i0, axis=0)
            run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))])
            keep = (run > 1.25 * line_w) & (run < run[-1] - 1.25 * line_w)
            coords = coords[keep]
            if len(coords) < 2:
                continue
        cut = _parts(region.difference(_slit(coords)))
        if len(cut) == 1:
            region = cut[0]
            n += 1
    return region, n


def unsupported(regions, line_w, first_spiral):
    """Per layer, the area of its perimeter (a line width in from its edge)
    with nothing of the perimeter below within OVERHANG line widths:
    [(layer, mm2)] where it is more than a speck."""
    out = []
    band = lambda r: r.difference(r.buffer(-line_w)) if r is not None else None
    prev = None
    for k, r in enumerate(regions):
        b = band(r)
        if k > first_spiral and b is not None and prev is not None:
            free = b.difference(prev.buffer(OVERHANG * line_w + 0.5 * line_w))
            if free.area > 0.5:
                out.append((k, float(free.area)))
        prev = b if b is not None else prev
    return out


def stack_mesh(bounds, regions, shift=(0.0, 0.0, 0.0)):
    """Triangles (n, 3, 3): each layer's region a prism between its
    boundaries, a run of identical layers one prism."""
    tris = []
    k, n = 0, len(regions)
    while k < n:
        r = regions[k]
        if r is None:
            k += 1
            continue
        j = k + 1
        while j < n and regions[j] is not None and regions[j].equals_exact(r, 1e-6):
            j += 1
        za, zb = bounds[k], bounds[j]
        for p in _parts(r):
            p = orient(p.buffer(0), 1.0)
            for ring in [p.exterior, *p.interiors]:
                xy = np.asarray(ring.coords)[:-1]
                # (no repeated points: a wall of no width slices into nothing)
                xy = xy[np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1) > 1e-6]
                a, b = xy, np.roll(xy, -1, axis=0)
                A0 = np.column_stack([a, np.full(len(a), za)])
                B0 = np.column_stack([b, np.full(len(a), za)])
                A1 = np.column_stack([a, np.full(len(a), zb)])
                B1 = np.column_stack([b, np.full(len(a), zb)])
                tris.append(np.stack([A0, B0, B1], 1))
                tris.append(np.stack([A0, B1, A1], 1))
            cap = shapely.constrained_delaunay_triangles(p)
            for t in cap.geoms:
                xy = np.asarray(orient(t, 1.0).exterior.coords)[:3]
                top = np.column_stack([xy, np.full(3, zb)])
                bot = np.column_stack([xy[::-1], np.full(3, za)])
                tris.append(top[None])
                tris.append(bot[None])
        k = j
    out = np.concatenate(tris, 0) if tris else np.zeros((0, 3, 3))
    return out + np.asarray(shift)


def summary(rep):
    def runs(ks):
        if not ks:
            return "none"
        ks = sorted(ks)
        out, a, b = [], ks[0], ks[0]
        for x in ks[1:]:
            if x != b + 1:
                out.append((a, b))
                a = x
            b = x
        out.append((a, b))
        return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out)
    sup = rep["support"]
    uns = rep["unsupported"]
    return (f"{rep['layers']} layers, {rep['apexes']} truss apexes; islands joined: "
            f"{runs(rep['islands_joined'])}; holes connected: {runs(rep['holes_connected'])}; "
            f"no truss: {runs(rep['no_structure'])}; necks: {runs(rep['necks'])}; "
            f"skirts under overhangs: {len(sup)} layers, {sum(a for _, a in sup):.0f} mm2; "
            f"perimeter still unsupported: {runs([k for k, _ in uns])} "
            f"({sum(a for _, a in uns):.0f} mm2)")
