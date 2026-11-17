"""sim.vase: what spiral vase mode keeps of each layer is all of it."""

import numpy as np
from shapely.geometry import Point, Polygon

from sim import vase


def _airfoil(chord, t, n=60):
    """A symmetric section, trailing edge at x = 0, leading edge at x = chord."""
    x = chord * (1.0 - np.cos(np.linspace(0.0, np.pi, n))) / 2.0
    xc = x / chord
    half = 5.0 * t * chord * (0.2969 * np.sqrt(1.0 - xc) - 0.126 * (1.0 - xc) - 0.3516 * (1.0 - xc) ** 2
                              + 0.2843 * (1.0 - xc) ** 3 - 0.1036 * (1.0 - xc) ** 4)
    half = np.maximum(half, 0.0)
    return Polygon(np.vstack([np.column_stack([x, half]), np.column_stack([x[::-1], -half[::-1]])]))


def _part():
    """A tapered wing 20 mm tall standing on its root, with a pocket up from
    the bed for its first 3 mm (as the elevon's horn pocket)."""
    bounds = vase.layer_bounds(20.0, 0.2, 0.2)
    layers = []
    for k in range(len(bounds) - 1):
        z = 0.5 * (bounds[k] + bounds[k + 1])
        sec = _airfoil(40.0 - 0.5 * z, 0.18)
        if z < 3.0:
            sec = sec.difference(Point(30.0 - 0.5 * z, 0.0).buffer(1.5))
        layers.append(sec)
    return vase.stack_mesh(bounds, layers)


def test_every_spiral_layer_is_one_contour_with_its_structure():
    bounds, regions, rep = vase.prepare(_part())
    assert rep["apexes"] >= 2
    for k, r in enumerate(regions[2:], start=2):
        assert isinstance(r, Polygon), k
        assert not r.interiors, k                 # the pocket joined on, not dropped
    # the truss: the perimeter runs in and out along the slit, so it is
    # well over the outline's own length
    r = regions[len(regions) // 2]
    outline = Polygon(r.exterior).convex_hull.length
    assert r.exterior.length > 1.8 * outline
    assert not rep["necks"]


def test_the_stack_slices_back_to_its_regions():
    bounds, regions, _ = vase.prepare(_part())
    tris = vase.stack_mesh(bounds, regions)
    mids = 0.5 * (bounds[:-1] + bounds[1:])
    again = vase.slice_mesh(tris, mids)
    for r, g in zip(regions, again):
        assert abs(r.area - g.area) < 1e-3 * r.area
