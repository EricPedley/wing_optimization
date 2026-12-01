"""The simplified model (sim/wing_mesh.py) and the CAD (sim/wing_cad.py)
generated from a wing config, checked against the as-built Onshape CAD."""

import json
import os

import numpy as np
import pytest

from sim import wing_mesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AS_BUILT = os.path.join(ROOT, "sim", "as_built.json")


def _vol(tris):
    t = np.asarray(tris, float)
    return np.sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6.0


def test_generated_hinge_matches_the_cad():
    """Built from the physics' parameters, the hinge line lands on the
    as-built CAD's hinge mate: same axis, within ~1 mm."""
    with open(AS_BUILT) as f:
        d = json.load(f)
    body, elevon, h = wing_mesh.build(d)
    a = np.array([h["axisR"][k] for k in "xyz"])
    p = np.array([h["pointR"][k] for k in "xyz"])
    a_cad = np.array([d["hinge"]["axisR"][k] for k in "xyz"])
    p_cad = np.array([d["hinge"]["pointR"][k] for k in "xyz"])
    assert np.degrees(np.arccos(min(1.0, abs(a @ a_cad)))) < 1.0
    off = (p_cad - p) - ((p_cad - p) @ a) * a
    assert np.linalg.norm(off) < 2e-3
    # closed, outward-wound surfaces: positive volume (raylib culls back faces)
    assert _vol(body) > 0 and _vol(elevon) > 0


def test_cad_builds_valid_solids():
    pytest.importorskip("build123d")
    from sim import wing_cad
    with open(AS_BUILT) as f:
        parts = wing_cad.build(json.load(f))
    assert {"fuselage", "wing_left", "wing_right", "elevon_left", "elevon_right", "bay_cover"} <= set(parts)
    for name, s in parts.items():
        assert s.is_valid, name
    # the elevons are mirror images; the as-built CAD's is 25.8 cm^3 (the
    # knuckle nose and printable trailing edge add a little here)
    vl, vr = parts["elevon_left"].volume, parts["elevon_right"].volume
    assert abs(vl - vr) / vr < 1e-3
    assert 20e3 < vr < 40e3
