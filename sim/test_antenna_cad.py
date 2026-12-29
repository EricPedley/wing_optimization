"""The antennas' mounts (sim.antenna_cad) on the wing that has them: where
they go, not the solids (the full build takes minutes)."""

import json
import os

import numpy as np
import pytest

pytest.importorskip("build123d")
pytest.importorskip("shapely")
from shapely.geometry import LineString                              # noqa: E402

import airfoil.airfoil_model as am                                   # noqa: E402
from sim import antenna_cad as ac, wing_cad as wc                     # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def wing():
    saved = {k: getattr(am, k) for k in dir(am) if k.isupper()}
    with open(os.path.join(ROOT, "sim/wings/fpv_clean_hinge.json")) as f:
        d = json.load(f)
    am.PROP_DIAMETER = d["propDiameter"]
    mount, boom = wc.MOTOR_MOUNT, wc.BOOM_D
    wc.use_components(d)
    yield d, wc.layout(d)
    for k, v in saved.items():
        setattr(am, k, v)
    wc.MOTOR_MOUNT, wc.BOOM_D = mount, boom


def test_the_vtx_coax_reaches_its_head_bending_only_where_it_is_bare(wing):
    d, L = wing
    path, r = ac.coax_path(d, L)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    slack = ac.straight() - ac.STRAIGHT_PAST + ac.COAX_BARE - length
    assert 1.0 < slack < 5.0
    assert r >= 3.0 * ac.COAX
    assert np.linalg.norm(path[-1] - path[-2]) == pytest.approx(ac.straight())
    assert ac.STRAIGHT_PAST >= 2.0
    # it starts at the VTX's connector, leaving straight, with room to turn
    assert path[0][1] == pytest.approx(ac.vtx_y(d), abs=0.3)
    assert path[0][0] - path[1][0] > 1.0
    assert path[:, 0].min() - 0.5 * ac.COAX > ac.bay_room(d, L)[0][0]
    # the straight passes the VTX's corner
    c, _, n, _ = ac.head_pose(d)
    corner = np.array([L["vtx"]["xAft"], ac.vtx_y(d) + 0.5 * wc.vtx_size_mm()[1], 0.0]) - c
    assert np.dot(corner, n) - 0.5 * ac.SHRINK[0] > ac.CLEAR


def test_the_vtx_coax_passes_over_the_cell(wing):
    d, L = wing
    path, _ = ac.coax_path(d, L)
    b = L["battery"]
    fine = np.vstack([np.linspace(p, q, 20) for p, q in zip(path[:-1], path[1:])])
    over = fine[fine[:, 1] < 0.5 * 1e3 * wc.am_const("BATTERY_WIDTH")]
    assert np.all(over[:, 2] - 0.5 * ac.COAX > b["zFloor"] + 1e3 * wc.am_const("BATTERY_THICKNESS"))


def test_both_root_pockets_clear_the_joint_and_the_motor_leads(wing):
    d, L = wing
    *_, proud = ac.head_pose(d)
    assert proud < 2.5
    yj = wc.joint_y(d, L)
    for outline, sgn in ((ac.cover_outline(d, L, ac.GAP), -1), (ac.gps_outline(d, L, ac.GAP), 1)):
        comb = LineString(wc.motor_lead_path(d, L, sgn)).buffer(0.5 * wc.motor_comb_width())
        assert outline.distance(comb) > 0.8
        assert max(abs(v) for v in outline.bounds[1::2]) < yj - ac.JOINT_WALL


def test_the_gps_is_under_the_skin_with_a_cover_worth_printing(wing):
    d, L = wing
    x, y, roof, top, zc = ac.gps_pose(d)
    h = 0.5 * wc.GPS[0]
    X, Y = np.meshgrid(x + np.linspace(-h, h, 4), y + np.linspace(-h, h, 4))
    assert zc - wc.surface_z(d, X.ravel(), Y.ravel())[0].max() > 1.2
    assert ac.vtx_y(d) - 0.5 * wc.vtx_size_mm()[1] - (y + h) > 7.0


def test_the_dipole_clears_the_latch_and_its_coax_has_somewhere_to_go(wing):
    d, L = wing
    x, _, skin = ac.dipole_axis(d)
    yd = ac.dipole_y(d)
    assert skin > wc.SLOT_SKIN
    assert abs(yd) + ac.DIPOLE_HALF < wc.joint_y(d, L) - ac.JOINT_WALL
    cav = wc.latch_profile(d, L)["cavity"].bounds
    assert x + 0.5 * ac.DIPOLE_TEE[1] + ac.GAP < cav[0] - 1.0
    assert yd - 0.5 * ac.DIPOLE_LEG[1] - ac.GAP > 0.5 * wc.LATCH_W + wc.LATCH_GAP + 0.8
    slack, turn = ac.coil_room(d, L)
    x0, x1, y0, y1 = ac.COIL
    assert min(x1 - x0, y1 - y0) > 2 * ac.COIL_BEND + ac.DIPOLE_COAX[0]
    assert abs(slack - turn) < 8.0                # one turn takes it, near enough


def test_the_hinge_is_on_the_chord_where_the_design_has_it(wing):
    """The hinge's points are from the CG: a config with only its cgX changed
    has the hinge, the servos and the elevons' cut moved (antenna_cad.move_cg)."""
    d, _ = wing
    y = 1e3 * d["elevonInboardY"]
    r, s = 1e3 * d["rootHalfWidth"], 500.0 * d["span"]
    yb = r + d["break"]["t"] * (s - r)
    chord = 1e3 * np.interp(y, [yb, s], [d["break"]["chord"], d["tipChord"]])
    want = -(wc.surface_le(d, y) + d["xHinge"] * chord)
    at = lambda d_: wc._aero_to_cad_mm(d_["hinge"]["pointR"], d_["cgX"], d_["cgZ"])[0]
    assert at(d) == pytest.approx(want, abs=0.3)
    assert at(ac.move_cg(d, d["cgX"] + 0.002)) == pytest.approx(at(d), abs=1e-6)
