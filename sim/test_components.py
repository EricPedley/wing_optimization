"""The hardware catalogue (sim/assets/components, from the Onshape assembly)
against the constants the optimizer packages with, and the generated CAD
built around it."""

import json
import os

import numpy as np
import pytest

import airfoil.airfoil_model as am
from sim import components as comp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def size_mm(name):
    lo, hi = comp.bounds(name)
    return (hi - lo) * 1e3


def test_battery_and_board_constants_match_the_parts():
    assert sorted(size_mm("battery")) == pytest.approx(
        sorted(np.array([am.BATTERY_LENGTH, am.BATTERY_WIDTH, am.BATTERY_THICKNESS]) * 1e3), abs=0.05)
    fc = size_mm("fc")
    # the mesh's full height, plug to block; flipped, the stack over the cell
    # is the grommet's foot to the lid, the plug hanging beside the cell
    assert fc[2] == pytest.approx(7.0, abs=0.05)
    assert am.FC_HEIGHT == am.FC_LID_TOP
    assert fc[:2] == pytest.approx([am.FC_ARM_SPAN * 1e3] * 2, abs=0.05)


def test_servo_constants_match_the_part():
    (x0, x1), (y0, y1) = comp.SERVO_BOXES["body"]
    lo, hi = comp.bounds("servo")
    assert x1 - x0 == pytest.approx(am.SERVO_LENGTH * 1e3, abs=0.05)
    assert -lo[1] * 1e3 == pytest.approx(am.SERVO_WIDTH * 1e3, abs=0.05)   # body + gearbox
    assert (hi[2] - lo[2]) * 1e3 == pytest.approx(am.SERVO_DEPTH * 1e3, abs=0.05)
    assert 2 * comp.SERVO_HALF_DEPTH == pytest.approx(am.SERVO_DEPTH * 1e3)


def test_motor_model_is_the_drawing():
    """The motor wing_cad builds: 13.59 mm bell, 8.25 mm from the mount face
    to the bell's top, the shaft 3.75 mm beyond, and the prop disk on the
    hub's middle, where the model puts it."""
    pytest.importorskip("build123d")
    from sim import wing_cad
    m = wing_cad.motor_solid()
    bb = m["bell"].bounding_box()
    assert bb.max.X == pytest.approx(8.25) and bb.size.Y == pytest.approx(13.59)
    assert m["motor"].bounding_box().max.X == pytest.approx(8.25 + 3.75)
    disk = m["prop"].bounding_box()
    assert 0.5 * (disk.min.X + disk.max.X) == pytest.approx(am.MOTOR_BODY_LENGTH * 1e3)
    assert disk.size.Y == pytest.approx(am.PROP_DIAMETER * 1e3)
    # the screw lobes sit on the mount's holes, on the 6.6 mm circle
    for dy, dz in comp.profiles()["spigot"]["screws"]:
        assert np.hypot(dy, dz) == pytest.approx(3.3, abs=0.05)


def test_wire_limits_are_the_as_built_runs():
    """Read off the build, measured the way the model measures them."""
    lay = comp.as_built_layout()
    fx = lay["fc"]["x"]
    m, s = lay["motor"], lay["servo"]
    motor = np.hypot(m["mountX"] - fx, m["y"])
    servo = np.hypot(s["x"] - fx, s["y"])
    assert am.MAX_MOTOR_WIRE >= motor + 0.020     # longer leads than the build's, by choice
    assert am.MAX_SERVO_WIRE == pytest.approx(servo + 0.020, abs=0.0005)


def test_as_built_board_is_on_the_cell():
    lay = comp.as_built_layout()
    assert lay["fc"]["stacked"] == 1.0
    assert lay["fc"]["zFloor"] == pytest.approx(lay["battery"]["zFloor"] + am.BATTERY_THICKNESS,
                                                abs=1e-4)


def test_cad_layout_from_a_design_is_the_models():
    """sim.wing_variants writes the optimizer's placement in the CAD frame,
    which wing_cad reads back into the same stations."""
    import jax.numpy as jnp
    from sim import wing_variants, wing_cad
    with open(os.path.join(ROOT, "airfoil", "optimum.json")) as f:
        opt = json.load(f)
    p = jnp.asarray(am.design_vector(dict(zip(opt["design_vars"], opt["x"]), fc_station=0.6)))
    h = am.hardware_layout(p)
    with open(os.path.join(ROOT, "sim", "as_built.json")) as f:
        d = json.load(f)
    d["layout"] = wing_variants.cad_layout(h)
    L = wing_cad.layout(d)
    assert L["fc"]["x"] == pytest.approx(-h["fc"]["x"] * 1e3)
    assert L["battery"]["xFwd"] == pytest.approx(-h["battery"]["x0"] * 1e3)
    assert L["servo"]["y"] == pytest.approx(-h["servo"]["y"] * 1e3)
    # the servo's stroke is turned square to the hinge line, pointing aft
    _, a = wing_cad._hinge_cad(d)
    yaw = np.radians(L["servo"]["yawDeg"])
    stroke = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    assert abs(stroke @ a) < 1e-9 and stroke[0] < 0.0


@pytest.mark.slow
def test_radial_screw_reach_matches_the_cad():
    """The standoff the model keeps for the mount's radial screws is where the
    CAD cuts them: the flange, the hole behind it, the counterbore's radius."""
    from sim import wing_cad as wc
    with open(os.path.join(comp.DIR, "profiles.json")) as f:
        flange = json.load(f)["spigot"]["flange"] - wc.MOUNT_FLANGE_TRIM
    assert am.MOTOR_RADIAL_SCREW_AFT * 1e3 == pytest.approx(
        flange + wc.RADIAL_HOLE[1] + wc.RADIAL_CBORE[0], abs=0.02)


def test_the_battery_bay_is_the_as_built_length():
    """71 mm for the 65 mm cell: the as-built bay's room for the connector."""
    from sim import wing_cad as wc
    assert am.BATTERY_LENGTH * 1e3 + wc.BAY_FWD + wc.BAY_AFT == pytest.approx(70.99, abs=0.01)


def test_the_servo_horn_constants_match_its_mesh():
    v = comp.read_stl(os.path.join(comp.DIR, "servo_horn.stl")).reshape(-1, 3) * 1e3
    assert v[:, 2].min() == pytest.approx(comp.HORN_ARM_TIP, abs=0.05)
    # its faces along the output are the measured HORN_PLATE's, not the mesh's
    assert v[:, 1].max() == pytest.approx(comp.HORN_PLATE[1], abs=0.2)
    assert 0.5 * (v[:, 0].min() + v[:, 0].max()) == pytest.approx(comp.HORN_AXIS[0], abs=0.05)


@pytest.mark.parametrize("wing", ["pod_abs_v4",
                                  pytest.param("fpv_lipo680_abs_v5", marks=pytest.mark.slow)])
def test_motor_leads_take_the_short_way(wing):
    """The motor leads' channel turns off the nacelle's keel as soon as it can
    (the channels on the nacelle's underside or behind the leading edge, clear
    of the servo, its horn and the elevon) and
    runs straight at the board, tangent to the turn: shorter than turning
    where the keel merges into the belly, as pod_abs_v4 first did."""
    from sim import wing_cad as wc
    with open(os.path.join(ROOT, "sim", "wings", f"{wing}.json")) as f:
        d = json.load(f)
    am.PROP_DIAMETER = d.get("propDiameter", am.PROP_DIAMETER)
    wc.use_components(d)
    L = wc.layout(d)
    pts, C, k, turn = wc.motor_route(d, L)
    keep = wc.motor_keepout(d, L)
    assert wc._motor_route_ok(d, L, pts, keep)
    length = lambda p: float(np.sum(np.linalg.norm(np.diff(np.asarray(p), axis=0), axis=1)))
    merged = wc._motor_route(d, L, wc.nacelle_front(L) - wc.motor_keel_turn(d, L))[0]
    # shorter than turning where the keel merges, where that route is clear
    # at all (FPV v5's crosses its elevon's inboard end)
    assert length(pts) < length(merged) - 5.0 or not wc._motor_route_ok(d, L, merged, keep)
    # no leg turns more than one step of the arc: the run meets it tangentially
    t = np.diff(np.asarray(pts), axis=0)
    ang = np.degrees(np.abs(np.arctan2(t[:-1, 0] * t[1:, 1] - t[:-1, 1] * t[1:, 0], np.einsum("ij,ij->i", t[:-1], t[1:]))))
    assert ang.max() <= wc.MOTOR_TURN_STEP + 0.5
    # and the plan path is mirrored side to side
    r, l_ = np.asarray(wc.motor_lead_path(d, L, 1.0)), np.asarray(wc.motor_lead_path(d, L, -1.0))
    assert r[:, 0] == pytest.approx(l_[:, 0]) and r[:, 1] == pytest.approx(-l_[:, 1])


@pytest.mark.parametrize("wing", ["pod_abs_v4", "fpv_lipo680_abs_v5"])
def test_the_servo_ribbon_has_room_where_it_is_folded(wing):
    """A flat ribbon turning in plan is folded flat and lies double either
    side of the corner: the slot is one ribbon deeper over all of that."""
    from sim import wing_cad as wc
    with open(os.path.join(ROOT, "sim", "wings", f"{wing}.json")) as f:
        d = json.load(f)
    am.PROP_DIAMETER = d.get("propDiameter", am.PROP_DIAMETER)
    wc.use_components(d)
    L = wc.layout(d)
    plan = [np.asarray(q) for q in wc.servo_lead_plan(d, L, 1.0)]
    folds = wc.servo_folds(d, L, 1.0)
    assert len(folds) == len(plan) - 2
    sw, st = wc.SERVO_SLOT
    for (c, half, extra), a, b, e in zip(folds, plan[:-2], plan[1:-1], plan[2:]):
        u, v = (b - a) / np.linalg.norm(b - a), (e - b) / np.linalg.norm(e - b)
        turn = np.arccos(np.clip(u @ v, -1.0, 1.0))
        assert np.allclose(c, b) and extra == pytest.approx(st)
        # the double layer reaches sw / (2 tan(turn / 2)) along each leg;
        # the pocket a little past it and no further (a single ribbon in a
        # slot that deep could turn and slip out)
        assert half == pytest.approx(0.5 * sw / np.tan(0.5 * turn) + wc.SERVO_FOLD_MARGIN)


def test_the_boards_lid_is_the_part():
    """The fit report's diamond against the plate as wing_cad puts it over the board."""
    pytest.importorskip("build123d")
    from sim import wing_cad as wc
    with open(os.path.join(ROOT, "sim/wings/fpv_lipo680_abs_v5.json")) as f:
        d = json.load(f)
    L = wc.layout(d)
    lid = wc.fc_pocket_outline(L, wc.placements(d, L))[3] - (L["fc"]["x"], 0.0)
    mid = 0.5 * (lid.min(axis=0) + lid.max(axis=0))
    assert 0.5 * np.ptp(lid, axis=0) == pytest.approx([wc.FC_LID_HALF] * 2, abs=0.05)
    assert mid == pytest.approx([0.0, L["fc"]["plugSide"] * wc.FC_LID_OFFSET], abs=0.2)
