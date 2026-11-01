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
def test_generated_cad_builds_with_the_hardware_in_it(tmp_path):
    """The as-built airframe regenerated: valid solids, every component
    placed, and the room round them what the build has (the board's plug
    stands through its lid, as built)."""
    pytest.importorskip("build123d")
    from sim import wing_cad
    with open(os.path.join(ROOT, "sim", "as_built.json")) as f:
        d = json.load(f)
    L = wing_cad.layout(d)
    R = wing_cad.knuckle_radius(d)
    assert R == pytest.approx(wing_cad.KNUCKLE_R, abs=0.6)       # as built: 5.25 mm
    parts = wing_cad.build(d, L, R)
    assert set(parts) == {"fuselage", "wing_left", "wing_right", "elevon_left", "elevon_right"}
    assert all(s.is_valid for s in parts.values())
    hw = wing_cad.hardware_meshes(d, L)
    assert {"battery", "fc", "fc_plate", "battery_clip", "servo_left", "servo_right",
            "motor_mount_left", "motor_mount_right"} <= set(hw)
    fit = wing_cad.fit_report(d, L)
    assert fit["battery"]["roof"] > 0.0 and fit["servo"]["roof"] > 0.0
    assert fit["fc"]["stacked"]
    # the pushrod from the as-built servo meets the hinge where the as-built
    # horn is: 34.7 mm out along it from the hinge mate's origin
    T = wing_cad.placements(d, L)
    _, s_h, _ = wing_cad.linkage(d, L, T, 1)
    assert s_h == pytest.approx(34.7, abs=1.0)
    # the pivots at the hinge's ends are inside the wing, with a wall round them
    p, a, _, e0, e1 = wing_cad.hinge_frame(d, 1)
    for e in (e0, e1):
        q = p + a * e
        lo, up = wing_cad.surface_z(d, [q[0]], [q[1]])
        assert min(up[0] - q[2], q[2] - lo[0]) > wing_cad.PIVOT[0] + am.SKIN_MIN
    clr = wing_cad.motor_clearance(d, L)
    assert all(v["bell_to_wing"] > 0.0 and v["prop_disk_to_wing"] > 0.0 for v in clr.values())
    wing_cad.export(parts, str(tmp_path), hw, fit, L)
    for f in ("fuselage.stl", "wing_left.stl", "reference/fc.stl", "reference/motor_right.stl"):
        assert (tmp_path / f).exists()


def test_radial_screw_reach_matches_the_cad():
    """The standoff the model keeps for the mount's radial screws is where the
    CAD cuts them: the flange, the hole behind it, the counterbore's radius."""
    from sim import wing_cad as wc
    with open(os.path.join(comp.DIR, "profiles.json")) as f:
        flange = json.load(f)["spigot"]["flange"]
    assert am.MOTOR_RADIAL_SCREW_AFT * 1e3 == pytest.approx(
        flange + wc.RADIAL_HOLE[1] + wc.RADIAL_CBORE[0], abs=0.02)


def test_the_battery_bay_is_the_as_built_length():
    """71 mm for the 65 mm cell: the as-built bay's room for the connector."""
    from sim import wing_cad as wc
    assert am.BATTERY_LENGTH * 1e3 + wc.BAY_FWD + wc.BAY_AFT == pytest.approx(70.99, abs=0.01)


def test_the_servo_horn_constants_match_its_mesh():
    v = comp.read_stl(os.path.join(comp.DIR, "servo_horn.stl")).reshape(-1, 3) * 1e3
    assert v[:, 2].min() == pytest.approx(comp.HORN_ARM_TIP, abs=0.05)
    assert v[:, 1].max() == pytest.approx(comp.HORN_PLATE[1], abs=0.05)
    assert 0.5 * (v[:, 0].min() + v[:, 0].max()) == pytest.approx(comp.HORN_AXIS[0], abs=0.05)
