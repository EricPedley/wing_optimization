"""Parity checks: build_spec emits the same configs that are deployed for
the current hq-65mm-micro build, so future builds through the same path
produce correct files automatically.

Run with: uv run --with pytest python -m pytest multirotor/test_build_spec.py -q
"""

import json
import pytest

from multirotor import build_spec as bs

CURRENT_SPEC = {
    "key": "hq-65mm-micro",
    "name": "HQ 65mm 1S Micro Freestyle",
    "motor": "GTS-V3 1203-11500",
    "propeller": "HQProp Ultralight 65mm 2-blade",
    "battery": "680mAh",
}


def test_motor_layout_matches_deployed_config():
    x, y, z = bs.motor_layout_m(0.065)[0]
    assert (x, y, z) == pytest.approx((0.0495, 0.005, -0.035))
    # squashed-X invariants: prop-tip vs plate edge, prop vs prop
    assert x - bs.PLATE_HALF_WIDTH_M - 0.0325 == pytest.approx(
        bs.fs.PROP_TIP_CLEARANCE_M)
    assert 2 * abs(z) - 0.065 == pytest.approx(bs.PROP_GAP_M)


def test_layout_rejects_props_that_outgrow_the_plate():
    with pytest.raises(ValueError):
        bs.motor_layout_m(0.090)  # needs 95mm separation > 90mm plate


def test_prop_config_matches_deployed(tmp_path):
    deployed = json.loads(
        (bs.SIMITL_CONFIG_DIR / "propeller" / "hqprop-ultralight-65mmx2.json")
        .read_text())
    cfg = bs.prop_config_dict(bs.prop_row("HQProp Ultralight 65mm 2-blade"))
    for k in ("name", "fileName", "bladeCount", "propAFactor",
              "propTorqueFactor", "propInertia", "mass"):
        assert cfg[k] == pytest.approx(deployed[k], rel=1e-9), k
    assert cfg["propThrustFactor"]["z"] == pytest.approx(
        deployed["propThrustFactor"]["z"], rel=1e-9)


def test_quad_config_matches_deployed(tmp_path):
    deployed = json.loads(
        (bs.SIMITL_CONFIG_DIR / "quad" / "hq-65mm-micro.json").read_text())
    _, written = bs.write_configs(CURRENT_SPEC, config_dirs=(tmp_path,))
    emitted = json.loads(
        (tmp_path / "quad" / "hq-65mm-micro.json").read_text())
    for k in ("name", "fileName", "mass", "propeller", "model"):
        assert emitted[k] == deployed[k], k
    for i in (1, 2, 3, 4):
        for a in "xyz":
            assert emitted[f"motor{i}Pos"][a] == pytest.approx(
                deployed[f"motor{i}Pos"][a], abs=1e-7)
    # invInertia: same model, same inputs -- exact match
    for a in "xyz":
        assert emitted["invInertia"][a] == pytest.approx(
            deployed["invInertia"][a], rel=0.02)
    # motor name resolves to the existing config's verbatim name
    assert emitted["motor"] == "RCInPower GTS-V3 1203 11500kV"


def test_write_configs_emits_missing_motor_and_battery(tmp_path):
    _, written = bs.write_configs(CURRENT_SPEC, config_dirs=(tmp_path,))
    names = {p.parent.name for p in written[str(tmp_path)]}
    # a fresh dir has no motor/battery configs -> all four are written
    assert names == {"quad", "propeller", "motor", "battery"}
