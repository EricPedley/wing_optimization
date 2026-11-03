"""The FPV cruiser's powertrain against the bench table it was fitted to."""

import numpy as np
import pytest

from sim import powertrain as pt


@pytest.fixture(autouse=True)
def restore():
    yield
    pt.use("built")


def test_specter_hq65_matches_bench():
    # HGLRC Specter 1202.5 11000 kV, HQ 65 mm 2-blade, 3.7 V, full throttle:
    # 5.9 A, 118 g
    pt.use("ex1202_hq65")
    rpm = pt.full_throttle_rpm(0.0, 3.7)
    T, _ = pt.thrust_torque(rpm, 0.0)
    assert T / 9.81e-3 == pytest.approx(118.0, rel=0.08)
    assert pt.motor_current(rpm, 3.7) == pytest.approx(5.9, rel=0.08)


def test_parametric_parts_reproduce_the_fit():
    prop = pt.propeller(0.065, 0.0254, 2)
    ref = pt.POWERTRAINS["ex1202_hq65"]
    assert np.allclose(prop["PROP_CT"], ref["PROP_CT"], rtol=1e-3)
    assert np.allclose(prop["PROP_CP"], ref["PROP_CP"], rtol=1e-3)
    assert prop["PROP_ZERO_THRUST_J"] == pytest.approx(ref["PROP_ZERO_THRUST_J"])
    m = pt.specter_1202(11000.0)
    assert m["MOTOR_R"] == ref["MOTOR_R"] and m["MOTOR_I0"] == ref["MOTOR_I0"]


def test_duty_cap_holds_the_esc_current():
    pt.use("ex1202_hq65")
    pt.__dict__.update(pt.specter_1202(15000.0))
    pt.DUTY_MAX = pt.duty_cap(12.0, 4.2)
    assert pt.DUTY_MAX < 1.0
    rpm = pt.full_throttle_rpm(0.0, 4.2)
    assert pt.motor_current(rpm, pt.DUTY_MAX * 4.2) == pytest.approx(12.0, rel=1e-3)
    # the prop unloads with airspeed, so the current only falls
    v = 20.0
    assert pt.motor_current(pt.full_throttle_rpm(v, 4.2), pt.DUTY_MAX * 4.2) < 12.0
