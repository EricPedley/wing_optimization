"""airfoil.fpv_shape: signed margins that agree with the optimizer's own
constraints, the drag of lift held to what physics allows, and the looks rules."""

import json

import numpy as np
import pytest

V5 = "airfoil/fpv/lipo680_hq65_abs_v5.json"

fs = pytest.importorskip("airfoil.fpv_shape")
import jax                     # noqa: E402  (after fpv_shape, which sets its flags)
import jax.numpy as jnp        # noqa: E402

from airfoil import airfoil_model as am, play  # noqa: E402

SPEAR = "airfoil/testdata/negative_drag_example.json"


@pytest.fixture(scope="module", autouse=True)
def cruiser():
    keep = {m: play._constants(m) for m, _ in play._PRISTINE}
    z, config = fs.start(V5, 14.157)
    play._apply(config)
    yield
    for m, values in keep.items():
        for n, v in values.items():
            setattr(m, n, v)
    jax.clear_caches()


@pytest.fixture(scope="module")
def v5():
    z, _ = fs.start(V5, 14.157)

    def both(z):
        r = am.evaluate(z[:-1])
        lat = am.lateral_evaluate(z[:-1], r)
        return fs.evaluate(z), am.constraints(z[:-1], _r=r, _lat=lat)
    return jax.tree.map(float, jax.jit(both)(jnp.asarray(z)))


def test_the_signed_margins_are_the_models_constraints(v5):
    ours, model = v5
    summed = {"hinge_inside", "vtx_fit"}        # there a sum of hinges, here the worst
    for k, v in model.items():
        if k not in summed:
            assert max(0.0, ours["c"][k]) == pytest.approx(min(v, 50.0), abs=1e-6), k
        else:
            assert (ours["c"][k] > 1e-6) == (v > 1e-6), k


def test_v5_just_covers_the_distance_at_its_speed_and_looks_odd(v5):
    c = v5[0]["c"]
    assert abs(c["energy"]) < 0.01 and c["thrust"] < 0.0
    for k in ("tip_shortest", "elevon_unkinked", "motor_sweep"):
        assert c["look_" + k] > 0.0


def test_lift_is_never_free():
    """A long nose standing off the wing's plane: the strip model's forces
    there sum to thrust."""
    with open(SPEAR) as f:
        d = json.load(f)
    x = jnp.asarray(d["points"][0]["x"])
    q = jax.jit(lambda x: fs.cruise(x, d["v"]))(x)
    assert float(q["lifting"]) < -0.05          # the fault this guards against
    ideal = (float(am.evaluate(x)["mass"]) * 9.81) ** 2 / (
        np.pi * 0.5 * 1.225 * d["v"] ** 2 * 0.52 ** 2)
    assert float(q["wake"]) > 0.8 * ideal
