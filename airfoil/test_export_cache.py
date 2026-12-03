"""airfoil.export_cache: reuse across processes, and above all, invalidation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import airfoil.airfoil_model as am
from airfoil import aero3d, export_cache
from jax import export as jex


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAP_EXPORT_CACHE_DIR", str(tmp_path))
    exports = []
    real = jex.export
    monkeypatch.setattr(export_cache.jex, "export",
                        lambda f: (exports.append(1), real(f))[1])
    return tmp_path, exports


def toy(x):
    # reads a model constant: the export must follow it
    return jnp.sum(x) * am.MAX_SPAN


X = jnp.arange(3.0)


def test_second_process_loads_instead_of_tracing(cache):
    path, exports = cache
    a = export_cache.cached(toy, "toy")(X)
    assert len(exports) == 1 and len(list(path.glob("toy-*.bin"))) == 1
    b = export_cache.cached(toy, "toy")(X)          # a "new process": fresh wrapper
    assert len(exports) == 1
    assert float(a) == float(b) == float(toy(X))


def test_changed_constant_re_exports(cache, monkeypatch):
    path, exports = cache
    f = export_cache.cached(toy, "toy")
    old = float(f(X))
    monkeypatch.setattr(am, "MAX_SPAN", am.MAX_SPAN * 2)
    new = float(f(X))                               # same wrapper, state moved
    assert new == pytest.approx(2 * old) and len(exports) == 2
    monkeypatch.undo()
    assert float(export_cache.cached(toy, "toy")(X)) == pytest.approx(old)
    assert len(exports) == 2                        # the original export is still on disk


def test_changed_source_re_exports(cache, monkeypatch):
    _, exports = cache
    export_cache.cached(toy, "toy")(X)
    real = export_cache._source_digest
    monkeypatch.setattr(export_cache, "_source_digest",
                        lambda p: "edited" if p.endswith("airfoil_model.py") else real(p))
    export_cache.cached(toy, "toy")(X)
    assert len(exports) == 2


def test_swapped_envelope_re_exports(cache, monkeypatch):
    _, exports = cache
    f = export_cache.cached(toy, "toy")
    f(X)
    env = {k: np.asarray(v) * 1.5 for k, v in aero3d.envelope().items()}
    monkeypatch.setattr(aero3d, "_ENV", env)
    f(X)
    assert len(exports) == 2


def test_new_shape_gets_its_own_export(cache):
    _, exports = cache
    f = export_cache.cached(toy, "toy")
    f(X); f(jnp.arange(5.0)); f(X)
    assert len(exports) == 2


def test_pytree_arguments(cache):
    _, exports = cache
    g = lambda s, v: ((s[0] + v, s[1] * 2), jnp.sum(v))
    s = (jnp.ones(2), jnp.ones(2))
    f = export_cache.cached(g, "tree")
    got = f(s, jnp.arange(2.0))
    want = g(s, jnp.arange(2.0))
    assert jax.tree_util.tree_all(jax.tree_util.tree_map(jnp.allclose, got, want))
    export_cache.cached(g, "tree")(s, jnp.arange(2.0))
    assert len(exports) == 1


def test_inside_another_transform_it_is_plain_jit(cache):
    _, exports = cache
    f = export_cache.cached(toy, "toy")
    xs = jnp.ones((4, 3))
    assert jnp.allclose(jax.vmap(f)(xs), jax.vmap(toy)(xs))
    assert jnp.allclose(jax.grad(f)(X), jax.grad(toy)(X))
    assert not exports


def test_disabled_with_empty_dir(monkeypatch):
    monkeypatch.setenv("FLAP_EXPORT_CACHE_DIR", "")
    assert float(export_cache.cached(toy, "toy")(X)) == float(toy(X))


def test_corrupt_export_is_replaced(cache):
    path, exports = cache
    export_cache.cached(toy, "toy")(X)
    for b in path.glob("toy-*.bin"):
        b.write_bytes(b"garbage")
    assert float(export_cache.cached(toy, "toy")(X)) == float(toy(X))
    assert len(exports) == 2


def test_stale_exports_are_pruned(cache, monkeypatch):
    path, _ = cache
    f = export_cache.cached(toy, "toy")
    for k in range(export_cache.KEEP + 3):
        monkeypatch.setattr(am, "MAX_SPAN", 0.3 + 0.01 * k)
        f(X)
    assert len(list(path.glob("toy-*.json"))) == export_cache.KEEP
    assert len(list(path.glob("toy-*.bin"))) == export_cache.KEEP
