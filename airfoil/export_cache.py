"""On-disk cache of traced-and-lowered JAX functions (``jax.export``).

    from airfoil import export_cache
    cost_jit = export_cache.cached(cost, "cost")      # then call it like jax.jit(cost)

Why: tracing the design model takes ~14 s per process and compiling it takes
~3 min on a cold XLA cache (value_and_grad of ``airfoil_model.cost``).  JAX's
persistent compilation cache already removes the compile; this removes the
trace, which it cannot (first call 18 s -> 7 s).  The saved artefact is the
StableHLO of the function, so a new process never imports-and-traces the model
to call it.  The XLA compile still happens on the first call, so keep the
persistent compilation cache on as well (``optimize_fast`` and ``conftest``
do) -- the two together are what make a fresh process cheap.

Invalidation -- the part that has to be right, because a stale export computes
the *old* model and says nothing.  An export is reused only if the digest of
everything it could depend on is unchanged:

  * the source bytes of every repo module that was loaded when it was traced
    (recorded next to the export, so lazily imported modules are covered
    without having to know about them ahead of time),
  * every module-level UPPER_CASE constant of those modules, at the time of
    the call -- the optimizer mutates these at run time (``use_material``,
    ``fpv_cruiser`` setting the payload), and ``optimize._fingerprint`` hashes
    the same names for the same reason,
  * data the model loads lazily and swaps at run time, registered with
    ``register_state`` (the flight envelope, the departure states),
  * the jax/jaxlib versions, backend, device kind and the x64 flag,
  * the argument shapes and dtypes (one export per distinct signature, pytree structure included).

The digest is recomputed on every call (about a millisecond) rather than once,
so changing a constant between calls re-exports instead of silently reusing.
Stale files are never overwritten in place: each state gets its own file, and
only the newest KEEP per (name, signature) are kept.

What it does not do, and falls back to a plain ``jax.jit`` for:

  * arguments with tracers in them (the wrapper is being called inside another jit,
    vmap or grad -- ``vmap`` of an exported call is not implemented in JAX, so
    export the batched function itself, e.g. ``cached(jax.vmap(f), ...)``,
    one export per batch size),
  * keyword arguments and non-array leaves,
  * outputs that are not plain pytrees (dict/tuple/list of arrays),
  * any failure to read, write or export: one warning, then ``jax.jit``.

``name`` identifies the function and must be unique per function: two different
functions cached under one name would share exports (the digest covers the
code, not which function of it you meant).

Set ``FLAP_EXPORT_CACHE_DIR`` to move the cache, or to an empty string to
disable it (every wrapper then behaves as ``jax.jit``).  Needs ``flatbuffers``.
"""

import hashlib
import importlib
import json
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import jax
import numpy as np
from jax import export as jex

ROOT = Path(__file__).resolve().parent.parent
KEEP = 8

_STATE_HOOKS = {}
_SOURCES = {}       # path -> ((mtime_ns, size), digest)
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")


def cache_dir():
    d = os.environ.get("FLAP_EXPORT_CACHE_DIR",
                       os.path.join(os.path.expanduser("~"), ".cache",
                                    "flap_simulation", "export"))
    return Path(d) if d else None


def register_state(name, fn):
    """Include ``fn()`` in every export's digest.

    For run-time state that lives outside UPPER_CASE module constants, e.g. a
    lazily loaded table that a driver can swap.  ``fn`` is called on every
    cached call, so it should be cheap."""
    _STATE_HOOKS[name] = fn


def _digest_value(h, v):
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        h.update(repr(v).encode())
    elif isinstance(v, (np.ndarray, jax.Array)) or hasattr(v, "__jax_array__"):
        a = np.asarray(v)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    elif isinstance(v, dict):
        for k in sorted(v, key=repr):
            h.update(repr(k).encode())
            _digest_value(h, v[k])
    elif isinstance(v, (list, tuple)):
        h.update(f"{type(v).__name__}{len(v)}".encode())
        for x in v:
            _digest_value(h, x)
    elif callable(v) or isinstance(v, type(sys)):
        h.update(getattr(v, "__qualname__", type(v).__name__).encode())
    else:
        h.update(_ADDR.sub("", repr(v)).encode())


def _source_digest(path):
    st = os.stat(path)
    sig = (st.st_mtime_ns, st.st_size)
    hit = _SOURCES.get(path)
    if hit is None or hit[0] != sig:
        hit = _SOURCES[path] = (sig, hashlib.sha256(Path(path).read_bytes()).hexdigest())
    return hit[1]


def _repo_modules():
    """Names of the loaded modules that are this repo's own code (not tests)."""
    out = []
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f or name == "__main__":
            continue
        p = Path(f).resolve()
        if ROOT not in p.parents or ".venv" in p.parts:
            continue
        if p.name.startswith("test_") or p.name == "conftest.py":
            continue
        out.append(name)
    return sorted(out)


def _state(deps):
    """Digest of the code, constants, data and runtime the export depends on."""
    h = hashlib.sha256()
    import jaxlib
    dev = jax.devices()[0]
    h.update(f"{jax.__version__} {jaxlib.__version__} {jax.default_backend()} "
             f"{dev.device_kind} x64={jax.config.jax_enable_x64}".encode())
    mods = [sys.modules.get(n) or importlib.import_module(n) for n in deps]
    for m in mods:
        h.update(m.__name__.encode())
        h.update(_source_digest(m.__file__).encode())
        for k in sorted(dir(m)):
            if k.isupper() and not k.startswith("_"):
                h.update(k.encode())
                _digest_value(h, getattr(m, k))
    for k in sorted(_STATE_HOOKS):
        h.update(k.encode())
        _digest_value(h, _STATE_HOOKS[k]())
    return h.hexdigest()


def _signature(args):
    """(tree structure, leaf shapes and dtypes) -- what jit retraces on."""
    leaves, tree = jax.tree_util.tree_flatten(args)
    return (str(tree), tuple((tuple(np.shape(a)), str(a.dtype)) for a in leaves))


class cached:
    """``jax.jit(fn)`` whose trace is saved to and reloaded from disk."""

    def __init__(self, fn, name):
        self.fn, self.name = fn, name
        self._jit = jax.jit(fn)
        self._memo = {}         # signature -> (deps, state, callable)
        self._failed = set()    # signatures that fell back to plain jit

    def __repr__(self):
        return f"cached({self.name})"

    def __call__(self, *args, **kwargs):
        d = cache_dir()
        leaves = jax.tree_util.tree_leaves(args)
        if (d is None or kwargs
                or not all(isinstance(a, (np.ndarray, jax.Array)) for a in leaves)
                or any(isinstance(a, jax.core.Tracer) for a in leaves)):
            return self._jit(*args, **kwargs)
        sig = _signature(args)
        if sig in self._failed:
            return self._jit(*args)
        try:
            ent = self._memo.get(sig)
            if ent is None or ent[1] != _state(ent[0]):
                ent = self._memo[sig] = self._resolve(d, sig, args)
            return ent[2](*args)
        except Exception as e:          # never let the cache break a computation
            self._failed.add(sig)
            warnings.warn(f"export cache off for {self.name}{sig}: {type(e).__name__}: {e}")
            return self._jit(*args)

    def _resolve(self, d, sig, args):
        stem = f"{self.name}-{hashlib.sha256(repr(sig).encode()).hexdigest()[:10]}"
        for meta in sorted(d.glob(f"{stem}-*.json"), key=lambda p: -p.stat().st_mtime):
            try:
                info = json.loads(meta.read_text())
                state = _state(info["deps"])
                if state != info["state"]:
                    continue
                exp = jex.deserialize(meta.with_suffix(".bin").read_bytes())
            except Exception:
                continue
            os.utime(meta)
            return info["deps"], state, jax.jit(exp.call)
        # No valid export: trace once and save it.  The deps are taken after
        # the trace so modules it imported lazily are included.
        # A fresh closure, not just a fresh jax.jit(self.fn): JAX caches traces
        # by function object and argument shape, not by the module constants
        # the trace read, so re-tracing the same function object would hand
        # back the trace from before the constant changed.
        fn = self.fn
        self._jit = jax.jit(lambda *a: fn(*a))
        shapes = jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), args)
        exp = jex.export(self._jit)(*shapes)
        deps = _repo_modules()
        state = _state(deps)
        d.mkdir(parents=True, exist_ok=True)
        base = d / f"{stem}-{state[:16]}"
        for suffix, data in ((".bin", exp.serialize()),
                             (".json", json.dumps({"name": self.name, "sig": sig,
                                                   "state": state, "deps": deps}).encode())):
            fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, str(base) + suffix)     # json last: it is what makes it visible
        for old in sorted(d.glob(f"{stem}-*.json"), key=lambda p: -p.stat().st_mtime)[KEEP:]:
            old.unlink(missing_ok=True)
            old.with_suffix(".bin").unlink(missing_ok=True)
        return deps, state, jax.jit(exp.call)
