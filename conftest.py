"""Repo-wide pytest setup.

JAX persistent compilation cache.  The airfoil and sim models run mostly
eagerly, and eager JAX compiles one small XLA program per distinct primitive
and shape: the first lateral/aero3d evaluation or gradient in a process spends
30-70 s doing that, every run.  Caching those programs on disk (including the
sub-second ones, hence the zero thresholds) turns that into loading them.
Override the location with JAX_COMPILATION_CACHE_DIR; set it to an empty
string to disable.
"""

import os

# Tests run on the CPU: they are many small eager computations, which a GPU
# runs slower (launch and compile overhead), and the C++/numpy/JAX equivalence
# checks expect plain float64.  The optimizer drivers use the GPU.  Override
# with JAX_PLATFORMS=cuda.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

_CACHE = os.environ.get(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "flap_simulation", "jax"))

if _CACHE:
    try:
        import jax
    except ImportError:
        pass
    else:
        jax.config.update("jax_compilation_cache_dir", _CACHE)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

