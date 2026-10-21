# JAX on the GPU: allocate as needed instead of grabbing 75% of the card up
# front (other processes use it too).  Must be set before JAX starts a backend,
# which is why it lives in the package init.
import os as _os
_os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
