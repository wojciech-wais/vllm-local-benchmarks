"""Force vLLM to resolve its platform to CUDA on this box.

Why this exists
---------------
On this machine the ``amdsmi`` package is installed and *falsely* reports a
single ROCm processor handle (it picks up an AMD CPU component, not a GPU).
As a result vLLM detects BOTH the ``cuda`` and ``rocm`` builtin platform
plugins and aborts at import time with::

    RuntimeError: Only one platform plugin can be activated, but got:
    ['rocm', 'cuda']

We drop the ``rocm`` builtin plugin from the registry *before* vLLM lazily
resolves ``vllm.platforms.current_platform``. ``import vllm.platforms`` does
not itself trigger resolution (it is lazy via ``__getattr__``), so importing
this module first is sufficient.

Usage
-----
Import this module *before* importing anything else from ``vllm``::

    from engine import platform_fix  # noqa: F401  (side-effecting)
    from vllm import ...

The behaviour can be disabled by setting ``VLLM_KVOPT_NO_PLATFORM_FIX=1`` in
the environment (e.g. on a real ROCm machine).
"""

from __future__ import annotations

import os

_applied = False


def force_cuda_platform() -> bool:
    """Remove the rocm builtin plugin so cuda resolves unambiguously.

    Returns True if the fix was applied, False if skipped (already applied,
    explicitly disabled, or the rocm plugin was not present).
    """
    global _applied
    if _applied or os.environ.get("VLLM_KVOPT_NO_PLATFORM_FIX"):
        return False

    import vllm.platforms as platforms

    removed = platforms.builtin_platform_plugins.pop("rocm", None)
    _applied = True
    return removed is not None


# Apply on import — this module is intended to be imported for its side effect.
force_cuda_platform()
