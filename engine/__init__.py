"""Cache-instrumented vLLM engine package.

Importing this package applies the CUDA platform fix as a side effect, so any
``from engine ...`` import is guaranteed to run before the first ``import vllm``
in submodules (Python imports the package ``__init__`` before the submodule).
"""

from engine import platform_fix as platform_fix  # noqa: F401  (side-effecting)
