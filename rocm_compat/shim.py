"""ROCm/HIP compatibility shim — provides drop-in replacements for CUDA-specific ops."""

import logging
import warnings
import sys

logger = logging.getLogger("rocm_compat.shim")

_shim_applied = False


def _warn(op: str, fallback: str) -> None:
    """Emit a shim-replacement notice via warnings and the module logger.

    :param op: Name of the original CUDA operation being replaced.
    :param fallback: Description of the fallback that is used instead.
    """
    msg = f"[ROCm shim] {op} replaced with {fallback}"
    warnings.warn(msg, stacklevel=3)
    logger.warning(msg)
    return None


def _patch_cuda_aliases() -> None:
    """Verify that the ROCm/HIP backend is visible through the CUDA API."""
    import torch

    # ROCm exposes itself through the CUDA API; this check confirms the HIP backend is active.
    if not torch.cuda.is_available():
        logger.warning(
            "[ROCm shim] torch.cuda.is_available() returned False"
            " — ROCm may not be properly installed"
        )
        return
    else:
        logger.info("[ROCm shim] torch.cuda confirmed available (ROCm/HIP backend)")


def _patch_cuda_extension_loading() -> None:
    """Wrap CUDA extension loaders so they no-op gracefully on ROCm.

    # Why: custom CUDA .so extensions may not be compiled for ROCm.
    """
    import torch

    _orig_load_library = torch.ops.load_library

    def _safe_load_library(path):
        try:
            return _orig_load_library(path)
        except (OSError, RuntimeError):
            return _warn(f"load_library({path})", "no-op (library unavailable on ROCm)")

    torch.ops.load_library = _safe_load_library

    try:
        import torch.utils.cpp_extension as _cpp_ext

        _orig_cpp_load = _cpp_ext.load

        def _safe_cpp_load(*args, **kwargs):
            try:
                return _orig_cpp_load(*args, **kwargs)
            except (OSError, RuntimeError):
                name = kwargs.get("name", args[0] if args else "<unknown>")
                return _warn(f"cpp_extension.load({name})", "no-op (library unavailable on ROCm)")

        _cpp_ext.load = _safe_cpp_load
    except (ImportError, AttributeError):
        pass


def _patch_triton_import() -> None:
    """Install a stub for `triton` when it is not available on ROCm.

    # Why: Cosmos may import triton for fused kernels; ROCm triton support is experimental.
    """
    if "triton" in sys.modules:
        return

    import types

    _warned = {"done": False}

    class _TritonStubModule(types.ModuleType):
        def __getattr__(self, name):
            if not _warned["done"]:
                _warn("triton", "no-op stub (triton unavailable on ROCm)")
                _warned["done"] = True

            def _noop(*args, **kwargs):
                return None

            return _noop

    class _TritonFinder:
        """Meta-path finder that intercepts triton imports."""

        # -- modern protocol (PEP 451): find_spec --
        def find_spec(self, fullname, path, target=None):
            if fullname == "triton" or fullname.startswith("triton."):
                from importlib.machinery import ModuleSpec
                return ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            if not _warned["done"]:
                _warn("triton", "no-op stub (triton unavailable on ROCm)")
                _warned["done"] = True
            mod = _TritonStubModule(spec.name)
            mod.__package__ = spec.name.rpartition(".")[0] or spec.name
            mod.__loader__ = self
            mod.__spec__ = spec
            return mod

        def exec_module(self, module):
            pass  # stub is ready as-is

        # -- legacy protocol (PEP 302): find_module / load_module --
        def find_module(self, fullname, path=None):
            if fullname == "triton" or fullname.startswith("triton."):
                return self
            return None

        def load_module(self, fullname):
            if fullname not in sys.modules:
                if not _warned["done"]:
                    _warn("triton", "no-op stub (triton unavailable on ROCm)")
                    _warned["done"] = True
                mod = _TritonStubModule(fullname)
                mod.__package__ = fullname.rpartition(".")[0] or fullname
                mod.__loader__ = self
                mod.__spec__ = None
                sys.modules[fullname] = mod
            return sys.modules[fullname]

    sys.meta_path.append(_TritonFinder())


def apply_shim():
    """Apply all ROCm/HIP compatibility patches.

    Safe to call multiple times; the shim is applied only once.
    """
    global _shim_applied
    if _shim_applied:
        logger.debug("[ROCm shim] already applied — skipping")
        return
    _patch_cuda_aliases()
    _patch_cuda_extension_loading()
    _patch_triton_import()
    _shim_applied = True
