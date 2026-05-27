# rocm_compat/__init__.py
# Re-export apply_shim for convenience; lazy import avoids pulling in
# torch or Cosmos at package-import time.

def apply_shim():
    """Activate all ROCm/HIP compatibility patches. Call before any Cosmos imports."""
    from rocm_compat.shim import apply_shim as _apply
    return _apply()
