"""Tests for ROCm shim guards."""

import logging
import sys
import types
import unittest
import warnings


def _cleanup():
    for k in list(sys.modules):
        if k in ("triton", "flash_attn") or k.startswith(("triton.", "flash_attn.")):
            del sys.modules[k]
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != "_TritonFinder"]


class TestShimGuards(unittest.TestCase):

    def setUp(self):
        import rocm_compat.shim as _s
        _s._shim_applied = False
        _cleanup()

    def tearDown(self):
        import rocm_compat.shim as _s
        _s._shim_applied = False
        _cleanup()

    def test_apply_shim_no_error(self):
        """apply_shim() completes without exception in a plain environment."""
        from rocm_compat.shim import apply_shim
        try:
            apply_shim()
        except Exception as exc:
            self.fail(f"apply_shim() raised: {exc}")

    def test_apply_shim_idempotent(self):
        """Second apply_shim() call must not raise and must log 'already applied'."""
        from rocm_compat.shim import apply_shim
        apply_shim()

        records = []

        class _Cap(logging.Handler):
            def emit(self, r):
                records.append(r.getMessage())

        cap = _Cap()
        lg = logging.getLogger("rocm_compat.shim")
        lg.addHandler(cap)
        lvl = lg.level
        lg.setLevel(logging.DEBUG)
        try:
            apply_shim()
        except Exception as exc:
            self.fail(f"Second apply_shim() raised: {exc}")
        finally:
            lg.removeHandler(cap)
            lg.setLevel(lvl)

        self.assertTrue(any("already applied" in m for m in records),
                        f"'already applied' not found in logs: {records}")

    def test_cuda_extension_guard(self):
        """load_library('/nonexistent/path.so') must not raise and warns '[ROCm shim]'."""
        from rocm_compat.shim import apply_shim
        import torch
        apply_shim()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                torch.ops.load_library("/nonexistent/path.so")
            except Exception as exc:
                self.fail(f"load_library raised after shim: {exc}")
        msgs = [str(w.message) for w in caught]
        self.assertTrue(any("[ROCm shim]" in m for m in msgs),
                        f"Expected '[ROCm shim]' warning; got: {msgs}")

    def test_triton_import_guard(self):
        """After apply_shim(), 'import triton' yields a stub and triton.some_function() is safe."""
        from rocm_compat.shim import apply_shim
        sys.modules.pop("triton", None)
        apply_shim()
        try:
            import triton  # noqa: PLC0415
        except ImportError as exc:
            self.fail(f"import triton raised after shim: {exc}")
        self.assertIsInstance(triton, types.ModuleType)
        try:
            triton.some_function()
        except Exception as exc:
            self.fail(f"triton.some_function() raised: {exc}")

    def test_no_cosmos_import_at_import_time(self):
        """import rocm_compat must not pull any cosmos* module into sys.modules."""
        for k in list(sys.modules):
            if k.startswith("rocm_compat"):
                del sys.modules[k]
        import rocm_compat  # noqa: F401
        cosmos = [k for k in sys.modules if k.startswith("cosmos")]
        self.assertEqual(cosmos, [],
                         f"cosmos* modules found after 'import rocm_compat': {cosmos}")

    def test_all_warnings_printed(self):
        """apply_shim() emits at least one warning containing '[ROCm shim]'."""
        from rocm_compat.shim import apply_shim
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            apply_shim()
        msgs = [str(w.message) for w in caught]
        self.assertTrue(any("[ROCm shim]" in m for m in msgs),
                        f"No '[ROCm shim]' warning found; got: {msgs}")


if __name__ == "__main__":
    unittest.main()
