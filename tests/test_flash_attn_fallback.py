"""Tests for the flash_attn SDPA fallback injected by rocm_compat.shim."""

import sys
import unittest
import warnings

import torch


def _remove_flash_attn_modules():
    for k in [k for k in sys.modules if k == "flash_attn" or k.startswith("flash_attn.")]:
        del sys.modules[k]


class TestFlashAttnFallback(unittest.TestCase):

    def setUp(self):
        import rocm_compat.shim as _s
        _s._shim_applied = False
        _remove_flash_attn_modules()

    def tearDown(self):
        _remove_flash_attn_modules()
        import rocm_compat.shim as _s
        _s._shim_applied = False

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _qkv(dtype=torch.float32):
        """Random (B=2, S=8, H=4, D=64) tensors in flash-attn v2 layout."""
        shape = (2, 8, 4, 64)
        return (torch.randn(*shape, dtype=dtype),) * 3

    def _apply_and_import(self):
        from rocm_compat.shim import apply_shim
        apply_shim()
        import flash_attn  # noqa: PLC0415
        return flash_attn

    @staticmethod
    def _valid(out, q):
        """Assert output shape, dtype, and absence of NaNs."""
        assert out.shape == (2, 8, 4, 64), f"bad shape {out.shape}"
        assert out.dtype == q.dtype, f"dtype mismatch {out.dtype} vs {q.dtype}"
        assert not torch.isnan(out).any().item(), "output contains NaNs"

    # -- test 1: stub injection -------------------------------------------

    def test_sdpa_fallback_injected(self):
        """apply_shim() injects the flash_attn stub; flash_attn_func is callable."""
        fa = self._apply_and_import()
        self.assertIs(fa, sys.modules["flash_attn"])
        self.assertTrue(callable(fa.flash_attn_func))

    # -- test 2: basic forward pass ---------------------------------------

    def test_sdpa_fallback_4d_tensor(self):
        """flash_attn_func returns correct shape, dtype, and no NaNs."""
        fa = self._apply_and_import()
        q, k, v = self._qkv()
        self._valid(fa.flash_attn_func(q, k, v), q)

    # -- test 3: causal mask ---------------------------------------------

    def test_sdpa_fallback_causal(self):
        """flash_attn_func with causal=True returns valid output."""
        fa = self._apply_and_import()
        q, k, v = self._qkv()
        self._valid(fa.flash_attn_func(q, k, v, causal=True), q)

    # -- test 4: explicit softmax scale ----------------------------------

    def test_sdpa_fallback_with_scale(self):
        """flash_attn_func with softmax_scale=0.1 returns valid output."""
        fa = self._apply_and_import()
        q, k, v = self._qkv()
        self._valid(fa.flash_attn_func(q, k, v, softmax_scale=0.1), q)

    # -- test 5: varlen raises -------------------------------------------

    def test_varlen_raises(self):
        """flash_attn_varlen_func must raise NotImplementedError."""
        fa = self._apply_and_import()
        q, k, v = self._qkv()
        with self.assertRaises(NotImplementedError):
            fa.flash_attn_varlen_func(q, k, v)

    # -- test 6: warning message -----------------------------------------

    def test_warning_printed(self):
        """apply_shim() emits at least one warning containing '[ROCm shim]'."""
        from rocm_compat.shim import apply_shim
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            apply_shim()
        messages = [str(w.message) for w in caught]
        self.assertTrue(
            any("[ROCm shim]" in m for m in messages),
            f"Expected '[ROCm shim]' in warnings; got: {messages}",
        )


if __name__ == "__main__":
    unittest.main()
