"""Tests for patches/autocast_patch.py."""
import importlib, logging
from unittest import mock
import pytest, torch
import patches.autocast_patch as acp

@pytest.fixture(autouse=True)
def _reset():
    """Reload module & restore autocast.__init__ after each test."""
    orig = torch.cuda.amp.autocast.__init__
    importlib.reload(acp)
    yield
    torch.cuda.amp.autocast.__init__ = orig
    acp._original_init = None

# 1. Non-ROCm: no-op
def test_no_patch_on_non_rocm():
    with mock.patch.object(torch.version, "hip", None):
        result = acp.patch_autocast_device_type()
    assert result == ["No patch needed: not running on ROCm"]
    assert torch.cuda.amp.autocast.__init__.__name__ != "_guarded_init"

# 2. ROCm: patches, delegates, and logs debug message
def test_patch_on_rocm_delegates_and_logs(caplog):
    saved = torch.cuda.amp.autocast.__init__
    with mock.patch.object(torch.version, "hip", "5.7"):
        result = acp.patch_autocast_device_type()
    assert result == [
        "Patched torch.cuda.amp.autocast.__init__ with ROCm device_type guard"
    ]
    assert torch.cuda.amp.autocast.__init__.__name__ == "_guarded_init"
    sentinel = object()
    fake_orig = mock.MagicMock()
    acp._original_init = fake_orig
    with caplog.at_level(logging.DEBUG, logger=acp.__name__):
        torch.cuda.amp.autocast.__init__(sentinel, device_type="cuda")
    fake_orig.assert_called_once_with(sentinel, device_type="cuda")
    assert "device_type='cuda' on ROCm" in caplog.text

# 3. Unpatch restores original
def test_unpatch_restores_original():
    original = torch.cuda.amp.autocast.__init__
    with mock.patch.object(torch.version, "hip", "5.7"):
        acp.patch_autocast_device_type()
    assert torch.cuda.amp.autocast.__init__.__name__ == "_guarded_init"
    acp.unpatch_autocast_device_type()
    assert torch.cuda.amp.autocast.__init__ is original

def test_unpatch_raises_without_patch():
    with pytest.raises(RuntimeError, match="No patch to undo"):
        acp.unpatch_autocast_device_type()

# 4. AttributeError when autocast is missing
def test_raises_attribute_error_when_autocast_missing():
    saved = torch.cuda.amp.autocast
    try:
        delattr(torch.cuda.amp, "autocast")
        with pytest.raises(AttributeError, match="torch.cuda.amp.autocast"):
            acp.patch_autocast_device_type()
    finally:
        torch.cuda.amp.autocast = saved

# 5. Wrapper does NOT swallow exceptions from original __init__
def test_wrapper_propagates_original_exceptions():
    with mock.patch.object(torch.version, "hip", "5.7"):
        acp.patch_autocast_device_type()
    def _exploding_init(self, *a, **kw):
        raise ValueError("boom")
    acp._original_init = _exploding_init
    with pytest.raises(ValueError, match="boom"):
        torch.cuda.amp.autocast.__init__(object())
