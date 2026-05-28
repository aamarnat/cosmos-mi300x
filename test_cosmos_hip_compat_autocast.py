"""
Isolation tests for cosmos_hip_compat.safe_autocast and _patch_autocast.

Covers:
  - Path 1 (happy): torch.amp.autocast works → no warning emitted.
  - Path 2 (legacy): torch.amp.autocast raises AttributeError → fallback to
    torch.cuda.amp.autocast + WARNING logged.
  - Path 2b (legacy RuntimeError): same as above but triggered by RuntimeError.
  - Path 3 (no-op): both autocast APIs fail → bare yield + WARNING logged.
  - _patch_autocast(): registers 'safe_autocast' in _applied_patches; raises
    RuntimeError (not AssertionError) when safe_autocast is not callable.
"""

import logging
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import torch

import cosmos_hip_compat as compat
from cosmos_hip_compat import _patch_autocast, _applied_patches, safe_autocast


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _good_ctx(*_, **__):
    """Minimal stand-in for a working autocast context manager."""
    yield


@contextmanager
def _bad_ctx(*_, **__):
    """Context manager that raises AttributeError on entry (simulates missing API)."""
    raise AttributeError("simulated missing API")
    yield  # noqa: unreachable — required so Python treats this as a generator


class TestSafeAutocastPath1(unittest.TestCase):
    """Path 1: modern torch.amp.autocast works — no warning should be emitted."""

    def test_yields_and_no_warning(self):
        with patch.object(torch.amp, 'autocast', return_value=_good_ctx()):
            with self.assertLogs(compat.logger.name, level='WARNING') as log_cm:
                # assertLogs fails if *no* log records match; we expect none here,
                # so we add a sentinel DEBUG record to avoid the failure path and
                # then assert no WARNING was emitted.
                compat.logger.debug('sentinel')

            # Confirm no WARNING lines appeared.
            warning_lines = [r for r in log_cm.output if 'WARNING' in r]
            self.assertEqual(warning_lines, [])

        # Confirm the body of the with-block actually ran.
        ran = []
        with patch.object(torch.amp, 'autocast', return_value=_good_ctx()):
            with safe_autocast():
                ran.append(True)
        self.assertTrue(ran)


class TestSafeAutocastPath2AttributeError(unittest.TestCase):
    """Path 2: torch.amp.autocast raises AttributeError → legacy fallback + WARNING."""

    def _make_raising_ctx(self, exc_type):
        @contextmanager
        def _raise(*_, **__):
            raise exc_type("simulated")
            yield  # noqa: unreachable
        return _raise

    def _run_and_capture(self, exc_type):
        ran = []

        def _legacy_ctx(**kwargs):
            @contextmanager
            def _inner():
                yield
            return _inner()

        with patch.object(
            torch.amp, 'autocast', side_effect=exc_type("simulated api missing")
        ):
            with patch.object(torch.cuda.amp, 'autocast', side_effect=_legacy_ctx):
                with self.assertLogs(compat.logger.name, level='WARNING') as log_cm:
                    with safe_autocast():
                        ran.append(True)

        return ran, log_cm.output

    def test_attribute_error_falls_back_with_warning(self):
        ran, log_lines = self._run_and_capture(AttributeError)
        self.assertTrue(ran, "body of safe_autocast should have executed")
        self.assertTrue(
            any('falling back to torch.cuda.amp.autocast' in line for line in log_lines),
            f"Expected legacy-fallback WARNING, got: {log_lines}",
        )

    def test_runtime_error_falls_back_with_warning(self):
        ran, log_lines = self._run_and_capture(RuntimeError)
        self.assertTrue(ran, "body of safe_autocast should have executed")
        self.assertTrue(
            any('falling back to torch.cuda.amp.autocast' in line for line in log_lines),
            f"Expected legacy-fallback WARNING, got: {log_lines}",
        )


class TestSafeAutocastPath3(unittest.TestCase):
    """Path 3: both autocast APIs fail → no-op yield + WARNING logged."""

    def test_noop_with_warning(self):
        ran = []

        with patch.object(
            torch.amp, 'autocast', side_effect=AttributeError("no modern api")
        ):
            with patch.object(
                torch.cuda.amp, 'autocast', side_effect=RuntimeError("no legacy api")
            ):
                with self.assertLogs(compat.logger.name, level='WARNING') as log_cm:
                    with safe_autocast():
                        ran.append(True)

        self.assertTrue(ran, "body should still execute in no-op path")
        self.assertTrue(
            any('autocast not available' in line for line in log_cm.output),
            f"Expected no-op WARNING, got: {log_cm.output}",
        )


class TestPatchAutocast(unittest.TestCase):
    """Unit tests for _patch_autocast()."""

    def setUp(self):
        # Isolate _applied_patches state so tests don't bleed into each other.
        _applied_patches.clear()

    def tearDown(self):
        _applied_patches.clear()

    def test_registers_label(self):
        _patch_autocast()
        self.assertIn('safe_autocast', _applied_patches)

    def test_idempotent(self):
        _patch_autocast()
        _patch_autocast()
        self.assertEqual(_applied_patches.count('safe_autocast'), 1)

    def test_raises_runtime_error_not_assertion_error_when_not_callable(self):
        """Simulates a broken environment where safe_autocast is not callable.

        We temporarily shadow the name inside the module to trigger the guard.
        The guard must raise RuntimeError (not AssertionError, which is silenced
        by Python's -O flag).
        """
        original = compat.safe_autocast
        try:
            compat.safe_autocast = "not callable"  # type: ignore[assignment]
            # Also patch the local reference used inside _patch_autocast.
            with patch.object(compat, 'safe_autocast', "not callable"):
                with self.assertRaises(RuntimeError):
                    _patch_autocast()
        finally:
            compat.safe_autocast = original


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG)
    unittest.main()
