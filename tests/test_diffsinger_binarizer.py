"""Tests for the Aroceze unvoiced-safe DiffSinger binarizer.

Heavy integration tests require the DiffSinger checkout (and its venv) to be
importable; they are skipped otherwise so the default Aroceze test suite stays
green.
"""

import os
import sys
import unittest
from pathlib import Path

DIFFSINGER_ROOT = Path(
    os.environ.get(
        "DIFFSINGER_ROOT",
        str(Path(__file__).resolve().parents[1] / "external" / "DiffSinger"),
    )
)
ENGINE_ROOT = Path(__file__).resolve().parents[1]

diffsinger_available = False
try:
    if str(DIFFSINGER_ROOT) not in sys.path:
        sys.path.insert(0, str(DIFFSINGER_ROOT))
    if str(ENGINE_ROOT) not in sys.path:
        sys.path.insert(0, str(ENGINE_ROOT))
    from aroceze.diffsinger_binarizer import UnvoicedSafeAcousticBinarizer  # noqa: E402
    from preprocessing.acoustic_binarizer import AcousticBinarizer  # noqa: E402
    diffsinger_available = True
except Exception:  # pragma: no cover - environment dependent
    diffsinger_available = False


@unittest.skipUnless(diffsinger_available, "DiffSinger checkout not importable")
class TestUnvoicedSafeBinarizer(unittest.TestCase):
    def test_subclasses_acoustic_binarizer(self):
        self.assertTrue(issubclass(UnvoicedSafeAcousticBinarizer, AcousticBinarizer))

    def test_overrides_process_item(self):
        self.assertIn("process_item", UnvoicedSafeAcousticBinarizer.__dict__)

    def test_interp_uv_disabled_in_source(self):
        import inspect

        src = inspect.getsource(UnvoicedSafeAcousticBinarizer.process_item)
        # The unvoiced-safe binarizer must not interpolate unvoiced frames.
        self.assertIn("interp_uv=False", src)
        # It must not return None on uv.all().
        self.assertNotIn("Skipped", src)


if __name__ == "__main__":
    unittest.main()
