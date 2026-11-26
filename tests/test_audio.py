"""Regression tests for WAV encoding and failure handling."""

import contextlib
import io
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from aroceze.audio import write_wav


class TestWriteWav(unittest.TestCase):
    def test_writes_mono_pcm_at_requested_sample_rate_and_bounds_peak(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "render.wav"
            write_wav(path, np.array([-2.0, 0.0, 2.0]), 22050)

            with wave.open(str(path), "rb") as wav:
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getframerate(), 22050)
                self.assertEqual(wav.getnframes(), 3)
                samples = np.frombuffer(wav.readframes(3), dtype="<i2")

        self.assertEqual(int(np.max(np.abs(samples))), 32767)

    def test_rejects_non_mono_audio_and_invalid_sample_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "render.wav"
            with self.assertRaisesRegex(ValueError, "mono"):
                write_wav(path, np.zeros((4, 2)), 22050)
            with self.assertRaisesRegex(ValueError, "sample rate"):
                write_wav(path, np.zeros(4), 0)

    def test_open_error_is_not_masked_by_wave_writer_destructor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing" / "render.wav"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(FileNotFoundError):
                    write_wav(path, np.zeros(4), 22050)

        self.assertNotIn("Wave_write.__del__", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
