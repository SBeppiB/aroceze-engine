"""Tests for ArocezeEngine milestone 1 (no external deps, unittest).

Run: python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from aroceze import render_hybrid_note, render_melody, render_note, write_wav, read_wav
from aroceze.voice import AROCEZE, VOWELS, note_to_freq
from aroceze.texture import breath
from aroceze.synth import adsr_envelope

SR = 22050


class TestVoice(unittest.TestCase):
    def test_note_to_freq(self):
        self.assertAlmostEqual(note_to_freq(69), 440.0)
        self.assertAlmostEqual(note_to_freq(60), 261.63, delta=0.01)
        with self.assertRaises(ValueError):
            note_to_freq(-1)

    def test_vowels_well_formed(self):
        self.assertEqual(set(VOWELS), {"a", "e", "i", "o", "u"})
        for formants in VOWELS.values():
            self.assertEqual(len(formants), 4)
            freqs = [f.freq for f in formants]
            self.assertTrue(all(100 < f < 6000 for f in freqs))
            self.assertEqual(freqs, sorted(freqs))  # F1 < F2 < F3 < F4


class TestSynth(unittest.TestCase):
    def test_render_length_and_finite(self):
        x = render_note(69, 0.3, "a", sr=SR)
        self.assertEqual(len(x), int(round(0.3 * SR)))
        self.assertTrue(np.all(np.isfinite(x)))

    def test_not_silent_and_peaky(self):
        x = render_note(69, 0.5, "a", sr=SR)
        self.assertGreater(float(np.sqrt(np.mean(x ** 2))), 0.05)
        self.assertGreater(float(np.max(np.abs(x))), 0.4)

    def test_envelope_starts_and_ends_quiet(self):
        env = adsr_envelope(0.5, SR, (0.03, 0.06, 0.85, 0.12))
        self.assertAlmostEqual(float(env[0]), 0.0)
        self.assertAlmostEqual(float(env[-1]), 0.0)

    def test_steady_f0_autocorrelation(self):
        # A3 (220 Hz): autocorrelation peak of mid-note should sit at SR/220.
        x = render_note(57, 1.0, "a", sr=SR)
        mid = np.asarray(x[SR // 4: 3 * SR // 4], dtype=np.float64)
        mid = mid - np.mean(mid)
        ac = np.correlate(mid, mid, mode="full")[len(mid) - 1:]
        lag = int(np.argmax(ac[int(SR / 400):int(SR / 100)]) + int(SR / 400))
        f0 = SR / lag
        self.assertTrue(200 < f0 < 245, f"f0={f0}")

    def test_vowels_differ_spectrally(self):
        a = render_note(69, 0.4, "a", sr=SR)
        i = render_note(69, 0.4, "i", sr=SR)
        corr = float(np.corrcoef(a, i)[0, 1])
        self.assertLess(abs(corr), 0.95)  # different formants => different sound

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            render_note(69, 0.0, "a", sr=SR)
        with self.assertRaises(ValueError):
            render_note(69, 0.3, "ZZ", sr=SR)


class TestHybridAndIO(unittest.TestCase):
    def test_hybrid_deterministic(self):
        x1 = render_hybrid_note(69, 0.3, "a", sr=SR, seed=3)
        x2 = render_hybrid_note(69, 0.3, "a", sr=SR, seed=3)
        np.testing.assert_array_equal(x1, x2)

    def test_texture_deterministic(self):
        np.testing.assert_array_equal(breath(0.1, sr=SR, seed=7), breath(0.1, sr=SR, seed=7))

    def test_melody_concat_and_normalized(self):
        m = render_melody(sr=SR)
        self.assertGreater(len(m), SR)
        self.assertLessEqual(float(np.max(np.abs(m))), 1.0)

    def test_wav_roundtrip(self):
        x = render_note(69, 0.2, "e", sr=SR)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.wav"
            write_wav(p, x, SR)
            y, sr = read_wav(p)
        self.assertEqual(sr, SR)
        self.assertEqual(len(y), len(x))
        self.assertGreater(float(np.corrcoef(x, y)[0, 1]), 0.99)


if __name__ == "__main__":
    unittest.main()
