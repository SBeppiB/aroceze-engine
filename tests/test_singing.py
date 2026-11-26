"""Milestone 3 tests: phonemes, transitions, continuous singing.

Run: py -3 -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from aroceze import render_phoneme, render_phrase, write_wav, read_wav
from aroceze.expression import Expression
from aroceze.phonemes import ALL_SYMBOLS, PHONEMES
from aroceze.singing import Segment, _cosine_ramp
from aroceze.validate import estimate_f0
from aroceze.voice import note_to_freq

SR = 22050


class TestPhonemes(unittest.TestCase):
    def test_expression_passes_through_render_phoneme(self):
        expression = Expression(grit=0.25)
        actual = render_phoneme("a", 0.4, expression=expression)
        expected = render_phrase([Segment("a", 69, 0.4)], expression=expression)
        np.testing.assert_array_equal(actual, expected)

    def test_every_phoneme_renders(self):
        self.assertEqual(len(ALL_SYMBOLS), 20)
        for symbol in ALL_SYMBOLS:
            with self.subTest(phoneme=symbol):
                x = render_phoneme(symbol, 0.4)
                self.assertEqual(len(x), int(round(0.4 * SR)))
                self.assertTrue(np.all(np.isfinite(x)))
                rms = float(np.sqrt(np.mean(x ** 2)))
                self.assertGreater(rms, 0.02, f"{symbol} near-silent")
                self.assertGreater(float(np.max(np.abs(x))), 0.05)

    def test_fricative_differs_from_vowel(self):
        s = render_phoneme("s", 0.4)
        a = render_phoneme("a", 0.4)
        self.assertLess(abs(float(np.corrcoef(s, a)[0, 1])), 0.9)

    def test_consonants_distinguishable(self):
        k = render_phoneme("k", 0.4)
        s = render_phoneme("s", 0.4)
        self.assertLess(abs(float(np.corrcoef(k, s)[0, 1])), 0.9)


class TestSequences(unittest.TestCase):
    def test_invalid_sequences(self):
        with self.assertRaises(ValueError):
            render_phrase([])
        with self.assertRaises(ValueError):
            render_phrase([Segment("x", 69, 0.4)])
        with self.assertRaises(ValueError):
            render_phrase([Segment("a", 69, 0.0)])
        with self.assertRaises(ValueError):
            render_phrase([Segment("a", 200, 0.4)])
        with self.assertRaises(ValueError):
            render_phrase([Segment("a", 69, 0.4, 0.0)])
        with self.assertRaises(ValueError):
            render_phrase([Segment("a", 69, 0.4, 3.0)])

    def test_dict_events(self):
        x = render_phrase([{"phoneme": "a", "midi": 69, "duration": 0.3}])
        self.assertEqual(len(x), int(round(0.3 * SR)))

    def test_duration_accuracy(self):
        events = [Segment("m", 60, 0.2), Segment("a", 64, 0.35), Segment("n", 69, 0.45)]
        x = render_phrase(events)
        expected = int(round(sum(e.duration for e in events) * SR))
        self.assertLessEqual(abs(len(x) - expected), 2)

    def test_deterministic(self):
        events = [Segment("k", 60, 0.15), Segment("a", 60, 0.4), Segment("s", 64, 0.2)]
        np.testing.assert_array_equal(render_phrase(events, seed=5),
                                      render_phrase(events, seed=5))

    def test_wav_output(self):
        x = render_phrase([Segment("k", 60, 0.15), Segment("a", 60, 0.4)])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "phrase.wav"
            write_wav(p, x, SR)
            y, sr = read_wav(p)
        self.assertEqual(sr, SR)
        self.assertGreater(float(np.corrcoef(x, y)[0, 1]), 0.99)

    def test_short_phrase(self):
        events = [
            Segment("k", 60, 0.12), Segment("a", 60, 0.35),
            Segment("m", 64, 0.15), Segment("i", 64, 0.35),
            Segment("t", 69, 0.12), Segment("u", 69, 0.45),
        ]
        x = render_phrase(events)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertGreater(float(np.sqrt(np.mean(x ** 2))), 0.1)
        self.assertLessEqual(float(np.max(np.abs(x))), 1.0)


class TestTransitions(unittest.TestCase):
    def test_crossfade_ramp_reaches_the_new_value_without_reversing(self):
        ramp = _cosine_ramp(101)
        self.assertEqual(ramp[0], 0.0)
        self.assertEqual(ramp[-1], 1.0)
        self.assertTrue(np.all(np.diff(ramp) >= 0.0))

    def test_no_clicks_at_boundaries(self):
        events = [Segment("m", 69, 0.4), Segment("a", 69, 0.4), Segment("n", 69, 0.4)]
        x = render_phrase(events)
        d = np.abs(np.diff(x))
        p99 = float(np.percentile(d, 99))
        peak = float(np.max(np.abs(x)))
        for boundary in (int(0.4 * SR), int(0.8 * SR)):
            local = float(d[boundary - 200:boundary + 200].max())
            self.assertLess(local, 2.0 * p99)
            self.assertLess(local, 1.2 * peak)

    def test_edges_are_quiet(self):
        x = render_phrase([Segment("a", 69, 0.5)])
        self.assertLess(float(np.abs(x[:5]).max()), 0.01)
        self.assertLess(float(np.abs(x[-5:]).max()), 0.01)

    def test_transition_parameter(self):
        events = [Segment("a", 60, 0.5), Segment("i", 60, 0.5)]
        for transition in (0.0, 0.08):
            x = render_phrase(events, transition=transition)
            self.assertTrue(np.all(np.isfinite(x)))


class TestMusic(unittest.TestCase):
    def test_pitch_accuracy_per_segment(self):
        events = [Segment("a", 60, 0.6), Segment("a", 72, 0.6), Segment("a", 64, 0.6)]
        x = render_phrase(events, glide=0.08)
        for midi, start in ((60, 0.0), (72, 0.6), (64, 1.2)):
            seg = x[int((start + 0.15) * SR):int((start + 0.45) * SR)]
            f0 = estimate_f0(seg, SR, target=note_to_freq(midi))
            self.assertLess(abs(f0 - note_to_freq(midi)), note_to_freq(midi) * 0.06)

    def test_velocity_scaling(self):
        loud = render_phrase([Segment("a", 69, 0.5, 1.0)])
        quiet = render_phrase([Segment("a", 69, 0.5, 0.5)])
        ratio = float(np.sqrt(np.mean(quiet ** 2))) / float(np.sqrt(np.mean(loud ** 2)))
        self.assertTrue(0.4 < ratio < 0.65, f"ratio={ratio}")

    def test_pitch_offset(self):
        x = render_phrase([Segment("a", 69, 0.5, 1.0, 12.0)])
        f0 = estimate_f0(x, SR, target=880.0)
        self.assertLess(abs(f0 - 880.0), 880.0 * 0.06)

    def test_loudness_consistency(self):
        rms = {}
        for symbol in ("a", "e", "i", "o", "u", "m", "n", "l", "r", "h"):
            x = render_phoneme(symbol, 0.4)
            rms[symbol] = float(np.sqrt(np.mean(x ** 2)))
        values = list(rms.values())
        self.assertLess(max(values) / min(values), 2.0, rms)


if __name__ == "__main__":
    unittest.main()
