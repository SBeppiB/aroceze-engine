"""Milestone 2 tests: generation, metadata, validation, determinism.

Run: py -3 -m unittest discover -s tests -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aroceze import write_wav
from aroceze.dataset import DatasetSpec, TEXTURE_CONFIGS, generate_dataset, small_spec
from aroceze.validate import estimate_f0, validate_dataset
from aroceze.voice import note_to_freq

SR = 22050


def tiny_spec() -> DatasetSpec:
    return DatasetSpec(
        midi_notes=(60, 69), vowels=("a", "i"), durations=(0.5,),
        textures=("clean", "breath"), seeds=(0, 1), sample_rate=SR,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestDatasetGeneration(unittest.TestCase):
    def test_small_dataset_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            summary = generate_dataset(d, tiny_spec())
            wavs = sorted(Path(d, "wav").glob("*.wav"))
            self.assertEqual(len(wavs), len(list(tiny_spec().combos())))
            self.assertEqual(summary["files"], len(wavs))
            self.assertTrue(Path(d, "metadata.jsonl").exists())
            self.assertTrue(Path(d, "summary.json").exists())
            meta = [json.loads(l) for l in Path(d, "metadata.jsonl").read_text().splitlines()]
            self.assertEqual(len(meta), len(wavs))
            for m in meta:
                self.assertTrue(Path(d, m["file"]).exists())
                self.assertEqual(m["sample_rate"], SR)
                self.assertAlmostEqual(m["freq_hz"], note_to_freq(m["midi"]), delta=0.1)
                self.assertIn(m["vowel"], ("a", "i"))

    def test_metadata_correctness(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            meta = [json.loads(l) for l in Path(d, "metadata.jsonl").read_text().splitlines()]
            for m in meta:
                self.assertEqual(m["frames"], int(round(m["duration_s"] * SR)))
                self.assertIn(m["texture"]["name"], TEXTURE_CONFIGS)
                self.assertGreater(m["rms"], 0.0)
                self.assertLessEqual(m["peak"], 1.0)
            # All 5 vowels present in the small preset; zero-noise seeds collapse.
            summary = generate_dataset(Path(d) / "s", small_spec())
            self.assertEqual(summary["config"]["vowels"], ["a", "e", "i", "o", "u"])

    def test_no_random_seed_duplicates(self):
        # clean texture: seeds (0,1) must not both generate (byte-identical).
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            hashes = [_sha(p) for p in Path(d, "wav").glob("*.wav")]
            self.assertEqual(len(hashes), len(set(hashes)))

    def test_deterministic_output(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            generate_dataset(d1, tiny_spec())
            generate_dataset(d2, tiny_spec())
            for p1 in sorted(Path(d1, "wav").glob("*.wav")):
                self.assertEqual(_sha(p1), _sha(Path(d2, "wav", p1.name)))
            m1 = Path(d1, "metadata.jsonl").read_text()
            m2 = Path(d2, "metadata.jsonl").read_text()
            self.assertEqual(m1, m2)

    def test_incremental_write_skips_existing(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec(), overwrite=True)
            wav = next(Path(d, "wav").glob("*.wav"))
            before = wav.stat().st_mtime_ns
            import time
            time.sleep(0.02)
            summary = generate_dataset(d, tiny_spec(), overwrite=False)
            self.assertEqual(summary["generated"], 0)
            self.assertGreater(summary["skipped_existing"], 0)
            self.assertEqual(wav.stat().st_mtime_ns, before)

    def test_estimate_f0_accuracy(self):
        from aroceze import render_note
        for midi in (57, 69, 77):
            f0 = estimate_f0(render_note(midi, 1.0, "a", sr=SR), SR)
            self.assertLess(abs(f0 - note_to_freq(midi)), note_to_freq(midi) * 0.03)


class TestValidation(unittest.TestCase):
    def test_validate_good_dataset_passes(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            report = validate_dataset(d)
            self.assertTrue(report.ok, report.failures)
            self.assertEqual(report.checked, len(list(tiny_spec().combos())))
            self.assertEqual(report.duplicate_groups, [])

    def test_validate_catches_silent_file(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            png = next(Path(d, "wav").glob("*.wav"))
            write_wav(png, np.zeros(11025, dtype=np.float32), SR)  # silent
            report = validate_dataset(d)
            self.assertFalse(report.ok)
            self.assertTrue(any(f["file"].endswith(png.name) and "silent" in f["reason"]
                                for f in report.failures), report.failures)

    def test_validate_catches_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            wav = next(Path(d, "wav").glob("*.wav"))
            wav.unlink()
            report = validate_dataset(d)
            self.assertFalse(report.ok)
            self.assertTrue(any("missing" in f["reason"] for f in report.failures))
            # corrupt: non-wav bytes under a listed name
            wav2 = next(Path(d, "wav").glob("*.wav"))
            wav2.write_bytes(b"not a wav file")
            report = validate_dataset(d)
            self.assertTrue(any("unreadable" in f["reason"] for f in report.failures))

    def test_validate_catches_duplicate_content(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            files = sorted(Path(d, "wav").glob("*.wav"))
            # copy first file over second -> same bytes under two names
            files[1].write_bytes(files[0].read_bytes())
            report = validate_dataset(d)
            self.assertFalse(report.ok)
            self.assertTrue(report.duplicate_groups)

    def test_validate_catches_pitch_and_metadata_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset(d, tiny_spec())
            # wrong metadata freq -> metadata mismatch failure, not a silent pass
            p = Path(d, "metadata.jsonl")
            lines = p.read_text().splitlines()
            e = json.loads(lines[0])
            e["freq_hz"] = e["freq_hz"] + 50.0
            lines[0] = json.dumps(e)
            p.write_text("\n".join(lines) + "\n")
            report = validate_dataset(d)
            self.assertFalse(report.ok)
            self.assertTrue(any("freq_hz" in f["reason"] for f in report.failures))


if __name__ == "__main__":
    unittest.main()
