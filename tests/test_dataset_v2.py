"""Milestone 4 tests: dataset V2 generation, validation, coverage, metrics.

Run: py -3 -m unittest discover -s tests -v
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aroceze import render_phoneme
from aroceze.dataset_v2 import generate_dataset_v2, plan_entries, v2_coverage
from aroceze.evaluate import consonant_levels, plosive_contrast, vowel_consistency
from aroceze.validate import validate_dataset_v2

SR = 22050


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class TestDatasetV2(unittest.TestCase):
    def test_plan_small_is_deterministic_and_sized(self):
        e1 = plan_entries("small")
        e2 = plan_entries("small")
        self.assertEqual(len(e1), len(e2))
        self.assertTrue(all(a.kind == b.kind and a.phonemes == b.phonemes
                            for a, b in zip(e1, e2)))
        self.assertGreaterEqual(len(e1), 15)

    def test_small_generation_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            summary = generate_dataset_v2(d, preset="small")
            wavs = sorted(Path(d, "wav").glob("*.wav"))
            self.assertEqual(summary["files"], len(wavs))
            self.assertEqual(len(wavs), len(plan_entries("small")))
            meta = [json.loads(l) for l in Path(d, "metadata.jsonl").read_text().splitlines()]
            self.assertEqual(len(meta), len(wavs))
            for m in meta:
                self.assertTrue(Path(d, m["file"]).exists())
                self.assertEqual(m["sample_rate"], SR)
                self.assertIn("events", m)
                self.assertEqual(m["frames"], int(round(m["duration_s"] * SR)))
            self.assertIn("by_kind", summary)

    def test_metadata_alignment_and_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset_v2(d, preset="small")
            meta = [json.loads(l) for l in Path(d, "metadata.jsonl").read_text().splitlines()]
            for m in meta:
                evs = m["events"]
                self.assertEqual(evs[0]["start_frame"], 0)
                self.assertEqual(evs[-1]["end_frame"], m["frames"])
                for a, b in zip(evs, evs[1:]):
                    self.assertEqual(a["end_frame"], b["start_frame"])
                self.assertAlmostEqual(sum(e["duration_s"] for e in evs),
                                       m["duration_s"], places=5)

    def test_deterministic_output(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            generate_dataset_v2(d1, preset="small")
            generate_dataset_v2(d2, preset="small")
            for p in sorted(Path(d1, "wav").glob("*.wav")):
                self.assertEqual(_sha(p), _sha(Path(d2, "wav", p.name)))
            self.assertEqual(Path(d1, "metadata.jsonl").read_text(),
                             Path(d2, "metadata.jsonl").read_text())

    def test_incremental_write(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset_v2(d, preset="small", overwrite=True)
            wav = next(Path(d, "wav").glob("*.wav"))
            before = wav.stat().st_mtime_ns
            import time
            time.sleep(0.02)
            summary = generate_dataset_v2(d, preset="small", overwrite=False)
            self.assertEqual(summary["generated"], 0)
            self.assertGreater(summary["skipped_existing"], 0)
            self.assertEqual(wav.stat().st_mtime_ns, before)

    def test_validate_passes_on_small(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset_v2(d, preset="small")
            report = validate_dataset_v2(d)
            self.assertTrue(report.ok, report.failures)
            self.assertEqual(report.coverage["by_kind"]["isolated"], 10)
            self.assertEqual(report.duplicate_groups, [])

    def test_validate_catches_metadata_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset_v2(d, preset="small")
            p = Path(d, "metadata.jsonl")
            lines = p.read_text().splitlines()
            e = json.loads(lines[0])
            # Corrupt the alignment (first event now ends mid-file).
            e["events"][0]["end_frame"] = 1
            lines[0] = json.dumps(e)
            p.write_text("\n".join(lines) + "\n")
            report = validate_dataset_v2(d)
            self.assertFalse(report.ok)

    def test_coverage_reports_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            generate_dataset_v2(d, preset="small")
            meta = [json.loads(l) for l in Path(d, "metadata.jsonl").read_text().splitlines()]
            cov = v2_coverage(meta)
            self.assertIn("missing_phonemes", cov)
            self.assertTrue(cov["missing_phonemes"])  # small is a partial set


class TestMetrics(unittest.TestCase):
    def test_vowel_rms_spread_bounded(self):
        data = vowel_consistency(midis=(60, 69, 72))
        for v, info in data.items():
            self.assertLess(info["spread"], 1.8, f"{v}: {info['rms_by_midi']}")

    def test_plosive_voiceless_contrast(self):
        data = plosive_contrast()
        for c in "ptk":
            self.assertGreater(data[c]["ratio"], 5.0, data[c])

    def test_consonant_levels_non_silent(self):
        levels = consonant_levels()
        for c, info in levels.items():
            if info["peak"] > 0:
                self.assertGreater(info["rms"], 0.01, f"{c}: {info}")


if __name__ == "__main__":
    unittest.main()
