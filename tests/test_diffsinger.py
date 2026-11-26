"""Tests for the Dataset V2 to DiffSinger export bridge."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aroceze.audio import write_wav
from aroceze.diffsinger import export_diffsinger_dataset

SR = 22050
FRAMES = int(0.4 * SR)
WAV_NAME = "0000_isolated_a_clean_s0"


def _record(name=WAV_NAME, record_id=0):
    return {
        "id": record_id,
        "file": f"wav/{name}.wav",
        "kind": "isolated",
        "events": [{
            "phoneme": "a",
            "midi": 69,
            "pitch_offset": 0.0,
            "freq_hz": 440.0,
            "duration_s": 0.4,
            "start_frame": 0,
            "end_frame": FRAMES,
        }],
        "phonemes": "a",
        "duration_s": 0.4,
        "sample_rate": SR,
        "frames": FRAMES,
    }


def _make_dataset(root, records, *, missing=()):
    wav_dir = root / "wav"
    wav_dir.mkdir(parents=True)
    audio = 0.3 * np.sin(2 * np.pi * 440 * np.arange(FRAMES) / SR)
    for record in records:
        path = root / record["file"]
        if record["file"] not in missing and not path.exists():
            write_wav(path, audio, SR)
    (root / "metadata.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


class TestDiffSingerExport(unittest.TestCase):
    def test_exports_ordered_events_durations_and_special_tokens(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            output = Path(temp_dir, "export")
            root.mkdir()
            record = _record()
            _make_dataset(root, [record])
            metadata_before = (root / "metadata.jsonl").read_bytes()
            wav_before = (root / record["file"]).read_bytes()

            result = export_diffsinger_dataset(root, output)

            with (output / "transcriptions.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[0], ["name", "ph_seq", "ph_dur"])
            self.assertEqual(rows[1], [WAV_NAME, "a AP SP", "0.4 0 0"])
            self.assertEqual(result["files"], 1)
            self.assertEqual((output / "wavs" / f"{WAV_NAME}.wav").read_bytes(), wav_before)
            self.assertEqual((root / "metadata.jsonl").read_bytes(), metadata_before)
            self.assertEqual((root / record["file"]).read_bytes(), wav_before)

    def test_rejects_missing_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            root.mkdir()
            _make_dataset(root, [_record()], missing={f"wav/{WAV_NAME}.wav"})
            with self.assertRaisesRegex(ValueError, "Missing WAV"):
                export_diffsinger_dataset(root, Path(temp_dir, "export"))

    def test_rejects_invalid_duration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            root.mkdir()
            record = _record()
            record["events"][0]["duration_s"] = float("nan")
            _make_dataset(root, [record])
            with self.assertRaisesRegex(ValueError, "Invalid duration"):
                export_diffsinger_dataset(root, Path(temp_dir, "export"))

    def test_rejects_mismatched_phoneme_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            root.mkdir()
            record = _record()
            record["phonemes"] = "aa"
            _make_dataset(root, [record])
            with self.assertRaisesRegex(ValueError, "Phoneme count or sequence mismatch"):
                export_diffsinger_dataset(root, Path(temp_dir, "export"))

    def test_rejects_duplicate_entries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            root.mkdir()
            _make_dataset(root, [_record(), _record()])
            with self.assertRaisesRegex(ValueError, "Duplicate Dataset V2 entry id"):
                export_diffsinger_dataset(root, Path(temp_dir, "export"))

    def test_rejects_output_inside_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir, "source")
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "outside the source"):
                export_diffsinger_dataset(root, root / "export")


if __name__ == "__main__":
    unittest.main()
