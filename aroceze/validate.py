"""Dataset validation: readable, consistent, pitch-correct, deduplicated.

``validate_dataset`` never raises on bad audio — failures are returned
in the report so a whole dataset can be checked and every bad file named.
"""

from __future__ import annotations

import hashlib
import json
import math
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import read_wav
from .voice import note_to_freq


def estimate_f0(audio, sr: float, target: float | None = None) -> float:
    """Autocorrelation F0 of the steady middle half. 0.0 if undecidable.

    With ``target``, the lag search is confined to +-200 cents around
    it, which prevents octave-down errors on high notes.
    """
    x = np.asarray(audio, dtype=np.float64)
    if len(x) < int(0.03 * sr):
        return 0.0
    mid = x[len(x) // 4: 3 * len(x) // 4]
    mid = mid - np.mean(mid)
    if np.max(np.abs(mid)) < 1e-6:
        return 0.0
    # FFT autocorrelation (O(n log n)); np.correlate would be O(n^2).
    n_fft = 1 << int(np.ceil(np.log2(2 * len(mid))))
    spec = np.fft.rfft(mid, n_fft)
    ac = np.fft.irfft(spec * np.conjugate(spec), n_fft)[: len(mid)]
    if target is not None:
        oct2 = 2 ** (200 / 1200)
        lo, hi = int(sr / (target * oct2)), int(sr / (target / oct2))
    else:
        lo, hi = int(sr / 1200), int(sr / 50)
    hi = min(hi, len(ac) - 1)
    lag = int(np.argmax(ac[lo:hi + 1]) + lo)
    return float(sr / lag) if lag > 0 else 0.0


def pitch_cents(estimated: float, target: float) -> float:
    if estimated <= 0 or target <= 0:
        return float("inf")
    return abs(1200.0 * math.log2(estimated / target))


@dataclass
class ValidationReport:
    checked: int = 0
    ok: bool = False
    expected_sample_rate: int | None = None
    failures: list = field(default_factory=list)  # [{"file": ..., "reason": ...}]
    duplicate_groups: list = field(default_factory=list)  # [[file, ...], ...]
    pitch_errors_cents: list = field(default_factory=list)
    coverage: dict | None = None  # V2 only

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "expected_sample_rate": self.expected_sample_rate,
            "failures": self.failures,
            "duplicate_groups": self.duplicate_groups,
            "pitch_errors_cents": self.pitch_errors_cents,
            "coverage": self.coverage,
        }


def validate_dataset_v2(dataset_dir: str | Path,
                        pitch_tolerance_cents: float = 100.0,
                        min_rms: float = 1e-3) -> ValidationReport:
    """Validate a Dataset V2 (phoneme-sequence) directory.

    Checks alignment (event durations vs frames), per-segment pitch on
    voiced phonemes, audio integrity, duplicates, and coverage.
    """
    from .phonemes import ALL_SYMBOLS, phoneme_spec

    root = Path(dataset_dir)
    report = ValidationReport()
    meta_path = root / "metadata.jsonl"
    if not meta_path.exists():
        report.failures.append({"file": "metadata.jsonl", "reason": "missing"})
        return report
    entries = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    counter: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    observed_pairs: set[str] = set()
    from .dataset_v2 import CONSONANT_SYMBOLS, VOWEL_SYMBOLS

    by_hash: dict[str, list[str]] = {}
    for e in entries:
        rel = e.get("file", "")
        path = root / rel
        report.checked += 1

        def fail(reason, _rel=rel):
            report.failures.append({"file": _rel, "reason": reason})

        by_kind[e.get("kind", "?")] = by_kind.get(e.get("kind", "?"), 0) + 1
        if e.get("kind") in ("cv", "vc"):
            observed_pairs.add(e.get("phonemes", ""))
        for ev in e.get("events", []):
            counter[ev["phoneme"]] = counter.get(ev["phoneme"], 0) + 1

        if not path.exists():
            fail("missing file")
            continue
        try:
            with wave.open(str(path), "rb") as wf:
                channels = wf.getnchannels()
                frames = wf.getnframes()
            audio, sr = read_wav(path)
        except Exception as exc:
            fail(f"unreadable wav: {exc}")
            continue
        if sr != e.get("sample_rate"):
            fail(f"sample_rate {sr} != {e.get('sample_rate')}")
        if channels != 1:
            fail(f"channels {channels} != 1")
        expected = int(round(float(e.get("duration_s", 0)) * sr))
        if abs(frames - expected) > 1 or abs(len(audio) - expected) > 1:
            fail(f"frames {frames} != expected {expected}")
        if len(audio) and not np.all(np.isfinite(audio)):
            fail("non-finite samples")
        rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))) if len(audio) else 0.0
        if rms < min_rms:
            fail(f"near-silent (rms={rms:.2g})")
        # Alignment: event boundaries must tile the file exactly.
        evs = e.get("events", [])
        if not evs or evs[0].get("start_frame", 0) != 0 or evs[-1].get("end_frame") != frames:
            fail("event boundaries do not tile the file")
        for a, b in zip(evs, evs[1:]):
            if a.get("end_frame") != b.get("start_frame"):
                fail("event boundary gap/overlap")
                break
        # Pitch on the middle of each voiced segment.
        for ev in evs:
            if phoneme_spec(ev["phoneme"]).voiced < 0.5:
                continue
            lo, hi = int(ev["start_frame"]), int(ev["end_frame"])
            seg = audio[lo + (hi - lo) // 4: lo + 3 * (hi - lo) // 4]
            if len(seg) < 200:
                continue
            target = note_to_freq(ev["midi"] + ev["pitch_offset"])
            cents = pitch_cents(estimate_f0(seg, sr, target=target), target)
            report.pitch_errors_cents.append(round(cents, 2))
            if cents > pitch_tolerance_cents:
                fail(f"pitch on {ev['phoneme']}: {cents:.0f} cents")
                break
        by_hash.setdefault(_sha256(path), []).append(rel)

    dups = [files for files in by_hash.values() if len(files) > 1]
    report.duplicate_groups = dups
    expected_pairs = {c + v for c in CONSONANT_SYMBOLS for v in VOWEL_SYMBOLS} | \
                     {v + c for c in CONSONANT_SYMBOLS for v in VOWEL_SYMBOLS}
    report.coverage = {
        "by_kind": by_kind,
        "phoneme_events": counter,
        "missing_phonemes": sorted(set(ALL_SYMBOLS) - set(counter)),
        "missing_pairs": sorted(expected_pairs - observed_pairs)
        if observed_pairs else [],
    }
    report.ok = not report.failures and not dups
    return report


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(dataset_dir: str | Path,
                     pitch_tolerance_cents: float = 100.0,
                     min_rms: float = 1e-3) -> ValidationReport:
    root = Path(dataset_dir)
    report = ValidationReport()
    meta_path = root / "metadata.jsonl"
    if not meta_path.exists():
        report.failures.append({"file": "metadata.jsonl", "reason": "missing"})
        return report
    entries = [json.loads(l) for l in meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    summary_sr = None
    if (root / "summary.json").exists():
        summary_sr = json.loads((root / "summary.json").read_text(encoding="utf-8")).get("sample_rate")

    by_hash: dict[str, list[str]] = {}
    for e in entries:
        rel = e.get("file", "")
        path = root / rel
        report.checked += 1

        def fail(reason):
            report.failures.append({"file": rel, "reason": reason})

        if not path.exists():
            fail("missing file")
            continue
        try:
            with wave.open(str(path), "rb") as wf:
                channels = wf.getnchannels()
                frames = wf.getnframes()
            audio, sr = read_wav(path)
        except Exception as exc:  # unreadable file
            fail(f"unreadable wav: {exc}")
            continue
        if sr != (summary_sr or e.get("sample_rate")):
            fail(f"sample_rate {sr} != expected {summary_sr or e.get('sample_rate')}")
        if channels != 1:
            fail(f"channels {channels} != 1")
        if frames == 0 or len(audio) == 0:
            fail("empty file")
        expected_frames = int(round(float(e.get("duration_s", 0)) * sr))
        if abs(frames - expected_frames) > 1:
            fail(f"frames {frames} != expected {expected_frames}")
        if abs(float(e.get("freq_hz", 0)) - note_to_freq(int(e["midi"]))) > 0.1:
            fail("metadata freq_hz does not match midi")
        if len(audio) and not np.all(np.isfinite(audio)):
            fail("non-finite samples")
        rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))) if len(audio) else 0.0
        if rms < min_rms:
            fail(f"silent or near-silent (rms={rms:.2g})")
        target = note_to_freq(int(e["midi"]))
        f0 = estimate_f0(audio, sr, target=target)
        cents = pitch_cents(f0, target)
        report.pitch_errors_cents.append(round(cents, 2))
        if cents > pitch_tolerance_cents:
            fail(f"pitch {f0:.1f} Hz vs target {note_to_freq(int(e['midi'])):.1f} Hz ({cents:.0f} cents)")
        by_hash.setdefault(_sha256(path), []).append(rel)

    dups = [files for files in by_hash.values() if len(files) > 1]
    report.duplicate_groups = dups
    report.ok = not report.failures and not dups
    return report
