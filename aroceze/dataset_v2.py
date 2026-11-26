"""Dataset V2 (roadmap: phoneme-aware): timed singing events.

Layout::

    wav/0000_isolated_a_clean_s0.wav
    metadata.jsonl  one object per sample (events + boundaries + coverage data)
    summary.json    counts, audio minutes, coverage, known gaps

Only procedural synthesiser output is written. Rendering is
incremental (per-file writes, skip-if-exists) and deterministic:
the same preset + seed always produces byte-identical files.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import write_wav
from .dataset import TEXTURE_CONFIGS
from .phonemes import ALL_SYMBOLS, CONSONANT_SYMBOLS, VOWEL_SYMBOLS
from .singing import Segment, render_phrase
from .voice import SAMPLE_RATE, VoiceParams, note_to_freq


@dataclass
class V2Entry:
    kind: str
    events: list[Segment]
    texture: str = "clean"
    seed: int = 0

    @property
    def duration(self) -> float:
        return sum(e.duration for e in self.events)

    @property
    def phonemes(self) -> str:
        return "".join(e.phoneme for e in self.events)


def _ev(phoneme, midi, duration, velocity=1.0, pitch_offset=0.0) -> Segment:
    return Segment(phoneme, midi, duration, velocity, pitch_offset)


_PHRASE_SHAPES = [
    [("k", 60, 0.12), ("a", 60, 0.35), ("m", 64, 0.15), ("a", 64, 0.35),
     ("k", 69, 0.12), ("a", 69, 0.45)],
    [("s", 60, 0.25), ("a", 60, 0.30), ("h", 64, 0.10), ("i", 64, 0.40),
     ("n", 67, 0.15), ("a", 67, 0.50)],
    [("t", 62, 0.12), ("e", 62, 0.35), ("m", 62, 0.15), ("e", 65, 0.35),
     ("s", 69, 0.20), ("e", 69, 0.40)],
    [("p", 60, 0.12), ("a", 60, 0.30), ("l", 64, 0.20), ("o", 64, 0.40),
     ("r", 69, 0.15), ("u", 69, 0.40)],
    [("h", 60, 0.12), ("a", 60, 0.35), ("z", 64, 0.15), ("a", 64, 0.35),
     ("f", 69, 0.20), ("i", 69, 0.45)],
    [("d", 62, 0.12), ("u", 62, 0.30), ("v", 64, 0.15), ("a", 64, 0.40),
     ("g", 69, 0.12), ("o", 69, 0.45)],
    [("b", 60, 0.12), ("e", 60, 0.30), ("n", 64, 0.15), ("i", 64, 0.40),
     ("t", 69, 0.12), ("a", 69, 0.45)],
    [("v", 62, 0.15), ("o", 62, 0.35), ("m", 67, 0.12), ("a", 67, 0.40),
     ("s", 69, 0.20), ("u", 69, 0.40)],
]


def plan_entries(preset: str = "small") -> list[V2Entry]:
    """Deterministic entry list. ``small`` is the validation smoke set."""
    entries: list[V2Entry] = []
    if preset == "small":
        for v in VOWEL_SYMBOLS:
            entries.append(V2Entry("isolated", [_ev(v, 69, 0.4)]))
        for c in ("m", "s", "h", "t", "k"):
            entries.append(V2Entry("isolated", [_ev(c, 69, 0.4)]))
        for c in ("k", "s"):
            entries.append(V2Entry("cv", [_ev(c, 69, 0.15), _ev("a", 69, 0.35)]))
            entries.append(V2Entry("vc", [_ev("a", 69, 0.35), _ev(c, 69, 0.2)]))
        entries.append(V2Entry("syllable", [_ev("k", 60, 0.12), _ev("a", 64, 0.4)]))
        entries.append(V2Entry("multi", [_ev("a", m, 0.35) for m in (60, 62, 64, 67, 69)]))
        for shape in _PHRASE_SHAPES[:2]:
            entries.append(V2Entry("phrase", [_ev(*t) for t in shape]))
        return entries

    if preset == "full":
        # Isolated phonemes: voiced phonemes at three pitches (pitch
        # matters); voiceless ones carry no pitch, so one pitch only.
        from .phonemes import phoneme_spec

        for p in ALL_SYMBOLS:
            midis = (60, 69, 72) if phoneme_spec(p).voiced > 0 else (69,)
            for midi in midis:
                entries.append(V2Entry("isolated", [_ev(p, midi, 0.4)]))
                entries.append(V2Entry("isolated", [_ev(p, midi, 0.4)],
                                       texture="breath", seed=1))
        # VC + CV pairs at two pitches.
        for c in CONSONANT_SYMBOLS:
            for v in VOWEL_SYMBOLS:
                for midi in (60, 69):
                    entries.append(V2Entry("cv", [_ev(c, midi, 0.15), _ev(v, midi, 0.35)]))
                    entries.append(V2Entry("vc", [_ev(v, midi, 0.35), _ev(c, midi, 0.2)]))
        # Rising syllables (consonant lower, vowel higher).
        for c in CONSONANT_SYMBOLS:
            for v in VOWEL_SYMBOLS:
                entries.append(V2Entry("syllable", [_ev(c, 60, 0.12), _ev(v, 64, 0.4)]))
        # Multi-note scales, one per vowel.
        for v in VOWEL_SYMBOLS:
            entries.append(V2Entry("multi", [_ev(v, m, 0.35) for m in (60, 62, 64, 67, 69, 72)]))
        # Phrases with controlled pitch variation, two textures x two seeds.
        for shape in _PHRASE_SHAPES:
            base = [_ev(*t) for t in shape]
            entries.append(V2Entry("phrase", base))
            entries.append(V2Entry("phrase", base, texture="breath", seed=1))
        return entries

    if preset == "stage_b":
        # Stage B: ~30 min of diverse synthetic singing audio.
        # Reuses the full preset's coverage, then expands pitch range,
        # textures, durations, velocities and phrases.
        from .phonemes import phoneme_spec

        # Pitch levels for voiced phonemes (broad singing range).
        VOICED_PITCHES = (55, 60, 64, 69, 74, 79)
        CV_PITCHES = (55, 62, 69, 76)
        SYL_PITCHES = (60, 69)
        TEXTURES = ("clean", "breath", "rich")
        # Extra phrase shapes for prosodic diversity.
        extra_shapes = [
            [("a", 60, 0.30), ("m", 62, 0.15), ("i", 64, 0.40)],
            [("e", 62, 0.35), ("s", 64, 0.20), ("o", 67, 0.40), ("n", 69, 0.15)],
            [("i", 60, 0.25), ("t", 62, 0.12), ("a", 64, 0.35), ("l", 67, 0.15), ("e", 69, 0.40)],
            [("o", 60, 0.30), ("r", 62, 0.15), ("a", 64, 0.35), ("n", 67, 0.15), ("g", 69, 0.12), ("e", 72, 0.40)],
            [("u", 57, 0.35), ("v", 60, 0.15), ("a", 62, 0.40)],
            [("a", 64, 0.20), ("n", 67, 0.15), ("d", 69, 0.12), ("a", 72, 0.35)],
            [("e", 60, 0.25), ("h", 64, 0.10), ("i", 67, 0.35), ("n", 69, 0.15)],
            [("o", 62, 0.30), ("p", 64, 0.12), ("e", 67, 0.35), ("n", 69, 0.15)],
            [("a", 60, 0.25), ("r", 62, 0.15), ("i", 64, 0.30), ("s", 67, 0.20), ("e", 69, 0.35)],
            [("e", 62, 0.30), ("l", 64, 0.15), ("o", 67, 0.35), ("v", 69, 0.20)],
        ]
        all_shapes = _PHRASE_SHAPES + extra_shapes

        # 1. Isolated phonemes.
        for p in ALL_SYMBOLS:
            midis = VOICED_PITCHES if phoneme_spec(p).voiced > 0 else (69,)
            for midi in midis:
                for tex in TEXTURES:
                    seed = 0 if tex in ("clean", "rich") else 1
                    # duration variants for voiced phonemes
                    durs = (0.4, 0.5) if phoneme_spec(p).voiced > 0 else (0.3, 0.4, 0.5)
                    for dur in durs:
                        entries.append(V2Entry("isolated", [_ev(p, midi, dur)],
                                                texture=tex, seed=seed))
                    # velocity contrast for voiced phonemes (clean texture only)
                    if phoneme_spec(p).voiced > 0 and tex == "clean":
                        for dur in durs:
                            entries.append(V2Entry("isolated", [_ev(p, midi, dur, velocity=0.75)],
                                                    texture=tex, seed=seed))
                            entries.append(V2Entry("isolated", [_ev(p, midi, dur, velocity=1.25)],
                                                    texture=tex, seed=seed))

        # 2. CV + VC pairs (all consonants x vowels).
        for c in CONSONANT_SYMBOLS:
            for v in VOWEL_SYMBOLS:
                for midi in CV_PITCHES:
                    for tex in TEXTURES:
                        seed = 0 if tex in ("clean", "rich") else 1
                        entries.append(V2Entry("cv", [_ev(c, midi, 0.15), _ev(v, midi, 0.35)],
                                                texture=tex, seed=seed))
                        entries.append(V2Entry("vc", [_ev(v, midi, 0.35), _ev(c, midi, 0.20)],
                                                texture=tex, seed=seed))

        # 3. Syllables (consonant lower, vowel higher).
        for c in CONSONANT_SYMBOLS:
            for v in VOWEL_SYMBOLS:
                for midi in SYL_PITCHES:
                    for tex in ("clean", "breath"):
                        seed = 0 if tex == "clean" else 1
                        entries.append(V2Entry("syllable", [_ev(c, midi - 4, 0.12), _ev(v, midi, 0.40)],
                                                texture=tex, seed=seed))

        # 4. Multi-note scales.
        for v in VOWEL_SYMBOLS:
            for tex in TEXTURES:
                seed = 0 if tex in ("clean", "rich") else 1
                entries.append(V2Entry("multi", [_ev(v, m, 0.35) for m in (57, 60, 62, 64, 67, 69, 72, 76)],
                                        texture=tex, seed=seed))

        # 5. Phrases (original + extra), multiple textures and seeds.
        for shape in all_shapes:
            base = [_ev(*t) for t in shape]
            for tex in TEXTURES:
                seed = 0 if tex in ("clean", "rich") else 1
                entries.append(V2Entry("phrase", base, texture=tex, seed=seed))

        # 6. Longer connected phrases (concatenate two shapes).
        for i in range(0, len(all_shapes) - 1, 2):
            combined = [_ev(*t) for t in all_shapes[i]] + [_ev(*t) for t in all_shapes[i + 1]]
            entries.append(V2Entry("phrase", combined, texture="clean", seed=0))
            entries.append(V2Entry("phrase", combined, texture="breath", seed=1))

        return entries

    raise ValueError(f"unknown preset {preset!r}, expected 'small', 'full', or 'stage_b'")


def _boundaries(events: list[Segment], sr: int):
    """(start_s, end_s, start_frame, end_frame) per event, render-true."""
    frames, bounds = [], [0]
    for e in events:
        bounds.append(bounds[-1] + int(round(e.duration * sr)))
    total_frames = int(round(sum(e.duration for e in events) * sr))
    if bounds[-1] != total_frames:
        bounds[-1] = total_frames
    for i, e in enumerate(events):
        frames.append((bounds[i] / sr, bounds[i + 1] / sr, bounds[i], bounds[i + 1]))
    return frames, total_frames


def _filename(idx: int, entry: V2Entry) -> str:
    return f"{idx:04d}_{entry.kind}_{entry.phonemes}_{entry.texture}_s{entry.seed}.wav"


def generate_dataset_v2(output_dir: str | Path, preset: str = "small",
                        sample_rate: int = SAMPLE_RATE,
                        overwrite: bool = False) -> dict:
    out = Path(output_dir)
    wav_dir = out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    entries = plan_entries(preset)
    started = time.monotonic()
    audio_seconds = 0.0
    skipped = 0
    meta_entries = []
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as fh:
        for idx, entry in enumerate(entries):
            fname = _filename(idx, entry)
            path = wav_dir / fname
            cfg = TEXTURE_CONFIGS[entry.texture]
            voice = cfg.voice(VoiceParams())
            was_skipped = path.exists() and not overwrite
            if was_skipped:
                skipped += 1
                from .audio import read_wav
                audio, _ = read_wav(path)
            else:
                audio = render_phrase(entry.events, sr=sample_rate, voice=voice, seed=entry.seed)
                write_wav(path, audio, sample_rate)
            bounds, frames = _boundaries(entry.events, sample_rate)
            event_meta = []
            for e, (s0, s1, f0, f1) in zip(entry.events, bounds):
                event_meta.append({
                    "phoneme": e.phoneme, "midi": e.midi,
                    "pitch_offset": e.pitch_offset, "freq_hz": round(note_to_freq(e.midi + e.pitch_offset), 4),
                    "duration_s": e.duration, "velocity": e.velocity,
                    "start_s": round(s0, 6), "end_s": round(s1, 6),
                    "start_frame": f0, "end_frame": f1,
                })
            audio_seconds += entry.duration
            rec = {
                "id": idx, "file": f"wav/{fname}", "kind": entry.kind,
                "events": event_meta,
                "phonemes": entry.phonemes,
                "duration_s": entry.duration,
                "sample_rate": sample_rate,
                "texture": {"name": entry.texture, "breath": cfg.breath,
                            "hum": cfg.hum, "static": cfg.static},
                "seed": entry.seed,
                "frames": frames,
                "rms": round(float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))), 6),
                "peak": round(float(np.max(np.abs(audio))), 6),
            }
            meta_entries.append(rec)
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()

    wall = time.monotonic() - started
    counter: dict[str, int] = {}
    for rec in meta_entries:
        for e in rec["events"]:
            counter[e["phoneme"]] = counter.get(e["phoneme"], 0) + 1
    by_kind: dict[str, int] = {}
    for rec in meta_entries:
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
    missing = sorted(set(ALL_SYMBOLS) - set(counter))
    # Exhaustive VC/CV pair coverage check (pairs only, per spec).
    pair_kinds = {"cv", "vc"}
    observed_pairs = {rec["phonemes"] for rec in meta_entries if rec["kind"] in pair_kinds}
    expected_pairs = {c + v for c in CONSONANT_SYMBOLS for v in VOWEL_SYMBOLS} | \
                     {v + c for c in CONSONANT_SYMBOLS for v in VOWEL_SYMBOLS}
    missing_pairs = sorted(expected_pairs - observed_pairs)
    summary = {
        "format": "aroceze-dataset/2",
        "sample_rate": sample_rate,
        "channels": 1,
        "preset": preset,
        "files": len(meta_entries),
        "generated": len(meta_entries) - skipped,
        "skipped_existing": skipped,
        "audio_seconds": round(audio_seconds, 3),
        "audio_minutes": round(audio_seconds / 60, 3),
        "by_kind": by_kind,
        "phoneme_events": counter,
        "missing_phonemes": missing,
        "missing_pairs": missing_pairs,
        "wall_seconds": round(wall, 3),
        "files_per_second": round(len(meta_entries) / wall, 3) if wall > 0 else None,
        "est_30min_seconds": round(1800 / audio_seconds * wall, 1) if audio_seconds else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def v2_coverage(meta_entries: list[dict]) -> dict:
    """Coverage of an in-memory metadata list (see summary.json for disk)."""
    counter: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    for rec in meta_entries:
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
        for e in rec["events"]:
            counter[e["phoneme"]] = counter.get(e["phoneme"], 0) + 1
    return {"by_kind": by_kind, "phoneme_events": counter,
            "missing_phonemes": sorted(set(ALL_SYMBOLS) - set(counter))}
