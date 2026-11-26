"""Dataset generation (roadmap 1.4): procedural, deterministic, CPU-only.

Layout written to ``output_dir``::

    wav/0000_a_m60_0.5_clean_s0.wav   one file per (vowel, midi, dur, texture, seed)
    metadata.jsonl                    one JSON object per line
    summary.json                      counts, sample rate, durations, timing

Only synthesiser output is written — no human recordings anywhere.
Writes are incremental: each sample hits disk before the next is
rendered, and existing files are skipped unless ``overwrite=True``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .audio import write_wav
from .hybrid import render_hybrid_note
from .voice import SAMPLE_RATE, VOWELS, VoiceParams, note_to_freq


@dataclass(frozen=True)
class TextureConfig:
    """Mixture of the hybrid renderer's procedural texture levels."""

    name: str
    breath: float
    hum: float
    static: float

    @property
    def is_random(self) -> bool:
        """True if the seed can change the output (noise present)."""
        return self.breath > 0 or self.static > 0

    def voice(self, base: VoiceParams) -> VoiceParams:
        return replace(base, breath=self.breath, hum=self.hum, static=self.static)


TEXTURE_CONFIGS: dict[str, TextureConfig] = {
    "clean": TextureConfig("clean", 0.0, 0.0, 0.0),
    "breath": TextureConfig("breath", 0.06, 0.02, 0.0),
    "rich": TextureConfig("rich", 0.12, 0.04, 0.03),
}


@dataclass(frozen=True)
class DatasetSpec:
    """What to generate. ``small`` = smoke test, ``full`` = training set."""

    midi_notes: tuple[int, ...]
    vowels: tuple[str, ...]
    durations: tuple[float, ...]
    textures: tuple[str, ...]
    seeds: tuple[int, ...]
    sample_rate: int = SAMPLE_RATE

    def combos(self):
        """Yield (midi, vowel, dur, texture, seed) in deterministic order.

        For noiseless textures (clean/hum) only the first seed is kept:
        extra seeds would produce byte-identical files.
        """
        for midi in sorted(self.midi_notes):
            for vowel in sorted(self.vowels):
                for dur in sorted(self.durations):
                    for tname in self.textures:
                        cfg = TEXTURE_CONFIGS[tname]
                        for seed in sorted(self.seeds):
                            if not cfg.is_random and seed != sorted(self.seeds)[0]:
                                continue
                            yield midi, vowel, dur, tname, seed


def small_spec() -> DatasetSpec:
    """Fast representative set: all 5 vowels, 3 pitches, 7.5 s audio."""
    return DatasetSpec(
        midi_notes=(60, 64, 69),
        vowels=tuple(sorted(VOWELS)),  # all five
        durations=(0.5,),
        textures=("clean",),
        seeds=(0,),
    )


def full_spec() -> DatasetSpec:
    """Production set (~50 min audio): G3–G5 x5 vowels x3 durs x3 tex x seeds."""
    return DatasetSpec(
        midi_notes=tuple(range(55, 80)),  # 25 semitones
        vowels=tuple(sorted(VOWELS)),
        durations=(0.5, 1.0, 2.0),
        textures=tuple(TEXTURE_CONFIGS),
        seeds=(0, 1, 2),
    )


def _filename(idx: int, vowel: str, midi: int, duration: float,
              texture: str, seed: int) -> str:
    return f"{idx:04d}_{vowel}_m{midi}_{duration:.1f}_{texture}_s{seed}.wav"


def generate_dataset(output_dir: str | Path, spec: DatasetSpec,
                     overwrite: bool = False) -> dict:
    """Render the spec into ``output_dir``. Returns the summary dict."""
    out = Path(output_dir)
    wav_dir = out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    combos = list(spec.combos())
    started = time.monotonic()
    audio_seconds = 0.0
    entries = []
    skipped = 0
    # Metadata is appended per sample so a crash keeps a usable manifest.
    meta_path = out / "metadata.jsonl"
    with open(meta_path, "w", encoding="utf-8") as meta_fh:
        for idx, (midi, vowel, dur, tname, seed) in enumerate(combos):
            fname = _filename(idx, vowel, midi, dur, tname, seed)
            path = wav_dir / fname
            cfg = TEXTURE_CONFIGS[tname]
            was_skipped = path.exists() and not overwrite
            if was_skipped:
                skipped += 1
            else:
                audio = render_hybrid_note(
                    midi, dur, vowel, sr=spec.sample_rate,
                    voice=cfg.voice(VoiceParams()), seed=seed,
                )
                write_wav(path, audio, spec.sample_rate)
            # RMS/peak come from the freshly rendered audio, or the file on disk.
            if was_skipped:
                from .audio import read_wav
                audio, _ = read_wav(path)
            audio_seconds += dur
            entry = {
                "id": idx,
                "file": f"wav/{fname}",
                "vowel": vowel,
                "midi": midi,
                "freq_hz": round(note_to_freq(midi), 4),
                "duration_s": dur,
                "sample_rate": spec.sample_rate,
                "texture": {"name": tname, "breath": cfg.breath,
                            "hum": cfg.hum, "static": cfg.static},
                "seed": seed,
                "frames": int(round(dur * spec.sample_rate)),
                "rms": round(float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2))), 6),
                "peak": round(float(np.max(np.abs(audio))), 6),
            }
            entries.append(entry)
            meta_fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
            meta_fh.flush()

    wall = time.monotonic() - started
    summary = {
        "format": "aroceze-dataset/1",
        "sample_rate": spec.sample_rate,
        "channels": 1,
        "files": len(entries),
        "generated": len(entries) - skipped,
        "skipped_existing": skipped,
        "audio_seconds": round(audio_seconds, 3),
        "audio_minutes": round(audio_seconds / 60, 3),
        "config": {
            "midi_notes": sorted(spec.midi_notes),
            "vowels": sorted(spec.vowels),
            "durations_s": sorted(spec.durations),
            "textures": list(spec.textures),
            "seeds": sorted(spec.seeds),
        },
        "wall_seconds": round(wall, 3),
        "files_per_second": round(len(entries) / wall, 3) if wall > 0 else None,
        "est_30min_seconds": round(1800 / audio_seconds * wall, 1) if audio_seconds else None,
        "est_60min_seconds": round(3600 / audio_seconds * wall, 1) if audio_seconds else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

