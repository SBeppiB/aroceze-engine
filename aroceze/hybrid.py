"""Hybrid voice: formant vowel + texture layers, and melody rendering.

Roadmap 1.3: this is the 'hybrid' output - LPC-style formant carrier
plus layered texture - before any training is involved.
"""

from __future__ import annotations

import numpy as np

from . import texture
from .audio import mix, normalize
from .synth import render_note
from .voice import VoiceParams, AROCEZE


def render_hybrid_note(
    midi: int,
    duration: float,
    vowel: str = "a",
    sr: float = 22050,
    voice: VoiceParams = AROCEZE,
    seed: int = 0,
) -> np.ndarray:
    carrier = render_note(midi, duration, vowel, sr=sr, voice=voice)
    parts = [carrier]
    if voice.breath > 0:
        parts.append(texture.breath(duration, sr=sr, seed=seed, level=voice.breath))
    if voice.hum > 0:
        parts.append(texture.hum(duration, sr=sr, level=voice.hum))
    if voice.static > 0:
        parts.append(texture.static(duration, sr=sr, seed=seed + 1, level=voice.static))
    return mix(*parts)


# A short scale used by the demo and tests: C major, vowel "a".
DEMO_SCALE = [(60 + i, 0.35, "a") for i in (0, 2, 4, 5, 7, 9, 12)]


def render_melody(
    notes: list[tuple[int, float, str]] | None = None,
    sr: float = 22050,
    voice: VoiceParams = AROCEZE,
    gap: float = 0.02,
    seed: int = 0,
) -> np.ndarray:
    seq = notes if notes is not None else DEMO_SCALE
    if not seq:
        raise ValueError("melody must contain at least one note")
    chunks: list[np.ndarray] = []
    for i, (midi, dur, vowel) in enumerate(seq):
        chunks.append(render_hybrid_note(midi, dur, vowel, sr=sr, voice=voice, seed=seed + i))
        if gap > 0:
            chunks.append(np.zeros(int(round(gap * sr)), dtype=np.float32))
    return normalize(np.concatenate(chunks))
