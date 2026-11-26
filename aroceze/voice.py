"""Aroceze voice identity.

All parameters here are hand-designed synthesis values. No human
recordings, voice models, or pretrained weights are used anywhere
in this engine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SAMPLE_RATE = 22050


@dataclass(frozen=True)
class Formant:
    freq: float  # Hz
    bw: float    # Hz, -3 dB bandwidth (Gaussian sigma approx)
    gain: float  # linear gain


@dataclass(frozen=True)
class VoiceParams:
    """One synthetic voice. Defaults define the Aroceze identity."""

    base_f0: float = 261.63  # C4, reference note only
    vibrato_rate: float = 5.6  # Hz
    vibrato_depth: float = 0.006  # +/- fraction of f0 (~10 cents)
    vibrato_onset: float = 0.12  # seconds until full vibrato
    # Harmonic rolloff: amplitude of nth harmonic ~ n ** -tilt
    spectral_tilt: float = 1.1
    # Texture mix levels (0 = off)
    breath: float = 0.06
    hum: float = 0.02
    static: float = 0.0
    # Default note envelope (seconds)
    attack: float = 0.03
    decay: float = 0.06
    sustain: float = 0.85
    release: float = 0.12


# Vowel formants: (F1, F2, F3, F4). Aroceze is a distinct synthetic
# identity, deliberately not copied from the ALIZARIN mascot voice.
_V = {
    "a": ([730, 1090, 2440, 3600], [90, 110, 200, 300]),
    "i": ([270, 2290, 3010, 4100], [70, 130, 200, 350]),
    "u": ([300, 870, 2240, 3300], [70, 100, 180, 300]),
    "e": ([530, 1840, 2480, 3600], [80, 120, 200, 300]),
    "o": ([570, 840, 2410, 3400], [80, 100, 190, 300]),
}

VOWELS: dict[str, list[Formant]] = {}
for _name, (_freqs, _bws) in _V.items():
    VOWELS[_name] = [
        Formant(float(f), float(b), max(0.15, 1.0 - 0.22 * i))
        for i, (f, b) in enumerate(zip(_freqs, _bws))
    ]

AROCEZE = VoiceParams()
VOICE = AROCEZE  # convenience alias


def note_to_freq(midi: int) -> float:
    """MIDI note number -> Hz (A4 = 440)."""
    if not 0 <= midi <= 127:
        raise ValueError(f"midi note out of range: {midi}")
    return 440.0 * 2 ** ((midi - 69) / 12)


def vowel_formants(vowel: str) -> list[Formant]:
    key = vowel.lower().strip()
    if key not in VOWELS:
        raise ValueError(f"unknown vowel {vowel!r}, expected one of {sorted(VOWELS)}")
    return VOWELS[key]
