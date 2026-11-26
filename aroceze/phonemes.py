"""Procedural phoneme inventory for Aroceze.

Five vowels reuse the hand-designed formants in ``voice``. Consonants are
parameterised by three procedural properties only:

* ``voiced``    -- how much glottal (harmonic) energy the phoneme carries
* noise weights -- how much high/mid/low filtered noise it carries
* ``burst``     -- plosive release place (which noise band carries the burst)

Plus the formant quad used when the phoneme is voiced (and for smooth
formant transitions into/out of it). Nothing here is sampled or copied
from human speech.
"""

from __future__ import annotations

from dataclasses import dataclass

from .voice import Formant, VOWELS


@dataclass(frozen=True)
class PhonemeSpec:
    kind: str  # vowel | sonorant | fricative | aspirate | plosive
    voiced: float  # 0..1 glottal energy
    noise_high: float = 0.0
    noise_mid: float = 0.0
    noise_low: float = 0.0
    burst: str | None = None  # 'low' | 'mid' | 'high'
    formants: tuple[Formant, ...] = ()
    # Loudness compensation so segments sit at similar RMS.
    gain: float = 1.0


def _f(freqs, bws, gains=None) -> tuple[Formant, ...]:
    gains = gains or [1.0, 0.8, 0.55, 0.35]
    return tuple(Formant(float(f), float(b), float(g))
                 for f, b, g in zip(freqs, bws, gains))


_CONSONANTS: dict[str, PhonemeSpec] = {
    # Sonorants: vowel-like but muffled / nasal.
    "m": PhonemeSpec("sonorant", 0.85, formants=_f([250, 800, 2400, 3300], [100, 200, 300, 400], [1.2, 0.5, 0.3, 0.2]), gain=0.81),
    "n": PhonemeSpec("sonorant", 0.85, formants=_f([280, 1200, 2600, 3400], [100, 250, 300, 400], [1.2, 0.5, 0.3, 0.2]), gain=0.97),
    "l": PhonemeSpec("sonorant", 0.9, formants=_f([350, 1200, 2400, 3500], [90, 150, 250, 350]), gain=0.79),
    "r": PhonemeSpec("sonorant", 0.9, formants=_f([390, 900, 1700, 3200], [90, 150, 250, 350]), gain=0.40),
    # Fricatives: sibilant / labial noise, voiced counterparts add glottal.
    "s": PhonemeSpec("fricative", 0.0, noise_high=1.0, formants=_f([1800, 4500, 6500, 8000], [600, 800, 1000, 1200], [0.4] * 4), gain=0.92),
    "z": PhonemeSpec("fricative", 0.5, noise_high=0.8, formants=_f([1800, 4500, 6500, 8000], [600, 800, 1000, 1200], [0.5] * 4), gain=0.92),
    "f": PhonemeSpec("fricative", 0.0, noise_mid=0.9, noise_low=0.2, formants=_f([1200, 3000, 4500, 6000], [500, 700, 900, 1000], [0.4] * 4), gain=0.95),
    "v": PhonemeSpec("fricative", 0.5, noise_mid=0.6, noise_low=0.2, formants=_f([1200, 3000, 4500, 6000], [500, 700, 900, 1000], [0.5] * 4), gain=0.93),
    # Aspirate: breath noise shaped around the previous vowel's neighbourhood.
    "h": PhonemeSpec("aspirate", 0.0, noise_mid=0.7, noise_low=0.3, formants=_f([730, 1090, 2440, 3600], [90, 110, 200, 300]), gain=1.10),
    # Plosives: closure (near-silence) then a band-limited release burst.
    "p": PhonemeSpec("plosive", 0.0, burst="low", formants=_f([500, 1000, 2000, 3000], [300, 300, 400, 500], [0.4] * 4), gain=1.2),
    "b": PhonemeSpec("plosive", 0.2, burst="low", formants=_f([500, 1000, 2000, 3000], [300, 300, 400, 500], [0.6] * 4), gain=1.2),
    "t": PhonemeSpec("plosive", 0.0, burst="high", formants=_f([500, 1500, 3500, 5000], [300, 300, 500, 600], [0.4] * 4), gain=1.2),
    "d": PhonemeSpec("plosive", 0.2, burst="high", formants=_f([500, 1500, 3500, 5000], [300, 300, 500, 600], [0.6] * 4), gain=1.2),
    "k": PhonemeSpec("plosive", 0.0, burst="mid", formants=_f([500, 2200, 3200, 4500], [300, 400, 500, 600], [0.4] * 4), gain=1.2),
    "g": PhonemeSpec("plosive", 0.2, burst="mid", formants=_f([500, 2200, 3200, 4500], [300, 400, 500, 600], [0.6] * 4), gain=1.2),
}

# RMS calibration (measured, target ~0.24): vowel formant peaks differ in
# energy, so each phoneme carries a compensation gain (see IMPLEMENTATION.md).
_VOWEL_GAINS = {"a": 1.0, "e": 0.87, "i": 0.96, "o": 0.62, "u": 0.49}

PHONEMES: dict[str, PhonemeSpec] = {}
for _v, _forms in VOWELS.items():
    PHONEMES[_v] = PhonemeSpec("vowel", 1.0, formants=tuple(_forms),
                               gain=_VOWEL_GAINS[_v])
for _c, _spec in _CONSONANTS.items():
    PHONEMES[_c] = _spec

VOWEL_SYMBOLS = tuple(sorted(v for v, s in PHONEMES.items() if s.kind == "vowel"))
CONSONANT_SYMBOLS = tuple(sorted(s for s in PHONEMES if s not in VOWEL_SYMBOLS))
ALL_SYMBOLS = tuple(sorted(PHONEMES))


def phoneme_spec(symbol: str) -> PhonemeSpec:
    key = str(symbol).lower().strip()
    if key not in PHONEMES:
        raise ValueError(f"unknown phoneme {symbol!r}, expected one of {list(ALL_SYMBOLS)}")
    return PHONEMES[key]


def is_vowel(symbol: str) -> bool:
    return phoneme_spec(symbol).kind == "vowel"
