"""Continuous emotional expression controls for the Aroceze voice.

One underlying synthetic voice expresses a smooth arc from delicate
vulnerability to aggressive intensity. Every control is a float in
``[0, 1]``; all zeros reproduces the pre-expression output exactly.
There are no binary modes and no preset switching: turning one master
arc (``Expression.from_intensity``) moves breath, tension, grit,
resonance and pressure together along deterministic easing curves.

Nothing here models human anatomy literally; this is parameter
shaping on the existing additive formant engine, designed to grow a
real fry-scream layer later (the ``grit`` control is the hook).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .voice import Formant, VoiceParams


def _unit(x, name: str) -> float:
    v = float(x)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {x!r}")
    return v


@dataclass(frozen=True)
class Expression:
    """Continuous expression controls. All zeros == neutral/identity."""

    breath: float = 0.0     # extra airiness on top of the voice default
    tension: float = 0.0    # glottal tension: hotter upper harmonics
    grit: float = 0.0       # fry-inspired odd-harmonic saturation
    resonance: float = 0.0  # formant focus (narrower bandwidth, more gain)
    pressure: float = 0.0   # dynamic force (faster attack, denser sustain)

    def __post_init__(self) -> None:
        for name in ("breath", "tension", "grit", "resonance", "pressure"):
            object.__setattr__(self, name, _unit(getattr(self, name), name))

    @classmethod
    def from_intensity(cls, intensity: float) -> "Expression":
        """Map a single 0.0 (vulnerable/airy) .. 1.0 (intense) arc."""
        x = _unit(intensity, "intensity")
        return cls(
            breath=0.85 * (1.0 - x) ** 1.7,
            tension=x ** 1.55,
            grit=x ** 2.3,
            resonance=0.9 * x,
            pressure=x ** 1.25,
        )

    @property
    def is_neutral(self) -> bool:
        return (self.breath == 0.0 and self.tension == 0.0 and self.grit == 0.0
                and self.resonance == 0.0 and self.pressure == 0.0)

    def voice_for(self, voice: VoiceParams) -> VoiceParams:
        """Derive an effective VoiceParams for this expression."""
        return replace(
            voice,
            breath=min(voice.breath + 0.45 * self.breath, 0.9),
            spectral_tilt=max(0.4, voice.spectral_tilt * (1.0 - 0.42 * self.tension)),
            attack=max(0.008, voice.attack * (1.0 - 0.75 * self.pressure)),
            sustain=min(0.97, voice.sustain + 0.12 * self.pressure),
            vibrato_depth=voice.vibrato_depth * (1.0 - 0.35 * self.tension),
        )

    @property
    def drive(self) -> float:
        """tanh knee for ``grit``; 1.0 == no shaping."""
        return 1.0 + 7.0 * self.grit

    @property
    def focus(self) -> tuple[float, float]:
        """(bandwidth_divisor, gain_multiplier) for ``resonance``."""
        return 1.0 + 0.7 * self.resonance, 1.0 + 0.45 * self.resonance


NEUTRAL = Expression()


def focus_formants(formants, resonance: float) -> tuple:
    """Narrower/stronger formants for ``resonance`` in [0, 1]."""
    r = _unit(resonance, "resonance")
    if r == 0.0:
        return tuple(formants)
    bw_div, gain_mul = Expression(resonance=r).focus
    return tuple(replace(f, bw=f.bw / bw_div, gain=f.gain * gain_mul)
                 for f in formants)


def grit_shape(y: np.ndarray, grit: float) -> np.ndarray:
    """Odd-harmonic saturation. Identity at grit == 0."""
    g = _unit(grit, "grit")
    if g == 0.0:
        return y
    k = Expression(grit=g).drive
    return np.tanh(k * y) / np.tanh(k)
