"""Additive formant synthesis core.

Pipeline: phase-continuous harmonic source shaped by the vowel's
formant envelope. Pure numpy, no external audio dependencies.
"""

from __future__ import annotations

import numpy as np

from .expression import Expression, focus_formants, grit_shape
from .voice import VoiceParams, vowel_formants, AROCEZE

Envelope = tuple[float, float, float, float]  # (attack, decay, sustain, release)


def adsr_envelope(duration: float, sr: float, env: Envelope) -> np.ndarray:
    n = max(int(round(duration * sr)), 1)
    attack, decay, sustain, release = env
    out = np.full(n, float(sustain))
    a = min(max(int(attack * sr), 1), n)
    d = min(max(int(decay * sr), 1), n - a)
    r = min(max(int(release * sr), 1), n)
    out[:a] = np.linspace(0.0, 1.0, a) ** 2
    if d > 0:
        out[a:a + d] = np.linspace(1.0, sustain, d)
    start = n - r
    if start >= 0:
        out[start:] = np.linspace(out[start], 0.0, r)
    return out


def formant_gain(freq, formants) -> np.ndarray | float:
    """Gaussian formant envelope at one frequency or an array thereof."""
    freq = np.asarray(freq, dtype=np.float64)
    # 0.15 floor keeps the fundamental audible when it sits below F1.
    total = np.full_like(freq, 0.15)
    for f in formants:
        sigma = max(f.bw / 2.355, 10.0)
        total += f.gain * np.exp(-0.5 * ((freq - f.freq) / sigma) ** 2)
    if total.ndim == 0:
        return float(total)
    return total


def render_vowel(
    vowel: str,
    f0_start: float,
    f0_end: float,
    duration: float,
    sr: float = 22050,
    voice: VoiceParams = AROCEZE,
    envelope: Envelope | None = None,
    peak: float = 0.8,
    expression: Expression | None = None,
) -> np.ndarray:
    """Render one steady vowel with a pitch glide and formant timbre."""
    if duration <= 0:
        raise ValueError("duration must be > 0")
    if f0_start <= 0 or f0_end <= 0:
        raise ValueError("f0 must be > 0")
    if expression is not None:
        voice = expression.voice_for(voice)
    n = int(round(duration * sr))
    t = np.arange(n) / sr
    # Pitch trajectory: linear glide + vibrato ramped in over time.
    f0 = np.linspace(f0_start, f0_end, n)
    vib = 1.0 + voice.vibrato_depth * np.sin(
        2 * np.pi * voice.vibrato_rate * t
    ) * np.minimum(1.0, t / max(voice.vibrato_onset, 1e-6))
    f0 = f0 * vib
    phase = 2 * np.pi * np.cumsum(f0) / sr
    formants = vowel_formants(vowel)
    if expression is not None:
        formants = focus_formants(formants, expression.resonance)

    # Additive harmonics up to Nyquist, shaped by tilt + formants.
    max_n = int((sr / 2) // max(f0.max(), 1.0))
    audio = np.zeros(n, dtype=np.float64)
    for k in range(1, max_n + 1):
        f = f0 * k
        amp = formant_gain(f, formants) * (k ** -voice.spectral_tilt)
        amp[f >= sr / 2] = 0.0
        audio += amp * np.sin(phase * k)
    env = envelope or (voice.attack, voice.decay, voice.sustain, voice.release)
    audio *= adsr_envelope(duration, sr, env)
    if expression is not None and expression.grit > 0.0:
        audio = grit_shape(audio, expression.grit)
    p = np.max(np.abs(audio)) if n else 0.0
    if p > 0:
        audio *= peak / p
    return audio.astype(np.float32)


def render_note(
    midi: int,
    duration: float,
    vowel: str = "a",
    sr: float = 22050,
    voice: VoiceParams = AROCEZE,
    expression: Expression | None = None,
) -> np.ndarray:
    from .voice import note_to_freq

    f = note_to_freq(midi)
    return render_vowel(vowel, f, f, duration, sr=sr, voice=voice,
                        expression=expression)
