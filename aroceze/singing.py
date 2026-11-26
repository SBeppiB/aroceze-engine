"""Continuous singing renderer.

One phase-continuous signal for the whole phrase: a single glottal
phase accumulator, one F0 trajectory, and formant/noise parameter
trajectories that crossfade at event boundaries. That is what gives
click-free consonant<->vowel coarticulation and pitch glides without
restarting the audio. The vowel core in ``synth`` is reused by
formula (additive harmonics x Gaussian formants), not by calling
``render_note`` per segment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import texture
from .expression import Expression, focus_formants, grit_shape
from .phonemes import phoneme_spec
from .voice import SAMPLE_RATE, VoiceParams, AROCEZE

# Fixed output gains (no peak renormalisation -> per-event velocity survives).
VOICED_GAIN = 2.0
NOISE_GAIN = 0.55
BURST_GAIN = 0.75
CLOSURE_FRACTION = 0.45  # share of a plosive event spent in closure


@dataclass
class Segment:
    """One timed event. ``pitch_offset`` is in semitones (float)."""

    phoneme: str
    midi: int
    duration: float
    velocity: float = 1.0
    pitch_offset: float = 0.0


def _coerce(events) -> list[Segment]:
    out = []
    for e in events:
        if isinstance(e, Segment):
            out.append(e)
        elif isinstance(e, dict):
            out.append(Segment(
                phoneme=e["phoneme"], midi=int(e["midi"]),
                duration=float(e["duration"]),
                velocity=float(e.get("velocity", 1.0)),
                pitch_offset=float(e.get("pitch_offset", 0.0)),
            ))
        else:
            raise TypeError(f"event must be Segment or dict, got {type(e).__name__}")
    return out


def _validate(events: list[Segment]) -> None:
    if not events:
        raise ValueError("phrase must contain at least one segment")
    for e in events:
        phoneme_spec(e.phoneme)  # raises on unknown symbol
        if not 0 <= e.midi <= 127:
            raise ValueError(f"midi out of range: {e.midi}")
        if e.duration <= 0:
            raise ValueError("duration must be > 0")
        if not 0 < e.velocity <= 2.0:
            raise ValueError("velocity must be in (0, 2]")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _band_noise(rng: np.random.Generator, n: int, sr: float,
                lo: float, hi: float) -> np.ndarray:
    """White noise FFT-shaped to [lo, hi], RMS-normalised to ~0.5."""
    white = rng.standard_normal(max(n, 1))
    freqs = np.fft.rfftfreq(len(white), 1.0 / sr)
    weight = _sigmoid((freqs - lo) / (0.15 * (hi - lo))) * (
        1.0 - _sigmoid((freqs - hi) / (0.15 * (hi - lo))))
    # Keep a DC blocker so low bands don't rumble.
    weight[freqs < 80.0] = 0.0
    shaped = np.fft.irfft(np.fft.rfft(white) * weight, len(white))
    rms = float(np.sqrt(np.mean(shaped ** 2))) or 1.0
    return (shaped / rms * 0.5).astype(np.float64)


def _cosine_ramp(n: int) -> np.ndarray:
    """Smoothly ramp from the previous value to the next."""
    if n <= 1:
        return np.ones(max(n, 1))
    return 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))


POWER_REF_HZ = 440.0
POWER_CLAMP = (0.25, 3.0)


def _voiced_power(formants, f0: float, tilt: float, sr: float) -> float:
    """Sum of squared harmonic amplitudes for one F0.

    Harmonics that land on a formant peak dominate; this power
    predicts the voiced RMS for that (formants, f0) pair.
    """
    total = 0.0
    k = 1
    while k * f0 < sr / 2:
        f = k * f0
        amp = 0.15
        for fm in formants:
            sigma = max(fm.bw / 2.355, 10.0)
            amp += fm.gain * np.exp(-0.5 * ((f - fm.freq) / sigma) ** 2)
        total += (amp * (k ** -tilt)) ** 2
        k += 1
    return total


def _power_scale(formants, f0: float, tilt: float, sr: float) -> float:
    """Pitch-dependent level compensation so RMS stays pitch-stable."""
    p_evt = _voiced_power(formants, f0, tilt, sr)
    p_ref = _voiced_power(formants, POWER_REF_HZ, tilt, sr)
    scale = float(np.sqrt(p_ref / max(p_evt, 1e-9)))
    return float(np.clip(scale, *POWER_CLAMP))


def render_phrase(events, sr: float = SAMPLE_RATE, voice: VoiceParams = AROCEZE,
                  transition: float = 0.05, glide: float = 0.06,
                  seed: int = 0,
                  vibrato_rate: float | None = None,
                  vibrato_depth: float | None = None,
                   expression: Expression | None = None) -> np.ndarray:
    """Render a sequence of timed phonemes as one continuous signal."""
    segs = _coerce(list(events))
    _validate(segs)
    if transition < 0 or glide < 0:
        raise ValueError("transition/glide must be >= 0")

    ev = expression.voice_for(voice) if expression is not None else voice
    res = expression.resonance if expression is not None else 0.0
    v_rate = ev.vibrato_rate if vibrato_rate is None else vibrato_rate
    v_depth = ev.vibrato_depth if vibrato_depth is None else vibrato_depth

    total_dur = sum(e.duration for e in segs)
    n = int(round(total_dur * sr))
    t = np.arange(n) / sr
    # Event boundaries in samples.
    bounds = [0]
    for e in segs:
        bounds.append(bounds[-1] + int(round(e.duration * sr)))
    if bounds[-1] != n:
        bounds[-1] = n  # absorb rounding into the last event

    # --- Parameter trajectories: one value per sample, crossed at bounds.
    def build_traj(values, kind="linear"):
        traj = np.zeros(n, dtype=np.float64)
        for i, v in enumerate(values):
            traj[bounds[i]:bounds[i + 1]] = v
        return traj

    midi_traj = build_traj([e.midi + e.pitch_offset for e in segs])
    vel_traj = build_traj([e.velocity for e in segs])
    voiced_traj = build_traj([phoneme_spec(e.phoneme).voiced for e in segs])
    # Per-event pitch compensation (normalised to 1.0 at A4) keeps each
    # phoneme's voiced RMS stable as F0 sweeps across formants.
    gain_traj = []
    for e in segs:
        spec = phoneme_spec(e.phoneme)
        forms = focus_formants(spec.formants, res)
        f0_evt = 440.0 * 2 ** ((e.midi + e.pitch_offset - 69) / 12)
        gain_traj.append(spec.gain * _power_scale(forms, f0_evt,
                                                  ev.spectral_tilt, sr))
    gain_traj = build_traj(gain_traj)
    nh = build_traj([phoneme_spec(e.phoneme).noise_high for e in segs])
    nm = build_traj([phoneme_spec(e.phoneme).noise_mid for e in segs])
    nl = build_traj([phoneme_spec(e.phoneme).noise_low for e in segs])

    # Formant quads: shape (N, 4) freq / gain / bandwidth.
    f_freq = np.zeros((n, 4)); f_gain = np.zeros((n, 4)); f_bw = np.zeros((n, 4))
    for i, e in enumerate(segs):
        forms = focus_formants(phoneme_spec(e.phoneme).formants, res)
        s, e2 = bounds[i], bounds[i + 1]
        for j, f in enumerate(forms):
            f_freq[s:e2, j] = f.freq
            f_gain[s:e2, j] = f.gain
            f_bw[s:e2, j] = f.bw

    def crossfade(traj, width_samples: int):
        """Cosine-crossfade step trajectories across each boundary."""
        if width_samples <= 1:
            return traj
        half = width_samples // 2
        for b in bounds[1:-1]:
            lo, hi = max(0, b - half), min(n, b + half)
            if hi <= lo:
                continue
            a = traj[lo]; c = traj[hi - 1]
            w = _cosine_ramp(hi - lo)
            traj[lo:hi] = a * (1 - w) + c * w
        return traj

    # Cap smoothings so short segments still have a steady core.
    min_dur = min(e.duration for e in segs)
    eff_transition = min(transition, 0.35 * min_dur) if min_dur > 0 else transition
    eff_glide = min(glide, 0.45 * min_dur) if min_dur > 0 else glide
    for arr in (midi_traj, vel_traj, voiced_traj, gain_traj, nh, nm, nl):
        crossfade(arr, int(round(eff_transition * sr)))
    for j in range(4):
        crossfade(f_freq[:, j], int(round(eff_transition * sr)))
        crossfade(f_gain[:, j], int(round(eff_transition * sr)))
        crossfade(f_bw[:, j], int(round(eff_transition * sr)))
    crossfade(midi_traj, int(round(eff_glide * sr)))

    # --- Plosive closure shaping + release bursts.
    burst_env = {"low": np.zeros(n), "mid": np.zeros(n), "high": np.zeros(n)}
    for i, e in enumerate(segs):
        spec = phoneme_spec(e.phoneme)
        if spec.kind != "plosive":
            continue
        s, e2 = bounds[i], bounds[i + 1]
        closure_len = int((e2 - s) * CLOSURE_FRACTION)
        release_at = s + closure_len
        ramp = max(int(0.01 * sr), 1)
        # Voiced bar: dip to near (voiceless) or low (voiced) level, then rise.
        level = 0.15 if spec.voiced > 0 else 0.0
        if e2 > s:
            voiced_traj[s:release_at] = level
            r_end = min(e2, release_at + ramp)
            if r_end > release_at:
                w = _cosine_ramp(r_end - release_at)
                voiced_traj[release_at:r_end] = level * (1 - w) + spec.voiced * w
        sigma = max(int(0.015 * sr), 1)
        centre = release_at + ramp // 2
        window = 3 * sigma
        lo, hi = max(0, centre - window), min(n, centre + window)
        xs = (np.arange(lo, hi) - centre) / sigma
        burst_env[spec.burst][lo:hi] += np.exp(-0.5 * xs ** 2)

    # --- Glottal source: one continuous phase across the whole phrase.
    f0 = 440.0 * 2 ** ((midi_traj - 69) / 12)
    vib = 1.0 + v_depth * np.sin(2 * np.pi * v_rate * t) * np.minimum(1.0, t / max(ev.vibrato_onset, 1e-6))
    f0 = f0 * vib
    phase = 2 * np.pi * np.cumsum(f0) / sr

    audio = np.zeros(n, dtype=np.float64)
    max_k = int((sr / 2) // max(f0.max(), 1.0))
    amp_scale = vel_traj * gain_traj * voiced_traj
    for k in range(1, max_k + 1):
        f = f0 * k
        amp = np.full(n, 0.15)
        for j in range(4):
            sigma = np.maximum(f_bw[:, j] / 2.355, 10.0)
            amp = amp + f_gain[:, j] * np.exp(-0.5 * ((f - f_freq[:, j]) / sigma) ** 2)
        amp = amp * (k ** -ev.spectral_tilt) * amp_scale
        amp[f >= sr / 2] = 0.0
        audio += amp * np.sin(phase * k)

    # --- Noise: fricatives / aspirate / bursts.
    rng = np.random.default_rng(seed)
    fric_noise = np.zeros(n, dtype=np.float64)
    for weights, lo, hi in ((nh, 4500, 9500), (nm, 700, 4500), (nl, 80, 900)):
        if float(weights.max()) > 0:
            fric_noise += weights * vel_traj * _band_noise(rng, n, sr, lo, hi)
    burst_noise = np.zeros(n, dtype=np.float64)
    for band, (lo, hi) in (("low", (250, 1200)), ("mid", (1200, 3800)), ("high", (3800, 7000))):
        if float(burst_env[band].max()) > 0:
            burst_noise += burst_env[band] * vel_traj * _band_noise(rng, n, sr, lo, hi)

    # --- Background texture (voice character, gated by voicing so
    # plosive closures stay quiet).
    breath_gate = 0.1 + 0.9 * voiced_traj
    breath = texture.breath(total_dur, sr=sr, seed=seed, level=ev.breath) if ev.breath > 0 else 0.0
    hum = texture.hum(total_dur, sr=sr, level=ev.hum) if ev.hum > 0 else 0.0
    static = texture.static(total_dur, sr=sr, seed=seed + 1, level=ev.static) if ev.static > 0 else 0.0

    mixed = (audio * VOICED_GAIN + fric_noise * NOISE_GAIN + burst_noise * BURST_GAIN
             + (breath + hum + static) * VOICED_GAIN * vel_traj * breath_gate)
    # Phrase envelope: gentle attack/release so edges never click.
    env = np.ones(n)
    a = min(max(int(0.03 * sr), 1), n)
    r = min(max(int(0.10 * sr), 1), n)
    env[:a] = np.linspace(0, 1, a) ** 2
    env[n - r:] = np.linspace(env[n - r], 0.0, r)
    mixed *= env
    if expression is not None and expression.grit > 0.0:
        mixed = grit_shape(mixed, expression.grit)
    # Soft ceiling only (no peak renormalisation -> velocity changes survive).
    mixed = 0.95 * np.tanh(mixed / 0.95)
    return mixed.astype(np.float32)


def render_phoneme(phoneme: str, duration: float, midi: int = 69,
                   velocity: float = 1.0, pitch_offset: float = 0.0,
                   sr: float = SAMPLE_RATE, seed: int = 0,
                   expression: Expression | None = None,
                   **kwargs) -> np.ndarray:
    """Render a single isolated phoneme."""
    return render_phrase(
        [Segment(phoneme, midi, duration, velocity, pitch_offset)],
        sr=sr, seed=seed, expression=expression, **kwargs)


def demo_phrase() -> list[Segment]:
    """Short example replacing the old vowel-only scale (C4..G4 "a-...")."""
    scale = [(60, 0.4), (62, 0.4), (64, 0.4), (67, 0.4), (69, 0.6)]
    return [Segment("a", m, d) for m, d in scale]


def phrase_text() -> list[Segment]:
    """Tiny word-like phrase: /ka.ma.ka./ with a rising line."""
    return [
        Segment("k", 60, 0.12), Segment("a", 60, 0.35),
        Segment("m", 64, 0.15), Segment("a", 64, 0.35),
        Segment("k", 69, 0.12), Segment("a", 69, 0.45),
    ]
