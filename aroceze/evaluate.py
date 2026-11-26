"""Objective quality metrics for the singing renderer.

These measure signal properties (loudness, stability, continuity) —
they are not perceptual quality. Use them to catch regressions.
"""

from __future__ import annotations

import numpy as np

from .phonemes import ALL_SYMBOLS
from .singing import Segment, render_phoneme, render_phrase
from .validate import estimate_f0
from .voice import note_to_freq


def rms(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def crest(x) -> float:
    r = rms(x)
    return float(np.max(np.abs(x))) / r if r else 0.0


def spectral_centroid(x, sr: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 4:
        return 0.0
    mag = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((mag * f).sum() / mag.sum()) if mag.sum() else 0.0


def vowel_consistency(midis=(55, 60, 64, 69, 72, 79), vowels="aeiou", sr=22050):
    """RMS spread of each vowel across pitches."""
    out = {}
    for v in vowels:
        vals = {m: rms(render_phoneme(v, 0.5, midi=m, sr=sr)) for m in midis}
        out[v] = {"rms_by_midi": {str(k): round(val, 4) for k, val in vals.items()},
                  "spread": round(max(vals.values()) / min(vals.values()), 3)}
    return out


def consonant_levels(sr=22050):
    out = {}
    for c in ALL_SYMBOLS:
        x = render_phoneme(c, 0.5, sr=sr)
        out[c] = {"rms": round(rms(x), 4), "peak": round(float(np.max(np.abs(x))), 4),
                  "crest": round(crest(x), 2)}
    return out


def plosive_contrast(sr=22050):
    """Quiet early-closure vs release-burst RMS for each plosive."""
    out = {}
    for c in "pbtdkg":
        x = render_phoneme(c, 0.5, sr=sr)
        n = len(x)
        closure = rms(x[: int(0.2 * n)])
        burst = rms(x[int(0.45 * n): int(0.6 * n)])
        out[c] = {"closure_rms": round(closure, 5), "burst_rms": round(burst, 4),
                  "ratio": round(burst / closure, 1) if closure else 0.0}
    return out


def pitch_stability(sr=22050):
    out = {}
    for m in (60, 72, 79):
        x = render_phrase([Segment("a", m, 1.0)], sr=sr)
        vals = []
        for i in range(5):
            seg = x[int((0.1 * i + 0.05) * sr):int((0.1 * i + 0.2) * sr)]
            vals.append(round(estimate_f0(seg, sr, target=note_to_freq(m)), 1))
        out[str(m)] = {"target": round(note_to_freq(m), 1), "windows": vals}
    return out


def transition_smoothness(sr=22050):
    """Boundary derivative probe on a sonorant phrase."""
    x = render_phrase([Segment("m", 69, 0.4), Segment("a", 69, 0.4),
                       Segment("n", 69, 0.4)], sr=sr)
    d = np.abs(np.diff(x))
    p99 = float(np.percentile(d, 99))
    peak = float(np.max(np.abs(x)))
    bounds = {}
    for b in (int(0.4 * sr), int(0.8 * sr)):
        bounds[str(b)] = round(float(d[b - 200:b + 200].max()), 4)
    return {"p99": round(p99, 4), "peak": round(peak, 4), "boundary_max": bounds}


def repeat_consistency(sr=22050):
    """Same phoneme, same pitch, two seeds: spectral centroid distance."""
    out = {}
    for c in ("a", "s", "k"):
        cents = [spectral_centroid(render_phoneme(c, 0.4, sr=sr, seed=s), sr)
                 for s in (0, 1, 2)]
        mean = float(np.mean(cents))
        out[c] = {"centroids": [round(v, 1) for v in cents],
                  "spread_hz": round(max(cents) - min(cents), 1),
                  "mean_hz": round(mean, 1)}
    return out


def evaluate_all(sr=22050) -> dict:
    return {
        "sample_rate": sr,
        "vowel_consistency": vowel_consistency(sr=sr),
        "consonant_levels": consonant_levels(sr=sr),
        "plosive_contrast": plosive_contrast(sr=sr),
        "pitch_stability": pitch_stability(sr=sr),
        "transition_smoothness": transition_smoothness(sr=sr),
        "repeat_consistency": repeat_consistency(sr=sr),
    }
