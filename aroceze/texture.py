"""Procedural texture layer (roadmap 1.1): breath, hum, static.

All textures are generated from a seeded RNG - fully deterministic,
no samples, no human recordings.
"""

from __future__ import annotations

import numpy as np


def _lowpass(x: np.ndarray, sr: float, cutoff: float) -> np.ndarray:
    """One-pole lowpass (numpy only)."""
    if cutoff >= sr / 2:
        return x.copy()
    rc = 1.0 / (2 * np.pi * cutoff)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    out = np.empty_like(x)
    acc = x[0]
    for i, v in enumerate(x):
        acc = acc + alpha * (v - acc)
        out[i] = acc
    return out


def breath(duration: float, sr: float = 22050, cutoff: float = 4000.0,
           seed: int = 0, level: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration * sr))
    noise = rng.standard_normal(np.maximum(n, 1))
    shaped = _lowpass(noise, sr, cutoff)
    # Gentle amplitude breathing.
    t = np.arange(len(shaped)) / sr
    shaped *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t)
    return (shaped * level).astype(np.float32)


def hum(duration: float, sr: float = 22050, freq: float = 120.0,
        level: float = 1.0) -> np.ndarray:
    n = int(round(duration * sr))
    t = np.arange(np.maximum(n, 1)) / sr
    return ((np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 2 * t)) * 0.4 * level).astype(np.float32)


def static(duration: float, sr: float = 22050, seed: int = 1,
           level: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration * sr))
    return (rng.standard_normal(np.maximum(n, 1)) * level).astype(np.float32)
