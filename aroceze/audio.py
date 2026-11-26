"""WAV I/O via stdlib `wave` - no soundfile/librosa dependency."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_wav(path: str | Path, audio: np.ndarray, sr: int) -> None:
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("audio must be a mono 1-D array")
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio must contain only finite samples")
    peak = np.max(np.abs(audio)) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    # Open the path first: wave.open(path, "wb") can leave a partially
    # initialized Wave_write whose destructor masks the original OSError.
    with Path(path).open("wb") as file:
        with wave.open(file, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            wf.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n = wf.getnframes()
        sr = wf.getframerate()
        raw = wf.readframes(n)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0
    return audio, sr


def normalize(audio: np.ndarray, peak: float = 0.9) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    p = np.max(np.abs(audio)) if audio.size else 0.0
    if p > 0:
        audio = audio * (peak / p)
    return audio.astype(np.float32)


def mix(*tracks: np.ndarray) -> np.ndarray:
    """Mix tracks, zero-padding to the longest."""
    if not tracks:
        return np.zeros(0, dtype=np.float32)
    n = max(len(t) for t in tracks)
    out = np.zeros(n, dtype=np.float64)
    for t in tracks:
        out[:len(t)] += np.asarray(t, dtype=np.float64)
    return normalize(out).astype(np.float32)
