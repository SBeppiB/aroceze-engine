"""Reverb effect: convolution with a procedurally generated impulse response.

The impulse response is dense exponentially-decaying noise with a few
sparse early reflections, shaped by a one-pole low-pass for damping and
normalised to unit energy. It is generated deterministically from a fixed
seed, so rendering is repeatable and playback/export stay identical.
"""

from __future__ import annotations

import math

import numpy as np

from .base import Effect, EffectParameter
from .dsp import fft_convolve, static_iir
from .registry import register_effect

_SEED = 0x4A0CE


@register_effect
class Reverb(Effect):
    """Algorithmic (convolution) reverb with room size and damping."""

    effect_id = "reverb"
    display_name = "Reverb"
    description = "Simulated room ambience from a decaying noise impulse response."
    presets = {
        "Small room": {"size": 30, "damping": 55, "wet": 20, "dry": 100},
        "Large hall": {"size": 90, "damping": 25, "wet": 35, "dry": 100},
    }
    parameters = (
        EffectParameter("size", "Room size", 60, 10, 100, 1, "%"),
        EffectParameter("damping", "Damping", 40, 0, 100, 1, "%"),
        EffectParameter("wet", "Wet", 30, 0, 100, 1, "%"),
        EffectParameter("dry", "Dry", 100, 0, 100, 1, "%"),
    )

    def __init__(self, parameters: dict | None = None):
        self._ir_cache: dict[tuple, np.ndarray] = {}
        super().__init__(parameters)

    def reset(self) -> None:
        self._ir_cache.clear()

    def on_parameter_changed(self, name: str, value: float) -> None:
        if name in ("size", "damping"):
            self._ir_cache.clear()

    # -- helpers ----------------------------------------------------------
    @property
    def _rt60(self) -> float:
        """Reverberation time in seconds (time to -60 dB)."""
        return 0.4 + 2.6 * self.get_parameter("size") / 100.0

    def tail_seconds(self) -> float:
        # The impulse response decays to -60 dB at ``_rt60``; that is the
        # audible tail this effect can add after its input ends.
        return min(8.0, self._rt60 * 1.1)

    def impulse_response(self, sr: float) -> np.ndarray:
        """The (cached, deterministic) impulse response for ``sr``."""
        damping = self.get_parameter("damping")
        key = (float(sr), self._rt60, damping)
        cached = self._ir_cache.get(key)
        if cached is not None:
            return cached

        rt60 = self._rt60
        size = max(64, int(round(self.tail_seconds() * float(sr))))
        rng = np.random.default_rng(_SEED)
        t = np.arange(size, dtype=np.float64) / float(sr)
        decay = np.exp(-6.9078 * t / rt60)  # amplitude reaches -60 dB at rt60
        ir = rng.standard_normal(size) * decay

        # Sparse early reflections give the room a sense of geometry.
        for tap_ms, gain in ((11.0, 0.5), (17.0, -0.35), (23.0, 0.28), (31.0, -0.2)):
            index = int(float(sr) * tap_ms / 1000.0)
            if 0 <= index < size:
                ir[index] += gain

        # Damping: darken the tail with a one-pole low-pass.
        nyquist = float(sr) * 0.45
        cutoff = min(nyquist, 18000.0 - damping / 100.0 * 16000.0)
        pole = math.exp(-2.0 * math.pi * cutoff / float(sr))
        ir = static_iir(ir, b_coeffs=[1.0 - pole], a_coeffs=[1.0, -pole])

        energy = float(np.sqrt(np.sum(ir * ir)))
        if energy > 0:
            ir = ir / energy
        self._ir_cache[key] = ir
        return ir

    # -- processing -------------------------------------------------------
    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        wet = self.get_parameter("wet") / 100.0
        dry = self.get_parameter("dry") / 100.0
        if x.size == 0 or (wet == 0.0 and dry == 0.0):
            return x
        output = dry * x
        if wet > 0.0:
            output = output + wet * fft_convolve(x, self.impulse_response(rate))
        return output
