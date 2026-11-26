"""Parametric equaliser: three peaking bands (RBJ biquad topology)."""

from __future__ import annotations

import math

import numpy as np

from .base import Effect, EffectParameter
from .dsp import db_to_gain, static_iir
from .registry import register_effect


def peaking_coefficients(sr: float, hz: float, gain_db: float, q: float) -> tuple[list, list]:
    """RBJ audio-EQ-cookbook peaking filter coefficients for ``B(z)/A(z)``."""
    a_gain = db_to_gain(gain_db / 2.0)  # A = 10^(gain/40): amplitude ratio
    omega = 2.0 * math.pi * min(max(hz, 1.0), sr * 0.49) / sr
    sine = math.sin(omega)
    cosine = math.cos(omega)
    alpha = sine / (2.0 * max(q, 0.05))
    b0 = 1.0 + alpha * a_gain
    b1 = -2.0 * cosine
    b2 = 1.0 - alpha * a_gain
    a0 = 1.0 + alpha / a_gain
    a1 = -2.0 * cosine
    a2 = 1.0 - alpha / a_gain
    return [b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0]


@register_effect
class ParametricEQ(Effect):
    """Three fully adjustable peaking bands."""

    effect_id = "parametric_eq"
    display_name = "Parametric EQ"
    description = "Three peaking bands with frequency, gain and Q per band."
    presets = {
        "Vocal presence": {
            "mid_freq": 3200, "mid_gain": 2, "high_freq": 8000, "high_gain": 1.5,
        },
        "Warmth": {"low_freq": 160, "low_gain": 2, "mid_gain": -1},
    }
    parameters = (
        EffectParameter("low_freq", "Low frequency", 120, 20, 1000, 1, "Hz"),
        EffectParameter("low_gain", "Low gain", 0, -18, 18, 0.5, "dB"),
        EffectParameter("low_q", "Low Q", 0.7, 0.3, 8.0, 0.1, ""),
        EffectParameter("mid_freq", "Mid frequency", 1000, 100, 8000, 1, "Hz"),
        EffectParameter("mid_gain", "Mid gain", 0, -18, 18, 0.5, "dB"),
        EffectParameter("mid_q", "Mid Q", 1.0, 0.3, 8.0, 0.1, ""),
        EffectParameter("high_freq", "High frequency", 6000, 500, 18000, 1, "Hz"),
        EffectParameter("high_gain", "High gain", 0, -18, 18, 0.5, "dB"),
        EffectParameter("high_q", "High Q", 0.7, 0.3, 8.0, 0.1, ""),
    )

    _BANDS = (("low", "low_freq", "low_gain", "low_q"),
              ("mid", "mid_freq", "mid_gain", "mid_q"),
              ("high", "high_freq", "high_gain", "high_q"))

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        if x.size == 0:
            return x
        output = x
        for _, freq_name, gain_name, q_name in self._BANDS:
            gain = self.get_parameter(gain_name)
            if gain == 0.0:
                continue  # a flat band is exactly transparent
            b_coeffs, a_coeffs = peaking_coefficients(
                rate,
                self.get_parameter(freq_name),
                gain,
                self.get_parameter(q_name),
            )
            output = static_iir(output, b_coeffs=b_coeffs, a_coeffs=a_coeffs)
        return output
