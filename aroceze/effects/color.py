"""Colouring effects: saturation, distortion and bitcrusher."""

from __future__ import annotations

import math

import numpy as np

from .base import Effect, EffectParameter
from .dsp import db_to_gain, static_iir
from .registry import register_effect


@register_effect
class Saturation(Effect):
    """Smooth tanh soft-clipper with drive and output level."""

    effect_id = "saturation"
    display_name = "Saturation"
    description = "Warm harmonic saturation from a normalised tanh curve."
    parameters = (
        EffectParameter("drive", "Drive", 25, 0, 100, 1, "%"),
        EffectParameter("output", "Output", 0, -18, 18, 0.5, "dB"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        self._validate_sr(sr)
        output_gain = db_to_gain(self.get_parameter("output"))
        amount = self.get_parameter("drive") / 100.0
        if x.size == 0 or amount == 0.0:
            return x * output_gain
        # ``curve`` normalises tanh so a full-scale input still reaches
        # full scale while the slope at zero stays (near) unity: small
        # signals pass through untouched, large ones are rounded off.
        curve = 0.05 + 3.0 * amount
        return np.tanh(curve * x) / math.tanh(curve) * output_gain


@register_effect
class Distortion(Effect):
    """Hard-clipping overdrive with a tone control."""

    effect_id = "distortion"
    display_name = "Distortion"
    description = "Hard-clip overdrive with post-filter tone shaping."
    parameters = (
        EffectParameter("drive", "Drive", 45, 0, 100, 1, "%"),
        EffectParameter("tone", "Tone", 8000, 500, 16000, 100, "Hz"),
        EffectParameter("output", "Output", 0, -18, 18, 0.5, "dB"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        output_gain = db_to_gain(self.get_parameter("output"))
        amount = self.get_parameter("drive") / 100.0
        if x.size == 0:
            return x
        if amount == 0.0:
            return x * output_gain  # no pre-gain, no clipping, no colouring
        pre_gain = 1.0 + amount * 19.0
        clipped = np.clip(pre_gain * x, -1.0, 1.0)
        cutoff = min(self.get_parameter("tone"), rate * 0.45)
        pole = math.exp(-2.0 * math.pi * cutoff / rate)
        shaped = static_iir(clipped, b_coeffs=[1.0 - pole], a_coeffs=[1.0, -pole])
        return shaped * output_gain


@register_effect
class Bitcrusher(Effect):
    """Bit-depth and sample-rate reduction for digital artefacts."""

    effect_id = "bitcrusher"
    display_name = "Bitcrusher"
    description = "Quantises amplitude and sample rate for lo-fi texture."
    parameters = (
        EffectParameter("bits", "Bit depth", 8, 1, 16, 1, "bit"),
        EffectParameter("downsample", "Downsample", 4, 1, 64, 1, "x"),
        EffectParameter("mix", "Mix", 100, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        if x.size == 0 or mix == 0.0:
            return x
        levels = 2.0 ** (int(round(self.get_parameter("bits"))) - 1)
        crushed = np.round(x * levels) / levels
        stride = int(round(self.get_parameter("downsample")))
        if stride > 1:
            hold = (np.arange(x.size) // stride) * stride
            crushed = crushed[hold]
        if mix >= 1.0:
            return crushed
        return (1.0 - mix) * x + mix * crushed
