"""Delay effect: feedback echo line with a tone control on the repeats."""

from __future__ import annotations

import math

import numpy as np

from .base import Effect, EffectParameter
from .dsp import comb_feedback, static_iir
from .registry import register_effect


@register_effect
class Delay(Effect):
    """Classic echo: repeats of the input at a fixed interval."""

    effect_id = "delay"
    display_name = "Delay"
    description = "Feedback echo with a tone-shaped repeat trail."
    presets = {
        "Slapback": {"time": 100, "feedback": 15, "tone": 80, "mix": 25},
        "Long echo": {"time": 500, "feedback": 45, "tone": 65, "mix": 35},
    }
    parameters = (
        EffectParameter("time", "Time", 300, 20, 2000, 1, "ms"),
        EffectParameter("feedback", "Feedback", 35, 0, 90, 1, "%"),
        EffectParameter("tone", "Tone", 70, 0, 100, 1, "%"),
        EffectParameter("mix", "Mix", 35, 0, 100, 1, "%"),
    )

    def tail_seconds(self) -> float:
        seconds = self.get_parameter("time") / 1000.0
        feedback = self.get_parameter("feedback") / 100.0
        if feedback <= 0.0:
            return seconds
        # Repeats decay by ``feedback`` each round trip; stop once they
        # fall below -60 dB in amplitude.
        rounds = math.log(1e-3) / math.log(feedback)
        return min(10.0, seconds * max(1.0, rounds))

    def _echo(self, x: np.ndarray, sr: float) -> np.ndarray:
        delay_samples = max(1, int(round(self.get_parameter("time") / 1000.0 * sr)))
        feedback = self.get_parameter("feedback") / 100.0
        echoes = comb_feedback(x, delay_samples, feedback) - x
        tone = self.get_parameter("tone") / 100.0
        if tone < 1.0:
            nyquist = sr * 0.45
            cutoff = min(nyquist, 400.0 + tone * max(nyquist - 400.0, 1.0))
            pole = math.exp(-2.0 * math.pi * cutoff / sr)
            echoes = static_iir(echoes, b_coeffs=[1.0 - pole], a_coeffs=[1.0, -pole])
        return echoes

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        if x.size == 0 or mix == 0.0:
            return x
        return x + mix * self._echo(x, rate)
