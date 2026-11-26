"""Dynamics effects: compressor, limiter and noise gate.

All three follow the same shape: build a smoothed envelope of the signal
level, derive a target gain from it, then smooth that gain with a fast
and a slow one-pole so attack and release behave like hardware. The
smoothing is applied to the *deviation from unity*, which keeps the
identity case (nothing to do) sample-exact instead of fading in.
"""

from __future__ import annotations

import numpy as np

from .base import Effect, EffectParameter
from .dsp import EPS, db_to_gain, sliding_minimum, smooth_pair
from .registry import register_effect


@register_effect
class Compressor(Effect):
    """Threshold/ratio dynamics processor with attack and release."""

    effect_id = "compressor"
    display_name = "Compressor"
    description = "Reduces loud passages above a threshold by a set ratio."
    presets = {
        "Gentle vocal": {
            "threshold": -24, "ratio": 3, "attack": 8, "release": 120, "makeup": 2,
        },
        "Firm control": {
            "threshold": -18, "ratio": 6, "attack": 3, "release": 100, "makeup": 3,
        },
    }
    parameters = (
        EffectParameter("threshold", "Threshold", -18, -60, 0, 0.5, "dB"),
        EffectParameter("ratio", "Ratio", 4, 1, 20, 0.1, ":1"),
        EffectParameter("attack", "Attack", 10, 0.1, 100, 0.1, "ms"),
        EffectParameter("release", "Release", 150, 5, 2000, 5, "ms"),
        EffectParameter("makeup", "Makeup gain", 0, -12, 24, 0.5, "dB"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        ratio = self.get_parameter("ratio")
        makeup = self.get_parameter("makeup")
        if x.size == 0:
            return x
        if ratio <= 1.0 and makeup == 0.0:
            return x

        attack = self.get_parameter("attack") / 1000.0
        release = self.get_parameter("release") / 1000.0
        envelope = smooth_pair(np.abs(x), attack, release, rate, np.maximum)
        level_db = 20.0 * np.log10(np.maximum(envelope, EPS))
        over_db = np.maximum(level_db - self.get_parameter("threshold"), 0.0)
        reduction_db = over_db * (1.0 - 1.0 / max(ratio, 1.0))
        reduction = 1.0 - np.power(10.0, -reduction_db / 20.0)
        smoothed = smooth_pair(reduction, attack, release, rate, np.maximum)
        gain = 1.0 - smoothed
        return x * gain * db_to_gain(makeup)


@register_effect
class Limiter(Effect):
    """Look-ahead brickwall limiter."""

    effect_id = "limiter"
    display_name = "Limiter"
    description = "Prevents the signal from exceeding a ceiling."
    parameters = (
        EffectParameter("ceiling", "Ceiling", -0.5, -12, 0, 0.1, "dB"),
        EffectParameter("release", "Release", 100, 10, 1000, 10, "ms"),
        EffectParameter("lookahead", "Look-ahead", 5, 0, 20, 0.5, "ms"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        if x.size == 0:
            return x
        ceiling_gain = db_to_gain(self.get_parameter("ceiling"))
        gain_target = np.minimum(1.0, ceiling_gain / (np.abs(x) + EPS))
        look = int(round(self.get_parameter("lookahead") / 1000.0 * rate))
        if look > 1:
            gain_target = sliding_minimum(gain_target, look)
        reduction = 1.0 - gain_target
        smoothed = smooth_pair(reduction, 0.001, self.get_parameter("release") / 1000.0,
                               rate, np.maximum)
        # Never smooth *up* past the instantaneous target: the ceiling
        # guarantee holds exactly while smoothing only adds pre-attenuation.
        gain = np.minimum(1.0 - smoothed, gain_target)
        return x * gain


@register_effect
class NoiseGate(Effect):
    """Mutes signal below a threshold with attack and release."""

    effect_id = "noise_gate"
    display_name = "Noise Gate"
    description = "Attenuates everything quieter than a threshold."
    parameters = (
        EffectParameter("threshold", "Threshold", -40, -80, 0, 0.5, "dB"),
        EffectParameter("range", "Range", 100, 0, 100, 1, "%"),
        EffectParameter("attack", "Attack", 2, 0.1, 50, 0.1, "ms"),
        EffectParameter("release", "Release", 150, 5, 2000, 5, "ms"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        if x.size == 0:
            return x
        attack = self.get_parameter("attack") / 1000.0
        release = self.get_parameter("release") / 1000.0
        envelope = smooth_pair(np.abs(x), attack, release, rate, np.maximum)
        floor = 1.0 - self.get_parameter("range") / 100.0
        closed = np.where(envelope >= db_to_gain(self.get_parameter("threshold")),
                          0.0, 1.0 - floor)
        # Smoothing the *closedness* with the fast/slow pair gives fast
        # opening (attack) and slow closing (release), and keeps an
        # always-open gate exactly transparent.
        closed_smoothed = smooth_pair(closed, attack, release, rate, np.minimum)
        return x * (1.0 - closed_smoothed)
