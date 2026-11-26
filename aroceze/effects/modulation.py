"""Modulation effects: chorus, flanger, phaser, tremolo and vibrato.

All of these are built from two vectorised primitives: fractional-delay
reads driven by an LFO (:func:`frac_delay`) and blockwise first-order
IIRs with LFO-modulated coefficients (:func:`varying_first_order`).
"""

from __future__ import annotations

import math

import numpy as np

from .base import Effect, EffectParameter
from .dsp import frac_delay, lfo, varying_first_order
from .registry import register_effect


def _read_positions(size: int, delay_samples: np.ndarray) -> np.ndarray:
    """Sample positions reading ``delay_samples[n]`` behind sample ``n``."""
    return np.arange(size, dtype=np.float64) - delay_samples


@register_effect
class Chorus(Effect):
    """Several slightly detuned delayed copies blended with the dry signal."""

    effect_id = "chorus"
    display_name = "Chorus"
    description = "Multi-voice pitch shimmer from LFO-modulated delays."
    presets = {
        "Subtle": {"rate": 0.6, "depth": 30, "voices": 3, "mix": 20},
        "Wide": {"rate": 0.3, "depth": 75, "voices": 5, "mix": 55},
    }
    parameters = (
        EffectParameter("rate", "Rate", 0.8, 0.1, 8.0, 0.1, "Hz"),
        EffectParameter("depth", "Depth", 50, 0, 100, 1, "%"),
        EffectParameter("voices", "Voices", 3, 1, 5, 1, ""),
        EffectParameter("mix", "Mix", 50, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        if x.size == 0 or mix == 0.0:
            return x
        n = x.size
        voices = int(round(self.get_parameter("voices")))
        base = 0.010 * rate
        sweep = self.get_parameter("depth") / 100.0 * 0.008 * rate
        wet = np.zeros(n, dtype=np.float64)
        for voice in range(voices):
            phase = 2.0 * math.pi * voice / max(voices, 1)
            delay = base + sweep * lfo(n, rate, self.get_parameter("rate"), phase)
            wet += frac_delay(x, _read_positions(n, delay))
        wet /= max(voices, 1)
        return (1.0 - mix) * x + mix * wet


@register_effect
class Flanger(Effect):
    """Short modulated delay with feedback for sweeping comb notches."""

    effect_id = "flanger"
    display_name = "Flanger"
    description = "Jet-sweep comb filtering from a short feedback delay."
    parameters = (
        EffectParameter("rate", "Rate", 0.4, 0.05, 10.0, 0.05, "Hz"),
        EffectParameter("depth", "Depth", 60, 0, 100, 1, "%"),
        EffectParameter("feedback", "Feedback", 40, 0, 90, 1, "%"),
        EffectParameter("mix", "Mix", 50, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        if x.size == 0 or mix == 0.0:
            return x
        n = x.size
        base = 0.0005 * rate
        sweep = self.get_parameter("depth") / 100.0 * 0.005 * rate
        delay = base + sweep * (0.5 + 0.5 * lfo(n, rate, self.get_parameter("rate")))
        positions = _read_positions(n, delay)
        dry_read = frac_delay(x, positions)
        wet = dry_read
        feedback = self.get_parameter("feedback") / 100.0
        if feedback > 0.0:
            # The feedback loop y = read + fb * read(y) is solved as a
            # truncated Neumann series; each pass is one vectorised read.
            passes = min(64, max(1, int(math.ceil(math.log(1e-5) / math.log(feedback)))))
            for _ in range(passes):
                wet = dry_read + feedback * frac_delay(wet, positions)
        return (1.0 - mix) * x + mix * wet


@register_effect
class Phaser(Effect):
    """A cascade of LFO-modulated first-order all-pass filters."""

    effect_id = "phaser"
    display_name = "Phaser"
    description = "Moving notches from a stack of swept all-pass stages."
    parameters = (
        EffectParameter("rate", "Rate", 0.3, 0.05, 10.0, 0.05, "Hz"),
        EffectParameter("depth", "Depth", 70, 0, 100, 1, "%"),
        EffectParameter("stages", "Stages", 6, 2, 16, 1, ""),
        EffectParameter("mix", "Mix", 50, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        if x.size == 0 or mix == 0.0:
            return x
        n = x.size
        stages = int(round(self.get_parameter("stages")))
        depth = self.get_parameter("depth") / 100.0 * 0.95
        base_rate = self.get_parameter("rate")
        signal = x
        for stage in range(stages):
            phase = 2.0 * math.pi * stage / max(stages, 1)
            sweep = depth * lfo(n, rate, base_rate, phase)
            # First-order all-pass: y = a x + x' - a y'  <=>  H = (a + z^-1)/(1 + a z^-1)
            signal = varying_first_order(signal, a_coeff=sweep, b_coeff=1.0,
                                         c_coeff=-sweep)
        return (1.0 - mix) * x + mix * signal


@register_effect
class Tremolo(Effect):
    """Periodic amplitude modulation."""

    effect_id = "tremolo"
    display_name = "Tremolo"
    description = "Rhythmic volume pulsing from a sine LFO."
    parameters = (
        EffectParameter("rate", "Rate", 5.0, 0.1, 30.0, 0.1, "Hz"),
        EffectParameter("depth", "Depth", 60, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        depth = self.get_parameter("depth") / 100.0
        if x.size == 0 or depth == 0.0:
            return x
        gain = (1.0 - depth) + depth * (0.5 + 0.5 * lfo(
            x.size, rate, self.get_parameter("rate")))
        return x * gain


@register_effect
class Vibrato(Effect):
    """Periodic pitch wobble from a modulated delay line."""

    effect_id = "vibrato"
    display_name = "Vibrato"
    description = "Pitch wobble from an LFO-driven fractional delay."
    parameters = (
        EffectParameter("rate", "Rate", 5.5, 0.1, 12.0, 0.1, "Hz"),
        EffectParameter("depth", "Depth", 15, 0, 100, 1, "%"),
        EffectParameter("mix", "Mix", 100, 0, 100, 1, "%"),
    )

    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        x = self._signal(audio)
        rate = self._validate_sr(sr)
        mix = self.get_parameter("mix") / 100.0
        depth = self.get_parameter("depth") / 100.0
        if x.size == 0:
            return x
        if depth == 0.0:
            return x  # zero delay reads the input back exactly
        n = x.size
        maximum = depth * 0.020 * rate  # up to 20 ms of delay at full depth
        delay = maximum * (0.5 + 0.5 * lfo(n, rate, self.get_parameter("rate")))
        wet = frac_delay(x, _read_positions(n, delay))
        if mix >= 1.0:
            return wet
        return (1.0 - mix) * x + mix * wet
