"""Compatibility base classes for the effects framework.

The studio UI (``aroceze.studio.effects_panel``) works against a small
object model: ``Parameter``, ``Effect`` (with ``bypass``, ``get``/``set``,
``parameters``, ``display_name``) and ``EffectChain``
(``add``/``remove``/``move``/``copy``). Those names live here, while the DSP
primitives are in :mod:`aroceze.effects.dsp` and the effect implementations
in the sibling modules.

Conventions:

* an effect class declares ``effect_id``, ``display_name``, ``description``
  and ``parameters``, and implements ``_process(self, audio, sr)``;
  :meth:`Effect.process` wraps that with bypass handling, parameter
  clamping and shape/finite checks;
* a chain serializes as ``[{"id": ..., "bypass": ..., "params": {...}}]`` —
  the format the studio project files use. Reading is lenient by default
  (``strict=False``) so unknown ids or malformed params degrade to a no-op
  instead of raising while loading a project.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "EPS",
    "Effect",
    "EffectChain",
    "EffectError",
    "EffectParameter",
    "Parameter",
    "coerce_chain",
    "effect_from_dict",
    "parameter_spec",
    "render_chain",
]

#: Values closer to this than zero are treated as silence for ratio maths.
EPS = 1e-12


class EffectError(ValueError):
    """Raised for invalid effect ids or out-of-range parameter values."""


@dataclass(frozen=True)
class EffectParameter:
    """Declarative description of one effect parameter.

    Field order follows how the effect modules declare their parameters:
    ``(name, label, default, minimum, maximum, step, unit)``. ``step`` drives
    the UI slider granularity, ``decimals`` how many digits the panel shows,
    and ``choices`` turns a parameter into a combo box.
    """

    name: str
    label: str
    default: float
    minimum: float
    maximum: float
    step: float = 1.0
    unit: str = ""
    choices: Sequence[Any] | None = None
    decimals: int | None = None

    def __post_init__(self) -> None:
        if self.maximum < self.minimum:
            raise ValueError(f"{self.name}: maximum below minimum")
        if self.step <= 0:
            raise ValueError(f"{self.name}: step must be positive")
        if not self.minimum <= self.default <= self.maximum:
            raise ValueError(f"{self.name}: default outside [minimum, maximum]")
        if self.decimals is None:
            # Derive display precision from the step so 0.5 shows one digit
            # and 1.0 shows none, matching what the slider can actually hold.
            text = f"{self.step:.10f}".rstrip("0")
            fraction = text.split(".", 1)[1] if "." in text else ""
            object.__setattr__(self, "decimals", min(6, len(fraction)))

    @property
    def slider_steps(self) -> int:
        """Number of discrete slider positions spanning the range."""
        return max(1, int(round((self.maximum - self.minimum) / self.step)))

    def coerce(self, value: Any) -> float:
        """Clamp ``value`` into range, returning a float."""
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise EffectError(f"{self.name}: {value!r} is not a number") from exc
        if not math.isfinite(number):
            raise EffectError(f"{self.name}: value must be finite")
        return min(self.maximum, max(self.minimum, number))


Parameter = EffectParameter


def parameter_spec(name: str, value: Any) -> EffectParameter:
    """Build a permissive parameter spec for an ad-hoc value (tests)."""
    if isinstance(value, bool):
        return EffectParameter(
            name, name, float(value), 0.0, 1.0, 1.0, "", (False, True)
        )
    if isinstance(value, int):
        return EffectParameter(name, name, float(value), float(value), float(value), 1.0)
    number = float(value)
    span = max(1.0, abs(number) * 4.0)
    return EffectParameter(name, name, number, number - span, number + span, span / 50.0)


class Effect(ABC):
    """Base class for every audio effect.

    Subclasses declare ``effect_id``/``display_name``/``parameters`` and
    implement ``_process``; the public ``process`` method handles bypass,
    clamping and output validation.
    """

    effect_id: str = ""
    display_name: str = ""
    description: str = ""
    parameters: tuple[EffectParameter, ...] = ()
    presets: Mapping[str, Mapping[str, Any]] = {}

    def __init__(self, parameters: Mapping | None = None, **params: Any) -> None:
        self.bypass = False
        self._values: dict[str, float] = {
            spec.name: spec.default for spec in self.parameters
        }
        if parameters:
            self.update(parameters)
        if params:
            self.update(params)

    # -- identity ---------------------------------------------------------

    @property
    def id(self) -> str:
        """Stable id written into project files."""
        return self.effect_id

    @property
    def name(self) -> str:
        """Human readable label (``display_name`` when set, else the id)."""
        return self.display_name or self.effect_id

    @property
    def label(self) -> str:
        return self.name

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.parameters)

    @property
    def values(self) -> dict[str, float]:
        """Copy of the current parameter values."""
        return dict(self._values)

    def param(self, name: str) -> EffectParameter:
        """Look up a parameter definition by name."""
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise KeyError(f"{self.effect_id or type(self).__name__} has no parameter {name!r}")

    # -- parameters -------------------------------------------------------

    def get_parameter(self, name: str) -> float:
        """Current value of ``name``."""
        try:
            return self._values[name]
        except KeyError:
            self.param(name)  # raises a KeyError with a helpful message
            raise

    def set_parameter(self, name: str, value: Any) -> float:
        """Set ``name`` to ``value``, clamped to the declared range.

        Fires :meth:`on_parameter_changed` when the stored value moves, so
        caches built from parameters invalidate themselves.
        """
        spec = self.param(name)
        coerced = spec.coerce(value)
        if self._values.get(name) != coerced:
            self._values[name] = coerced
            self.on_parameter_changed(name, coerced)
        return coerced

    #: Aliases used by the studio panel.
    get = get_parameter
    set = set_parameter

    def update(self, values: Mapping[str, Any]) -> None:
        """Set several parameters at once; unknown names are ignored."""
        for name, value in values.items():
            if name in self._values:
                self.set_parameter(name, value)

    def apply_preset(self, name: str) -> None:
        """Apply one named factory preset, raising when it is unavailable."""
        try:
            values = self.presets[name]
        except KeyError as exc:
            raise KeyError(f"{self.effect_id} has no preset {name!r}") from exc
        for parameter, value in values.items():
            self.set_parameter(parameter, value)

    def on_parameter_changed(self, name: str, value: float) -> None:
        """Hook for effects that cache work derived from parameters."""

    def reset(self) -> None:
        """Drop any state carried between renders (cursors, caches)."""

    def copy(self) -> "Effect":
        """Deep copy, including the bypass flag."""
        clone = type(self)()
        clone.bypass = bool(self.bypass)
        clone._values = dict(self._values)
        return clone

    # -- processing ------------------------------------------------------

    @abstractmethod
    def _process(self, audio: np.ndarray, sr: float) -> np.ndarray:
        """Apply the effect to a mono float array (never bypassed)."""

    def _signal(self, audio: Any) -> np.ndarray:
        """Coerce input to a mono float64 array."""
        data = np.asarray(audio, dtype=np.float64)
        if data.ndim != 1:
            raise ValueError(f"{self.name}: expected mono input, got {data.shape}")
        return data

    def _validate_sr(self, sr: Any) -> float:
        """Check the sample rate and return it as a float."""
        try:
            rate = float(sr)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{self.name}: sample rate must be a number") from exc
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{self.name}: sample rate must be positive")
        return rate

    def tail_seconds(self) -> float:
        """How long this effect can keep ringing after its input ends.

        Used to extend the rendered buffer so tails are not cut off; effects
        without a tail (most of them) return zero.
        """
        return 0.0

    def process(self, x: np.ndarray, sr: Any) -> np.ndarray:
        """Apply the effect unless bypassed; validates input and output."""
        data = self._signal(x)
        if self.bypass or data.size == 0:
            return data
        rate = self._validate_sr(sr)
        out = np.asarray(self._process(data, rate), dtype=np.float64)
        if out.shape != data.shape:
            raise ValueError(f"{self.name}: returned {out.shape} for input {data.shape}")
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{self.name}: produced non-finite samples")
        return out

    # -- serialization ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.effect_id,
            "name": self.name,
            "bypass": bool(self.bypass),
            "params": self.values,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Effect":
        """Rebuild an effect from ``{"id", "bypass", "params"}`` data."""
        effect = effect_from_dict(data)
        if effect is None:
            raise EffectError(f"unknown effect id {data.get('id')!r}")
        return effect

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "bypassed" if self.bypass else "active"
        return f"<{type(self).__name__} {self.name} {state} {self.values}>"


class EffectChain:
    """Ordered list of :class:`Effect` entries."""

    def __init__(self, effects: Iterable[Any] | None = None) -> None:
        self.effects: list[Effect] = []
        for item in effects or ():
            self.add(item)

    def __len__(self) -> int:
        return len(self.effects)

    def __iter__(self):
        return iter(self.effects)

    def __getitem__(self, index: int) -> Effect:
        return self.effects[index]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EffectChain):
            return NotImplemented
        if len(self) != len(other):
            return False
        return all(
            mine.effect_id == theirs.effect_id
            and mine.bypass == theirs.bypass
            and mine.values == theirs.values
            for mine, theirs in zip(self.effects, other.effects)
        )

    # -- mutation --------------------------------------------------------

    @property
    def is_empty(self) -> bool:
        return not self.effects

    def add(self, effect: str | Effect, *, bypass: bool | None = None) -> Effect:
        """Append an effect given by id or instance.

        Unknown ids raise ``KeyError`` so a typo surfaces immediately rather
        than silently dropping an effect.
        """
        if isinstance(effect, str):
            instance = effect_from_dict({"id": effect})
            if instance is None:
                raise KeyError(f"unknown effect id {effect!r}")
        elif isinstance(effect, Effect):
            instance = effect
        else:
            raise TypeError(f"cannot add {type(effect).__name__} to an effect chain")
        if bypass is not None:
            instance.bypass = bool(bypass)
        self.effects.append(instance)
        return instance

    def insert(self, index: int, effect: str | Effect, *, bypass: bool | None = None) -> Effect:
        instance = self.add(effect, bypass=bypass)
        self.effects.remove(instance)
        self.effects.insert(index, instance)
        return instance

    def remove(self, effect: Any) -> None:
        """Remove ``effect`` (an instance, an id or a positional index)."""
        if isinstance(effect, int) and not isinstance(effect, bool):
            del self.effects[effect]
            return
        target = effect.effect_id if isinstance(effect, Effect) else effect
        for index, instance in enumerate(self.effects):
            if instance is effect or instance.effect_id == target:
                del self.effects[index]
                return
        raise KeyError(f"effect {target!r} is not in the chain")

    def move(self, source: int, destination: int) -> None:
        """Move the entry at ``source`` to ``destination`` (in place)."""
        if source == destination:
            return
        if not 0 <= source < len(self.effects):
            raise IndexError(f"no effect at index {source}")
        if not 0 <= destination < len(self.effects):
            raise IndexError(f"no effect at index {destination}")
        instance = self.effects.pop(source)
        self.effects.insert(destination, instance)

    def clear(self) -> None:
        self.effects.clear()

    @property
    def active_effects(self) -> list[Effect]:
        """Entries that actually process audio (bypass excluded)."""
        return [effect for effect in self.effects if not effect.bypass]

    def tail_seconds(self) -> float:
        """Worst-case ringing time of the chain (bypassed entries excluded).

        Tails of effects in series add up: a delay feeding a reverb can ring
        for both, so the buffer is extended by their sum.
        """
        return float(
            sum(effect.tail_seconds() for effect in self.effects if not effect.bypass)
        )

    # -- processing ------------------------------------------------------

    def process(self, x: np.ndarray, sr: Any) -> np.ndarray:
        """Run the chain in order, skipping bypassed entries."""
        out = np.asarray(x, dtype=np.float64)
        for effect in self.effects:
            out = effect.process(out, sr)
        return out

    # -- conversion ------------------------------------------------------

    def to_dict(self) -> list[dict[str, Any]]:
        return [effect.to_dict() for effect in self.effects]

    def to_list(self) -> list[dict[str, Any]]:
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: Any, *, strict: bool = False) -> "EffectChain":
        """Build a chain from project data.

        ``strict=True`` raises on unknown ids or malformed entries; the
        default is lenient so old or hand-edited projects still load, with
        unusable entries dropped.
        """
        chain = cls()
        if data is None:
            return chain
        if not isinstance(data, (EffectChain, list, tuple)):
            raise EffectError(f"effect chain must be a list, got {type(data).__name__}")
        for item in data:
            try:
                if isinstance(item, Effect):
                    chain.effects.append(item)
                elif isinstance(item, Mapping):
                    effect = effect_from_dict(item)
                    if effect is None:
                        raise EffectError(f"unknown effect id {item.get('id')!r}")
                    chain.effects.append(effect)
                elif isinstance(item, str):
                    chain.add(item)
                else:
                    raise EffectError(f"unsupported chain entry {type(item).__name__}")
            except (EffectError, KeyError, TypeError, ValueError):
                if strict:
                    raise
        return chain

    def copy(self) -> "EffectChain":
        clone = EffectChain()
        clone.effects = [effect.copy() for effect in self.effects]
        return clone

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        names = ", ".join(
            f"{effect.name}{'(bypass)' if effect.bypass else ''}"
            for effect in self.effects
        )
        return f"<EffectChain [{names}]>"


def coerce_chain(data: Any, *, strict: bool = False) -> EffectChain:
    """Accept a chain, a serialized chain, or ``None``."""
    if isinstance(data, EffectChain):
        return data.copy()
    return EffectChain.from_dict(data, strict=strict)


def effect_from_dict(data: Mapping[str, Any]) -> Effect | None:
    """Instantiate the effect named by ``data["id"]`` (None when unknown).

    Accepts both ``params`` and ``parameters`` spellings and applies the
    stored bypass flag.
    """
    from .registry import get as get_effect_class

    if not isinstance(data, Mapping):
        return None
    effect_id = data.get("id")
    if not isinstance(effect_id, str):
        return None
    cls = get_effect_class(effect_id)
    if cls is None:
        return None
    params = data.get("params")
    if params is None:
        params = data.get("parameters")
    effect = cls(params if isinstance(params, Mapping) else None)
    effect.bypass = bool(data.get("bypass", False))
    return effect


def render_chain(
    chain: EffectChain | Sequence[Any] | None, x: np.ndarray, sr: int
) -> np.ndarray:
    """Convenience helper: run ``x`` through ``chain`` if there is one."""
    if chain is None:
        return np.asarray(x, dtype=np.float64)
    return coerce_chain(chain).process(x, sr)
