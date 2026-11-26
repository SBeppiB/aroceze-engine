"""Effect registry: maps stable ids to effect classes.

Ids are what get written into project files, so they must never change once
released. Display names live on the class (``name``) and are free to change.
"""

from __future__ import annotations

from typing import Any, Mapping

from .base import EPS, Effect, EffectChain, Parameter, effect_from_dict

__all__ = [
    "EPS",
    "Parameter",
    "available_effects",
    "chain_from_project",
    "create",
    "create_effect",
    "db_to_lin",
    "effect_catalog",
    "effect_from_dict",
    "effect_ids",
    "get",
    "lin_to_db",
    "list_effects",
    "register",
    "register_effect",
    "registry",
    "unregister",
]

_REGISTRY: dict[str, type[Effect]] = {}


def register(cls: type[Effect]) -> type[Effect]:
    """Class decorator registering an effect under its ``effect_id``."""
    effect_id = getattr(cls, "effect_id", "") or ""
    if not isinstance(effect_id, str) or not effect_id:
        raise ValueError(f"{cls.__name__} must define a non-empty effect_id")
    existing = _REGISTRY.get(effect_id)
    if existing is not None and existing is not cls:
        raise ValueError(f"effect id {effect_id!r} already registered")
    _REGISTRY[effect_id] = cls
    return cls


def unregister(effect_id: str) -> None:
    """Remove an effect id (used by tests to keep the registry clean)."""
    _REGISTRY.pop(effect_id, None)


def get(effect_id: str) -> type[Effect] | None:
    """Look up an effect class; ``None`` when unknown."""
    return _REGISTRY.get(effect_id)


#: Alias used by the effect modules when decorating their classes.
register_effect = register


def registry() -> Mapping[str, type[Effect]]:
    """Read-only snapshot of the registry."""
    return dict(_REGISTRY)


def list_effects() -> list[str]:
    """Sorted list of registered effect ids."""
    return sorted(_REGISTRY)


def available_effects() -> tuple[tuple[str, str], ...]:
    """``(id, display name)`` pairs in registration order.

    The studio panel builds its picker from this; order follows import order
    so grouping (time / tone / dynamics / colour) stays stable.
    """
    return tuple(
        (cls.effect_id, cls.display_name or cls.effect_id)
        for cls in _REGISTRY.values()
    )


def effect_ids() -> list[str]:
    """Registered effect ids in registration order."""
    return list(_REGISTRY)


def effect_catalog() -> dict[str, dict[str, Any]]:
    """Full metadata per effect: name, description and parameter specs.

    Handy for UIs that need ranges and units without instantiating anything.
    """
    catalog: dict[str, dict[str, Any]] = {}
    for effect_id, cls in _REGISTRY.items():
        params = list(cls.parameters or ())
        catalog[effect_id] = {
            "id": effect_id,
            "name": cls.display_name or effect_id,
            "description": getattr(cls, "description", ""),
            "parameters": [
                {
                    "name": p.name,
                    "label": p.label,
                    "min": p.minimum,
                    "max": p.maximum,
                    "default": p.default,
                    "step": p.step,
                    "unit": p.unit,
                    "choices": list(p.choices) if p.choices is not None else None,
                    "decimals": p.decimals,
                }
                for p in params
            ],
        }
    return catalog


def create(
    effect_id: str, parameters: Mapping[str, Any] | None = None, **params: Any
) -> Effect:
    """Instantiate an effect by id, or raise ``KeyError``.

    Parameters are passed as a mapping (not keywords) because every effect
    accepts a positional parameter dict.
    """
    cls = get(effect_id)
    if cls is None:
        raise KeyError(f"unknown effect id {effect_id!r}")
    merged: dict[str, Any] = dict(parameters or {})
    merged.update(params)
    return cls(merged)


#: Alias used by the studio panel.
create_effect = create


def chain_from_project(data: Any, *, strict: bool = False) -> EffectChain:
    """Alias of :meth:`EffectChain.from_dict` for loading project data."""
    return EffectChain.from_dict(data, strict=strict)


def db_to_lin(db: float) -> float:
    """Decibels to linear gain (``0 dB -> 1.0``)."""
    return float(10.0 ** (float(db) / 20.0))


def lin_to_db(linear: float) -> float:
    """Linear gain to decibels, floor-protected against log(0)."""
    import math

    return 20.0 * math.log10(max(float(linear), EPS))
