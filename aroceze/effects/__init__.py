"""Audio effects framework for Aroceze Studio.

Public surface:

* :class:`Effect`, :class:`EffectChain`, :class:`Parameter` — the object
  model the studio UI and project serializer work against;
* :func:`register`, :func:`get`, :func:`available_effects` — the registry of
  built-in effects;
* the DSP helpers in :mod:`aroceze.effects.dsp` for writing new effects.

Effect modules are imported on package import so the registry is complete as
soon as ``aroceze.effects`` is imported.
"""

from __future__ import annotations

from .base import (
    EPS,
    Effect,
    EffectChain,
    EffectError,
    EffectParameter,
    Parameter,
    coerce_chain,
    effect_from_dict,
    parameter_spec,
    render_chain,
)
from .registry import (
    available_effects,
    chain_from_project,
    create,
    create_effect,
    db_to_lin,
    effect_catalog,
    effect_ids,
    get,
    lin_to_db,
    list_effects,
    register,
    register_effect,
    registry,
    unregister,
)

# Importing the modules registers the built-in effects.
from . import color, delay, dynamics, eq, modulation, reverb  # noqa: E402,F401

__all__ = [
    "EPS",
    "Effect",
    "EffectChain",
    "EffectError",
    "EffectParameter",
    "Parameter",
    "available_effects",
    "chain_from_project",
    "coerce_chain",
    "create",
    "create_effect",
    "db_to_lin",
    "effect_catalog",
    "effect_from_dict",
    "effect_ids",
    "get",
    "lin_to_db",
    "list_effects",
    "parameter_spec",
    "register",
    "register_effect",
    "registry",
    "render_chain",
    "unregister",
]
