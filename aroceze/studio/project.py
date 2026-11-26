"""Versioned project data and persistence for Aroceze Studio.

Tracks are referenced by **position** (``note.track`` is an index into
``project.tracks``), which is what the studio UI edits and what the renderer
groups by. Projects saved before tracks existed — or with string track ids —
are translated to indices on load, so they keep loading unchanged.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..effects import EffectChain, coerce_chain
from ..phonemes import PHONEMES

PROJECT_FORMAT_VERSION = 1
DEFAULT_TRACK_NAME = "Track 1"
PARAMETER_DEFAULTS = {
    "pitch": 0,
    "breathiness": 0,
    "tension": 0,
    "resonance": 0,
    "distortion": 0,
    "expression": 0,
}


def _coerce_effects(value) -> EffectChain:
    """Accept an EffectChain, its serialized list form, or ``None``."""
    return coerce_chain(value)


@dataclass
class StudioTrack:
    """A named mix bus carrying its own effect chain."""

    name: str = DEFAULT_TRACK_NAME
    effects: EffectChain = field(default_factory=EffectChain)

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.effects = _coerce_effects(self.effects)
        self.validate()

    def validate(self) -> None:
        if not self.name:
            raise ValueError("track name cannot be empty")
        if not isinstance(self.effects, EffectChain):
            raise ValueError("track effects must be an EffectChain")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "effects": self.effects.to_dict(),
        }

    @classmethod
    def from_dict(cls, data) -> "StudioTrack":
        if not isinstance(data, dict):
            raise ValueError("each project track must be an object")
        # A legacy "id" is accepted and ignored: notes now reference tracks
        # by position, so ids carry no information anymore.
        return cls(
            name=data.get("name", DEFAULT_TRACK_NAME),
            effects=_coerce_effects(data.get("effects")),
        )


def _resolve_track_index(value, track_count: int | None = None) -> int:
    """Translate a stored track reference into a valid index.

    Accepts the current integer form as well as the legacy string ids and
    numeric strings; anything unusable falls back to the first track. When
    ``track_count`` is given the result is clamped into range, otherwise only
    the lower bound is applied (used when a note is read on its own).
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        index = value
    elif isinstance(value, float) and value.is_integer():
        index = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if text.startswith("track-") and text[6:].isdigit():
            index = int(text[6:]) - 1  # legacy "track-1" -> first track
        elif text.isdigit():
            index = int(text)
        else:
            return 0
    else:
        return 0
    index = max(index, 0)
    if track_count is None:
        return index
    if track_count <= 0:
        return 0
    return min(index, track_count - 1)


@dataclass
class StudioNote:
    start_beats: float = 0.0
    duration_beats: float = 1.0
    midi: int = 69
    lyric: str = "a"
    phoneme: str = "a"
    velocity: float = 1.0
    track: int = 0
    effects: EffectChain = field(default_factory=EffectChain)

    def __post_init__(self) -> None:
        try:
            self.start_beats = float(self.start_beats)
            self.duration_beats = float(self.duration_beats)
            self.velocity = float(self.velocity)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("note timing and velocity must be numeric") from exc
        self.phoneme = str(self.phoneme).strip().lower()
        self.lyric = str(self.lyric)
        if isinstance(self.track, bool) or not isinstance(self.track, int):
            raise ValueError("note track must be a track index")
        self.effects = _coerce_effects(self.effects)
        self.validate()

    def validate(self) -> None:
        if not math.isfinite(self.start_beats) or self.start_beats < 0:
            raise ValueError("note start must be a finite non-negative beat")
        if not math.isfinite(self.duration_beats) or self.duration_beats <= 0:
            raise ValueError("note duration must be a finite positive beat count")
        if isinstance(self.midi, bool) or not isinstance(self.midi, int) or not 0 <= self.midi <= 127:
            raise ValueError("note MIDI pitch must be an integer from 0 to 127")
        if self.phoneme not in PHONEMES:
            raise ValueError(f"unknown phoneme {self.phoneme!r}")
        if not math.isfinite(self.velocity) or not 0 < self.velocity <= 2:
            raise ValueError("note velocity must be in (0, 2]")
        if isinstance(self.track, bool) or not isinstance(self.track, int) or self.track < 0:
            raise ValueError("note track must be a non-negative track index")
        if not isinstance(self.effects, EffectChain):
            raise ValueError("note effects must be an EffectChain")

    def to_dict(self) -> dict:
        return {
            "start_beats": self.start_beats,
            "duration_beats": self.duration_beats,
            "midi": self.midi,
            "lyric": self.lyric,
            "phoneme": self.phoneme,
            "velocity": self.velocity,
            "track": self.track,
            "effects": self.effects.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StudioNote":
        if not isinstance(data, dict):
            raise ValueError("each project note must be an object")
        try:
            return cls(
                start_beats=data["start_beats"],
                duration_beats=data["duration_beats"],
                midi=data["midi"],
                lyric=data.get("lyric", ""),
                phoneme=data["phoneme"],
                velocity=data.get("velocity", 1.0),
                track=_resolve_track_index(data.get("track", 0)),
                effects=_coerce_effects(data.get("effects")),
            )
        except KeyError as exc:
            raise ValueError(f"project note is missing {exc.args[0]!r}") from exc


@dataclass
class StudioProject:
    title: str = "Untitled Project"
    tempo: float = 120.0
    notes: list[StudioNote] = field(default_factory=lambda: [StudioNote()])
    parameters: dict[str, int] = field(default_factory=lambda: dict(PARAMETER_DEFAULTS))
    tracks: list[StudioTrack] = field(default_factory=lambda: [StudioTrack()])
    master_effects: EffectChain = field(default_factory=EffectChain)

    def __post_init__(self) -> None:
        self.title = str(self.title)
        try:
            self.tempo = float(self.tempo)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("tempo must be numeric") from exc
        self.notes = list(self.notes)
        self.parameters = {**PARAMETER_DEFAULTS, **self.parameters}
        self.tracks = [
            StudioTrack.from_dict(track) if isinstance(track, dict) else track
            for track in (self.tracks or [])
        ]
        self.master_effects = _coerce_effects(self.master_effects)
        self.validate()

    def validate(self) -> None:
        if not self.title.strip():
            raise ValueError("project title cannot be empty")
        if not math.isfinite(self.tempo) or not 20 <= self.tempo <= 300:
            raise ValueError("tempo must be between 20 and 300 BPM")
        if not isinstance(self.notes, list):
            raise ValueError("project notes must be a list")
        for note in self.notes:
            if not isinstance(note, StudioNote):
                raise ValueError("project notes must be StudioNote objects")
            note.validate()
        if not isinstance(self.tracks, list) or not self.tracks:
            raise ValueError("a project needs at least one track")
        for track in self.tracks:
            if not isinstance(track, StudioTrack):
                raise ValueError("project tracks must be StudioTrack objects")
            track.validate()
        for note in self.notes:
            if not 0 <= note.track < len(self.tracks):
                raise ValueError(
                    f"note references track {note.track}, "
                    f"but the project has {len(self.tracks)}"
                )
        if not isinstance(self.master_effects, EffectChain):
            raise ValueError("master effects must be an EffectChain")
        unknown = set(self.parameters) - set(PARAMETER_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown project parameter(s): {', '.join(sorted(unknown))}")
        for name, value in self.parameters.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"parameter {name!r} must be an integer")
            lower, upper = (-12, 12) if name == "pitch" else (0, 100)
            if not lower <= value <= upper:
                raise ValueError(f"parameter {name!r} must be between {lower} and {upper}")

    def track(self, index: int) -> StudioTrack | None:
        """Look a track up by index (``None`` when out of range)."""
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        if 0 <= index < len(self.tracks):
            return self.tracks[index]
        return None

    def to_dict(self) -> dict:
        self.validate()
        return {
            "format_version": PROJECT_FORMAT_VERSION,
            "title": self.title,
            "tempo": self.tempo,
            "notes": [note.to_dict() for note in self.notes],
            "parameters": dict(self.parameters),
            "tracks": [track.to_dict() for track in self.tracks],
            "master_effects": self.master_effects.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StudioProject":
        if not isinstance(data, dict):
            raise ValueError("project file must contain a JSON object")
        version = data.get("format_version")
        if version != PROJECT_FORMAT_VERSION:
            raise ValueError(f"unsupported project format version: {version!r}")
        notes = data.get("notes")
        parameters = data.get("parameters", {})
        if not isinstance(notes, list) or not isinstance(parameters, dict):
            raise ValueError("project notes and parameters have invalid formats")
        tracks = data.get("tracks")
        if tracks is None:
            # Projects saved before tracks existed: one default bus.
            tracks = [StudioTrack().to_dict()]
        if not isinstance(tracks, list) or not tracks:
            raise ValueError("project tracks must be a non-empty list")
        track_count = len(tracks)
        rebuilt_notes = []
        for note in notes:
            if not isinstance(note, dict):
                raise ValueError("each project note must be an object")
            entry = dict(note)
            entry["track"] = _resolve_track_index(entry.get("track", 0), track_count)
            rebuilt_notes.append(StudioNote.from_dict(entry))
        return cls(
            title=data.get("title", "Untitled Project"),
            tempo=data.get("tempo", 120.0),
            notes=rebuilt_notes,
            parameters=parameters,
            tracks=[StudioTrack.from_dict(track) for track in tracks],
            master_effects=_coerce_effects(data.get("master_effects")),
        )

    @classmethod
    def load(cls, path: str | Path) -> "StudioProject":
        with Path(path).open("r", encoding="utf-8") as file:
            return cls.from_dict(json.load(file))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=target.parent, suffix=".tmp", delete=False
            ) as file:
                temporary_path = file.name
                file.write(payload)
            os.replace(temporary_path, target)
        except OSError:
            if temporary_path is not None:
                Path(temporary_path).unlink(missing_ok=True)
            raise
