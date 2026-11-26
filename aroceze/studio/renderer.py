"""Bridge Studio project notes to the existing procedural phrase renderer.

Rendering follows one fixed processing pipeline, shared by playback and
WAV export:

1. generate each note's audio with the singing engine,
2. apply that note's individual effect chain,
3. mix the processed notes into their tracks,
4. apply each track's effect chain,
5. mix the tracks into the master bus,
6. apply the master effect chain,
7. soft-clip the master and hand the buffer to playback/export.

Notes are grouped into contiguous phrases per track (the voice engine
renders legato phrases as one continuous signal). A group is only split
into per-note renders when at least one note actually carries effects,
so projects without effects render exactly as they always have.
"""

from __future__ import annotations

import math

import numpy as np

from ..expression import Expression
from ..singing import Segment, render_phrase
from ..voice import SAMPLE_RATE
from .project import StudioNote, StudioProject


def _project_expression(project: StudioProject) -> Expression:
    """Map the Studio parameter sliders onto an engine expression.

    The sliders are amounts: 0 means "off", so an untouched project must
    render the plain procedural voice. The engine's intensity arc
    (``Expression.from_intensity``) instead starts at its airy extreme
    (breath 0.85 at intensity 0), which rendered a broadband noise bed as
    loud as the signal itself. The arc is therefore scaled from neutral by
    the slider amount; ``Expression.from_intensity`` itself is unchanged.
    """
    parameters = project.parameters
    amount = parameters["expression"] / 100
    arc = Expression.from_intensity(amount)
    return Expression(
        breath=min(1.0, amount * arc.breath + parameters["breathiness"] / 100),
        tension=min(1.0, amount * arc.tension + parameters["tension"] / 100),
        grit=min(1.0, amount * arc.grit + parameters["distortion"] / 100),
        resonance=min(1.0, amount * arc.resonance + parameters["resonance"] / 100),
        pressure=amount * arc.pressure,
    )


def _group_contiguous(notes: list[StudioNote]) -> list[list[StudioNote]]:
    """Split a start-sorted note list into contiguous legato phrases."""
    groups: list[list[StudioNote]] = []
    for note in notes:
        if groups and math.isclose(
            groups[-1][-1].start_beats + groups[-1][-1].duration_beats,
            note.start_beats,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def _chain_tail_seconds(project: StudioProject) -> float:
    """Longest serial effect tail along any note's path to the master bus."""
    master_tail = project.master_effects.tail_seconds()
    track_tails = [track.effects.tail_seconds() for track in project.tracks]
    return max(
        (
            note.effects.tail_seconds()
            + track_tails[note.track]
            + master_tail
            for note in project.notes
        ),
        default=master_tail,
    )


def _tail_samples(seconds: float, sr: int) -> int:
    """Round a tail up to samples without adding one for float noise."""
    samples = math.nextafter(seconds * sr, -math.inf)
    return max(0, int(math.ceil(samples)))


def _mix_into(destination: np.ndarray, source: np.ndarray, start: int) -> None:
    """Add ``source`` into ``destination`` at ``start``, clipping the tail."""
    if start >= destination.size or start + len(source) <= 0:
        return
    begin = max(start, 0)
    end = min(start + len(source), destination.size)
    offset = begin - start
    destination[begin:end] += np.asarray(
        source[offset:offset + (end - begin)], dtype=np.float32
    )


def _render_note(
    note: StudioNote,
    project: StudioProject,
    expression: Expression,
    seconds_per_beat: float,
    sr: int,
) -> np.ndarray:
    """Render one note alone and pass it through its effect chain."""
    events = [
        Segment(
            phoneme=note.phoneme,
            midi=note.midi,
            duration=note.duration_beats * seconds_per_beat,
            velocity=note.velocity,
            pitch_offset=project.parameters["pitch"],
        )
    ]
    audio = render_phrase(events, sr=sr, expression=expression)
    if not len(note.effects):
        return audio
    # Pad with silence first so the note's effect tail (reverb, delay, ...)
    # survives and can spill into the gap that follows the note.
    tail = _tail_samples(note.effects.tail_seconds(), sr)
    padded = np.zeros(len(audio) + tail, dtype=np.float64)
    padded[: len(audio)] = audio
    return np.asarray(note.effects.process(padded, sr), dtype=np.float64)


def render_project(project: StudioProject, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Render a Studio project through the full note/track/master pipeline."""
    project.validate()
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    if not project.notes:
        raise ValueError("add at least one note before rendering")

    notes = sorted(project.notes, key=lambda note: note.start_beats)
    seconds_per_beat = 60.0 / project.tempo
    total_samples = int(round(
        max(note.start_beats + note.duration_beats for note in notes)
        * seconds_per_beat * sr
    ))
    # Effect tails may ring past the end of the timeline.
    tail = _chain_tail_seconds(project)
    if tail > 0:
        total_samples += _tail_samples(tail, sr)
    output = np.zeros(total_samples, dtype=np.float32)
    expression = _project_expression(project)

    for index, track in enumerate(project.tracks):
        track_audio = np.zeros(total_samples, dtype=np.float32)
        track_notes = [note for note in notes if note.track == index]

        for group in _group_contiguous(track_notes):
            if any(note.effects.active_effects for note in group):
                # Note-level effects need each note's audio separately.
                for note in group:
                    audio = _render_note(note, project, expression,
                                         seconds_per_beat, sr)
                    start = int(round(note.start_beats * seconds_per_beat * sr))
                    _mix_into(track_audio, audio, start)
                continue
            events = [
                Segment(
                    phoneme=note.phoneme,
                    midi=note.midi,
                    duration=note.duration_beats * seconds_per_beat,
                    velocity=note.velocity,
                    pitch_offset=project.parameters["pitch"],
                )
                for note in group
            ]
            audio = render_phrase(events, sr=sr, expression=expression)
            start = int(round(group[0].start_beats * seconds_per_beat * sr))
            _mix_into(track_audio, audio, start)

        if len(track.effects):
            track_audio = np.asarray(
                track.effects.process(track_audio, sr), dtype=np.float32
            )
        output += track_audio

    if len(project.master_effects):
        output = np.asarray(
            project.master_effects.process(output, sr), dtype=np.float32
        )

    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 0.95:
        output = (0.95 * np.tanh(output / 0.95)).astype(np.float32)
    return output
