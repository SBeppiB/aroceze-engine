"""Compact click-to-add piano roll for the Studio shell."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from .project import StudioNote

KEY_WIDTH = 58
TOP_HEIGHT = 26
ROW_HEIGHT = 16
BEAT_WIDTH = 56
BEATS_VISIBLE = 32
BEAT_SUBDIVISIONS = 4
GRID_STEP_BEATS = 1 / BEAT_SUBDIVISIONS
GRID_STEP_WIDTH = BEAT_WIDTH // BEAT_SUBDIVISIONS
LOW_MIDI = 0
HIGH_MIDI = 127
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def snap_beat(beat: float) -> float:
    """Round a beat position to the nearest sixteenth-note grid line."""
    steps = max(0, math.floor(beat * BEAT_SUBDIVISIONS + 0.5))
    return steps / BEAT_SUBDIVISIONS


class PianoRoll(QGraphicsView):
    noteAdded = Signal(float, int)
    noteSelected = Signal(int)
    noteMoved = Signal(int, float, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setBackgroundBrush(QColor("#111219"))
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMinimumHeight(460)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._zoom = 1.0
        self._notes: list[StudioNote] = []
        self._drag: tuple[int, float, int, float, float] | None = None
        self._draw_grid(BEATS_VISIBLE)

    def wheelEvent(self, event) -> None:
        if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
            return
        direction = event.angleDelta().y()
        if direction:
            zoom = min(2.0, max(0.5, self._zoom + (0.5 if direction > 0 else -0.5)))
            factor = zoom / self._zoom
            self.scale(factor, factor)
            self._zoom = zoom
        event.accept()

    def _draw_grid(self, beats: int) -> None:
        self._scene.clear()
        width = KEY_WIDTH + beats * BEAT_WIDTH
        height = TOP_HEIGHT + (HIGH_MIDI - LOW_MIDI + 1) * ROW_HEIGHT
        self._scene.setSceneRect(0, 0, width, height)
        self._scene.setBackgroundBrush(QColor("#111219"))

        font = QFont("Segoe UI", 8)
        for row, midi in enumerate(range(HIGH_MIDI, LOW_MIDI - 1, -1)):
            y = TOP_HEIGHT + row * ROW_HEIGHT
            is_black = midi % 12 in (1, 3, 6, 8, 10)
            key_color = "#20212b" if is_black else "#292a35"
            self._scene.addRect(
                0, y, KEY_WIDTH, ROW_HEIGHT,
                QPen(Qt.PenStyle.NoPen), QBrush(QColor(key_color)),
            )
            if midi % 12 == 0:
                label = self._scene.addText(f"C{midi // 12 - 1}", font)
                label.setDefaultTextColor(QColor("#aaa8b8"))
                label.setPos(8, y - 1)

            line_color = "#373440" if midi % 12 == 0 else "#24252f"
            self._scene.addLine(KEY_WIDTH, y, width, y, QPen(QColor(line_color), 1))

        self._scene.addRect(
            0, 0, width, TOP_HEIGHT, QPen(Qt.PenStyle.NoPen), QBrush(QColor("#191a22"))
        )
        for step in range(beats * BEAT_SUBDIVISIONS + 1):
            x = KEY_WIDTH + step * GRID_STEP_WIDTH
            beat = step // BEAT_SUBDIVISIONS
            is_beat = step % BEAT_SUBDIVISIONS == 0
            color = "#686178" if is_beat and beat % 4 == 0 else (
                "#30313b" if is_beat else "#252630"
            )
            self._scene.addLine(x, TOP_HEIGHT, x, height, QPen(QColor(color), 1))
            if is_beat and beat < beats and beat % 4 == 0:
                label = self._scene.addText(f"{beat + 1}", font)
                label.setDefaultTextColor(QColor("#aaa8b8"))
                label.setPos(x + 5, 3)

    def set_notes(
        self, notes: list[StudioNote], selected_index: int | None, center_selected: bool = True
    ) -> None:
        self._notes = notes
        self._drag = None
        end_beat = max(
            (note.start_beats + note.duration_beats for note in notes),
            default=BEATS_VISIBLE,
        )
        beats = max(BEATS_VISIBLE, math.ceil(end_beat / 4) * 4)
        self._draw_grid(beats)
        selected_item = None
        for index, note in enumerate(notes):
            start_step = math.floor(note.start_beats * BEAT_SUBDIVISIONS + 0.5)
            duration_steps = max(
                1, math.floor(note.duration_beats * BEAT_SUBDIVISIONS + 0.5)
            )
            x = KEY_WIDTH + start_step * GRID_STEP_WIDTH
            y = TOP_HEIGHT + (HIGH_MIDI - note.midi) * ROW_HEIGHT
            width = duration_steps * GRID_STEP_WIDTH
            selected = index == selected_index
            color = QColor("#9b7bf4" if selected else "#6f58b8")
            rectangle = self._scene.addRect(
                x, y, width, ROW_HEIGHT, QPen(Qt.PenStyle.NoPen), QBrush(color)
            )
            rectangle.setData(0, index)
            if selected:
                selected_item = rectangle
            label = self._scene.addText(note.lyric or note.phoneme)
            label.setDefaultTextColor(QColor("#ffffff"))
            label.setPos(x + 4, y + 1)
            label.setData(0, index)
            label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        if center_selected and selected_item is not None:
            self.centerOn(selected_item)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        point = self.mapToScene(event.position().toPoint())
        item = self.itemAt(event.position().toPoint())
        index = item.data(0) if item is not None else None
        if isinstance(index, int):
            self.noteSelected.emit(index)
            if 0 <= index < len(self._notes):
                note = self._notes[index]
                start = snap_beat(note.start_beats)
                self._drag = (index, start, note.midi, point.x(), point.y())
        elif point.x() >= KEY_WIDTH and point.y() >= TOP_HEIGHT:
            beat = snap_beat((point.x() - KEY_WIDTH) / BEAT_WIDTH)
            midi = max(
                LOW_MIDI,
                min(HIGH_MIDI, HIGH_MIDI - int((point.y() - TOP_HEIGHT) // ROW_HEIGHT)),
            )
            self.noteAdded.emit(beat, midi)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None or not event.buttons() & Qt.MouseButton.LeftButton:
            super().mouseMoveEvent(event)
            return
        index, start, midi, press_x, press_y = self._drag
        point = self.mapToScene(event.position().toPoint())
        start_step = max(
            0,
            math.floor(
                start * BEAT_SUBDIVISIONS
                + (point.x() - press_x) / GRID_STEP_WIDTH
                + 0.5
            ),
        )
        pitch_delta = math.floor((point.y() - press_y) / ROW_HEIGHT + 0.5)
        moved_midi = max(LOW_MIDI, min(HIGH_MIDI, midi - pitch_delta))
        original_step = math.floor(start * BEAT_SUBDIVISIONS + 0.5)
        dx = (start_step - original_step) * GRID_STEP_WIDTH
        dy = (midi - moved_midi) * ROW_HEIGHT
        for note_item in self._scene.items():
            if note_item.data(0) == index:
                note_item.setPos(dx, dy)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            index, start, midi, press_x, press_y = self._drag
            point = self.mapToScene(event.position().toPoint())
            steps = max(
                0,
                math.floor(
                    start * BEAT_SUBDIVISIONS
                    + (point.x() - press_x) / GRID_STEP_WIDTH
                    + 0.5
                ),
            )
            pitch_delta = math.floor((point.y() - press_y) / ROW_HEIGHT + 0.5)
            moved_midi = max(LOW_MIDI, min(HIGH_MIDI, midi - pitch_delta))
            moved_start = steps / BEAT_SUBDIVISIONS
            self._drag = None
            if moved_start != start or moved_midi != midi:
                self.noteMoved.emit(index, moved_start, moved_midi)
        super().mouseReleaseEvent(event)
