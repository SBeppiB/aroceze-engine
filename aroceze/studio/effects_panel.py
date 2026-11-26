"""Effects chain editors for the note, track and master processing levels.

One generic :class:`ChainEditor` renders any :class:`EffectChain` (add,
remove, reorder, bypass, adjust), and :class:`EffectsPanel` hosts the
three levels side by side in tabs so it is always obvious which part of
the signal path is being edited.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..effects import Effect, EffectChain, Parameter, available_effects, create_effect
from .project import StudioProject, StudioTrack

LEVEL_ACCENTS = {
    "note": "#9b7bf4",
    "track": "#57b0f4",
    "master": "#f0a45c",
}
LEVEL_TITLES = {
    "note": "NOTE EFFECTS",
    "track": "TRACK EFFECTS",
    "master": "MASTER EFFECTS",
}
LEVEL_HINTS = {
    "note": "Runs on the selected note alone, before it is mixed into its track.",
    "track": "Runs on the summed output of the track, before the master bus.",
    "master": "Runs on the final mix, just before playback and WAV export.",
}


def _format_value(parameter: Parameter, value: float) -> str:
    text = f"{value:.{parameter.decimals}f}"
    if parameter.unit:
        separator = "" if parameter.unit.startswith(":") else " "
        text = f"{text}{separator}{parameter.unit}"
    return text


class ParameterSlider(QWidget):
    """Slider plus live value readout for a single effect parameter."""

    changed = Signal()

    def __init__(self, effect: Effect, parameter: Parameter, parent=None) -> None:
        super().__init__(parent)
        self.effect = effect
        self.parameter = parameter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        caption = QLabel(parameter.label)
        caption.setMinimumWidth(86)
        layout.addWidget(caption)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, parameter.slider_steps)
        self.slider.setValue(self._position(effect.get(parameter.name)))
        self.slider.setToolTip(
            f"{parameter.label}: {_format_value(parameter, effect.get(parameter.name))}"
        )
        self.slider.valueChanged.connect(self._on_moved)
        layout.addWidget(self.slider, 1)

        self.readout = QLabel()
        self.readout.setMinimumWidth(78)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.readout)
        self._refresh()

    def _position(self, value: float) -> int:
        step = self.parameter.step
        return int(round((value - self.parameter.minimum) / step))

    def _value_at(self, position: int) -> float:
        return self.parameter.minimum + position * self.parameter.step

    def _refresh(self) -> None:
        value = self.effect.get(self.parameter.name)
        self.readout.setText(_format_value(self.parameter, value))
        self.slider.setToolTip(
            f"{self.parameter.label}: {_format_value(self.parameter, value)}"
        )

    def sync_from_effect(self) -> None:
        """Refresh both the slider position and readout after a preset change."""
        self.slider.blockSignals(True)
        self.slider.setValue(self._position(self.effect.get(self.parameter.name)))
        self.slider.blockSignals(False)
        self._refresh()

    def _on_moved(self, position: int) -> None:
        stored = self.effect.set(self.parameter.name, self._value_at(position))
        if abs(stored - self._value_at(position)) > 1e-9:
            # clamped by the declared range: keep the slider truthful
            self.slider.blockSignals(True)
            self.slider.setValue(self._position(stored))
            self.slider.blockSignals(False)
        self._refresh()
        self.changed.emit()


class EffectRow(QFrame):
    """One effect in a chain: bypass, reorder, remove and its parameters."""

    changed = Signal()
    removeRequested = Signal(int)
    moveRequested = Signal(int, int)

    def __init__(self, effect: Effect, index: int, parent=None) -> None:
        super().__init__(parent)
        self.effect = effect
        self.index = index
        self.setObjectName("effectRow")
        self.setStyleSheet(
            "QFrame#effectRow { border: 1px solid #30313d; border-radius: 8px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel(f"{index + 1}. {effect.display_name}")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch(1)

        self.preset_selector = QComboBox()
        if effect.presets:
            self.preset_selector.addItem("Preset…", "")
            for preset_name in effect.presets:
                self.preset_selector.addItem(preset_name, preset_name)
            self.preset_selector.currentIndexChanged.connect(self._apply_preset)
        else:
            self.preset_selector.hide()
        header.addWidget(self.preset_selector)

        self.bypass = QCheckBox("Bypass")
        self.bypass.setChecked(effect.bypass)
        self.bypass.setToolTip("Skip this effect without removing it")
        self.bypass.toggled.connect(self._on_bypass)
        header.addWidget(self.bypass)

        for symbol, tooltip, step in (
            ("↑", "Move earlier in the chain", -1),
            ("↓", "Move later in the chain", 1),
            ("✕", "Remove this effect", 0),
        ):
            button = QPushButton(symbol)
            button.setFixedSize(26, 24)
            button.setToolTip(tooltip)
            if step:
                button.clicked.connect(
                    lambda checked=False, s=step: self.moveRequested.emit(self.index, self.index + s)
                )
            else:
                button.clicked.connect(lambda checked=False: self.removeRequested.emit(self.index))
            header.addWidget(button)
        layout.addLayout(header)

        if effect.description:
            description = QLabel(effect.description)
            description.setObjectName("mutedText")
            description.setWordWrap(True)
            layout.addWidget(description)

        self.parameter_widgets: list[ParameterSlider] = []
        for parameter in effect.parameters:
            control = ParameterSlider(effect, parameter)
            control.changed.connect(self.changed.emit)
            self.parameter_widgets.append(control)
            layout.addWidget(control)
        self._sync_enabled()

    def _apply_preset(self, index: int) -> None:
        preset_name = self.preset_selector.itemData(index)
        if not preset_name:
            return
        self.effect.apply_preset(preset_name)
        for control in self.parameter_widgets:
            control.sync_from_effect()
        self.changed.emit()

    def _on_bypass(self, checked: bool) -> None:
        self.effect.bypass = checked
        self._sync_enabled()
        self.changed.emit()

    def _sync_enabled(self) -> None:
        enabled = not self.effect.bypass
        for control in self.parameter_widgets:
            control.setEnabled(enabled)


class ChainEditor(QWidget):
    """Add / remove / reorder / bypass / tweak UI for one effect chain."""

    changed = Signal()

    def __init__(self, level: str, parent=None) -> None:
        super().__init__(parent)
        self.level = level
        self.accent = LEVEL_ACCENTS[level]
        self._chain: EffectChain | None = None
        self._rows: list[EffectRow] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        heading = QLabel(LEVEL_TITLES[level])
        heading.setStyleSheet(f"color: {self.accent}; font-weight: 700; letter-spacing: 1px;")
        layout.addWidget(heading)

        hint = QLabel(LEVEL_HINTS[level])
        hint.setObjectName("mutedText")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.context = QLabel("")
        self.context.setStyleSheet(f"color: {self.accent};")
        layout.addWidget(self.context)

        add_row = QHBoxLayout()
        self.selector = QComboBox()
        for effect_id, display_name in available_effects():
            self.selector.addItem(display_name, effect_id)
        self.selector.setMinimumWidth(150)
        add_row.addWidget(self.selector, 1)
        self.add_button = QPushButton("Add effect")
        self.add_button.clicked.connect(self._add_effect)
        add_row.addWidget(self.add_button)
        add_row.addStretch(1)
        layout.addLayout(add_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 4, 0)
        self.body_layout.setSpacing(6)
        self.body_layout.addStretch(1)
        self.scroll.setWidget(self.body)
        layout.addWidget(self.scroll, 1)

        self.empty_label = QLabel("No effects on this chain yet.")
        self.empty_label.setObjectName("mutedText")
        self.body_layout.insertWidget(0, self.empty_label)

    # -- public API -------------------------------------------------------
    def set_chain(self, chain: EffectChain | None, context: str) -> None:
        """Point the editor at a chain (``None`` disables it)."""
        self._chain = chain
        self.context.setText(context)
        self.setEnabled(chain is not None)
        self._rebuild()

    # -- internals --------------------------------------------------------
    def _rebuild(self) -> None:
        for row in self._rows:
            self.body_layout.removeWidget(row)
            row.deleteLater()
        self._rows.clear()

        count = len(self._chain) if self._chain is not None else 0
        self.empty_label.setVisible(count == 0)
        if self._chain is None:
            return
        for index, effect in enumerate(self._chain):
            row = EffectRow(effect, index)
            row.changed.connect(self.changed.emit)
            row.removeRequested.connect(self._remove)
            row.moveRequested.connect(self._move)
            self._rows.append(row)
            self.body_layout.insertWidget(index + 1, row)

    def _add_effect(self) -> None:
        if self._chain is None:
            return
        effect_id = self.selector.currentData()
        if not effect_id:
            return
        self._chain.add(create_effect(effect_id))
        self._rebuild()
        self.changed.emit()

    def _remove(self, index: int) -> None:
        if self._chain is None or not 0 <= index < len(self._chain):
            return
        self._chain.remove(index)
        self._rebuild()
        self.changed.emit()

    def _move(self, source: int, destination: int) -> None:
        if self._chain is None:
            return
        if not 0 <= destination < len(self._chain):
            return
        self._chain.move(source, destination)
        self._rebuild()
        self.changed.emit()


class EffectsPanel(QWidget):
    """Tabbed note / track / master effects editor."""

    changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._project: StudioProject | None = None
        self._note_index: int | None = None
        self._track_index = 0
        self._syncing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(6)

        self.tabs = QTabWidget()
        self.note_editor = ChainEditor("note")
        self.master_editor = ChainEditor("master")
        self.track_editor = ChainEditor("track")

        track_page = QWidget()
        track_layout = QVBoxLayout(track_page)
        track_layout.setContentsMargins(0, 0, 0, 0)
        track_layout.setSpacing(6)
        chooser = QHBoxLayout()
        chooser.addWidget(QLabel("Track"))
        self.track_selector = QComboBox()
        self.track_selector.currentIndexChanged.connect(self._select_track)
        chooser.addWidget(self.track_selector, 1)
        self.new_track_button = QPushButton("New track")
        self.new_track_button.setToolTip("Add another track to the project")
        self.new_track_button.clicked.connect(self._add_track)
        chooser.addWidget(self.new_track_button)
        track_layout.addLayout(chooser)
        track_layout.addWidget(self.track_editor, 1)

        self.tabs.addTab(self.note_editor, "Note")
        self.tabs.addTab(track_page, "Track")
        self.tabs.addTab(self.master_editor, "Master")
        for index, level in enumerate(("note", "track", "master")):
            self.tabs.setTabToolTip(
                index,
                f"{LEVEL_TITLES[level].title()} — {LEVEL_HINTS[level]}",
            )
        layout.addWidget(self.tabs)

        # Forward every editor's edits so the host window can mark the
        # project dirty and refresh its inspector.
        for editor in (self.note_editor, self.track_editor, self.master_editor):
            editor.changed.connect(self.changed.emit)

        self.note_editor.set_chain(None, "Select a note to edit its effects.")
        self.track_editor.set_chain(None, "Add a track to edit its effects.")
        self.master_editor.set_chain(None, "")

    # -- public API -------------------------------------------------------
    def sync(self, project: StudioProject, note_index: int | None) -> None:
        """Refresh every tab from the project and current selection."""
        self._project = project
        self._note_index = note_index
        self._syncing = True
        try:
            # Note tab
            valid_note = note_index is not None and 0 <= note_index < len(project.notes)
            if valid_note:
                note = project.notes[note_index]
                label = note.lyric or note.phoneme
                self.note_editor.set_chain(
                    note.effects,
                    f'Note "{label}" at beat {note.start_beats:g} '
                    f'→ {project.tracks[note.track].name}',
                )
            else:
                self.note_editor.set_chain(None, "Select a note to edit its effects.")

            # Track tab
            names = [track.name for track in project.tracks]
            self.track_selector.blockSignals(True)
            self.track_selector.clear()
            self.track_selector.addItems(names)
            self._track_index = min(max(self._track_index, 0), len(project.tracks) - 1)
            self.track_selector.setCurrentIndex(self._track_index)
            self.track_selector.blockSignals(False)
            self._refresh_track_editor()

            # Master tab
            self.master_editor.set_chain(project.master_effects, "Master output")
        finally:
            self._syncing = False

    # -- internals --------------------------------------------------------
    def _refresh_track_editor(self) -> None:
        if self._project is None or not self._project.tracks:
            self.track_editor.set_chain(None, "Add a track to edit its effects.")
            return
        track = self._project.tracks[self._track_index]
        count = len(self._project.tracks)
        self.track_editor.set_chain(
            track.effects,
            f"{track.name} · track {self._track_index + 1} of {count}",
        )

    def _select_track(self, index: int) -> None:
        if self._syncing or index < 0:
            return
        self._track_index = index
        self._refresh_track_editor()

    def _add_track(self) -> None:
        if self._project is None:
            return
        self._project.tracks.append(
            StudioTrack(name=f"Track {len(self._project.tracks) + 1}")
        )
        self._track_index = len(self._project.tracks) - 1
        self.sync(self._project, self._note_index)
        self.changed.emit()
