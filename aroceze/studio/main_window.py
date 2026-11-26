"""Aroceze Studio's first usable desktop workspace."""

from __future__ import annotations

import atexit
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSettings, QStandardPaths, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..audio import write_wav
from ..phonemes import ALL_SYMBOLS
from ..voice import SAMPLE_RATE
from .effects_panel import EffectsPanel
from .piano_roll import PianoRoll, snap_beat
from .project import StudioNote, StudioProject
from .renderer import render_project

APP_VERSION = "0.1.0"
PROJECT_FILTER = "Aroceze Studio projects (*.aroceze *.json)"


class SettingsDialog(QDialog):
    def __init__(self, data_dir: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Aroceze Studio Settings")
        self.setMinimumWidth(500)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("Application data", QLabel(str(data_dir)))
        form.addRow("Voice models", QLabel(str(data_dir / "models")))
        form.addRow("Audio sample rate", QLabel(f"{SAMPLE_RATE:,} Hz · mono"))
        layout.addLayout(form)

        model_note = QLabel(
            "The procedural Aroceze voice is built in. Downloadable model catalogues "
            "will be added in a later release."
        )
        model_note.setWordWrap(True)
        model_note.setObjectName("mutedText")
        layout.addWidget(model_note)

        open_folder = QPushButton("Open user data folder")
        open_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_dir)))
        )
        layout.addWidget(open_folder, alignment=Qt.AlignmentFlag.AlignLeft)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class StudioMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings()
        self.data_dir = Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
        )
        self.cache_dir = Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
        )
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.project = StudioProject()
        self.project_path: Path | None = None
        self.selected_note: int | None = 0
        self.dirty = False
        self._syncing_fields = False

        self.player = QMediaPlayer(self)
        self.audio_output: QAudioOutput | None = None
        self._playback_active = False
        self.player.errorOccurred.connect(self._playback_error)
        self.player.mediaStatusChanged.connect(self._media_status_changed)

        self.setWindowTitle("Untitled Project — Aroceze Studio")
        self.resize(1320, 850)
        self.setMinimumSize(980, 680)
        self._build_menus()
        self._build_workspace()
        self._refresh_all()

    def move_note(self, index: int, start_beats: float, midi: int) -> None:
        if not 0 <= index < len(self.project.notes):
            return
        note = self.project.notes[index]
        note.start_beats = snap_beat(start_beats)
        note.midi = midi
        note.validate()
        self.selected_note = index
        self._mark_dirty()
        self._refresh_all()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._action(file_menu, "&New Project", "Ctrl+N", self.new_project)
        self._action(file_menu, "&Open Project…", "Ctrl+O", self.open_project)
        self._action(file_menu, "&Save Project", "Ctrl+S", self.save_project)
        self._action(file_menu, "Save Project &As…", "Ctrl+Shift+S", self.save_project_as)
        self.recent_menu = file_menu.addMenu("Recent Projects")
        file_menu.addSeparator()
        self._action(file_menu, "Export &WAV…", "Ctrl+E", self.export_wav)
        file_menu.addSeparator()
        self._action(file_menu, "E&xit", "Ctrl+Q", self.close)

        settings_menu = self.menuBar().addMenu("&Studio")
        self._action(settings_menu, "&Settings…", "", self.show_settings)
        self._action(settings_menu, "Check for &Updates…", "", self.show_update_status)

    @staticmethod
    def _action(menu, text: str, shortcut: str, callback) -> QAction:
        action = QAction(text, menu)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(callback)
        menu.addAction(action)
        return action

    def _build_workspace(self) -> None:
        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 12, 18, 14)
        outer.setSpacing(12)

        header = QHBoxLayout()
        brand = QLabel("AROCEZE <span style='color:#a98cff'>STUDIO</span>")
        brand.setObjectName("brand")
        header.addWidget(brand)
        version = QLabel(f"PROCEDURAL VOICE  ·  v{APP_VERSION}")
        version.setObjectName("mutedText")
        header.addWidget(version)
        header.addStretch(1)
        header.addWidget(QLabel("BPM"))
        self.tempo_spin = QSpinBox()
        self.tempo_spin.setRange(20, 300)
        self.tempo_spin.setValue(int(self.project.tempo))
        self.tempo_spin.setFixedWidth(78)
        self.tempo_spin.valueChanged.connect(self._set_tempo)
        header.addWidget(self.tempo_spin)
        self.play_button = QPushButton("▶  Play")
        self.play_button.setObjectName("primaryButton")
        self.play_button.clicked.connect(self.play_project)
        header.addWidget(self.play_button)
        self.stop_button = QPushButton("■  Stop")
        self.stop_button.clicked.connect(self.stop_project)
        self.stop_button.setEnabled(False)
        header.addWidget(self.stop_button)
        header.addWidget(QLabel("Volume"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        self.volume_slider.setFixedWidth(90)
        self.volume_slider.setToolTip("Master playback volume")
        self.volume_slider.valueChanged.connect(self._set_master_volume)
        header.addWidget(self.volume_slider)
        self.mute_button = QPushButton("Mute")
        self.mute_button.setCheckable(True)
        self.mute_button.toggled.connect(self._set_muted)
        header.addWidget(self.mute_button)
        export_button = QPushButton("Export WAV")
        export_button.clicked.connect(self.export_wav)
        header.addWidget(export_button)
        settings_button = QPushButton("Settings")
        settings_button.clicked.connect(self.show_settings)
        header.addWidget(settings_button)
        update_button = QPushButton("Update")
        update_button.clicked.connect(self.show_update_status)
        header.addWidget(update_button)
        outer.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("PIANO ROLL"))
        title_row.addStretch(1)
        title_row.addWidget(QLabel("Click the grid to add a note · edit selected notes at right"))
        left_layout.addLayout(title_row)
        self.piano_roll = PianoRoll()
        self.piano_roll.noteAdded.connect(self.add_note)
        self.piano_roll.noteSelected.connect(self.select_note)
        self.piano_roll.noteMoved.connect(self.move_note)
        left_layout.addWidget(self.piano_roll, 1)
        splitter.addWidget(left)
        splitter.addWidget(self._build_inspector())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([960, 320])
        outer.addWidget(splitter, 1)

        self.setCentralWidget(root)
        self._build_effects_dock()
        self.statusBar().showMessage("Ready")

    def _build_effects_dock(self) -> None:
        """Bottom dock holding the note / track / master effect editors."""
        self.effects_panel = EffectsPanel(self)
        self.effects_panel.changed.connect(self._effects_edited)
        dock = QDockWidget("Effects", self)
        dock.setObjectName("effectsDock")
        dock.setWidget(self.effects_panel)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.setMinimumHeight(210)

    def _build_inspector(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(360)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(12)

        note_box = QGroupBox("Selected note")
        note_form = QFormLayout(note_box)
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0, 512)
        self.start_spin.setSingleStep(0.25)
        self.start_spin.setDecimals(2)
        self.start_spin.valueChanged.connect(lambda value: self._edit_note(start_beats=value))
        note_form.addRow("Start (beats)", self.start_spin)

        self.pitch_spin = QSpinBox()
        self.pitch_spin.setRange(0, 127)
        self.pitch_spin.valueChanged.connect(lambda value: self._edit_note(midi=value))
        note_form.addRow("Pitch (MIDI)", self.pitch_spin)

        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.25, 64)
        self.duration_spin.setSingleStep(0.25)
        self.duration_spin.setDecimals(2)
        self.duration_spin.valueChanged.connect(
            lambda value: self._edit_note(duration_beats=value)
        )
        note_form.addRow("Duration (beats)", self.duration_spin)

        self.velocity_spin = QDoubleSpinBox()
        self.velocity_spin.setRange(0.05, 2.0)
        self.velocity_spin.setSingleStep(0.05)
        self.velocity_spin.setDecimals(2)
        self.velocity_spin.valueChanged.connect(lambda value: self._edit_note(velocity=value))
        note_form.addRow("Velocity", self.velocity_spin)

        self.lyric_edit = QLineEdit()
        self.lyric_edit.textChanged.connect(lambda value: self._edit_note(lyric=value))
        note_form.addRow("Lyric", self.lyric_edit)

        self.phoneme_combo = QComboBox()
        self.phoneme_combo.setEditable(True)
        self.phoneme_combo.addItems(ALL_SYMBOLS)
        self.phoneme_combo.currentTextChanged.connect(
            lambda value: self._edit_note(phoneme=value)
        )
        note_form.addRow("Phoneme", self.phoneme_combo)

        self.track_combo = QComboBox()
        self.track_combo.setToolTip("Track this note is mixed into")
        self.track_combo.currentIndexChanged.connect(
            lambda index: self._edit_note(track=index) if index >= 0 else None
        )
        note_form.addRow("Track", self.track_combo)

        self.remove_note_button = QPushButton("Remove note")
        self.remove_note_button.clicked.connect(self.remove_selected_note)
        note_form.addRow(self.remove_note_button)
        layout.addWidget(note_box)

        voice_box = QGroupBox("Voice parameters")
        voice_grid = QGridLayout(voice_box)
        self.parameter_sliders: dict[str, QSlider] = {}
        self.parameter_values: dict[str, QLabel] = {}
        labels = (
            ("pitch", "Pitch shift", -12, 12, " st"),
            ("breathiness", "Breathiness", 0, 100, "%"),
            ("tension", "Tension", 0, 100, "%"),
            ("resonance", "Resonance", 0, 100, "%"),
            ("distortion", "Distortion", 0, 100, "%"),
            ("expression", "Expression", 0, 100, "%"),
        )
        for row, (name, label, low, high, suffix) in enumerate(labels):
            caption = QLabel(label)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(low, high)
            value_label = QLabel()
            value_label.setMinimumWidth(42)
            value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
            slider.valueChanged.connect(
                lambda value, parameter=name, unit=suffix:
                    self._set_parameter(parameter, value, unit)
            )
            voice_grid.addWidget(caption, row, 0)
            voice_grid.addWidget(slider, row, 1)
            voice_grid.addWidget(value_label, row, 2)
            self.parameter_sliders[name] = slider
            self.parameter_values[name] = value_label
        layout.addWidget(voice_box)

        model_box = QFrame()
        model_box.setObjectName("modelNotice")
        model_layout = QVBoxLayout(model_box)
        model_layout.setContentsMargins(12, 10, 12, 10)
        model_title = QLabel("AROCEZE PROCEDURAL")
        model_title.setObjectName("sectionTitle")
        model_layout.addWidget(model_title)
        model_text = QLabel("Built-in voice · no recordings or pretrained voice models")
        model_text.setObjectName("mutedText")
        model_text.setWordWrap(True)
        model_layout.addWidget(model_text)
        layout.addWidget(model_box)
        layout.addStretch(1)
        return panel

    def _refresh_all(self) -> None:
        self.piano_roll.set_notes(self.project.notes, self.selected_note)
        self._refresh_track_choices()
        self._refresh_note_fields()
        self._refresh_parameters()
        self._refresh_effects()
        self._syncing_fields = True
        self.tempo_spin.setValue(round(self.project.tempo))
        self._syncing_fields = False
        self._refresh_title()
        self._refresh_recent_menu()

    def _refresh_effects(self) -> None:
        """Point the effects dock at the current note / track / master."""
        self.effects_panel.sync(self.project, self.selected_note)

    def _refresh_track_choices(self) -> None:
        """Keep the inspector's track list in step with the project."""
        names = [track.name for track in self.project.tracks]
        shown = [self.track_combo.itemText(i) for i in range(self.track_combo.count())]
        if shown == names:
            return
        self.track_combo.blockSignals(True)
        self.track_combo.clear()
        self.track_combo.addItems(names)
        # Re-point at the selected note's track: repopulating resets the
        # combo to the first entry, which would otherwise display a track
        # the note is not on (signals stay blocked, so no edit is fired).
        if self.selected_note is not None and 0 <= self.selected_note < len(self.project.notes):
            self.track_combo.setCurrentIndex(self.project.notes[self.selected_note].track)
        self.track_combo.blockSignals(False)

    def _effects_edited(self) -> None:
        self._refresh_track_choices()
        self._refresh_note_fields()
        self._mark_dirty()

    def _refresh_note_fields(self) -> None:
        enabled = self.selected_note is not None and 0 <= self.selected_note < len(self.project.notes)
        for widget in (
            self.start_spin, self.pitch_spin, self.duration_spin, self.velocity_spin,
            self.lyric_edit, self.phoneme_combo, self.track_combo,
        ):
            widget.setEnabled(enabled)
        self.remove_note_button.setEnabled(enabled)
        if not enabled:
            return

        note = self.project.notes[self.selected_note]
        self._syncing_fields = True
        self.start_spin.setValue(note.start_beats)
        self.pitch_spin.setValue(note.midi)
        self.duration_spin.setValue(note.duration_beats)
        self.velocity_spin.setValue(note.velocity)
        self.lyric_edit.setText(note.lyric)
        self.phoneme_combo.setCurrentText(note.phoneme)
        self.track_combo.setCurrentIndex(note.track)
        self._syncing_fields = False

    def _refresh_parameters(self) -> None:
        self._syncing_fields = True
        for name, slider in self.parameter_sliders.items():
            value = self.project.parameters[name]
            slider.setValue(value)
            suffix = " st" if name == "pitch" else "%"
            shown = f"{value:+d}{suffix}" if name == "pitch" else f"{value}{suffix}"
            self.parameter_values[name].setText(shown)
        self._syncing_fields = False

    def _refresh_title(self) -> None:
        marker = " *" if self.dirty else ""
        self.setWindowTitle(f"{self.project.title}{marker} — Aroceze Studio")

    def _mark_dirty(self) -> None:
        self.dirty = True
        self._refresh_title()

    def _edit_note(self, **changes) -> None:
        if self._syncing_fields or self.selected_note is None:
            return
        if not 0 <= self.selected_note < len(self.project.notes):
            return
        note = self.project.notes[self.selected_note]
        old_phoneme = note.phoneme
        for name, value in changes.items():
            if name in ("start_beats", "duration_beats"):
                value = snap_beat(float(value))
                if name == "duration_beats":
                    value = max(0.25, value)
            if name == "phoneme":
                value = value.strip().lower()
                if value not in ALL_SYMBOLS:
                    self._refresh_note_fields()
                    return
            setattr(note, name, value)
        if "phoneme" in changes and note.lyric == old_phoneme:
            note.lyric = note.phoneme
        note.validate()
        self._mark_dirty()
        self.piano_roll.set_notes(self.project.notes, self.selected_note)
        self._refresh_note_fields()

    def _set_parameter(self, name: str, value: int, suffix: str) -> None:
        if self._syncing_fields:
            return
        self.project.parameters[name] = value
        shown = f"{value:+d}{suffix}" if name == "pitch" else f"{value}{suffix}"
        self.parameter_values[name].setText(shown)
        self._mark_dirty()

    def _set_tempo(self, value: int) -> None:
        if self._syncing_fields:
            return
        self.project.tempo = float(value)
        self._mark_dirty()

    def add_note(self, start_beats: float, midi: int) -> None:
        self.project.notes.append(
            StudioNote(start_beats=snap_beat(start_beats), duration_beats=1.0, midi=midi)
        )
        self.selected_note = len(self.project.notes) - 1
        self._mark_dirty()
        self._refresh_all()

    def select_note(self, index: int) -> None:
        if 0 <= index < len(self.project.notes):
            self.selected_note = index
            self.piano_roll.set_notes(
                self.project.notes, self.selected_note, center_selected=False
            )
            self._refresh_track_choices()
            self._refresh_note_fields()
            self._refresh_effects()

    def remove_selected_note(self) -> None:
        if self.selected_note is None or not 0 <= self.selected_note < len(self.project.notes):
            return
        del self.project.notes[self.selected_note]
        self.selected_note = min(self.selected_note, len(self.project.notes) - 1)
        if not self.project.notes:
            self.selected_note = None
        self._mark_dirty()
        self._refresh_all()

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        choice = QMessageBox.question(
            self,
            "Unsaved project",
            "Save changes to this project before continuing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if choice == QMessageBox.StandardButton.Save:
            return self.save_project()
        return choice == QMessageBox.StandardButton.Discard

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        self.project = StudioProject()
        self.project_path = None
        self.selected_note = 0
        self.dirty = False
        self._refresh_all()

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Open Project", "", PROJECT_FILTER)
        if filename:
            self._open_path(Path(filename))

    def _open_path(self, path: Path) -> None:
        try:
            project = StudioProject.load(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            return
        self.project = project
        self.project_path = path
        self.selected_note = 0 if project.notes else None
        self.dirty = False
        self._remember_project(path)
        self._refresh_all()
        self.statusBar().showMessage(f"Opened {path.name}", 4000)

    def save_project(self) -> bool:
        if self.project_path is None:
            return self.save_project_as()
        return self._save_to(self.project_path)

    def save_project_as(self) -> bool:
        suggested = f"{self.project.title}.aroceze"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Project As", suggested, PROJECT_FILTER
        )
        if not filename:
            return False
        path = Path(filename)
        if not path.suffix:
            path = path.with_suffix(".aroceze")
        return self._save_to(path)

    def _save_to(self, path: Path) -> bool:
        previous_title = self.project.title
        self.project.title = path.stem
        try:
            self.project.save(path)
        except (OSError, ValueError) as exc:
            self.project.title = previous_title
            QMessageBox.critical(self, "Could not save project", str(exc))
            return False
        self.project_path = path
        self.dirty = False
        self._remember_project(path)
        self._refresh_all()
        self.statusBar().showMessage(f"Saved {path.name}", 4000)
        return True

    def _remember_project(self, path: Path) -> None:
        recent = self.settings.value("recentProjects", [], type=list)
        normalized = str(path.resolve())
        recent = [item for item in recent if item != normalized and Path(item).is_file()]
        recent.insert(0, normalized)
        self.settings.setValue("recentProjects", recent[:10])

    def _refresh_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = self.settings.value("recentProjects", [], type=list)
        available = [item for item in recent if Path(item).is_file()]
        if not available:
            action = self.recent_menu.addAction("No recent projects")
            action.setEnabled(False)
            return
        for filename in available:
            path = Path(filename)
            action = self.recent_menu.addAction(path.name)
            action.setToolTip(str(path))
            action.triggered.connect(lambda checked=False, item=path: self._open_recent(item))

    def _open_recent(self, path: Path) -> None:
        if self._confirm_discard():
            self._open_path(path)

    def _set_master_volume(self, value: int) -> None:
        if self.audio_output is not None:
            self.audio_output.setVolume(value / 100)

    def _set_muted(self, muted: bool) -> None:
        if self.audio_output is not None:
            self.audio_output.setMuted(muted)

    def _refresh_playback_controls(self) -> None:
        self.play_button.setEnabled(not self._playback_active)
        self.stop_button.setEnabled(self._playback_active)

    def play_project(self) -> None:
        if self._playback_active:
            return
        self.player.stop()
        self.player.setSource(QUrl())
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            QMessageBox.warning(self, "No audio output", "No audio output device is available.")
            return

        try:
            audio = render_project(self.project)
            preview = self.cache_dir / f"preview-{uuid4().hex}.wav"
            atexit.register(preview.unlink, missing_ok=True)
            write_wav(preview, audio, SAMPLE_RATE)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Could not render project", str(exc))
            return

        self.player.setSource(QUrl.fromLocalFile(str(preview)))
        if self.audio_output is None:
            self.audio_output = QAudioOutput(device, self)
            self.audio_output.setVolume(self.volume_slider.value() / 100)
            self.audio_output.setMuted(self.mute_button.isChecked())
            self.player.setAudioOutput(self.audio_output)
        self._playback_active = True
        self._refresh_playback_controls()
        self.player.play()
        self.statusBar().showMessage("Playing procedural preview")

    def stop_project(self) -> None:
        self.player.stop()
        self.player.setSource(QUrl())
        self._playback_active = False
        self._refresh_playback_controls()
        self.statusBar().showMessage("Playback stopped")

    def _media_status_changed(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.EndOfMedia and self._playback_active:
            self.stop_project()
            self.statusBar().showMessage("Playback finished")

    def export_wav(self) -> None:
        if not self.project.notes:
            QMessageBox.information(self, "No notes", "Add at least one note before exporting.")
            return
        suggested = f"{self.project.title}.wav"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export WAV", suggested, "WAV audio (*.wav)"
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".wav":
            path = path.with_suffix(".wav")
        try:
            audio = render_project(self.project)
            write_wav(path, audio, SAMPLE_RATE)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Could not export WAV", str(exc))
            return
        self.statusBar().showMessage(f"Exported {path}", 5000)
        QMessageBox.information(self, "WAV exported", f"Saved rendered audio to:\n{path}")

    def show_settings(self) -> None:
        SettingsDialog(self.data_dir, self).exec()

    def show_update_status(self) -> None:
        QMessageBox.information(
            self,
            "Updates",
            "No verified release feed is configured yet. Aroceze Studio will not download "
            "or install an update until the release identity and asset checksums can be "
            "verified. No files were changed; projects and settings remain in your user "
            "data locations.",
        )

    def _playback_error(self, error, message: str) -> None:
        if error:
            self.stop_project()
            self.statusBar().showMessage(f"Playback error: {message}", 8000)

    def closeEvent(self, event) -> None:
        if self._confirm_discard():
            self.stop_project()
            self.player.deleteLater()
            if self.audio_output is not None:
                self.audio_output.deleteLater()
            event.accept()
        else:
            event.ignore()
