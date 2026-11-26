"""Focused tests for Studio projects and the procedural render bridge."""

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aroceze.studio.piano_roll import (
    BEAT_WIDTH,
    GRID_STEP_WIDTH,
    HIGH_MIDI,
    KEY_WIDTH,
    ROW_HEIGHT,
    TOP_HEIGHT,
    PianoRoll,
    snap_beat,
)
from aroceze.expression import Expression
from aroceze.singing import Segment, render_phrase
from aroceze.studio.project import StudioNote, StudioProject
from aroceze.studio.renderer import _project_expression, render_project


class TestStudioProject(unittest.TestCase):
    def test_project_round_trip(self):
        project = StudioProject(
            title="Starter",
            tempo=96,
            notes=[StudioNote(0.5, 1.25, 64, "mi", "m", 0.8)],
            parameters={"pitch": 2, "expression": 30},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "starter.aroceze"
            project.save(path)
            restored = StudioProject.load(path)

        self.assertEqual(restored.to_dict(), project.to_dict())

    def test_rejects_unknown_format_and_phoneme(self):
        with self.assertRaisesRegex(ValueError, "format version"):
            StudioProject.from_dict({"format_version": 2, "notes": []})
        with self.assertRaisesRegex(ValueError, "unknown phoneme"):
            StudioNote(phoneme="not-a-phoneme")

    def test_saved_file_is_versioned_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "project.aroceze"
            StudioProject().save(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["format_version"], 1)


class TestStudioRenderer(unittest.TestCase):
    def test_render_preserves_timeline_gaps(self):
        project = StudioProject(
            tempo=120,
            notes=[
                StudioNote(0, 0.25, 69, "a", "a"),
                StudioNote(0.5, 0.25, 72, "i", "i"),
            ],
        )
        audio = render_project(project, sr=4000)
        self.assertEqual(len(audio), 1500)
        self.assertTrue(np.all(audio[500:1000] == 0))
        self.assertGreater(float(np.max(np.abs(audio))), 0.01)
        self.assertLessEqual(float(np.max(np.abs(audio))), 0.95)

    def test_render_requires_notes(self):
        with self.assertRaisesRegex(ValueError, "at least one note"):
            render_project(StudioProject(notes=[]), sr=4000)

    def test_default_parameters_render_the_plain_engine_voice(self):
        """Regression: defaults used to hit ``from_intensity(0.0)`` (breath
        0.85), producing a broadband noise bed as loud as the signal itself
        (the audible "CRT static"). An untouched project must render the
        engine's plain voice, sample for sample."""
        project = StudioProject(notes=[StudioNote(0.0, 1.0, 69, "a", "a")])
        self.assertTrue(_project_expression(project).is_neutral)

        actual = render_project(project, sr=8000)
        expected = render_phrase([Segment("a", 69, 0.5)], sr=8000)  # 1 beat @ 120 BPM
        np.testing.assert_array_equal(actual, expected)

    def test_expression_slider_scales_the_arc_from_neutral(self):
        low = _project_expression(StudioProject(parameters={"expression": 5}))
        self.assertLess(low.breath, 0.1)  # was ~0.84 before the fix

        full = _project_expression(StudioProject(parameters={"expression": 100}))
        self.assertEqual(full, Expression.from_intensity(1.0))

    def test_manual_breathiness_slider_still_adds_breath(self):
        project = StudioProject(parameters={"breathiness": 40})
        self.assertAlmostEqual(_project_expression(project).breath, 0.4)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 studio extra is not installed")
class TestStudioQt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        from aroceze.studio import main_window

        cls.app = QApplication.instance() or QApplication([])
        cls.main_window = main_window


class TestPianoRoll(unittest.TestCase):
    def test_grid_snapping_is_quarter_beat_and_halfway_rounds_forward(self):
        self.assertEqual(snap_beat(0.12), 0.0)
        self.assertEqual(snap_beat(0.125), 0.25)
        self.assertEqual(snap_beat(0.62), 0.5)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 studio extra is not installed")
class TestPianoRollInteraction(TestStudioQt):
    def test_ctrl_wheel_zoom_scales_the_grid_as_one_scene(self):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        roll = PianoRoll()
        wheel = QWheelEvent(
            QPointF(100, 100),
            QPointF(100, 100),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ControlModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        roll.wheelEvent(wheel)
        self.assertEqual(roll.transform().m11(), 1.5)
        self.assertEqual(roll.transform().m22(), 1.5)

    def test_grid_click_snaps_and_note_geometry_is_integral(self):
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QGraphicsRectItem

        roll = PianoRoll()
        roll.resize(700, 520)
        roll.show()
        self.addCleanup(roll.close)
        added = []
        roll.noteAdded.connect(lambda beat, midi: added.append((beat, midi)))
        self.app.processEvents()

        scene_point = QPointF(
            KEY_WIDTH + 2 * GRID_STEP_WIDTH + GRID_STEP_WIDTH // 2,
            TOP_HEIGHT + 7 * ROW_HEIGHT + ROW_HEIGHT // 2,
        )
        QTest.mouseClick(
            roll.viewport(),
            Qt.MouseButton.LeftButton,
            pos=roll.mapFromScene(scene_point),
        )
        self.assertEqual(added, [(0.75, HIGH_MIDI - 7)])

        note = StudioNote(start_beats=0.75, duration_beats=0.5, midi=HIGH_MIDI - 7)
        roll.set_notes([note], 0)
        rectangle = next(
            item for item in roll.scene().items()
            if isinstance(item, QGraphicsRectItem) and item.data(0) == 0
        )
        self.assertEqual(rectangle.rect().x(), KEY_WIDTH + 3 * GRID_STEP_WIDTH)
        self.assertEqual(rectangle.rect().y(), TOP_HEIGHT + 7 * ROW_HEIGHT)
        self.assertEqual(rectangle.rect().width(), BEAT_WIDTH // 2)
        self.assertEqual(rectangle.rect().height(), ROW_HEIGHT)

    def test_drag_snaps_start_and_pitch_without_changing_duration(self):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtTest import QTest

        note = StudioNote(start_beats=0.5, duration_beats=0.75, midi=120)
        roll = PianoRoll()
        roll.resize(700, 520)
        roll.set_notes([note], 0)
        roll.show()
        self.addCleanup(roll.close)
        self.app.processEvents()
        moved = []
        roll.noteMoved.connect(lambda *args: moved.append(args))

        start = roll.mapFromScene(QPointF(
            KEY_WIDTH + 2 * GRID_STEP_WIDTH + 4,
            TOP_HEIGHT + 7 * ROW_HEIGHT + 8,
        ))
        end = start + QPointF(22, -17).toPoint()
        QTest.mousePress(roll.viewport(), Qt.MouseButton.LeftButton, pos=start)
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(end),
            QPointF(end),
            QPointF(roll.viewport().mapToGlobal(end)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        self.app.sendEvent(roll.viewport(), move)
        QTest.mouseRelease(roll.viewport(), Qt.MouseButton.LeftButton, pos=end)

        self.assertEqual(moved, [(0, 1.0, 121)])
        self.assertEqual(note.duration_beats, 0.75)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 studio extra is not installed")
class TestStudioPlayback(TestStudioQt):
    def test_inspector_timing_edits_snap_without_losing_pitch(self):
        window = self.main_window.StudioMainWindow()
        self.addCleanup(window.close)
        note = window.project.notes[0]
        note.midi = 64

        window._edit_note(start_beats=0.13, duration_beats=0.62)
        self.assertEqual((note.start_beats, note.duration_beats, note.midi), (0.25, 0.5, 64))

        window.move_note(0, 1.13, 65)
        self.assertEqual((note.start_beats, note.duration_beats, note.midi), (1.25, 0.5, 65))
        window.dirty = False

    def test_preview_stops_and_unloads_before_rendering(self):
        class FakePlayer:
            def __init__(self):
                self.calls = []

            def stop(self):
                self.calls.append("stop")

            def setSource(self, source):
                self.calls.append(("source", source))

            def setAudioOutput(self, output):
                self.calls.append(("audio_output", output))

            def play(self):
                self.calls.append("play")

            def deleteLater(self):
                pass

        class FakeAudioOutput:
            def __init__(self, device, parent):
                self.calls = []

            def setVolume(self, value):
                self.calls.append(("volume", value))

            def setMuted(self, muted):
                self.calls.append(("muted", muted))

            def deleteLater(self):
                pass

        class FakeDevice:
            def isNull(self):
                return False

        main_window = self.main_window
        window = main_window.StudioMainWindow()
        self.addCleanup(window.close)
        with tempfile.TemporaryDirectory() as directory:
            window.cache_dir = Path(directory)
            fake_player = FakePlayer()
            window.player = fake_player
            self.assertIsNone(window.audio_output)

            def write_preview(*args):
                self.assertEqual(
                    fake_player.calls[:2], ["stop", ("source", main_window.QUrl())]
                )

            with patch.object(main_window, "render_project", return_value=np.zeros(4)), \
                    patch.object(main_window, "write_wav", side_effect=write_preview), \
                    patch.object(main_window.QMediaDevices, "defaultAudioOutput",
                                 return_value=FakeDevice()), \
                    patch.object(main_window, "QAudioOutput", FakeAudioOutput):
                window.play_project()

        self.assertEqual(fake_player.calls[0:2], ["stop", ("source", main_window.QUrl())])
        self.assertIsInstance(fake_player.calls[2][1], main_window.QUrl)
        self.assertEqual(fake_player.calls[3][0], "audio_output")
        self.assertEqual(fake_player.calls[4], "play")
        self.assertEqual(window.audio_output.calls, [("volume", 0.8), ("muted", False)])

    def test_playback_does_not_duplicate_and_stop_clears_the_source(self):
        class FakePlayer:
            def __init__(self):
                self.calls = []

            def stop(self):
                self.calls.append("stop")

            def setSource(self, source):
                self.calls.append(("source", source))

            def setAudioOutput(self, output):
                self.calls.append(("audio_output", output))

            def play(self):
                self.calls.append("play")

            def deleteLater(self):
                pass

        class FakeAudioOutput:
            def __init__(self, device, parent):
                self.calls = []

            def setVolume(self, value):
                self.calls.append(("volume", value))

            def setMuted(self, muted):
                self.calls.append(("muted", muted))

            def deleteLater(self):
                pass

        class FakeDevice:
            def isNull(self):
                return False

        main_window = self.main_window
        window = main_window.StudioMainWindow()
        self.addCleanup(window.close)
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        window.cache_dir = Path(temporary_directory.name)
        fake_player = FakePlayer()
        window.player = fake_player
        with patch.object(main_window, "render_project", return_value=np.zeros(4)) as render, \
                patch.object(main_window, "write_wav"), \
                patch.object(main_window.QMediaDevices, "defaultAudioOutput",
                             return_value=FakeDevice()), \
                patch.object(main_window, "QAudioOutput", FakeAudioOutput):
            window.play_project()
            window.play_project()
            self.assertEqual(render.call_count, 1)
            self.assertEqual(fake_player.calls.count("play"), 1)
            self.assertTrue(window._playback_active)
            sources = [
                call[1].toLocalFile() for call in fake_player.calls
                if isinstance(call, tuple) and call[0] == "source"
                and call[1].isLocalFile()
            ]
            first_source = sources[-1]
            window.volume_slider.setValue(30)
            window.mute_button.setChecked(True)
            self.assertEqual(window.audio_output.calls[-2:], [
                ("volume", 0.3),
                ("muted", True),
            ])

            window.stop_project()
            window.play_project()
            self.assertEqual(render.call_count, 2)
            sources = [
                call[1].toLocalFile() for call in fake_player.calls
                if isinstance(call, tuple) and call[0] == "source"
                and call[1].isLocalFile()
            ]
            self.assertNotEqual(first_source, sources[-1])
            window.stop_project()

        self.assertEqual(fake_player.calls[-2:], ["stop", ("source", main_window.QUrl())])
        self.assertFalse(window._playback_active)
        self.assertTrue(window.play_button.isEnabled())
        self.assertFalse(window.stop_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
