"""Integration tests for the effects stack: window wiring, legacy loads,
and render side effects.

Complements ``tests/test_effects.py`` (DSP, chains, persistence, panel
widgets) with the pieces that span ``main_window`` + ``project`` +
``renderer`` together.
"""

from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aroceze.effects import EffectChain, create_effect
from aroceze.studio.project import StudioNote, StudioProject, StudioTrack
from aroceze.studio.renderer import render_project


class TestRenderSideEffects(unittest.TestCase):
    def test_render_leaves_the_project_untouched(self):
        """Rendering must never mutate note/track/master effect state."""
        project = StudioProject(
            notes=[StudioNote(
                0, 0.5, 60, "a", "a",
                effects=EffectChain([create_effect("reverb", size=40)]),
            )],
            tracks=[StudioTrack("Bus", EffectChain([create_effect(
                "delay", time=120,
            )]))],
            master_effects=EffectChain([create_effect("limiter", ceiling=-2)]),
        )
        before = copy.deepcopy(project.to_dict())
        silence = lambda events, sr, expression: np.zeros(  # noqa: E731
            int(round(sum(event.duration for event in events) * sr))
        )
        with patch("aroceze.studio.renderer.render_phrase", side_effect=silence):
            render_project(project, sr=1000)
            render_project(project, sr=1000)
        self.assertEqual(project.to_dict(), before)

    def test_render_is_repeatable_with_stateful_effects(self):
        """Reverb/delay caches must not leak between renders."""
        project = StudioProject(
            notes=[StudioNote(0, 0.5, 60, "a", "a",
                              effects=EffectChain([create_effect("delay")]))],
            master_effects=EffectChain([create_effect("reverb")]),
        )
        source = np.sin(np.linspace(0, 6.28, 200))
        with patch("aroceze.studio.renderer.render_phrase", return_value=source):
            first = render_project(project, sr=1000).copy()
            second = render_project(project, sr=1000)
        np.testing.assert_array_equal(first, second)


class TestLegacyProjectLoads(unittest.TestCase):
    def test_pre_effects_project_loads_with_empty_chains(self):
        legacy = {
            "format_version": 1,
            "title": "Old",
            "tempo": 90,
            "notes": [
                {"start_beats": 0, "duration_beats": 1, "midi": 60,
                 "lyric": "la", "phoneme": "a"},
                {"start_beats": 1, "duration_beats": 1, "midi": 64,
                 "lyric": "la", "phoneme": "a"},
            ],
            "parameters": {"pitch": 1},
        }
        project = StudioProject.from_dict(legacy)
        self.assertEqual(len(project.tracks), 1)
        self.assertTrue(all(not note.effects for note in project.notes))
        self.assertFalse(project.master_effects)
        self.assertEqual(project.parameters["pitch"], 1)
        # and it still renders (2 beats @ 90 BPM @ 100 Hz = 133 samples)
        with patch("aroceze.studio.renderer.render_phrase",
                   return_value=np.zeros(50)):
            self.assertEqual(render_project(project, sr=100).size, 133)

    def test_legacy_string_track_ids_resolve_to_indices(self):
        legacy = {
            "format_version": 1,
            "title": "Ids",
            "tempo": 120,
            "notes": [
                {"start_beats": 0, "duration_beats": 1, "midi": 60,
                 "phoneme": "a", "track": "track-2"},
                {"start_beats": 1, "duration_beats": 1, "midi": 62,
                 "phoneme": "a", "track": "track-1"},
                {"start_beats": 2, "duration_beats": 1, "midi": 64,
                 "phoneme": "a", "track": 5},  # out of range -> clamped
            ],
            "parameters": {},
            "tracks": [
                {"name": "First", "effects": []},
                {"name": "Second", "effects": [
                    {"id": "saturation", "bypass": False, "params": {"drive": 30}},
                ]},
            ],
        }
        project = StudioProject.from_dict(legacy)
        self.assertEqual([note.track for note in project.notes], [1, 0, 1])
        self.assertEqual(len(project.tracks[1].effects), 1)
        project.validate()

    def test_unknown_effect_ids_are_dropped_leniently(self):
        project = StudioProject.from_dict({
            "format_version": 1,
            "title": "Hand edited",
            "tempo": 120,
            "notes": [{"start_beats": 0, "duration_beats": 1, "midi": 60,
                       "phoneme": "a",
                       "effects": [{"id": "does_not_exist"}]}],
            "parameters": {},
            "master_effects": [{"id": "reverb", "bypass": True, "params": {}}],
        })
        self.assertEqual(len(project.notes[0].effects), 0)
        self.assertEqual(len(project.master_effects), 1)
        self.assertTrue(project.master_effects[0].bypass)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class TestMainWindowEffectsWiring(unittest.TestCase):
    """The dock, inspector track combo and project must stay in step."""

    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from aroceze.studio import main_window

        self.mw = main_window
        self.window = main_window.StudioMainWindow()
        self.addCleanup(self._close_window)

    def _close_window(self):
        # Tests intentionally dirty the project; skip the save-changes
        # modal so offscreen cleanup never blocks on a dialog.
        self.window.dirty = False
        self.window.close()

    def test_track_combo_maps_note_track_to_its_index(self):
        window = self.window
        window.project.tracks.append(StudioTrack("Backing"))
        window._refresh_all()

        window.project.notes[0].track = 1
        window.select_note(0)
        self.assertEqual(window.track_combo.currentIndex(), 1)
        self.assertEqual(
            [window.track_combo.itemText(i)
             for i in range(window.track_combo.count())],
            ["Track 1", "Backing"],
        )

        # Editing through the combo writes the track index back.
        window.track_combo.setCurrentIndex(0)
        self.assertEqual(window.project.notes[0].track, 0)
        self.assertTrue(window.dirty)

    def test_adding_a_track_keeps_the_combo_pointing_at_the_note(self):
        window = self.window
        window.project.tracks.append(StudioTrack("Second"))
        window.project.notes[0].track = 1
        window.select_note(0)
        self.assertEqual(window.track_combo.currentIndex(), 1)

        # A panel-side "New track" refreshes the combo without losing
        # the selected note's track or firing a spurious edit.
        window.effects_panel.new_track_button.click()
        self.assertEqual(len(window.project.tracks), 3)
        self.assertEqual(window.project.notes[0].track, 1)
        self.assertEqual(window.track_combo.currentIndex(), 1)
        self.assertEqual(window.track_combo.count(), 3)

    def test_effects_dock_edits_all_three_levels(self):
        window = self.window
        panel = window.effects_panel
        panel.sync(window.project, 0)

        for editor, effect_id in (
            (panel.note_editor, "chorus"),
            (panel.track_editor, "compressor"),
            (panel.master_editor, "limiter"),
        ):
            editor.selector.setCurrentIndex(editor.selector.findData(effect_id))
            editor._add_effect()

        self.assertEqual([e.effect_id for e in window.project.notes[0].effects],
                         ["chorus"])
        self.assertEqual([e.effect_id for e in window.project.tracks[0].effects],
                         ["compressor"])
        self.assertEqual([e.effect_id for e in window.project.master_effects],
                         ["limiter"])
        self.assertTrue(window.dirty)

        # Removing and reordering through the UI hit the real chains.
        panel.note_editor._remove(0)
        self.assertEqual(len(window.project.notes[0].effects), 0)

        panel.track_editor._chain.add("saturation")
        panel.track_editor._rebuild()
        panel.track_editor._move(1, 0)
        self.assertEqual([e.effect_id for e in window.project.tracks[0].effects],
                         ["saturation", "compressor"])

    def test_selecting_a_note_repoints_the_note_editor(self):
        window = self.window
        window.add_note(0.0, 72)
        new_index = window.selected_note
        panel = window.effects_panel
        panel.sync(window.project, new_index)
        panel.note_editor.selector.setCurrentIndex(
            panel.note_editor.selector.findData("tremolo"))
        panel.note_editor._add_effect()
        self.assertEqual(len(window.project.notes[new_index].effects), 1)

        window.select_note(0)
        self.assertIs(panel.note_editor._chain, window.project.notes[0].effects)
        self.assertEqual(len(window.project.notes[0].effects), 0)
        # The other note's chain is untouched by re-selection.
        self.assertEqual(len(window.project.notes[new_index].effects), 1)

    def test_project_save_and_reload_from_the_window_keeps_effects(self):
        window = self.window
        panel = window.effects_panel
        panel.sync(window.project, 0)
        panel.master_editor.selector.setCurrentIndex(
            panel.master_editor.selector.findData("reverb"))
        panel.master_editor._add_effect()
        window.project.master_effects[0].set("wet", 55)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "window.aroceze"
            self.assertTrue(window._save_to(path))
            restored = StudioProject.load(path)

        self.assertEqual(restored.to_dict(), window.project.to_dict())
        self.assertEqual(restored.master_effects[0].get("wet"), 55)


if __name__ == "__main__":
    unittest.main()
