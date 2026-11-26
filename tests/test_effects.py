"""Tests for Studio effects, project persistence and the shared render path."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aroceze.effects import EffectChain, available_effects, create_effect
from aroceze.studio.project import StudioNote, StudioProject, StudioTrack
from aroceze.studio.renderer import render_project


EFFECT_IDS = {
    "reverb",
    "delay",
    "chorus",
    "flanger",
    "phaser",
    "tremolo",
    "vibrato",
    "parametric_eq",
    "compressor",
    "limiter",
    "noise_gate",
    "saturation",
    "distortion",
    "bitcrusher",
}


def _test_signal(sr=8000):
    t = np.arange(sr // 2, dtype=np.float64) / sr
    return 0.8 * np.sin(2 * np.pi * 440 * t)


class TestEffects(unittest.TestCase):
    def test_all_requested_effects_are_registered_and_deterministic(self):
        self.assertEqual({effect_id for effect_id, _ in available_effects()}, EFFECT_IDS)
        signal = _test_signal()
        original = signal.copy()
        for effect_id in sorted(EFFECT_IDS):
            with self.subTest(effect=effect_id):
                effect = create_effect(effect_id)
                result = effect.process(signal, 8000)
                repeated = effect.process(signal, 8000)
                self.assertEqual(result.shape, signal.shape)
                self.assertTrue(np.all(np.isfinite(result)))
                np.testing.assert_array_equal(result, repeated)
                np.testing.assert_array_equal(signal, original)

    def test_bypass_is_sample_exact_for_every_effect(self):
        signal = _test_signal()
        for effect_id in sorted(EFFECT_IDS):
            with self.subTest(effect=effect_id):
                effect = create_effect(effect_id)
                effect.bypass = True
                np.testing.assert_array_equal(effect.process(signal, 8000), signal)

    def test_parameter_changes_affect_each_effect(self):
        changes = {
            "reverb": ("wet", 0),
            "delay": ("mix", 0),
            "chorus": ("mix", 0),
            "flanger": ("mix", 0),
            "phaser": ("mix", 0),
            "tremolo": ("depth", 0),
            "vibrato": ("depth", 0),
            "parametric_eq": ("mid_gain", 12),
            "compressor": ("threshold", -60),
            "limiter": ("ceiling", -12),
            "noise_gate": ("threshold", -5),
            "saturation": ("drive", 0),
            "distortion": ("drive", 0),
            "bitcrusher": ("bits", 1),
        }
        signal = _test_signal()
        for effect_id, (parameter, value) in changes.items():
            with self.subTest(effect=effect_id):
                effect = create_effect(effect_id)
                before = effect.process(signal, 8000)
                effect.set(parameter, value)
                after = effect.process(signal, 8000)
                self.assertFalse(np.allclose(before, after, rtol=1e-7, atol=1e-9))

    def test_factory_presets_change_and_persist_parameter_values(self):
        effect = create_effect("reverb")
        effect.apply_preset("Small room")
        self.assertEqual(effect.get("size"), 30)
        self.assertEqual(effect.get("wet"), 20)
        restored = create_effect("reverb", effect.values)
        self.assertEqual(restored.values, effect.values)

    def test_chain_order_bypass_and_multiple_effects(self):
        signal = _test_signal()
        first = create_effect("tremolo", rate=2, depth=100)
        second = create_effect("saturation", drive=80)
        forward = EffectChain([first.copy(), second.copy()]).process(signal, 8000)
        reverse = EffectChain([second.copy(), first.copy()]).process(signal, 8000)
        self.assertFalse(np.allclose(forward, reverse))

        first.bypass = True
        chain = EffectChain([first, second])
        np.testing.assert_array_equal(
            chain.process(signal, 8000), second.process(signal, 8000)
        )


class TestEffectProjectPersistence(unittest.TestCase):
    def test_all_processing_levels_round_trip(self):
        project = StudioProject(
            notes=[
                StudioNote(
                    0, 1, 60, "a", "a", effects=EffectChain([
                        create_effect("chorus", depth=72),
                        create_effect("delay", feedback=42),
                    ]),
                )
            ],
            tracks=[
                StudioTrack("Lead", EffectChain([create_effect("parametric_eq")])),
                StudioTrack("Backing", EffectChain([create_effect("compressor")])),
            ],
            master_effects=EffectChain([create_effect("limiter", ceiling=-1.5)]),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "effects.aroceze"
            project.save(path)
            restored = StudioProject.load(path)

        self.assertEqual(restored.to_dict(), project.to_dict())
        self.assertEqual(len(restored.notes[0].effects), 2)
        self.assertEqual(len(restored.tracks[0].effects), 1)
        self.assertEqual(len(restored.tracks[1].effects), 1)
        self.assertEqual(len(restored.master_effects), 1)

    def test_legacy_projects_default_to_empty_chains(self):
        project = StudioProject.from_dict({
            "format_version": 1,
            "title": "Legacy",
            "tempo": 120,
            "notes": [{
                "start_beats": 0,
                "duration_beats": 1,
                "midi": 60,
                "phoneme": "a",
            }],
            "parameters": {},
        })
        self.assertEqual(len(project.notes[0].effects), 0)
        self.assertEqual(len(project.tracks[0].effects), 0)
        self.assertEqual(len(project.master_effects), 0)

    def test_chains_are_independent_between_notes_and_tracks(self):
        shared = EffectChain([create_effect("tremolo")])
        first = StudioNote(effects=shared)
        second = StudioNote(effects=shared)
        track = StudioTrack(effects=shared)
        first.effects[0].set("depth", 10)
        self.assertNotEqual(first.effects[0].get("depth"), second.effects[0].get("depth"))
        self.assertNotEqual(first.effects[0].get("depth"), track.effects[0].get("depth"))


class TestStudioEffectsRenderer(unittest.TestCase):
    @staticmethod
    def _render_signal(events, sr, expression):
        size = int(round(sum(event.duration for event in events) * sr))
        return 0.2 * np.sin(2 * np.pi * 100 * np.arange(size) / sr)

    def test_note_and_track_effects_are_independent_when_notes_overlap(self):
        notes = [
            StudioNote(0, 0.5, 60, "a", "a", track=0,
                       effects=EffectChain([create_effect("bitcrusher", bits=1)])),
            StudioNote(0, 0.5, 72, "i", "i", track=0),
        ]
        project = StudioProject(notes=notes)

        def pitch_dependent(events, sr, expression):
            size = int(round(sum(event.duration for event in events) * sr))
            return np.full(size, events[0].midi / 300.0)

        with patch("aroceze.studio.renderer.render_phrase", side_effect=pitch_dependent):
            effected = render_project(project, sr=100)
            notes[0].effects.clear()
            untouched = render_project(project, sr=100)

        np.testing.assert_allclose(effected, np.full(25, 72 / 300.0))
        np.testing.assert_allclose(untouched, np.full(25, (60 + 72) / 300.0))

    def test_track_chains_do_not_leak_between_tracks(self):
        project = StudioProject(
            notes=[
                StudioNote(0, 0.5, 60, "a", "a", track=0),
                StudioNote(0, 0.5, 72, "i", "i", track=1),
            ],
            tracks=[
                StudioTrack("Crushed", EffectChain([
                    create_effect("bitcrusher", bits=1),
                ])),
                StudioTrack("Clean"),
            ],
        )

        def pitch_dependent(events, sr, expression):
            size = int(round(sum(event.duration for event in events) * sr))
            return np.full(size, events[0].midi / 300.0)

        with patch("aroceze.studio.renderer.render_phrase", side_effect=pitch_dependent):
            audio = render_project(project, sr=100)
        np.testing.assert_allclose(audio, np.full(25, 72 / 300.0))

    def test_note_track_and_master_chains_run_in_order(self):
        project = StudioProject(
            notes=[StudioNote(
                0, 0.2, 60, "a", "a",
                effects=EffectChain([create_effect("bitcrusher", bits=6)]),
            )],
            tracks=[StudioTrack(
                effects=EffectChain([create_effect("saturation", drive=65)]),
            )],
            master_effects=EffectChain([
                create_effect("tremolo", rate=3, depth=80),
            ]),
        )
        source = self._render_signal(
            [type("Event", (), {"duration": 0.1})()], 1000, None
        )
        expected = project.notes[0].effects.process(source, 1000)
        expected = project.tracks[0].effects.process(expected, 1000)
        expected = project.master_effects.process(expected, 1000)

        with patch("aroceze.studio.renderer.render_phrase", return_value=source):
            rendered = render_project(project, sr=1000)
        np.testing.assert_allclose(rendered, expected, rtol=1e-7, atol=1e-9)

    def test_serial_effect_tails_are_all_reserved(self):
        project = StudioProject(
            notes=[StudioNote(
                0, 0.2, 60, "a", "a",
                effects=EffectChain([create_effect(
                    "delay", time=100, feedback=0, mix=100,
                )]),
            )],
            tracks=[StudioTrack(effects=EffectChain([create_effect(
                "delay", time=200, feedback=0, mix=100,
            )]))],
            master_effects=EffectChain([create_effect(
                "delay", time=300, feedback=0, mix=100,
            )]),
        )
        with patch("aroceze.studio.renderer.render_phrase",
                   return_value=np.ones(100, dtype=np.float64)):
            audio = render_project(project, sr=1000)
        self.assertEqual(len(audio), 700)

    def test_bypassed_note_effect_does_not_split_a_legato_phrase(self):
        bypassed = create_effect("reverb")
        bypassed.bypass = True
        project = StudioProject(notes=[
            StudioNote(
                0, 0.25, 60, "a", "a",
                effects=EffectChain([bypassed]),
            ),
            StudioNote(0.25, 0.25, 62, "i", "i"),
        ])
        with patch("aroceze.studio.renderer.render_phrase",
                   return_value=np.zeros(25)) as render:
            render_project(project, sr=100)
        self.assertEqual(render.call_count, 1)
        self.assertEqual(len(render.call_args.args[0]), 2)

    def test_project_render_is_repeatable_for_playback_and_export(self):
        project = StudioProject(
            notes=[StudioNote(0, 0.2, 60, "a", "a")],
            tracks=[StudioTrack(effects=EffectChain([
                create_effect("reverb", size=20, wet=25),
            ]))],
            master_effects=EffectChain([create_effect("limiter")]),
        )
        with patch("aroceze.studio.renderer.render_phrase",
                   side_effect=self._render_signal):
            playback_buffer = render_project(project, sr=1000)
            export_buffer = render_project(project, sr=1000)
        np.testing.assert_array_equal(playback_buffer, export_buffer)


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 is not installed")
class TestEffectsPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_chain_rows_follow_processing_order(self):
        from aroceze.studio.effects_panel import ChainEditor, EffectRow

        editor = ChainEditor("master")
        chain = EffectChain([
            create_effect("reverb"),
            create_effect("delay"),
        ])
        editor.set_chain(chain, "Master output")
        rows = [editor.body_layout.indexOf(row) for row in editor._rows]
        self.assertEqual(rows, sorted(rows))
        self.assertTrue(all(
            isinstance(editor.body_layout.itemAt(index).widget(), EffectRow)
            for index in rows
        ))

    def test_preset_selection_updates_effect_and_parameter_controls(self):
        from aroceze.studio.effects_panel import ChainEditor

        editor = ChainEditor("master")
        effect = create_effect("reverb")
        editor.set_chain(EffectChain([effect]), "Master output")
        row = editor._rows[0]
        preset_index = row.preset_selector.findData("Small room")
        row.preset_selector.setCurrentIndex(preset_index)
        self.assertEqual(effect.get("size"), 30)
        size_control = next(
            control for control in row.parameter_widgets
            if control.parameter.name == "size"
        )
        self.assertEqual(size_control.slider.value(), 20)

    def test_playback_and_export_use_the_same_rendered_effect_buffer(self):
        from aroceze.studio import main_window

        class FakePlayer:
            def stop(self):
                pass

            def setSource(self, source):
                pass

            def setAudioOutput(self, output):
                pass

            def play(self):
                pass

            def deleteLater(self):
                pass

        class FakeAudioOutput:
            def __init__(self, device, parent):
                pass

            def setVolume(self, value):
                pass

            def setMuted(self, muted):
                pass

            def deleteLater(self):
                pass

        class FakeDevice:
            def isNull(self):
                return False

        window = main_window.StudioMainWindow()
        self.addCleanup(window.close)
        window.player = FakePlayer()
        buffers = []
        rendered = np.linspace(-0.2, 0.2, 128)
        with tempfile.TemporaryDirectory() as directory:
            window.cache_dir = Path(directory)
            with patch.object(main_window, "render_project", return_value=rendered) as render, \
                    patch.object(main_window, "write_wav",
                                 side_effect=lambda path, audio, sr: buffers.append(audio.copy())), \
                    patch.object(main_window.QMediaDevices, "defaultAudioOutput",
                                 return_value=FakeDevice()), \
                    patch.object(main_window, "QAudioOutput", FakeAudioOutput), \
                    patch.object(main_window.QFileDialog, "getSaveFileName",
                                 return_value=(str(Path(directory) / "export.wav"), "WAV")), \
                    patch.object(main_window.QMessageBox, "information"):
                window.play_project()
                window.stop_project()
                window.export_wav()

        self.assertEqual(render.call_count, 2)
        self.assertEqual(len(buffers), 2)
        np.testing.assert_array_equal(buffers[0], buffers[1])


if __name__ == "__main__":
    unittest.main()
