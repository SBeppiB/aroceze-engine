"""ArocezeEngine: fully synthetic voice engine (no human recordings)."""

from .audio import read_wav, write_wav
from .dataset import DatasetSpec, TEXTURE_CONFIGS, full_spec, generate_dataset, small_spec
from .hybrid import render_hybrid_note, render_melody
from .dataset_v2 import generate_dataset_v2, plan_entries
from .evaluate import evaluate_all
from .phonemes import ALL_SYMBOLS, CONSONANT_SYMBOLS, PHONEMES, VOWEL_SYMBOLS
from .singing import Segment, render_phoneme, render_phrase
from .synth import render_note, render_vowel
from .validate import estimate_f0, validate_dataset, validate_dataset_v2
from .voice import AROCEZE, VOWELS, VoiceParams, note_to_freq

__version__ = "0.3.0"
__all__ = [
    "AROCEZE", "VOWELS", "VoiceParams", "note_to_freq",
    "render_vowel", "render_note", "render_hybrid_note", "render_melody",
    "read_wav", "write_wav",
    "DatasetSpec", "TEXTURE_CONFIGS", "small_spec", "full_spec",
    "generate_dataset", "validate_dataset", "estimate_f0",
    "Segment", "render_phrase", "render_phoneme",
    "PHONEMES", "ALL_SYMBOLS", "VOWEL_SYMBOLS", "CONSONANT_SYMBOLS",
    "generate_dataset_v2", "plan_entries", "validate_dataset_v2", "evaluate_all",
]
