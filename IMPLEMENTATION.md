# ArocezeEngine — Implementation Notes

> Fork of [ALIZARIN Engine](README.md). The original ALIZARIN mascot
> voice/character assets are **not** used; Aroceze voice identity is
> independently designed in `aroceze/voice.py`. Engine framework:
> LGPL-3.0 (see `.github/LICENSE`).

## Assessment (2026-11-06, pre-implementation)

Docs-only repo: README + 4 guides, 0 lines of code. Roadmap Phase 1
(texture kit → Pyo formant synth → hybrid script → 30–60 min dataset)
is unimplemented. Dependencies (Pyo/MeloTTS/DiffSinger/OpenUTAU) not
installed; environment has numpy, scipy, torch.

## Design decisions (simplest viable, §80/20)

1. **No Pyo.** Pyo has no easy wheel on Windows/Python 3.11; PortAudio
   + realtime server needed. numpy additive formant synthesis gives the
   same core idea (harmonic source × formant envelope) with zero new
   dependencies and deterministic output. Pyo can be revisited if
   offline numpy proves too slow for dataset generation.
2. **No MeloTTS/DiffSinger yet.** They are training frameworks, not
   synthesisers — they need 30–60 min of *our own* synthetic dataset
   first (roadmap 1.4). Build the dataset, then decide.
3. **Stdlib `wave` instead of soundfile/librosa.** One WAV flavour
   (16-bit PCM mono) is all we need; one less binary dep.
4. **`unittest` instead of pytest.** Zero installs, runs via
   `python -m unittest`; tests are pytest-compatible (TestCase classes).
5. **Aroceze ≠ ALIZARIN timbre.** Hand-set F1–F4 per vowel, base C4,
   5.6 Hz vibrato, breath/hum texture mix. Tune by listening, not by
   copying any human or mascot voice.

## Milestone 1 — implemented (this change)

| File | What |
|---|---|
| `aroceze/voice.py` | Aroceze identity: vowels a/e/i/o/u (F1–F4), `VoiceParams`, `note_to_freq` |
| `aroceze/synth.py` | Additive formant synth: pitch glide + vibrato, ADSR, spectral tilt |
| `aroceze/texture.py` | Seeded procedural breath/hum/static (RL 1.1) |
| `aroceze/hybrid.py` | Formant + texture hybrid note + melody renderer (RL 1.3) |
| `aroceze/audio.py` | WAV read/write, normalize, mix |
| `tests/test_aroze.py` | 12 unittest tests (F0 tracking, vowel spectra, determinism, WAV roundtrip) |
| `examples/render_demo.py` | Emits `output/aroceze_scale.wav` + per-vowel notes |
| `pyproject.toml` | Package metadata, deps = `numpy` only |

Run:

```sh
python -m unittest discover -s tests -v
python examples/render_demo.py --output output
```

## Milestone 2 — implemented

| File | What |
|---|---|
| `aroceze/dataset.py` | Deterministic generator: vowel × MIDI × duration × texture × seed → `wav/`, `metadata.jsonl`, `summary.json`; incremental (per-file writes, skip-if-exists) |
| `aroceze/validate.py` | Validation: readable, sr/channel consistency, finite, non-silent, metadata≡audio, pitch within 100 cents (FFT autocorr, target-guided ±200c), SHA-256 dedupe |
| `tests/test_dataset.py` | 11 tests: generation, metadata, validation failure modes, determinism, incremental skip |
| `examples/generate_dataset.py` | `--preset small\|full --output DIR [--validate] [--overwrite]` |

Presets: `small` = 3 pitches × 5 vowels × 0.5 s × clean = 15 files/7.5 s.
`full` = MIDI 55–79 × 5 vowels × {0.5,1,2} s × {clean,breath,rich} × seeds {0,1,2} = **2625 files, 51.0 min audio**, generated in **173.3 s** (15.2 files/s) and validated clean (max pitch error 23 cents). Estimated: **30 min ≈ 102 s, 60 min ≈ 204 s**.

Seeds only vary where noise exists: noiseless textures collapse to one seed, otherwise extra seeds would be byte-identical duplicates.

## Milestone 3 — implemented

| File | What |
|---|---|
| `aroceze/phonemes.py` | 20 phonemes: 5 vowels + m,n,s,z,f,v,l,r,h + p,b,t,d,k,g, each as (voiced, noise weights, burst band, formants, RMS gain) |
| `aroceze/singing.py` | Continuous renderer: one phase accumulator per phrase, F0/formant/trajectory crossfades (coarticulation), plosive closure+burst, `Segment(phoneme, midi, duration, velocity, pitch_offset)` |
| `tests/test_singing.py` | 16 tests: all phonemes, invalid sequences, transitions, pitch/duration/velocity, determinism, WAV, phrase |
| `examples/render_phonemes.py` | 24 demo WAVs: isolated phonemes, syllables, phrase, old-vs-new scale |

Design: `render_phrase` uses one glottal phase for the whole phrase (pitch glides, no per-note restart), cosine-crossfades formants/voicing/noise across configurable `transition`/`glide` windows, shapes plosive closure (45%) + band-limited release burst, FFT-shapes fricative noise (fixed gains preserve velocity). Loudness gains were measured per-phoneme (non-plosive RMS ratio now 1.42).

Run:

```sh
py -3 -m unittest discover -s tests -v        # 50 tests
py -3 examples/render_phonemes.py --output output/phonemes
py -3 examples/evaluate_quality.py --output output/eval
py -3 examples/generate_dataset_v2.py --preset full --output dataset_v2_full --validate
```

## Milestone 4 — implemented

**Audit + evaluation** (`aroceze/evaluate.py`, `examples/evaluate_quality.py` → `output/eval/` + `eval_summary.json`):

| Finding | Before | After |
|---|---|---|
| Vowel RMS spread across pitches (F0×formant resonance) | 3.1× | **1.36×** |
| Voiceless plosive closure/burst ratio | 2.1× | **~30×** (closure 0–20% ≈ 0.006 RMS) |
| Pitch stability (windows @60/72/79) | ±0.5% | unchanged (excellent) |
| Repeat centroid spread | ±60 Hz | unchanged |

Metrics are signal-level, **not** listening evaluation. Improvements
(measured, §3): per-event **pitch-dependent power compensation**
(formant-harmonic power normalised to A4, clamped 0.25–3.0 — spread
3.1→1.36×); texture breath/hum/static **gated by voicing** (closures
stay quiet; retains `VoiceParams` semantics); burst window 4σ→3σ;
transition/glide capped to 35%/45% of shortest segment (C–V core
retained). Back-compat: APIs unchanged, all prior 39 tests pass.

**Dataset V2** (`aroceze/dataset_v2.py`, `validate_dataset_v2`,
`examples/generate_dataset_v2.py`): deterministic timed-event samples
— isolated/V-C/C-V/syllable/multi-note/phrase — with per-event
start/end frames, MIDI+offset, velocity, texture, seed. `small`=18
files/0.19 min (validates 1.4s), `full`=**492 files/4.51 min** in
40.2s (12.2 f/s, est. 30min≈4.5min), validated clean (max pitch
error 14.7 cents, no dupes). Coverage gate: full preset has **no
missing phonemes/pairs**; validated that isolated unvoiced items are
pitch-independent (one pitch only — earlier repeats were duplicates).

**DiffSinger**: see `DIFFSINGER_ASSESSMENT.md`. Headline: upstream
config 24 kHz (ours 22 050) + TextGrid/MIDI + GT durations (V2 has
these exactly), single-speaker trivial, pretrained NSF-HiFiGAN
reusable — but GPU absent (torch CPU-only), env mismatch (3.8-era),
scale missing (need hours of phrasal data), converter missing. First
experiment recommended: FFT-Singer smoke test at 24 kHz, then
DiffSinger.

## What's *not* done yet

- Roadmap 2.1–2.3: MeloTTS / DiffSinger / OpenUTAU training — untested, blocked on dataset. Dataset is generation-validated; it is **not** yet proven training-ready (no training run yet).
- Speech synthesis, FastAPI server, RVC hybrid workflow.
- Listening QA: no human ears in this environment; quality is judged by tests + spectral checks only.

## Known limitations

- Additive harmonics are CPU-bound (~0.06× audio duration, measured) but fine for 60-min datasets (~3–4 min wall).
- Phoneme model is procedural formant+noise: consonants are approximations (no linguistic realism, no intelligible-speech claim); static per-event targets with boundary crossfades, no prosody/rhythm beyond explicit durations.
- No loudness/RMS calibration across notes; peak-normalised only.
