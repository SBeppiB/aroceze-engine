# Aroceze Engine — Milestone 6 Plan: Training Readiness

Investigation + planning only. No full training, no code changes, no downloads.

## 0. Verified starting state

- Aroceze Engine v0.3.0; Dataset V2 `full` preset: 492 files, 270.8 s (4.51 min),
  20 phonemes, 75 CV + 75 VC pairs (all 15 consonants × 5 vowels each way),
  5 multi-note, 16 phrases; no missing phonemes/pairs; max pitch error ≤ 14.7 cents;
  no duplicate WAVs (SHA-256). Source: `dataset_v2_full/summary.json`.
- DiffSinger checkout: `external/DiffSinger` (OpenVPI maintained), 44.1 kHz,
  acoustic config. Vocoder checkpoint dir contains only `.gitkeep`.
- Smoke training verified (Milestone 5): 3 steps, finite losses, checkpoint reload OK.

---

## Workstream 1 — Vocoder

### 1.1 Supported architectures

`modules/vocoders/registry.py` registers exactly two vocoders:

- `NsfHifiGAN` (`modules/vocoders/nsf_hifigan.py`) — loads a checkpoint via
  `modules/nsf_hifigan/models.load_model(model_path)`; requires `vocoder_ckpt`
  to point to an existing file or raises `FileNotFoundError`. Validates mel
  params (sampling_rate, num_mels, n_fft, win_size, hop_size, fmin, fmax) and
  uses NSF-HiFiGAN (harmonic + noise) conditioned on mel + F0.
- `DDSP` (`modules/vocoders/ddsp.py`) — loads a TorchScript model
  (`torch.jit.load`) plus a sibling `config.yaml`; requires `vocoder_ckpt`
  to exist. Uses pc-ddsp (harmonic/noise additive). `to_device` is a no-op;
  device fixed at construction.

Both require a pre-existing checkpoint file. Neither can be used out of the box.

### 1.2 Expected configuration

- Config keys: `vocoder` (name or dotted class), `vocoder_ckpt` (path).
- Acoustic config defaults: `vocoder: NsfHifiGAN`,
  `vocoder_ckpt: checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt`,
  `audio_sample_rate: 44100`, `audio_num_mel_bins: 128`, `hop_size: 512`,
  `fft_size: 2048`, `win_size: 2048`, `fmin: 40`, `fmax: 16000`,
  `mel_base: 'e'`.
- `BaseVocoder` interface: `spec2wav_torch(mel, **kwargs)` with optional `f0`,
  `spec2wav(mel, **kwargs)`, `to_device`, `get_device`.

### 1.3 Checkpoint availability

- `external/DiffSinger/checkpoints/` contains only `.gitkeep`. No NSF-HiFiGAN
  or DDSP checkpoint is present anywhere in the repo. Confirmed by filesystem
  search (Milestone 5).
- `docs/BestPractices.md` §Vocoders points to the "DiffSinger Community
  Vocoders Project" (pre-trained universal NSF-HiFiGAN, ~50 MB) and the
  `SingingVocoders` training repo for fine-tuning, plus pc-ddsp for a
  self-trained DDSP vocoder.

### 1.4 Synthetic-only feasibility

- The community NSF-HiFiGAN vocoder is pre-trained on human singing data. Using
  it would introduce a human-derived pretrained model and violate the
  synthetic-only philosophy. **Not allowed under constraints.**
- DDSP (pc-ddsp) is a small additive model that can be trained from scratch on
  Aroceze synthetic audio. This is the compliant path, but requires:
  - Cloning the `pc-ddsp` repository (not present; would be a new external
    dependency, needs approval).
  - A DDSP training run on the synthetic dataset (hours of compute; exact
    cost unknown, pc-ddsp not installed).
  - Producing a TorchScript `model.pt` + `config.yaml` matching the 44.1 kHz /
    128-mel / 512-hop config.

### 1.5 Data and compute requirements

- Acoustic training itself does **not** require a vocoder. `val_with_vocoder`
  can be set `false` (verified in Milestone 5 smoke run). The acoustic model
  trains on mel-spectrograms directly. So full acoustic training can proceed
  without any vocoder; only TensorBoard audio plots and waveform inference are
  lost.
- Vocoder is only needed for: (a) `val_with_vocoder=true` validation audio,
  (b) `scripts/infer.py` waveform output. Mel-level inference/inspection
  remains possible without it.
- If a DDSP vocoder is later trained: training data = the same synthetic WAVs
  (44.1 kHz resampled), compute ≈ small (pc-ddsp is lightweight, hours on CPU
  or a single GPU). Not quantified here; needs pc-ddsp installation (approval).

### 1.6 Options and trade-offs

| Option | Compliant? | Effort | Outcome |
|---|---|---|---|
| A. Proceed with acoustic training, `val_with_vocoder=false` | Yes | None | Full acoustic model; no waveform inference locally. |
| B. Train pc-ddsp DDSP vocoder on synthetic data | Yes | Clone pc-ddsp + hours compute | Waveform inference; extra milestone. |
| C. Use community NSF-HiFiGAN checkpoint | No (human-derived) | Download | Blocked by constraints. |

**Recommendation:** Option A now; Option B as a later, separately approved
milestone. Option C rejected.

---

## Workstream 2 — Unvoiced phonemes

### 2.1 Exact discard point

`external/DiffSinger/preprocessing/acoustic_binarizer.py`, `process_item()`:

```python
pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=self.device)
gt_f0, uv = pitch_extractor.get_pitch(
    waveform, samplerate=hparams['audio_sample_rate'], length=length,
    hop_size=hparams['hop_size'], f0_min=hparams['f0_min'], f0_max=hparams['f0_max'],
    interp_uv=True
)
if uv.all():  # All unvoiced
    print(f'Skipped ...: empty gt f0')
    return None
processed_input['f0'] = gt_f0.astype(np.float32)
```

With `pe: parselmouth` (our smoke config), `get_pitch_parselmouth` returns
`uv = (f0 == 0)` and, because `interp_uv=True`, unvoiced frames inside a
mixed item are interpolated to a nonzero F0. An item is discarded only when
**every** frame is unvoiced (`uv.all()`). This is why isolated unvoiced
consonants (p, t, k, s, f, h, and unvoiced variants) are dropped, while
phrases containing any voiced content survive.

### 2.2 Upstream trace

- Dataset V2 generation (`aroceze/dataset_v2.py` `plan_entries`): voiceless
  phonemes are rendered at a single pitch (MIDI 69) but the synthesiser
  (`aroceze/singing.py`) sets `voiced=0` and `amp_scale` includes `voiced_traj`,
  so the audio is effectively unvoiced noise. The metadata still records
  `midi` and `freq_hz` for every event, including unvoiced ones.
- Export (`aroceze/diffsinger.py`): copies phoneme + `duration_s` into
  `ph_seq`/`ph_dur`; does not export F0 (DiffSinger derives F0 from audio).
  No discard here.
- F0 extraction (`utils/binarizer_utils.py` `get_pitch_parselmouth`): returns
  all-zero F0 for unvoiced audio; `uv.all()` true → discard in binarizer.
- Binarization (`basics/base_binarizer.py` `process_dataset`): `postprocess`
  skips `None` returns, so the item is absent from `train.data`/`valid.data`
  and from `lengths`/`names` metadata.
- Training representation: acoustic model consumes `f0` per frame as
  conditioning. DiffSinger convention for unvoiced frames is F0 = 0 (the
  binarizer's `uv` mask is not stored in the acoustic item; only `f0` is).
  Interpolated F0 (`interp_uv=True`) is DiffSinger's default choice for
  mixed segments.

### 2.3 Why discarding is wrong for us

Aroceze deliberately renders unvoiced consonants as distinct phonemes with
their own noise spectra. Dropping them means the trained model never sees
those phoneme tokens in isolation, and the coverage check passes only because
the phonemes appear in `ph_seq` metadata — not in the trainable data. This
weakens consonant quality and is the reason the smoke binarization logged ~30
"empty gt f0" skips.

### 2.4 Recommended smallest correct solution

Do **not** assign a synthetic pitch to unvoiced phonemes. Instead, treat F0 = 0
as the standard unvoiced marker (not an artificial pitch value):

- Create an Aroceze-side custom binarizer subclass of
  `AcousticBinarizer` (e.g. `aroceze/diffsinger_binarizer.py`) that overrides
  `process_item` to:
  - Run parselmouth F0 extraction with `interp_uv=False` (or keep True for
    mixed items).
  - If `uv.all()`: set `gt_f0` to a zero array of the right length (the
    unvoiced marker) instead of returning `None`, and continue building
    `mel`, `mel2ph`, `tokens`, etc.
  - Otherwise proceed as the base implementation.
- Register/use it via `binarizer_cls` in the smoke/full config (no change to
  the external checkout).
- This keeps unvoiced items in the trainable set with F0 = 0, consistent with
  DiffSinger's own convention for unvoiced frames, and requires no
  modification to DiffSinger.

Trade-offs:
- Pro: minimal, compliant, preserves consonant coverage, no artificial pitch.
- Con: a copy of ~150 lines of `process_item` must be maintained; if
  DiffSinger's binarizer changes, the override must be re-synced. Mitigation:
  delegate to `super().process_item` for the voiced case and only special-case
  the `uv.all()` branch — but `super()` returns `None` there, so the override
  must reimplement the tail. Acceptable for a thin wrapper.

Alternative (rejected): keeping `interp_uv=True` and assigning a neutral pitch
to unvoiced items — violates "no artificial F0".

### 2.5 Acceptance criteria (future milestone)

- Binarization of the full Dataset V2 produces **zero** "empty gt f0" skips.
- `train.data` item count increases by the number of previously skipped
  unvoiced items (≈30 in the current full preset).
- Every unvoiced item has an all-zero `f0` array; voiced items unchanged.
- Existing `tests/test_diffsinger.py` still pass; add a test asserting the
  custom binarizer does not skip an all-unvoiced WAV.

---

## Workstream 3 — Dataset scale

### 3.1 Current coverage (Dataset V2 `full`)

From `dataset_v2_full/summary.json`:

- Files: 492, audio: 270.8 s (4.51 min), generation wall: 40.2 s.
- By kind: isolated 96, cv 150, vc 150, syllable 75, multi 5, phrase 16.
- Phoneme events: vowels ~93–109 each; consonants ~29–37 each. No missing
  phonemes or pairs.
- Pitch: voiced isolated at MIDI 60/69/72; unvoiced at 69 only; CV/VC at
  60/69; syllables fixed (consonant 60, vowel 64); multi-note per vowel
  60/62/64/67/69/72; phrases fixed shapes at 60/62/64/67/69.
- Textures: clean + breath only (2). Seeds: 0 (clean) and 1 (breath).
- Velocities: all 1.0. Durations: fixed per kind.
- Validation: max pitch error 14.7 cents, no duplicate WAVs.

### 3.2 What is missing for training

1. **Audio volume**: 4.5 min is ~10× below the ~30–60 min minimum DiffSinger
   needs for a stable single-speaker model; 492 items but many are 0.4 s.
2. **Pitch range**: voiced coverage only 3 pitch levels (60/69/72). Dataset V1
   covered MIDI 55–79. Need at least 5–7 distinct pitches across the singing
   range to generalize.
3. **Phrasal diversity**: only 8 phrase shapes × 2 textures = 16 files
   (3.3% of data). Prosody, rhythm, and pitch contour variation are thin.
4. **Texture variety**: no `rich`/`static` textures (V1 had clean/breath/rich).
5. **Duration variety**: fixed durations per kind; no short/long variants.
6. **Velocity dynamics**: all 1.0; no soft/loud contrast.
7. **Longer phrases**: no multi-second utterances; max phrase ~1.7 s.

### 3.3 Would more synthetic examples add diversity?

Yes, but only if variation is injected along the axes above. Simply re-seeding
the same plans would produce near-duplicate audio (the dedupe gate would catch
byte-identical files, and near-duplicates add no information). Meaningful
diversity requires new plan dimensions: pitch levels, textures, durations,
velocities, phrase shapes.

### 3.4 Staged expansion target

| Stage | Audio target | Files (est.) | Key additions |
|---|---|---|---|
| A (done) | 4.5 min | 492 | smoke/coverage validation |
| B | ~30 min | ~3,000–4,000 | pitch range 55–79 (5–7 levels), rich/static textures, variable durations, 20+ phrase shapes, velocity variation |
| C | ~60 min | ~6,000–8,000 | longer phrases, more pitch contours, additional seeds where noise varies |
| D (optional) | 2+ h | — | only if quality plateau after C |

Rationale: DiffSinger community practice is 30 min minimum for a usable voice,
60 min for quality. Stage B is the first milestone worth training on.

### 3.5 Validation to avoid redundancy

- Coverage gates (already in `dataset_v2.py` + `validate.py`): no missing
  phonemes, no missing CV/VC pairs, pitch ≤ 100 cents (target 20), no
  duplicate WAVs (SHA-256).
- Add for Stage B: (a) pitch histogram per phoneme (ensure all levels used),
  (b) duration histogram, (c) texture balance, (d) phrase length distribution.
- Determinism: same preset + seed → byte-identical (already guaranteed).
- Human listening QA for Stage B onward (no human ears in current env; must be
  scheduled).

### 3.6 Estimated compute

- Generation: measured 12.2 files/s, 40 s for 4.5 min → ~9 min wall for 60 min
  audio (Stage C). Stage B (~30 min) ≈ 4.5 min generation.
- Binarization: 258 s for 4.5 min audio (4.5 min wall per audio minute) →
  Stage B ~2.25 h, Stage C ~4.5 h. (Binarization is the bottleneck; run once.)
- Training: acoustic model 3.3 M params; measured ~0.1–0.17 it/s on the
  smoke GPU run (batch 8, with validation every step). For 100 k steps
  (DiffSinger default `max_updates`): ≈ 7–12 days single GPU. With
  `val_check_interval` raised to a sane value (e.g. 1000) and batch tuning,
  likely 5–8 days. Must be run unattended; checkpoint every `val_check_interval`.
- Vocoder (if Stage B+): pc-ddsp training hours (unquantified; needs pc-ddsp).

### 3.7 Acceptance criteria (future milestones)

- M7 (custom binarizer): zero unvoiced skips; tests pass; binarization of full
  V2 succeeds.
- M8 (dataset Stage B): ≥ 30 min audio, no missing phonemes/pairs, pitch
  ≤ 20 cents, no duplicates, deterministic regeneration, listening QA sign-off.
- M9 (vocoder, optional, approved): DDSP checkpoint produced from synthetic
  data; mel→wav roundtrip verified; `val_with_vocoder=true` smoke passes.
- M10 (full training, approved): acoustic training reaches `max_updates` or
  convergence with finite losses and saved checkpoints; no NaN; reproducible
  from a documented config.

---

## 4. Recommended implementation order

1. M7 — custom unvoiced-safe binarizer (smallest, unblocks consonant
   coverage; no new data).
2. M8 — Stage B dataset expansion (30 min) with the new pitch/texture/duration
   dimensions; validate with extended gates.
3. M9 — DDSP vocoder training on synthetic data (separately approved; enables
   waveform inference).
4. M10 — full acoustic training run (separately approved; days of compute).

Do not skip M7 before M8: training on a voiced-only subset would bake in the
consonant gap.

## 5. Remaining uncertainties

- Whether `interp_uv=True` (DiffSinger default) is preferable to `False` for
  mixed segments; affects how unvoiced frames inside phrases are represented.
  Needs a small ablation (not done).
- Exact pc-ddsp training cost and data requirements (pc-ddsp not installed;
  cannot verify without approval to clone).
- Whether 30 min (Stage B) is sufficient for this synthetic voice or whether
  Stage C (60 min) is needed before quality is acceptable; unknown until
  listening QA.
- Whether the acoustic model's F0 conditioning handles F0 = 0 frames correctly
  for unvoiced consonants; the model has never been trained on such data in
  this repo. To be verified in M7 smoke training.
- DiffSinger's `pe: parselmouth` F0 accuracy on synthetic audio (measured max
  14.7 cents in V2 validation, but that is Aroceze's own FFT autocorr, not
  parselmouth). Could affect training targets.
- Hardware: single GPU assumed; multi-GPU strategy (NCCL) not tested. The
  smoke run used 1 GPU.
