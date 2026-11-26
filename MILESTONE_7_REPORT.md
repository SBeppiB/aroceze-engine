# Aroceze Engine — Milestone 7 Report: Unvoiced-Safe DiffSinger Binarizer

## 1. Original problem

DiffSinger's acoustic binarizer (`external/DiffSinger/preprocessing/acoustic_binarizer.py`,
`process_item()`) extracts ground-truth F0 with parselmouth and skips any item
whose F0 is entirely unvoiced (`uv.all()` → `return None`). For Aroceze's
synthetic data this silently discarded ~24 isolated unvoiced-consonant items
(p, t, k, s, f, h, and unvoiced variants), so those phonemes never appeared
in the trainable set even though they are present in metadata.

## 2. Root cause

- `get_pitch_parselmouth` (`utils/binarizer_utils.py`) returns `uv = (f0 == 0)`.
- With `interp_uv=True` (base default) unvoiced frames inside mixed items are
  interpolated to nonzero F0; an item is dropped only when every frame is
  unvoiced.
- Isolated unvoiced consonants produce all-zero F0 → `uv.all()` true → drop.
- Downstream (model, loss, inference) conditions on F0; F0 = 0 is the standard
  unvoiced marker (`modules/fastspeech/acoustic_encoder.py`:
  `f0_mel = (1 + f0 / 700).log()` → 0 for F0 = 0), so zero F0 is safe and
  is not an artificial pitch value.

## 3. Implementation details

Created `aroceze/diffsinger_binarizer.py` defining
`UnvoicedSafeAcousticBinarizer(AcousticBinarizer)` that overrides `process_item`:

- Extracts F0 with `interp_uv=False` (no interpolated artificial pitch; unvoiced
  frames become 0).
- If `uv.all()`: sets `gt_f0` to a zero array (unvoiced marker) and continues
  building mel/mel2ph/tokens instead of returning `None`.
- Otherwise preserves the voiced F0 values unchanged.
- Phoneme alignment (`mel2ph` from GT `ph_dur`), durations, and metadata are
  untouched. `need_energy`/breathiness/voicing/tension branches retained.

Upstream DiffSinger checkout is unmodified. Selected via `binarizer_cls` in the
config.

## 4. Files created or modified

- Created: `aroceze/diffsinger_binarizer.py`
- Created: `tests/test_diffsinger_binarizer.py` (3 tests, skip when DiffSinger
  not importable)
- Created: `tmp/diffsinger_config/m7.yaml`, `tmp/diffsinger_binary_m7/`
  (scratch artifacts, not tracked source)

No existing source files modified.

## 5. Tests executed and results

- `tests/test_diffsinger_binarizer.py`: 3/3 PASS (venv with DiffSinger on path);
  skips cleanly (3 skipped) in the default `.venv`.
- Binarization smoke (m7 config): PASS — 0 "empty gt f0" skips; train items
  491 (was 467); 24 all-zero-F0 items preserved.
- Spot check: unvoiced item has tokens + mel2ph length == mel length == f0
  length; f0 all zero.
- Training smoke (m7 config, 3 steps): PASS — `aux_mel_loss` ~0.14,
  `mel_loss` ~0.94, `val_loss` ~1.20, all finite; checkpoints
  `model_ckpt_steps_2/3.ckpt` saved. No NaN/inf or pitch-corruption warnings.
- Existing tests: `tests.test_diffsinger` (6) + `tests.test_dataset_v2` (11)
  still PASS.

## 6. Before/after comparison

| Metric | Before (base binarizer) | After (unvoiced-safe) |
|---|---|---|
| "empty gt f0" skips | ~24 | 0 |
| train items | 467 | 491 |
| all-zero F0 items in train | 0 | 24 |
| voiced F0 items | 467 | 467 |
| training losses | finite | finite |

## 7. Remaining limitations

- The override duplicates `process_item` (~150 lines); must be re-synced if
  DiffSinger's binarizer changes.
- `interp_uv=False` means mixed items now have F0 = 0 on unvoiced frames rather
  than interpolated pitch. This is more consistent with the no-artificial-F0
  philosophy and with inference (where unvoiced frames are 0), but differs from
  DiffSinger's default preprocessing; a small ablation is still warranted.
- No listening QA yet; whether F0 = 0 frames train correctly is verified only
  by finite losses, not by audio quality.
- Dataset still Stage A (4.5 min); consonant coverage is now preserved but
  scale remains the next blocker.

## 8. GO/NO-GO recommendation for Milestone 8

**GO** — proceed to Milestone 8 (Stage B dataset expansion). The unvoiced-safe
binarizer is verified end-to-end (binarization + training smoke + checkpoint),
preserves voiced F0, and introduces no artificial pitch. The remaining work is
dataset scale, which Milestone 8 addresses.
