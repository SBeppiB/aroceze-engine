# Aroceze Engine — Milestone 5 Report: DiffSinger Bridge

Date: 2026-11-26 (verified in-session)
Goal: compatibility verification of the existing synthetic Dataset V2 against the
actual DiffSinger (OpenVPI) training pipeline. Not full training.

## 1. Files inspected

- `AGENTS.md` — not present in repo.
- `IMPLEMENTATION.md` — milestones 1–4 status, known limitations.
- `DIFFSINGER_ASSESSMENT.md` — prior (2026-11-06) assessment against the
  OpenVPI checkout.
- `aroceze/diffsinger.py` — existing Dataset V2 → DiffSinger raw-data exporter.
- `aroceze/dataset_v2.py`, `aroceze/validate.py`, `aroceze/phonemes.py`.
- `tests/test_diffsinger.py`, `tests/test_dataset_v2.py`.
- `examples/export_diffsinger_dataset.py`.
- `pyproject.toml`.
- DiffSinger checkout `external/DiffSinger` (OpenVPI maintained version):
  - `configs/base.yaml`, `configs/acoustic.yaml`, `configs/variance.yaml`,
    `configs/templates/*`.
  - `scripts/binarize.py`, `scripts/train.py`, `scripts/infer.py`.
  - `preprocessing/acoustic_binarizer.py`, `basics/base_binarizer.py`,
    `basics/base_task.py`.
  - `utils/hparams.py`, `utils/phoneme_utils.py`.
  - `training/acoustic_task.py`.
  - `dictionaries/opencpop-extension.txt`, `checkpoints/` (only `.gitkeep`).
- Environments: project `.venv` (Python 3.11.9) and
  `external/diffsinger-venv` (Python 3.11.15).

## 2. Files changed

- None in the Aroceze source tree. The existing exporter (`aroceze/diffsinger.py`)
  and tests already implement the bridge; no code modification was required.
- Scratch artifacts created outside the repo's tracked source:
  `tmp/diffsinger_raw/` (exported raw data), `tmp/diffsinger_binary/` (binarized
  data), `tmp/diffsinger_config/smoke.yaml` (smoke config), and
  `external/DiffSinger/checkpoints/smoke/` (training output).
- This report file: `MILESTONE_5_REPORT.md`.

## 3. Commands executed

- `python examples/export_diffsinger_dataset.py --input dataset_v2_full --output tmp/diffsinger_raw`
  → `{"files": 492, "output_dir": ".../tmp/diffsinger_raw"}`.
- DiffSinger binarization:
  `python scripts/binarize.py --config .../smoke.yaml` (run with
  `PYTHONPATH=aroceze-engine;external/DiffSinger`).
  → completed: train 491 entries processed (many unvoiced items skipped as
  "empty gt f0"), train total duration 258.83 s; valid 1 entry.
- DiffSinger training (smoke):
  `python scripts/train.py --config .../smoke.yaml --exp_name smoke`
  → 3 training steps, finite losses, 2 checkpoints saved.
- Checkpoint reload check:
  `torch.load('checkpoints/smoke/model_ckpt_steps_3.ckpt')` → `global_step=3`,
  `epoch=0`, state_dict present.
- Tests: `python -m unittest tests.test_diffsinger tests.test_dataset_v2`
  → 17 tests, OK.

## 4. Tests and results

- `tests/test_diffsinger.py` (6 tests): PASS.
- `tests/test_dataset_v2.py` (11 tests): PASS.
- DiffSinger binarization: PASS (no `BinarizationError`; all 20 Aroceze
  phonemes present in metadata).
- DiffSinger training smoke: PASS — 3 steps, `aux_mel_loss` ~0.13–0.17,
  `mel_loss` ~0.94–1.34, `val_loss` ~1.24, all finite; no NaN/inf.

## 5. Dataset compatibility findings

- DiffSinger's actual maintained (OpenVPI) checkout uses **44.1 kHz** audio
  (not 24 kHz as in the older original and in the prior assessment). Aroceze
  generates at 22,050 Hz. **No native resampling/regeneration is required**:
  the acoustic binarizer resamples source WAVs to the configured rate via
  librosa during binarization. Audio is copied unchanged by the exporter.
- Raw format required: `raw_data_dir/wavs/*.wav` + `transcriptions.csv` with
  columns `name`, `ph_seq`, `ph_dur` (space-separated phonemes/durations in
  seconds). The existing exporter produces exactly this.
- Phoneme coverage: Aroceze has 20 symbols (5 vowels + 15 consonants). DiffSinger
  requires `AP` and `SP` tokens; the exporter appends them as zero-duration
  tokens. All 20 Aroceze symbols are registered via `extra_phonemes` in the
  smoke config; the empty dictionary file is sufficient.
- **Blocker/limitation — unvoiced items**: DiffSinger's acoustic binarizer
  extracts ground-truth F0 via parselmouth and skips any item whose F0 is
  entirely unvoiced (`uv.all()`). This silently drops all isolated unvoiced
  consonant items (p, t, k, s, f, h, and unvoiced variants) from the training
  set. Voiced items and V-C/C-V/syllable/phrase entries that contain voiced
  content survive. The synthetic inventory is preserved in metadata, but the
  trainable subset is voiced-only. This is a real compatibility constraint for
  any future full training.
- Pitch/timing/event detail beyond per-phoneme durations cannot be represented
  in DiffSinger's raw CSV format; only `ph_seq` + `ph_dur` are consumed. Pitch
  is re-derived from audio by the binarizer. Event-level velocity/offset
  information is not carried into training.
- GT durations from Dataset V2 are used directly (`ph_dur`), satisfying
  DiffSinger's GT-duration requirement.

## 6. Environment compatibility findings

- Usable training environment: `external/diffsinger-venv` (Python 3.11.15):
  - PyTorch 2.4.1+cu124, **CUDA available** (GPU present).
  - librosa 0.9.2, Lightning 2.3.3, h5py 3.11.0, pyworld 0.3.4,
    parselmouth available, numpy 1.26.4.
- Project `.venv` (Python 3.11.9): has numpy 2.4.6 + aroceze, no torch/PySide6
  (studio tests fail there); not suitable for DiffSinger.
- Global `python` (3.11.15): no numpy/torch; not usable.
- DiffSinger's `requirements.txt` (librosa, Lightning, h5py, parselmouth,
  pyworld) is satisfied by `diffsinger-venv`. No installation was performed.
- Vocoder checkpoint: **none present** (`checkpoints/` contains only `.gitkeep`).
  The acoustic config references `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt`,
  which does not exist. `val_with_vocoder` was set to `false` for the smoke run;
  waveform inference remains blocked without a vocoder checkpoint.
- RMVPE pitch-extractor checkpoint also absent, but `pe: parselmouth` avoids
  the need for it.

## 7. Smoke-test results

1. Dataset conversion: PASS (492 files exported, validated source).
2. Preprocessing/binarization: PASS (train.data + valid.data produced).
3. Dataset loading: PASS (DataLoader yielded batches).
4. One small batch: PASS (batch_size=8).
5. Very short training run: PASS (3 steps).
6. Finite-loss verification: PASS (all losses finite).
7. Checkpoint saving and reloading: PASS (`model_ckpt_steps_3.ckpt`,
   `global_step=3`, reloads via `torch.load`).
8. Inference: NOT FEASIBLE — no vocoder checkpoint and no Aroceze-compatible
   `.ds` project file; waveform inference blocked. Mel-level inference would
   require a `.ds` project using the Aroceze phoneme set.

## 8. Remaining blockers

- No vocoder checkpoint (NSF-HiFiGAN) → no waveform inference or
  vocoder-based validation.
- Unvoiced consonants dropped during binarization (pitch extraction) →
  voiced-only trainable subset.
- Dataset scale: 4.51 minutes / 492 files (mostly isolated phonemes) is far
  below what is needed for voice quality; only 16 phrase entries.
- Aroceze phoneme set is not a standard singing dictionary; integration with
  OpenUTAU/MakeDiffSinger tooling would need a custom dictionary.
- NCCL strategy / multiprocessing on Windows required `ds_workers=1` and
  `dataloader_prefetch_factor=2` adjustments in the smoke config.

## 9. GO/NO-GO recommendation

**NO-GO for full training at this time.** The bridge is technically functional
(conversion, binarization, training, and checkpointing all succeed), but full
training is blocked on (a) a vocoder checkpoint, (b) sufficient phrasal data
(hours, not minutes), and (c) a decision on how to handle unvoiced consonants
in the F0-extraction stage. Recommend: acquire/reuse a compatible
44.1 kHz NSF-HiFiGAN vocoder checkpoint, expand the dataset with phrasal
material, and revisit as a follow-up milestone before any full training run.
