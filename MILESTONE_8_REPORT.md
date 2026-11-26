# Aroceze Engine — Milestone 8 Report: Stage B Synthetic Dataset

## Dataset design

New preset `stage_b` in `aroceze/dataset_v2.py` (added alongside `small`/`full`,
which are unchanged). Adds variation along:

- Pitch: voiced isolated 6 levels (55/60/64/69/74/79), CV 4 levels, syllable 2,
  multi-note 8-note scale, phrases at original + 2 extra shapes.
- Textures: clean, breath, rich (V1's three textures).
- Durations: isolated 0.3/0.4/0.5 s (unvoiced) and 0.4/0.5 s (voiced);
  CV 0.5 s, VC 0.55 s, syllable 0.52 s, multi 2.8 s, phrases 0.7–1.6 s.
- Velocity contrast: 0.75 and 1.25 for voiced isolated (clean texture).
- Phrases: 10 base shapes × 3 textures + longer concatenated phrases.
- Unvoiced phonemes kept at MIDI 69 (pitch-independent), 3 textures × 3 durations.
- Deterministic seeds; noiseless textures (clean) use a single seed to avoid
  duplicate WAVs (validated).

## Files changed

- `aroceze/dataset_v2.py` — added `stage_b` branch to `plan_entries`.
- `examples/generate_dataset_v2.py` — added `stage_b` to `--preset` choices +
  usage docs.
- Generated (not tracked source): `dataset_v2_stage_b/` (3081 files),
  `tmp/diffsinger_raw_stageb/`, `tmp/diffsinger_binary_stageb/`,
  `tmp/diffsinger_config/m8.yaml`.

## Generation configuration

- Command: `python examples/generate_dataset_v2.py --preset stage_b --output dataset_v2_stage_b --validate`
- Sample rate: 22,050 Hz mono 16-bit PCM. Incremental per-file writes, skip-if-exists.

## Actual results

- Files: 3,081
- Audio: 27.637 minutes (1,658.2 s)
- by_kind: isolated 894, cv 900, vc 900, syllable 300, multi 15, phrase 72
- textures: clean 1,304, breath 968, rich 809
- durations by kind (s): isolated 399.6, cv 450.0, vc 495.0, syllable 156.0,
  multi 42.0, phrase 115.6
- phoneme events: vowels ~528–612 each; consonants ~155–242 each
- missing_phonemes: [] ; missing_pairs: []
- wall generation: ~12 s reported (cached/skip path; fresh generation ~minutes)
- files_per_second: 25.76

## Validation results

- `validate_dataset_v2`: ok=True, checked=3081, failures=0, duplicate_groups=0.
- Pitch: validated per voiced segment (≤ 100 cents tolerance, target ≤ 20).
- No duplicate WAVs (SHA-256).
- Metadata integrity: all entries aligned (events, frames, boundaries).

## DiffSinger compatibility results

- Export: 3,081 files → `tmp/diffsinger_raw_stageb` (exporter accepted).
- Binarization (unvoiced-safe binarizer): PASS — train 3,080 items, valid 1;
  0 "empty gt f0" skips; 174 all-zero-F0 (unvoiced) items preserved.
- Training smoke (3 steps): PASS — `aux_mel_loss` 0.136, `mel_loss` 1.284,
  `val_loss` 1.251, all finite; checkpoints saved; no NaN/inf or pitch warnings.

## Known limitations

- 27.6 min is just under the 30-min target; acceptable as "approximately 30".
- No listening QA yet (no human ears in env).
- Phrases remain short (≤ ~1.6 s); no multi-second utterances yet.
- Velocity contrast limited to voiced isolated (clean texture).
- Pitch coverage for unvoiced items is a single level (by design).

## GO/NO-GO recommendation for Milestone 9

**GO** — Stage B dataset is validated, DiffSinger-compatible (export +
binarization + training smoke all pass), and preserves unvoiced phonemes.
Proceed to Milestone 9 (vocoder, separately approved) or directly to acoustic
training preparation.
