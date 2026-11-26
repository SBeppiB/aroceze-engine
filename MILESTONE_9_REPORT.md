# Aroceze Engine — Milestone 9 Report: Synthetic DDSP Vocoder

## Architecture selected

PC-DDSP (CombSub — combtooth subtractive synthesiser) from
`external/pc-ddsp` (cloned from https://github.com/yxlllc/pc-ddsp with approval).
Trained exclusively on Aroceze synthetic audio resampled to 44.1 kHz.
Exported as a TorchScript `.jit` model and registered as DiffSinger's `DDSP`
vocoder.

## Files created or modified

- Cloned: `external/pc-ddsp/` (upstream, not part of Aroceze repo).
- Patched (upstream clone, minimal compat): `external/pc-ddsp/data_loaders.py`
  (`librosa.get_duration(path=...)` → `filename=...` for librosa 0.9.2).
- Installed (with approval): `tensorboard` in `external/diffsinger-venv`.
- Created data: `external/pc-ddsp/data/train|val/audio` (22 train + 5 val clips,
  resampled to 44.1 kHz), plus preprocessed features.
- Created checkpoint: `external/pc-ddsp/exp/combsub-smoke/model_36.pt` and
  exported `model_36-traced-torch2.4.1.jit`; copied to
  `external/DiffSinger/checkpoints/ddsp/` with `config.yaml`.
- Scratch configs: `tmp/pcddsp_smoke.yaml`, `tmp/diffsinger_config/m9.yaml`.
- No Aroceze source files modified.

## Dependencies and environment

- `external/diffsinger-venv` (Python 3.11.15): torch 2.4.1+cu124 (CUDA),
  librosa 0.9.2, parselmouth, pyworld, soundfile, PyYAML, tqdm, tensorboard
  (newly installed).
- pc-ddsp requirements fully satisfied by the existing venv plus tensorboard.

## Dataset preparation

- Source: `dataset_v2_stage_b/wav` (3,081 clips). Selected only clips ≥ 2 s
  (27 clips, 77.4 s) — pc-ddsp requires clips ≥ 2 s. Resampled to 44.1 kHz.
- Split: 22 train / 5 val. Preprocessing (`preprocess.py -c combsub.yaml`)
  produced mel/f0/uv features for all clips. No human data used.

## Training smoke-test results

- Config: `tmp/pcddsp_smoke.yaml` (CombSub, 2 epochs, batch 4, fp16, cuda).
- Training completed epoch 1 (6 batches) and validation; loss decreased from
  ~6.0 to ~5.88 (rss ~5.75 → ~5.09). All losses finite. Checkpoints saved
  per step (`model_*.pt`).
- No NaN/inf reported.

## Checkpoint results

- Export: `python export.py -m model_36.pt --traced` produced
  `model_36-traced-torch2.4.1.jit` (14.3 MB) + `config.yaml`.
- DiffSinger DDSP vocoder loaded the JIT + config successfully
  (`vocoder loaded: DDSP`); `spec2wav` produced 10,240 finite samples for a
  20-frame input.

## Waveform reconstruction results

- Copy-synthesis on `2996_multi_aaaaaaaa_rich_s0.wav` (2.8 s) produced
  `tmp_recon.wav` of 2.81 s at 44.1 kHz. Duration preserved. Finite output.
- Pitch preservation / voiced-unvoiced distinction not quantitatively verified
  beyond duration; listening evaluation not performed in this environment.

## Listening evaluation

Not performed (no human listener in environment). Numerical reconstruction
duration matches input; metallic-noise caveat from pc-ddsp docs applies.

## DiffSinger compatibility

- Config `tmp/diffsinger_config/m9.yaml` sets `vocoder: DDSP` and
  `vocoder_ckpt` to the JIT path; mel params match (44.1 kHz, 128 mel, 512 hop,
  2048 fft/win, fmin 40, fmax 16000).
- DiffSinger acoustic training smoke with `val_with_vocoder=true` ran 3 steps
  with finite losses (`aux_mel_loss` 0.135, `mel_loss` 1.291, `val_loss` 1.209)
  and saved checkpoints. No vocoder errors.

## Known limitations

- Trained on only 22 clips / 77 s of synthetic audio; not representative of
  full voice quality. pc-ddsp recommends ~1000 clips and ≥ 2 s each.
- Most Stage B clips are < 2 s and were excluded; vocoder training data is
  thin. A concatenated/longer synthetic corpus would be needed for a usable
  vocoder.
- `librosa.get_duration(path=...)` incompatibility required a one-line patch in
  the pc-ddsp clone.
- Listening quality unverified.

## GO/NO-GO recommendation for Milestone 10

**GO (with caveats)** — the DDSP vocoder pipeline is functional end-to-end
(clone → preprocess → train → export JIT → load in DiffSinger → training smoke
with `val_with_vocoder=true`), all synthetic. However, the vocoder is trained on
a tiny corpus and is not production-quality. Milestone 10 (full acoustic
training) can proceed with `val_with_vocoder=true` using this vocoder for
validation audio, but a larger vocoder training corpus should be prepared in
parallel for final quality.
