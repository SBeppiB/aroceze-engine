# DiffSinger compatibility assessment (ArocezeEngine)

> Verified 2026-11-06 against the local OpenVPI checkout at
> `C:\Users\endle\AppData\Local\Temp\opencode\DiffSingerVPI`. This is the
> maintained OpenVPI codebase, not the older 24 kHz original implementation.

## Verified checkout

- The acoustic config (`configs/acoustic.yaml`) uses 44.1 kHz audio, hop
  512, FFT/window 2048, 128 mel bins, and an NSF-HiFiGAN vocoder config.
- Raw acoustic data is `raw_data_dir/transcriptions.csv` with columns
  `name`, `ph_seq`, and `ph_dur`; phonemes and durations are space
  separated, with durations in seconds. WAVs live in `raw_data_dir/wavs/`.
- `scripts/binarize.py --config CONFIG` runs the configured binarizer.
  `scripts/train.py --config CONFIG --exp_name NAME --reset` trains.
  Acoustic inference is `scripts/infer.py acoustic PROJECT.ds --exp NAME`.
- The acoustic binarizer aligns `ph_seq` and `ph_dur`, rejects negative
  durations, resamples audio to the configured rate, builds mel features,
  and extracts F0. Its source accepts zero durations; frame conversion
  gives them zero frames.
- The phoneme dictionary always includes `AP` and `SP`, and the base
  binarizer's coverage check requires every dictionary token to occur.
  The export bridge adds these as zero-duration tokens in the DiffSinger
  CSV only; Aroceze's inventory, metadata, audio, and synthesis are
  unchanged.
- The checkout's `requirements.txt` includes librosa, Lightning, h5py,
  praat-parselmouth, pyworld, and other packages; its Getting Started
  guide requires Python 3.10+ and recommends PyTorch 2.4+.

## Aroceze Dataset V2 bridge

`aroceze/diffsinger.py` exports an existing Dataset V2 directory to
DiffSinger's `wavs/` and `transcriptions.csv` layout. It uses each event's
phoneme and `duration_s` in order, copies WAVs without resampling or
modifying the source, and checks the source with the existing V2
validator. The current full Dataset V2 has 492 mono WAVs at 22,050 Hz
(270.8 seconds). DiffSinger's binarizer resamples them to its configured
sample rate, so the exporter does not regenerate or alter the audio.

The bridge checks missing WAVs, invalid event durations, mismatched
phoneme sequence/count, and duplicate entry IDs/names. Its CLI is
`python examples/export_diffsinger_dataset.py --input DATASET_V2 --output RAW_DIR`.

## Environment and limitations

The available Python 3.11 environment has PyTorch 2.14 CPU-only, but lacks
several DiffSinger requirements, including librosa, Lightning, h5py,
parselmouth, and pyworld. Python 3.13 has no PyTorch. The checkout's
`checkpoints/` contains only `.gitkeep`; there is no local vocoder or
trained model checkpoint.

The 4.51-minute Dataset V2, including only 16 phrase entries, is suitable
for testing export and preprocessing plumbing, not for assessing voice
quality or generalization. A later model smoke test requires the missing
dependencies; waveform inference additionally requires a compatible
vocoder checkpoint. No model training or inference has been attempted.
