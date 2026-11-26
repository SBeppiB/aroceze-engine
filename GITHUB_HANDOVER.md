# Aroceze Engine — GitHub Handover

## Repository
- **URL:** https://github.com/SBeppiB/aroceze-engine
- **Branch:** `main`
- **Latest commit containing project code:** `a3e1b879510e445d33080528de8a22388f06e978`
  (Prepare Aroceze Engine for cross-device development)
- **Handover documentation:** added in the immediately following commit on `main`.
- **Aroceze version:** 0.3.0 (`pyproject.toml`)

## What is included in the repository
- All Aroceze source code under `aroceze/` (synthesis, audio, dataset, dataset V2,
  effects, expression, singing, texture, validation, voice, hybrid, DiffSinger export,
  unvoiced-safe DiffSinger binarizer, studio).
- Tests under `tests/`.
- Examples under `examples/`.
- Documentation and milestone reports (`README.md`, `IMPLEMENTATION.md`,
  `DIFFSINGER_ASSESSMENT.md`, `MILESTONE_*.md`, guides).
- Configuration and metadata (`.editorconfig`, `.gitattributes`, `.gitignore`,
  `pyproject.toml`, `.github/`).
- Dataset generation and validation tools.
- DiffSinger integration code (`aroceze/diffsinger.py`,
  `aroceze/diffsinger_binarizer.py`) and tests.
- Vocoder integration notes and the pc-ddsp compatibility patch
  (`patches/pc-ddsp-data_loaders.patch`).
- `GITHUB_HANDOVER.md` (this file).

## Python and dependency requirements
- Python `>= 3.10` (3.11 recommended; 3.13 has no PyTorch).
- Core dependency: `numpy >= 1.24`.
- Studio (optional): `PySide6 >= 6.6, < 7`.
- DiffSinger workflow (external): Python 3.10+, PyTorch 2.4+, librosa, Lightning,
  h5py, praat-parselmouth, pyworld, soundfile, PyYAML, tqdm, tensorboard.
- Aroceze package install: `pip install -e .` (and `pip install -e .[studio]`
  for the GUI).

## Setup on another computer
1. Clone the repository:
   ```bash
   git clone https://github.com/SBeppiB/aroceze-engine.git
   cd aroceze-engine
   ```
2. Create and activate a virtual environment, then install Aroceze:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux: source .venv/bin/activate
   pip install -e .
   # optional studio GUI:
   pip install -e .[studio]
   ```
3. (Optional, for DiffSinger/Milestone workflow) Clone upstream dependencies:
   ```bash
   git clone https://github.com/openvpi/DiffSinger.git external/DiffSinger
   git clone https://github.com/yxlllc/pc-ddsp.git external/pc-ddsp
   cd external/pc-ddsp && patch -p1 < ../../patches/pc-ddsp-data_loaders.patch && cd ../..
   ```
4. Create a separate Python 3.11 environment for DiffSinger (or reuse one) and
   install `external/DiffSinger/requirements.txt` plus `tensorboard`. Point
   `DIFFSINGER_ROOT` at the checkout when running Aroceze tests:
   ```bash
   # Windows PowerShell
   $env:DIFFSINGER_ROOT = "$PWD\external\DiffSinger"
   ```
   The Aroceze test default resolves to `external/DiffSinger` relative to the
   repository root.

## How to run tests
- Default Aroceze suite (no external dependencies):
  ```bash
  python -m unittest discover -s tests
  ```
- With DiffSinger available on `sys.path` (or `DIFFSINGER_ROOT` set), the
  DiffSinger binarizer integration tests also run.

## Resuming the DiffSinger / Milestone 10 workflow
Milestone 9 left the pipeline GO (with caveats) for full acoustic training.

1. Export a Dataset V2 to DiffSinger raw format:
   ```bash
   python examples/export_diffsinger_dataset.py --input DATASET_V2 --output tmp/diffsinger_raw
   ```
2. Binarize using the unvoiced-safe binarizer. Use a config based on
   `external/DiffSinger/configs/acoustic.yaml` with:
   - `binarizer_cls: aroceze.diffsinger_binarizer.UnvoicedSafeAcousticBinarizer`
   - `raw_data_dir` / `binary_data_dir` pointing at your raw/binary dirs.
   Run with DiffSinger on `PYTHONPATH`:
   ```bash
   set PYTHONPATH=.;external\DiffSinger
   python external\DiffSinger\scripts\binarize.py --config tmp/diffsinger_config/m9.yaml
   ```
3. Train acoustics with the DDSP vocoder:
   - Config `tmp/diffsinger_config/m9.yaml` sets `vocoder: DDSP` and
     `vocoder_ckpt` to the JIT checkpoint path; mel params must match
     (44.1 kHz, 128 mel, 512 hop, 2048 fft/win, fmin 40, fmax 16000).
   ```bash
   python external\DiffSinger\scripts\train.py --config tmp/diffsinger_config/m9.yaml --exp_name NAME --reset
   ```
4. For a stronger vocoder, prepare a larger synthetic corpus (>= 2 s clips,
   ~1000 clips) and re-run pc-ddsp preprocess/train/export, then update
   `vocoder_ckpt`.

The scratch configs under `tmp/` are intentionally not version-controlled;
recreate them from the Milestone 8/9 reports or keep local copies. The binary
data under `tmp/diffsinger_binary*` is reproducible via the binarizer.

## Large assets that need separate transfer
These are intentionally excluded from Git (generated or external):
- `external/DiffSinger/` upstream checkout and its `checkpoints/` (training
  outputs, including DDSP JIT).
- `external/pc-ddsp/` upstream checkout, its `data/` and `exp/` (checkpoints).
- `external/diffsinger-venv/` (Python environment, ~5 GB).
- `.venv/` (Aroceze environment).
- `dataset/`, `dataset_full/`, `dataset_v2_small/`, `dataset_v2_full/`,
  `dataset_v2_stage_b/` (generated datasets).
- `output/` (rendered audio) and `*.wav`.
- `tmp/` (binarized data, configs, raw exports).
- Model/checkpoint files (`*.ckpt`, `*.pt`, `*.pth`, `*.jit`, `*.onnx`, etc.).

Transfer these manually or regenerate them via the documented commands. The
DiffSinger and pc-ddsp checkouts are available from their upstream repositories.

## Environment-specific configuration to recreate
- `DIFFSINGER_ROOT` environment variable (or clone at `external/DiffSinger`).
- Git `safe.directory` entries for nested checkouts if you inspect them with Git.
- Absolute paths in scratch YAML configs (`tmp/diffsinger_config/*.yaml`,
  `tmp/pcddsp_smoke.yaml`, `external/pc-ddsp/exp/.../config.yaml`) — update to
  the new machine's paths.
- `.obsidian/` workspace settings (personal; not version-controlled).
- Python virtual environments (`.venv`, `external/diffsinger-venv`).

## Git LFS
Git LFS 3.8.0 is installed and configured for this repository, but no files are
currently tracked with LFS: all large/generated assets are excluded rather than
version-controlled. If large required assets are added later, track them with
`git lfs track` before committing.
