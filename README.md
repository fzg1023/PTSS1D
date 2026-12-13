# Decomposing the x-pred/n-pred Gap in One-Dimensional Signal Denoising

Official code repository for:

**Decomposing the x-pred/n-pred Gap in One-Dimensional Signal Denoising: Rank Floors, Excess Risk, and Branch Parameterization**

Zhigang Feng and Nan Wang  
Department of Automation, Shenyang Aerospace University, Shenyang 110136, China

This repository accompanies the manuscript submitted to *Signal Processing*. It provides the executable code for the analytical anchor, controlled synthetic experiments, and matched one-dimensional denoising experiments.

## Study summary

Clean-signal prediction (`x-pred`) and noise-residual prediction (`n-pred`) are algebraically equivalent under additive noise, but a finite denoiser may realize the two formulations differently. The study separates restricted-class approximation from optimization, representation, and branch-parameterization effects.

The code supports five denoising architectures:

- 1D ViT
- 1D U-Net
- 1D-DnCNN
- L-WPT
- TEM1Dformer

The experiments cover heart-sound, seismic, ECG, and vibration signals, with white-noise and pink-noise protocols. The main completed analyses use paired data partitions, matched evaluation procedures, and multiple random seeds. The conclusions are conditional on the tested datasets, architectures, noise protocols, and capacity settings.

## Repository and supplementary files

The code is hosted on GitHub:

<https://github.com/fzg1023/PTSS1D>

The prepared data, completed numerical results, and trained checkpoints are distributed separately through Baidu Netdisk because of their size and dataset redistribution restrictions.

**Baidu Netdisk download information**

- Link: `REPLACE_WITH_BAIDU_NETDISK_LINK`
- Extraction code: `REPLACE_WITH_EXTRACTION_CODE`
- Package folders: `data/`, `results/`, and `checkpoints/`
- Archive version: `PTSS1D reproducibility package v1.0`

Replace the two placeholders above with the final Baidu Netdisk link and extraction code before publishing this README.

After downloading and extracting the supplementary package, the recommended layout is:

```text
PTSS1D/
├── code/          # this directory
├── data/          # train.npy and test.npy for each signal domain
├── results/       # CSV, JSON, and log outputs
└── checkpoints/   # best.pt files and trained model weights
```

The relative paths under `results/` and `checkpoints/` mirror the original experiment output tree. Each checkpoint should remain associated with its `config.json`, `split.json`, `history.csv`, and `metrics.csv` files.

## Requirements

The main framework requires:

- Python 3.9 or newer
- NumPy 1.24 or newer
- PyTorch 2.0 or newer

Install a PyTorch wheel appropriate for the local CPU or CUDA environment, then install the remaining dependencies:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The controlled MLP experiment in `MLP_Toy_Experiment_Code/` has its own `requirements.txt` and should be installed separately when that module is used.

## Validation

Run the implementation smoke test before using the real datasets:

```bash
python -B tests/smoke.py
```

The smoke test uses temporary synthetic data and does not require the Baidu Netdisk package.

## Data placement

The four configurations expect the following prepared arrays by default:

```text
../data/audio/train.npy       ../data/audio/test.npy
../data/seismic/train.npy     ../data/seismic/test.npy
../data/ecg/train.npy         ../data/ecg/test.npy
../data/vibration/train.npy   ../data/vibration/test.npy
```

The arrays should contain numeric data with shape `[N, L]` or `[N, 1, L]`. Expected signal lengths are 16,384 for heart-sound (`audio`), 6,144 for seismic, 4,096 for ECG, and 1,024 for vibration. Update `configs/*.json` if the extracted data are stored elsewhere.

Dataset parsing, resampling, source-level splitting, and licensing permissions are not supplied by this code repository. Users must follow the original dataset terms and avoid data leakage between related recordings, patients, events, or equipment sources.

## Main commands

Run commands from this directory.

Train and evaluate one model in a single command:

```bash
python run.py run --config configs/audio.json --model 1D-ViT \
  --noise white --target x-pred --seed 42 \
  --run-dir ../results/audio_vit_x_42
```

Train and test from a saved run directory:

```bash
python run.py train --config configs/audio.json --model 1D-ViT \
  --noise white --target x-pred --seed 42 \
  --run-dir ../results/audio_vit_x_42
python run.py test --run-dir ../results/audio_vit_x_42
```

Preview or execute a sweep:

```bash
python batch.py
python batch.py --execute
```

Aggregate compatible completed runs:

```bash
python summarize.py --root ../results --output ../results/summary
```

Use `--device cpu` for a reproducible CPU check or `--device cuda:0` for a selected GPU. Keep the architecture, data split, noise protocol, target, capacity, loss mode, and seed matched when comparing `x-pred` and `n-pred`.

## Output files

Each run directory may contain:

- `config.json`: resolved training and evaluation settings
- `split.json`: training and validation indices
- `history.csv`: epoch-level loss history
- `metrics.csv`: test metrics and metadata
- `best.pt`: checkpoint with the lowest validation reconstruction loss

The `results/` and `checkpoints/` archives on Baidu Netdisk contain the completed local artifacts used for the manuscript. Re-running the code may produce small numerical differences across hardware, CUDA, PyTorch, and BLAS versions.

## Citation and license

If you use this code, please cite the accompanying manuscript and the original datasets and model implementations. The project has not yet assigned an open-source software license. Add the authors' chosen license before treating this repository as a public open-source release.
