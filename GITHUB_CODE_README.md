# Code module

This folder is the executable part of the release package. Run commands from this directory so that the relative configuration and data paths resolve as documented.

## Main entry points

- `run.py`: train, test, or run a complete train-and-test job.
- `infer.py`: apply a saved checkpoint to noisy inputs.
- `batch.py`: preview or launch a configured sweep.
- `summarize.py`: aggregate compatible run directories.
- `data_pipeline.py`: load arrays, create noisy observations, normalize targets, and create splits.
- `models/`: 1D ViT, U-Net, DnCNN, L-WPT, and TEM1Dformer implementations.
- `tests/smoke.py`: small synthetic end-to-end validation.
- `MLP_Toy_Experiment_Code/`: independent controlled synthetic MLP experiment.

## Dependencies

The main framework requires Python 3.9+, NumPy 1.24+, and PyTorch 2.0+. Install the correct CPU or CUDA PyTorch wheel for the target machine, then run:

```bash
python -m pip install -r requirements.txt
python -B tests/smoke.py
```

The MLP toy module has its own `requirements.txt` and validation record. Its protocol is independent from the real-data denoising framework.

## Path convention

When this package is checked out, the expected data paths are `../data/audio/train.npy`, `../data/seismic/train.npy`, `../data/ecg/train.npy`, and `../data/vibration/train.npy` relative to this folder. Update the four JSON configurations if the data are stored elsewhere. New run directories should be written under `../results/`, and downloaded or restored weights under `../checkpoints/`.
