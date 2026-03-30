# CNC Tool Condition Monitoring (TCM) on Vibration Signals

Standalone repository for deep-learning based TCM using CNC vibration data.

## Features

- PHM-style dataset conversion to manifest format
- Leakage-safe grouped split by run/cutting condition
- 1D-CNN training on raw vibration windows
- 2D ResNet-18 training on STFT spectrograms
- Grouped k-fold cross-validation
- ONNX export for deployment
- ONNX Runtime and TensorRT benchmark utilities

## Project Structure

- `src/` training, conversion, evaluation, export, benchmark scripts
- `data/` templates and dataset config
- `docs/` workflow guide

## Experiment Results

The repository includes reproducible baseline experiment artifacts in `docs/experiments/`:

- Accuracy summary: `docs/experiments/experiment_results.md`
- Confusion matrices:
  - `docs/experiments/confusion_matrix_raw1d.png`
  - `docs/experiments/confusion_matrix_spec2d.png`
- Loss curves:
  - `docs/experiments/loss_curves.png`
- Model comparison table:
  - `docs/experiments/comparison_table.md`

Quick snapshot (synthetic grouped split benchmark):

| Model | Accuracy | Macro-F1 | Test Loss |
|---|---:|---:|---:|
| raw1d | 0.1667 | 0.0952 | 1.0950 |
| spec2d | 0.3333 | 0.1905 | 3.3649 |

## Design Decisions

1. Why vibration was chosen:
   - Vibration captures spindle-tool-workpiece interaction directly and is highly sensitive to wear progression, chatter, and impact events.
   - Accelerometers are cost-effective and easier to deploy near spindle/tool-holder regions than many alternative sensing modalities.

2. Why this window size was chosen:
   - A 1024-sample window was used for fast baseline experiments to keep training runtime practical.
   - Larger windows improve frequency resolution, while smaller windows improve latency; the pipeline exposes `--window-size` to tune this trade-off per machine.

3. Why these STFT parameters were chosen:
   - The default STFT setup (`nperseg=256`, `noverlap=128`) balances temporal and spectral resolution for non-stationary cutting signals.
   - 50% overlap helps preserve transient behavior while controlling computational cost.

4. Why this model architecture was chosen:
   - `raw1d` is a strong baseline for direct time-series learning with low overhead.
   - `spec2d` (STFT + ResNet-18) enables transfer of mature image-CNN priors to time-frequency representations and is common in recent TCM literature.
   - Keeping both lets the project provide an ablation-ready comparison between direct waveform learning and spectral-image learning.

## Quick Start

1. Install dependencies:
   - `py -3 -m pip install -r requirements.txt`
2. Generate synthetic data:
   - `py -3 src/synthetic_tcm_dataset.py --output-dir data/tcm_synth`
3. Train model:
   - `py -3 src/train_tcm.py --manifest-csv data/tcm_synth/tcm_manifest.csv --model spec2d --target classification --output-dir models/tcm`
4. Export ONNX:
   - `py -3 src/export_tcm_onnx.py --checkpoint models/tcm/best.pt --output models/tcm/model.onnx --opset 18`
5. Benchmark:
   - `py -3 src/benchmark_tcm_onnx.py --onnx models/tcm/model.onnx --provider cpu`

See `docs/tcm_vibration_pipeline.md` for full workflow details.
