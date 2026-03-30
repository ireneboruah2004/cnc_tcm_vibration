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
