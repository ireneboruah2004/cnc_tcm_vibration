# Tool Condition Monitoring (TCM) with Deep Learning on CNC Vibration

This module adds a full vibration-based TCM workflow to this project.

## 1) Data Format

Store each pass as a NumPy array in `.npy` format:
- Shape `(N, 3)` for X/Y/Z vibration channels
- Or shape `(N,)` for single-axis vibration

Create a manifest CSV with required columns:
- `signal_path`
- `vb_mm`
- `run_id`

Optional metadata columns:
- `tool_id`, `spindle_rpm`, `feed_mm_min`, `depth_of_cut_mm`

Template: `data/tcm_manifest_template.csv`

## 2) Models

- `raw1d`: 1D-CNN on waveform windows
- `spec2d`: STFT spectrogram + ResNet-18

## 3) Leakage-Safe Split

The trainer performs grouped splitting by `run_id` (or user-selected group column).
This avoids train/test leakage across windows from the same run.

## 4) Quick Start (Synthetic Data)

1. Generate synthetic benchmark data:
   - `python src/synthetic_tcm_dataset.py --output-dir data/tcm_synth`
2. Train a spectrogram model:
   - `python src/train_tcm.py --manifest-csv data/tcm_synth/tcm_manifest.csv --model spec2d --target classification`
3. Evaluate checkpoint:
   - `python src/evaluate_tcm.py --manifest-csv data/tcm_synth/tcm_manifest.csv --checkpoint models/tcm/best.pt`
4. Export ONNX:
   - `python src/export_tcm_onnx.py --checkpoint models/tcm/best.pt --output models/tcm/model.onnx`

## 5) PHM 2010 Integration Notes

- Convert each run/pass signal to `.npy`
- Set `run_id` per experiment run
- Use measured `vb_mm` labels from microscopy
- Tune `--fs`, `--band-low`, `--band-high`, and `--window-size` to your machine conditions

## 6) PHM 2010 Conversion Utility

Use the converter to build a training-ready manifest from PHM-style files.

Expected label CSV columns:
- `file`
- `vb_mm`
- Optional: `run_id`, `tool_id`, `spindle_rpm`, `feed_mm_min`, `depth_of_cut_mm`

Command:
- `python src/convert_phm2010_to_manifest.py --signals-root <phm_signal_dir> --labels-csv <labels.csv> --output-dir data/phm2010_prepared`

Result:
- Converted `.npy` files in `data/phm2010_prepared/signals`
- Manifest CSV at `data/phm2010_prepared/tcm_manifest.csv`

## 7) Grouped K-Fold Cross Validation

Run robust evaluation across cutting conditions (grouped by `run_id`):

- `python src/train_tcm_kfold.py --manifest-csv data/phm2010_prepared/tcm_manifest.csv --folds 5 --group-col run_id --model spec2d --target classification`

Outputs:
- Fold checkpoints under `models/tcm_kfold/fold_XX/best.pt`
- Aggregate report at `models/tcm_kfold/kfold_report.json`

## 8) ONNX and Jetson/TensorRT Benchmarking

Benchmark ONNX inference latency:

- `python src/benchmark_tcm_onnx.py --onnx models/tcm/model.onnx --provider cpu`

Benchmark on GPU runtime (if available):

- `python src/benchmark_tcm_onnx.py --onnx models/tcm/model.onnx --provider cuda`

Run TensorRT `trtexec` benchmark (Jetson/devkit):

- `python src/benchmark_tcm_onnx.py --onnx models/tcm/model.onnx --provider cuda --run-trtexec`

## 9) Experiment Outputs (Research-Style Reporting)

This repository includes baseline experiment artifacts under `docs/experiments/`:

- `experiment_results.md` (accuracy summary)
- `confusion_matrix_raw1d.png` and `confusion_matrix_spec2d.png`
- `loss_curves.png`
- `comparison_table.md`

To regenerate these artifacts after training:

- `python src/generate_experiment_results.py`

## 10) Design Decisions

### Why vibration sensing

- Vibration has high sensitivity to tool wear, chatter, and impact-like events that correlate with flank wear progression.
- Accelerometers are practical to mount on spindle housing/tool holder with low integration complexity.

### Why the chosen window size

- Baseline experiments use `window_size=1024` for rapid iteration and lower latency.
- The pipeline parameterizes this value because frequency resolution improves with larger windows while reaction speed improves with smaller windows.

### Why the STFT parameters

- STFT defaults (`nperseg=256`, `noverlap=128`) provide a balanced time-frequency representation suitable for non-stationary machining dynamics.
- 50% overlap captures transient variation without excessive redundancy.

### Why the model architecture

- `raw1d` is a lightweight time-series baseline that learns directly from waveform segments.
- `spec2d` converts signals into spectrograms and uses ResNet-18, enabling strong inductive biases from mature 2D CNN design.
- Running both supports clear ablation and architecture-level comparison.
