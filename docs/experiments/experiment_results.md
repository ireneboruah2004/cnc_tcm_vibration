# Experiment Results

## Setup
- Dataset: synthetic CNC vibration (`data/tcm_results_synth/tcm_manifest.csv`)
- Split strategy: grouped split by run_id (train/val/test = 0.5/0.25/0.25)
- Task: 3-class wear classification (fresh, worn, end_of_life)

## Accuracy
- raw1d test accuracy: 0.1667
- spec2d test accuracy: 0.3333

## Comparison Table
See `docs/experiments/comparison_table.md`.

## Confusion Matrix
- ![Raw1D Confusion Matrix](confusion_matrix_raw1d.png)
- ![Spec2D Confusion Matrix](confusion_matrix_spec2d.png)

## Loss Curves
- ![Loss Curves](loss_curves.png)
