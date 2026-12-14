# CMPE 401 — Project 1: YOLO11 Object Detection

## Individual Contributions

**Koichi Saw and Arthur Shen:**

## Objective
Fine-tune a pretrained YOLO11n detector on aerial imagery and investigate whether increasing input resolution improves detection without increasing model parameter count.

## Dataset and method
VisDrone2019-DET contains ten classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus and motor. Ultralytics downloaded and converted the annotations. A fixed random sample of 1,500 of 6,471 training images (seed 42) was used, with all 548 official validation images (38,759 annotated instances). The 1,610 test-dev images were downloaded but not evaluated. The subset manifest is included.

Both runs started from the same pretrained `yolo11n.pt` checkpoint and used 10 epochs, batch size 8, AdamW, initial learning rate 0.001, seed 42, deterministic mode, two workers, and a Tesla T4 GPU. Saved argument files agree except for resolution and run/output names. The only deliberately modified training variable was input resolution (640 versus 800). The higher resolution increases input pixel count by 56.25%, potentially retaining spatial detail that would otherwise be lost during resizing. This is the theory-driven improvement cycle.

## Individual Contributions

- **Koichi Saw:** Completed the first phase of the project, including dataset preparation, baseline YOLO11n implementation, training, and initial performance evaluation.
- **Arthur Shen:** Completed the second phase of the project, including the higher-resolution improvement experiment, performance comparison, and analysis of the improved model.

## Validation results

| Metric | 640 baseline | 800 improvement |
|---|---:|---:|
| Precision | 0.322 | 0.362 |
| Recall | 0.239 | 0.290 |
| mAP50 | 0.197 | 0.249 |
| mAP50–95 | 0.109 | 0.140 |
| Total elapsed time (s) | 424.07 | 494.48 |
| Fused parameters | 2,599,238 | 2,599,238 |

These are rounded best-checkpoint validation metrics from the recorded comparison; epoch CSV metrics may differ slightly. Precision measures the fraction of predicted positives that are correct; recall measures the fraction of ground-truth positives recovered, at the evaluation operating point. mAP50 averages class AP at IoU 0.50; mAP50–95 averages AP over IoU thresholds 0.50–0.95.

mAP50 increased by 5.2 percentage points (26.4% relative), and mAP50–95 by 3.1 points (28.4% relative). Elapsed time increased by 16.6%. The improved model therefore achieved better observed validation accuracy at a modest additional training cost. Reported inference timings (4.0 vs 2.5 ms/image) are not a controlled latency benchmark and do not establish a speed advantage.

![Metric comparison](metric_comparison.png)

## Class-level analysis

| Class | AP50 baseline | AP50 improved |
|---|---:|---:|
| pedestrian | .208 | .280 |
| people | .155 | .210 |
| bicycle | .0188 | .0506 |
| car | .628 | .690 |
| van | .210 | .261 |
| truck | .153 | .187 |
| tricycle | .111 | .137 |
| awning-tricycle | .0525 | .0799 |
| bus | .224 | .312 |
| motor | .210 | .285 |

Class AP values are transcribed from the recorded validation logs. All ten classes improved. Bicycle AP remained low despite a large relative gain. Car was the strongest class; cars were also the most frequent validation class (14,064 instances). Class imbalance, occlusion and object scale may contribute to performance differences, but training-class frequency and size-stratified AP would be needed to establish these explanations.

## Learning dynamics and fitting analysis

![Training and validation losses](loss_comparison.png)

| Loss | Baseline train epoch 1 → 10 | Baseline val epoch 1 → 10 | Improved train epoch 1 → 10 | Improved val epoch 1 → 10 |
|---|---|---|---|---|
| Box | 1.9382 → 1.6547 | 1.8804 → 1.6570 | 1.8115 → 1.5553 | 1.7929 → 1.5393 |
| Classification | 2.0322 → 1.2547 | 1.8163 → 1.2667 | 2.0113 → 1.2043 | 1.8209 → 1.2052 |
| DFL | 1.0706 → .9469 | 1.0137 → .9320 | 1.0943 → .9697 | 1.0724 → .9618 |

Box loss penalizes localization error, classification loss penalizes class prediction error, and distribution focal loss (DFL) supports bounding-box coordinate distribution estimation. All six training/validation loss trajectories decline overall in both runs. The improved model shows a temporary validation setback around epoch 6, followed by recovery. There is no sustained divergence suggesting clear overfitting within this budget. Both models still improve near epoch 10, so full convergence is not established. The limited training subset, short schedule and compact nano architecture may constrain learning; low AP alone does not establish underfitting. Higher resolution improves final box and classification validation losses, but not DFL.

## Qualitative results

![Baseline validation predictions](Baseline_640/val_batch0_pred.jpg)

![Higher-resolution validation predictions](Improved_800/val_batch0_pred.jpg)

The run folders contain confusion matrices, precision–recall curves, training samples, validation labels and predictions for further inspection.

## Conclusion and limitations
The resolution experiment supports the hypothesis that higher-resolution inputs can improve aerial object detection under a fixed training budget. It does not prove that small-object AP specifically improved, because size-stratified AP was not measured. Results are from one seed, one subset and one validation split used for checkpoint selection. No independent test result or challenge submission is claimed. The trainer reported automatically increasing max_det to 370 in the improved run because of dense scenes; the saved configurations match, but effective detection limits should be explicitly fixed and checked in future evaluations. Longer training, multiple seeds, full training data, size-stratified AP and independent test evaluation would strengthen the findings. Multi-version comparison was not performed.

## Reproduction
Open `CMPE401_Project1_YOLO11.ipynb` in Google Colab, select a GPU runtime and run cells sequentially in a fresh session. The notebook downloads VisDrone, constructs the seeded subset, trains both models and exports results. Original Colab paths are retained in the manifest and YAML; regenerate them via the notebook if running elsewhere. Use a fresh output directory to avoid automatic run-name suffixes. Recorded environment: Ultralytics 8.4.234, Python 3.13.18, PyTorch 2.14.1+cu130, Tesla T4. Exact reproducibility across hardware/software versions is not guaranteed. Saved checkpoints were archived, not independently rerun during packaging.

## Repository contents
- Executed notebook and dependency list
- `Baseline_640/`, `Improved_800/`: original completed run artifacts, arguments, epoch CSVs, best/last weights and plots
- `model_comparison.csv`, `metric_comparison.png`, `loss_comparison.png`: comparative results
- `VisDrone_subset.yaml`, `train_subset.txt`: dataset configuration and subset manifest

Incomplete duplicate run directories were excluded. Dataset images are not redistributed.

## References
- Ultralytics YOLO11: https://docs.ultralytics.com/models/yolo11/
- Ultralytics VisDrone: https://docs.ultralytics.com/datasets/detect/visdrone/
- VisDrone dataset: https://github.com/VisDrone/VisDrone-Dataset
