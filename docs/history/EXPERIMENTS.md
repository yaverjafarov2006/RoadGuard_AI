# Experiment register

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17 December 2026 · Steps 20–22

The reference frame Czech_001278 produced a Quito D40 score near 0.47 in Step 20. Step 21 used job 192 and Step 22 used the saved prediction records. All rows below use 425 Czech validation images with IoU at least 0.50. The alarms column counts frames without the named label that received at least one prediction for that class.

| Detector | Code | Threshold | TP | FP | FN | Precision | Recall | F1 | Alarms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quito | D00 | 0.25 | 104 | 103 | 43 | .502 | .707 | .588 | 60/310 |
| Quito | D10 | 0.25 | 15 | 17 | 44 | .469 | .254 | .330 | 5/379 |
| Quito | D20 | 0.25 | 14 | 23 | 10 | .378 | .583 | .459 | 21/405 |
| Quito | D40 | 0.20 | 10 | 16 | 19 | .385 | .345 | .364 | 10/402 |
| Quito | D40 | 0.25 | 10 | 13 | 19 | .435 | .345 | .385 | 9/402 |
| Team YOLO11s | D40 | 0.20 | 5 | 12 | 24 | .294 | .172 | .217 | 3/402 |
| Quito with team union | D40 | 0.20 each | 10 | 24 | 19 | .294 | .345 | .317 | 11/402 |
| Agreement | D40 | 0.20 each | 5 | 2 | 24 | .714 | .172 | .278 | 2/402 |

Both models matched five D40 labels at 0.20, Quito alone matched five more, and the team model alone matched none. The D40_close trial at 0.50 had 101 extra boxes with zero matches. Its two paired alternatives had F1 of 0.130 and 0.256. These operating-point metrics cannot substitute for AP. The Step 22 report is reports/step22/validation_0891b4257918578d.json.



<!-- RoadGuard 2026-12-14 Step 18 completed, Step 19 protocol -->

## Czech validation · 14 December 2026

All figures below use the frozen validation split. The labeled test remains reserved. Server evidence comes from the team's terminal output. Exact weights, job IDs and data fingerprints are stored in the corresponding run receipts.

| Experiment | Evidence |
| --- | --- |
| P01 | Job 66 completed the two-epoch resume pilot. |
| B01 / C01 | YOLO11n and YOLO26n completed 50 epochs with mAP50–95 of 0.0664 and 0.0588. |
| C02 | YOLO11n mAP50–95 fell from 0.0664 to 0.0478 when inference size rose from 640 to 960 px. |
| Steps 14–15 | At 0.25, 0.10 and 0.05 YOLO11n D40 TP/FP/FN counts were 1/1/28, 2/19/27 and 5/74/24. |
| C03 · Step 16 | YOLO11s mAP50 0.1952, mAP50–95 0.0732, D40 AP50 0.1338. The matched YOLO11n values were 0.1810, 0.0664 and 0.0756. Receipt in `runs/comparison/yolo11s_czech_v1/comparison.json`. |

### Step 17 · Job 184

425 images, 29 D40 instances on 23 frames, 402 frames without D40. Each true positive must match a unique D40 annotation at IoU ≥ 0.50. FP counts extra boxes on any image. The last column counts distinct D40-negative frames with at least one prediction. F1 = 2TP / (2TP + FP + FN).

| Model | Confidence | TP | FP | FN | Precision | Recall | F1 | False alarm frames / 402 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 0.30 | 3 | 5 | 26 | 0.375 | 0.103 | 0.162 | 1 |
| YOLO11s | 0.25 | 4 | 8 | 25 | 0.333 | 0.138 | 0.195 | 2 |
| YOLO11s | 0.20 | 5 | 12 | 24 | 0.294 | 0.172 | 0.217 | 3 |
| YOLO11s | 0.10 | 6 | 28 | 23 | 0.176 | 0.207 | 0.190 | 6 |
| YOLO11s | 0.05 | 8 | 84 | 21 | 0.087 | 0.276 | 0.132 | 36 |
| YOLOX-Tiny | 0.30 | 0 | 4 | 29 | 0.000 | 0.000 | 0.000 | 4 |
| YOLOX-Tiny | 0.25 | 0 | 5 | 29 | 0.000 | 0.000 | 0.000 | 5 |
| YOLOX-Tiny | 0.20 | 0 | 12 | 29 | 0.000 | 0.000 | 0.000 | 9 |
| YOLOX-Tiny | 0.10 | 4 | 25 | 25 | 0.138 | 0.138 | 0.138 | 22 |
| YOLOX-Tiny | 0.05 | 4 | 64 | 25 | 0.059 | 0.138 | 0.082 | 40 |

At YOLO11s 0.25 and Tiny 0.10 one target was common and each detector found three exclusive targets. Step 18 reproduced their combined coverage from the saved predictions.

Step 16 used a candidate confidence floor of 0.001. The Step 17 pass dropped detections below 0.05, so its displayed mAP50–95 of 0.0646 cannot replace the Step 16 AP comparison. The OpenCV target warning did not stop the paired analysis. Checkpoint, predictions and hashes are recorded in `runs/validation/d40_locator_pair_v1/`.

External detector from [Pothole Reporter](https://github.com/coding-parrot/pothole-reporter/tree/36cfbf31730f818ec9b7d15a3c701f4034177a99/ml/detector). Its [source split](https://github.com/coding-parrot/pothole-reporter/blob/36cfbf31730f818ec9b7d15a3c701f4034177a99/ml/detector/prepare.py#L90-L148) assigns Czech data to validation. Treat this comparison as exploratory. There is no independent external-model test result here.

### Step 18 · Cached replay and controlled augmentation comparison complete

The Step 18 analysis used the 425 cached validation records. Both combination rules use YOLO11s at 0.25 and YOLOX-Tiny at 0.10. The filtered rule keeps every YOLO11s box and suppresses Tiny boxes with IoU above 0.50 against those boxes.

| D40 rule | TP | FP | FN | Precision | Recall | F1 | Negative frames with alarms / 402 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s at 0.25 | 4 | 8 | 25 | 0.333 | 0.138 | 0.195 | 2 |
| YOLO11s at 0.20 | 5 | 12 | 24 | 0.294 | 0.172 | 0.217 | 3 |
| Combined, all boxes | 7 | 34 | 22 | 0.171 | 0.241 | 0.200 | 24 |
| Combined, filtered | 7 | 32 | 22 | 0.179 | 0.241 | 0.206 | 24 |

Filtering removed two false boxes. All 24 affected D40-negative frames still triggered an alarm. Against YOLO11s at 0.20 the filtered combination gained two true positives at the cost of 20 additional false positives. Keep these observations exploratory because the threshold comparison uses only 29 targets. Evidence is in `runs/comparison/yolo11s_czech_nomosaic_v1/d40_replay.json`.

The two runs started from the same pretrained YOLO11s checkpoint. They used the same training split, AdamW, seed 22, 50 epochs, 640 px and batch 8. Only the Mosaic probability changed. Validation receipt in `runs/comparison/yolo11s_czech_nomosaic_v1/comparison.json`.

| Mosaic | mAP50 | mAP50–95 | D40 AP50 | D40 TP / FP / FN at 0.25 | F1 | D40 TP / FP / FN at 0.20 | F1 |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 1.0 · Step 16 | 0.1952 | 0.0732 | 0.1338 | 4 / 8 / 25 | 0.195 | 5 / 12 / 24 | 0.217 |
| 0.0 · Step 18 | 0.1624 | 0.0596 | 0.0850 | 2 / 3 / 27 | 0.118 | 3 / 8 / 26 | 0.150 |

The trial reduced false positives at 0.20 by four but missed two more potholes. The primary measure, mAP50–95, declined by 0.0136, or 1.36 percentage points. The chosen model still missed 24 of 29 potholes at the selected threshold. One seed and a small number of validation targets limit generalization.

### Step 19 · Frozen internal test protocol

The selected detector is the original Step 16 YOLO11s at imgsz 640. Before the internal test, fix D00, D10 and D20 at 0.25 and D40 at 0.20. Keep class-aware NMS at 0.70 and match at IoU 0.50. Use a 0.001 confidence floor for AP. Test results are pending.

Use one validation-engine pass with the labeled test partition. Use the same rectangular batching as Step 16 and record actual padded tensor shapes. Report native AP and threshold-specific per-class precision, recall and F1 from the same predictions. Report raw counts alongside D40 percentages because the test contains only 30 potholes. Keep the confusion matrix aligned with same-class point matches and assign cross-class overlaps among remaining errors. The first example by image ID for each outcome is descriptive.

The expected receipts are `runs/final/yolo11s_czech_test_v1/selection.json` before inference and `test_summary.json` after scoring. The Step 19 model ZIP is private and contains both verified trained checkpoints. Only the Step 16 model enters the held-out evaluation. Do not use these results to change the frozen settings.

## Original experiment plan

The initial plan below is retained for comparison with the completed runs above.

| ID | Question | Proposed comparison | Evidence needed |
| --- | --- | --- | --- |
| P01 | Does the full training pipeline work within the slice and wall-time limit? | Pretrained YOLO26n, 640 px, a small grouped subset, conservative batch size. | Slurm job ID, package versions, class IDs, peak memory, seconds per epoch, checkpoint and successful resume. |
| B01 | What is the baseline on the audited target classes? | YOLO11n at 640 px on the frozen training split. | Validation mAP50–95, mAP50, per-class precision, recall and AP. Keep confidence settings for point metrics. |
| C01 | Which nano detector performs better on pavement damage? | Compare pretrained YOLO26n to the YOLO11n baseline. Use the same split, resolution, seed, augmentations, effective batch size and training budget. Record the inference mode for each detector. | Validation mAP50–95, recall per damage class, and batch-one latency on the same device and runtime. Record peak memory and GPU hours. |
| C02 | Does more input detail help capture thin cracks? | Compare 960 vs 640 px on the same model if time permits. | Per-class AP and recall, representative missed cracks, peak memory and latency. |
| C03 | Does the small variant improve on the selected nano detector? | Compare small vs nano within the selected family if the pilot leaves enough GPU budget. | Validation accuracy by class, latency and incremental training cost. |
| T01 | How well does the selected configuration generalize? | Use a frozen checkpoint, an untouched labeled test set and a separate external set if available. | Metrics by source and class, failure cases, end-to-end latency, device details and dataset limitations. |

For each completed run, record the dataset manifest hash, source revision, model and weights, seed, hyperparameters, software environment, Slurm job ID, elapsed time, checkpoint path and selection rationale.
