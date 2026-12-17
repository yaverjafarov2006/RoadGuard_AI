# RoadGuard AI project status

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17 December 2026 · Validation complete through Step 22

Step 20 checked two external ONNX detectors. Step 21 scored 425 validation frames in job 192. Step 22 replayed those predictions and the Step 17 YOLO11s cache. Quito at confidence 0.25 matched 10 of 29 D40 labels, with 13 unmatched predictions and alarms in 9 of 402 D40-negative frames. Nineteen potholes were missed. The deployment comparison is exploratory.

The original Step 16 YOLO11s remains the default team model and the sole Step 19 selection. Check the existing Step 19 receipt before any further test action. No inference on the internal test is part of Steps 20–23.

Step 23 packages private Windows inference with two team checkpoints and the separate Quito candidate. Verify start-up on the authorized laptop, HTTPS access and real iPhone Safari and Android Chrome sessions. Physical-phone performance and Azerbaijan generalization remain unverified. Older entries below retain their original dates.



Team 22 · AI Academy · Track 3 · Updated 14 December 2026 · Due 18 December 2026

<!-- RoadGuard 2026-12-14 Step 18 completed, Step 19 protocol -->

## Step 18 complete · Internal test pending

The selected detector is the original Step 16 YOLO11s at imgsz 640. Before the internal test, fix D00, D10 and D20 at 0.25 and D40 at 0.20. Keep class-aware NMS at 0.70 and match at IoU 0.50. Use a 0.001 confidence floor for AP. Test results are pending. Keep the trained YOLO11n for a matched mobile benchmark only.

| Step | Evidence and interpretation |
| --- | --- |
| 14–15 | Job 100 exported D40 examples. Lowering YOLO11n confidence from 0.25 to 0.05 increased true positives from 1 to 5 and false positives from 1 to 74. |
| 16 | On 425 validation images YOLO11s reached mAP50 0.1952, mAP50–95 0.0732 and D40 AP50 0.1338. YOLO11n reached 0.1810, 0.0664 and 0.0756. Paired server medians were 9.21 and 9.10 ms, respectively. |
| 17 | Slurm job 184 printed D40 PAIR COMPLETE. At 0.25 YOLO11s reproduced 4 TP, 8 FP and 25 FN. YOLOX-Tiny produced 0 TP, 5 FP and 29 FN at the same threshold. |
| 17 decision | Keep the external pothole locator outside the default detector. See [experiments](../../EXPERIMENTS.md). |
| 18 | On the same 425 validation images, disabling Mosaic reduced mAP50 from 0.1952 to 0.1624, mAP50–95 from 0.0732 to 0.0596 and D40 AP50 from 0.1338 to 0.0850. The team reported NO MOSAIC COMPLETE. |

**Step 18 preparation.** The team confirmed six document updates and a backup in `docs-before-step18-hwq7z1_o`. Cached validation replay gave F1 0.200 for the raw union and 0.206 after suppressing duplicate boxes. Both raised alarms in 24 of 402 D40-negative images. YOLO11s at 0.20 gave F1 0.217 with alarms in 3 of 402 images.

**Step 19.** Validate the selected weights once on 428 internal test frames containing 260 annotations. Record fixed operating metrics, AP, errors and timing. The app will use the team’s actual trained weights. The mobile camera, authorized HTTPS host and obstacle dataset checks remain pending. Do not use the test to retune.

## Earlier validation through Step 13

**Step 13 complete · Keep 640 px for the existing YOLO11n checkpoint.** The team supplied the completed size-check log. The checkpoint trained at 640 px was evaluated at two input sizes on the same 425 validation images. The stored receipt is `runs/validation/yolo11n_input_sizes_v1/size_check.json`.

| Validation input | mAP50 | mAP50–95 | D40 AP50 | D40 TP | D40 FP | D40 FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 px | 0.1810 | 0.0664 | 0.0756 | 1 | 1 | 28 |
| 960 px | 0.1291 | 0.0478 | 0.0677 | 1 | 1 | 28 |

At confidence 0.25 and matching IoU 0.50, both sizes found 1 of 29 potholes (3.45% recall) with one false alarm. Raising the inference size reduced overall mAP50–95 by 0.0186. This comparison applies to these weights. Steps 14–17 above cover the subsequent error review and model comparisons.

| Completed work | Evidence |
| --- | --- |
| Steps 7–8 · Czech data acquisition and preparation | ZIP integrity passed. The 2,829 annotated source images yielded 1,745 boxes and 1,757 empty labels. The official test release contains 709 images without XML annotations. |
| Step 9 · Frozen labeled split | 1,976 train, 425 validation, 428 internal test. Zero of 974 checked visual pairs crossed partitions. The split definition is in `data/processed/rdd2022_czech_split_v1/data.yaml`. Class IDs are 0 D00, 1 D10, 2 D20, 3 D40. |
| Step 10 · GPU pilot | Slurm job 66 completed two YOLO26n epochs on the pilot subset and verified checkpoint resume. |
| Steps 11–12 · Full baseline and comparison | Both nano models completed 50 epochs. B01 weights are in `runs/baseline/yolo11n_czech_v1/fit/weights/best.pt`. Matched validation results are in `runs/comparison/yolo26n_czech_v1/comparison.json`. |

| Pavement model | Val mAP50 | Val mAP50–95 | Val D40 recall | Median latency on Academy GPU |
| --- | ---: | ---: | ---: | ---: |
| B01 · YOLO11n | 0.1810 | 0.0664 | 0.0345 | 8.81 ms |
| C01 · YOLO26n | 0.1592 | 0.0588 | 0.1034 | 10.07 ms |

Among the two nano models, YOLO11n led on aggregate validation accuracy and measured latency. YOLO26n recovered a larger share of the 29 labeled potholes at the reported operating point. Both missed most potholes. The labeled internal test set is reserved for one final evaluation after selection. Phone latency and live accuracy still require device tests.

### Agreed scope, 10 December

- **Pavement detection.** The primary deliverable is a scientifically evaluated detector. Dataset preparation and splitting are complete for the Czech baseline.
- **Mandatory final demo.** A user opens the application on a smartphone, grants rear-camera access, points it at a road and sees predictions from the trained model. Acceptance covers iPhone Safari and Android Chrome. Implementation belongs to the frontend and backend stages.
- **Mountain roads.** Investigate visible rocks and rock fragments already on the roadway after the pavement baseline review. Integrate a separately evaluated obstacle detector into the same app if its data qualify. Dataset reviews, obstacle results and live phone measurements are pending.
- The [roadmap](../../ROADMAP.md) sets the work order and acceptance checks. The [decision log](../../DECISIONS.md) records the split, model and deployment constraints.
