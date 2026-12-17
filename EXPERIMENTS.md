# Experiment register

[Earlier experiments and threshold sweeps](docs/history/EXPERIMENTS.md) · [Machine-readable validation summary](metrics/validation.json)

## Model selection

| Detector | Input | Val mAP50 | Val mAP50–95 | Val D40 AP50 |
| --- | ---: | ---: | ---: | ---: |
| YOLO11n | 640 | 0.1810 | 0.0664 | 0.0756 |
| YOLO11s | 640 | 0.1952 | 0.0732 | 0.1338 |
| YOLO11s, Mosaic disabled | 640 | 0.1624 | 0.0596 | 0.0850 |

The AP rows use the 425-image validation set. Keep the original YOLO11s. The size and augmentation comparisons were single training runs. Confidence cutoffs below are choices for displaying and counting detections. They do not define AP.

## Potholes at IoU ≥ 0.50

| Model | Cutoff | TP | FP | FN | F1 | Alarm frames out of 402 negatives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 0.20 | 5 | 12 | 24 | 0.217 | 3 |
| YOLO11s | 0.25 | 4 | 8 | 25 | 0.195 | 2 |
| Quito, external | 0.25 | 10 | 13 | 19 | 0.385 | 9 |

Each label can match at most once. A prediction can be unmatched on a positive image too. The tested threshold grid favored 0.25 for Quito. The 0.20 model union had 10 true positives and 24 false positives. The team model added no new D40 matches to Quito at that cutoff. Unknown external training overlap and threshold selection limit comparability.

## Windows demonstration

One known validation frame was repeated after warm-up. CPU n = 10, GPU n = 30. Timings include model preprocessing and postprocessing.

| Detector | CPU median | RTX median | RTX p95 |
| --- | ---: | ---: | ---: |
| Team YOLO11s | 95.1 ms | 11.7 ms | 13.0 ms |
| Team YOLO11n | 43.4 ms | 11.2 ms | 15.2 ms |
| External Quito YOLOv8s | 388.7 ms | 12.4 ms | 13.2 ms |

For visible boxes on that frame the class matched, box IoU was at least 0.95 and score differences were at most 0.02. This is a startup consistency check. It does not estimate detection quality.

## Mobile demonstration

The iPhone Safari session used Quito at 0.25. It processed 224 frames at a reported 6.87 FPS. Median capture-to-display time was 121 ms, p95 was 190 ms and model median was 45.2 ms. The first display took 1,124 ms. Camera, JPEG, transport and browser delays are included in the display estimate. See the [timing records](metrics/README.md). The session has no per-frame ground truth and cannot measure accuracy.
