# RoadGuard AI

**Team 22 · AI Academy · Deep Learning · 2026**

RoadGuard AI locates visible cracks and potholes in road photographs and live phone frames. A phone sends one JPEG at a time to FastAPI on the presenter’s laptop. The app draws each result on its matching frame, shows confidence and response time, and lets the operator compare three detectors on one image.

[Live dashboard](dashboard37/) · [Presenter’s demo guide](docs/DEPLOYMENT.md) · [Validation results](EXPERIMENTS.md) · [Dataset](DATASET_CARD.md) · [Project status](PROJECT_STATUS.md) · [Roadmap](ROADMAP.md)

## What the models detect

| ID | Label | Damage |
| --- | --- | --- |
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

The app starts with the team's **YOLO11s**. The second team model, YOLO11n, provides a smaller comparison. Quito YOLOv8s is an external model by daros10. The phone supports photo uploads, rear camera capture, confidence adjustment, overlay toggling, per-frame counts, annotated snapshots and JSON export. GPS is opt-in and is added locally to exported JSON.

## Live review dashboard

With [Panel 37](dashboard37/), the presenter can point an iPhone at the road and see a new observation appear on the laptop. Each saved frame includes the model, time, confidence and boxes. A reviewer can confirm a finding, flag a false alarm, browse history and export a report. The team confirmed automatic delivery from the phone to the dashboard on 17 December 2026.

Run these commands from the repository root on the verified presenter laptop. Skip the build command if the package is already in Downloads.

```powershell
py -3.12 -B .\dashboard37\build.py "$HOME\Downloads\RoadGuard_Panel37.pyz"
py -3.12 -I -B "$HOME\Downloads\RoadGuard_Panel37.pyz" --start
```

The phone opens the existing private HTTPS address. The operator opens [the dashboard on the laptop](http://127.0.0.1:8723/dashboard). Each has its own access code. Follow the [demo guide](docs/DEPLOYMENT.md) for pairing and a known-image check.

Automatic saving starts enabled. It can be switched off on the phone. The local SQLite history stores observations that pass the active threshold. GPS sharing with the panel requires a separate opt-in. Nearby frames can describe the same defect even after duplicate suppression. Validation examples stay out of field totals and reports.

## Results at a glance

The labeled RDD2022 Czech subset provided 1,976 training, 425 validation and 428 reserved internal test images. The validation split contains 29 pothole boxes in 23 positive frames.

| Detector | Validation mAP50 | Validation mAP50–95 | D40 F1 | D40 cutoff | Laptop RTX median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Team YOLO11s | 0.1952 | 0.0732 | 0.217 | 0.20 | 11.7 ms |
| Team YOLO11n | 0.1810 | 0.0664 | — | — | 11.2 ms |
| External Quito YOLOv8s | — | — | 0.385 | 0.25 | 12.4 ms |

These timing measurements predate Panel 37. The RTX medians use 30 repetitions of one known image after warm-up. A separate private iPhone Safari session using Quito reported **6.87 processed FPS** with 121 ms median and 190 ms p95 time to display across 224 frames. Network and device conditions matter.

**Important limits.** YOLO11s found 5 of 29 validation potholes at its default threshold and produced 12 unmatched detections. Quito found 10 and produced 13 unmatched detections. Its training overlap with this dataset is unknown. No verified internal-test result is available here. No measured Azerbaijani field accuracy, unique-object tracking or mountain obstacle coverage is claimed. This research prototype requires visual review. Operate it while stationary.

## Inspect the work

Run from the source root with Python 3.12. The timing summary uses the standard library. The HTTP tests also use FastAPI, Uvicorn, NumPy and HTTPX. The test runner reports skips if those test dependencies are missing.

```sh
python tools/summarize.py
python -B -m unittest discover -s tests -v
```

The presenter uses a private iPhone connection and has recorded the field demonstration. Live inference on the laptop requires the verified Windows 23 package and RTX environment. The [operator guide](docs/DEPLOYMENT.md) explains how to run that installation. This repository excludes all model binaries, private runtime files, photos, tunnel addresses and access codes.

| Directory | Contents |
| --- | --- |
| [scripts](scripts/) and [slurm](slurm/) | Data preparation, training, comparisons, evaluation and GPU checks |
| [windows](windows/) | Original Step 23 FastAPI service, mobile client and CPU setup source |
| [dashboard37](dashboard37/) | Phone synchronization, review dashboard, local storage, tests and launcher build |
| [RTX host](roadguard_rtx.py) | Private GPU service for the presenter’s phone and laptop |
| [metrics](metrics/) | Redacted timing and validation records |
| [docs/history](docs/history/) | Earlier decisions, resource notes and experiment logs |

The research scripts are a portable source snapshot. Paths in the release copy use the project working directory and active Python environment. Keep the original dataset, split manifest, private artifacts and scheduler history on the research host. The deployment procedure never starts training or a holdout evaluation. See [decisions](DECISIONS.md), [compute](GPU_BUDGET.md) and [third-party credits](THIRD_PARTY.md).
