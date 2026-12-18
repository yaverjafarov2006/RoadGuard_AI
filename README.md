# RoadGuard AI

**Team 22 · AI Academy · Deep Learning · 2026**

RoadGuard AI locates visible cracks and potholes in road photographs and live phone frames. A phone sends one JPEG at a time to FastAPI on the presenter’s laptop. The app draws each result on its matching frame, shows confidence and response time, and lets the operator compare three detectors on one image.

[Live dashboard](#live-review-dashboard) · [Presenter’s demo guide](docs/DEPLOYMENT.md) · [Validation results](EXPERIMENTS.md) · [Dataset](DATASET_CARD.md) · [Project status](PROJECT_STATUS.md) · [Roadmap](ROADMAP.md)

## Live iPhone demo

On wet pavement, RoadGuard follows a longitudinal crack on the left and flags a possible pothole on the right. Both recordings show **Quito YOLOv8s**, the external model running on the laptop’s RTX 4050.

[![Two iPhone recordings side by side. Yellow boxes follow a crack and orange boxes mark possible potholes. Each screen shows the frame count, FPS and processing times.](docs/roadguard-live.gif)](docs/roadguard-iphone-demo.mp4?raw=true)

[Download both recordings · MP4 · 29 seconds](docs/roadguard-iphone-demo.mp4?raw=true) · The silent video shows the crack first, then the pothole at 0:10. We cropped out the private browser address.

<details>
<summary>View two field screenshots and their frame timings</summary>

| Longitudinal crack · D00 | Possible pothole · D40 |
| :---: | :---: |
| [![Frame 268 with two overlapping yellow boxes along the same crack](docs/roadguard-crack.png)](docs/roadguard-crack.png) | [![Frame 68 with an orange box on a water-covered patch of pavement](docs/roadguard-pothole.png)](docs/roadguard-pothole.png) |
| Frame 268 · 2.0 FPS | Frame 68 · 0.8 FPS |
| Model 95 ms · Display 447 ms | Model 90 ms · Display 957 ms |

The two boxes in frame 268 overlap on the same crack. In frame 68, standing water obscures the pavement. Both examples need visual review.

</details>

The percentages on screen are confidence scores for individual predictions. We measured detection accuracy separately on the [labeled validation set](#results-at-a-glance).

## What the models detect

| ID | Label | Damage |
| --- | --- | --- |
| 0 | D00 | Longitudinal crack |
| 1 | D10 | Transverse crack |
| 2 | D20 | Alligator crack |
| 3 | D40 | Pothole |

The app starts with the team's **YOLO11s**. The second team model, YOLO11n, provides a smaller comparison. Quito YOLOv8s is an external model by daros10. The phone supports photo uploads, rear camera capture, confidence adjustment, overlay toggling, per-frame counts, annotated snapshots and JSON export. GPS is opt-in and is added locally to exported JSON.

## Live review dashboard

With auto-send on, [Panel 37](dashboard37/) adds a phone frame to the laptop’s review queue when a prediction passes the confidence threshold. The team verified iPhone-to-dashboard delivery on 17 December 2026.

[![Panel 37 in Azerbaijani. A yellow box marks a possible longitudinal crack in the selected photo. Three observations await review and one has been checked.](docs/roadguard-dashboard.svg)](docs/roadguard-dashboard.svg)

*In this local demo, the external Quito YOLOv8s model ran on CPU using [RDD2022 Czech photos](THIRD_PARTY.md). The yellow box marks a possible longitudinal crack in `Czech_003285` with 71.1% confidence. Both screenshots use a separate demo database.*

- **Find a frame.** Follow the latest observation with **Son qeyd** or open **Tarixçə** to filter by date, damage class and review status.
- **Review the prediction.** Zoom in and toggle the boxes to inspect the pavement. Choose **Təsdiqlə** to confirm a finding or **Yanlış siqnal** to flag a false alarm. **Şəkli yüklə** saves the current view as a PNG.
- **Share a report.** Open **Hesabat** to see counts by status and damage class. Export the filtered records as CSV or JSON, or print the summary to PDF.

<details>
<summary>View the report for these four photos</summary>

[![Report showing four observations, three pending and one checked, plus counts by damage class and CSV, JSON and print controls.](docs/roadguard-report.svg)](docs/roadguard-report.svg)

The fifth row is a built-in sample (**Sınaq**), so it stays out of the report. One photo contains both a crack and a possible pothole, so the four photos contribute five class counts.

</details>

### Run the dashboard

Run these commands from the repository root on the verified presenter laptop. Skip the build command if the package is already in Downloads.

```powershell
py -3.12 -B .\dashboard37\build.py "$HOME\Downloads\RoadGuard_Panel37.pyz"
py -3.12 -I -B "$HOME\Downloads\RoadGuard_Panel37.pyz" --start
```

The phone opens the existing private HTTPS address. The operator opens [the dashboard on the laptop](http://127.0.0.1:8723/dashboard). Each has its own access code. Follow the [demo guide](docs/DEPLOYMENT.md) for pairing and a known-image check.

Auto-send is on by default. You can switch it off on the phone before capture. Panel 37 saves observations locally in SQLite. Live GPS sharing and GPS export are separate opt-in settings. Nearby frames can show the same defect even after duplicate suppression.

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

The presenter connects the iPhone over a private HTTPS link. Live inference on the laptop requires the verified Windows 23 package and RTX environment. The [operator guide](docs/DEPLOYMENT.md) explains how to run that installation. The repository includes the public demo above. Model binaries, private runtime files, original captures, tunnel addresses and access codes stay off GitHub.

| Directory | Contents |
| --- | --- |
| [scripts](scripts/) and [slurm](slurm/) | Data preparation, training, comparisons, evaluation and GPU checks |
| [windows](windows/) | Original Step 23 FastAPI service, mobile client and CPU setup source |
| [dashboard37](dashboard37/) | Phone synchronization, review dashboard, local storage, tests and launcher build |
| [RTX host](roadguard_rtx.py) | Private GPU service for the presenter’s phone and laptop |
| [metrics](metrics/) | Redacted timing and validation records |
| [docs/history](docs/history/) | Earlier decisions, resource notes and experiment logs |

The research scripts are a portable source snapshot. Paths in the release copy use the project working directory and active Python environment. Keep the original dataset, split manifest, private artifacts and scheduler history on the research host. The deployment procedure never starts training or a holdout evaluation. See [decisions](DECISIONS.md), [compute](GPU_BUDGET.md) and [third-party credits](THIRD_PARTY.md).
