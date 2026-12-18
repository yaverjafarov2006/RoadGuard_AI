# Project status

Team 22 · 17 December 2026 · Submission due 18 December 2026

## Verified

- The frozen Czech split contains 1,976 training images, 425 validation images and 428 internal test images. The data audit found no cross-partition matches among 974 checked visual pairs.
- The team trained YOLO11s and YOLO11n. The original YOLO11s at 640 px leads the team models on validation mAP50–95. The model with Mosaic disabled performed worse. See the [experiment register](EXPERIMENTS.md).
- The trusted Windows 23 package verified all three checkpoints. The laptop's RTX 4050 ran the two team models and the external Quito comparator. Their CPU and GPU visible boxes agreed within the reference-image tolerances.
- Private HTTPS and a live iPhone 14 Pro Max Safari session worked. The saved 224-frame timing run used Quito. The operator subsequently reported a successful field check. No independently labeled field set was supplied.
- The optional Step 35 camera modifications were deferred by the team. This delivery preserves the tested Step 23 phone client and Step 30 RTX runtime.

## Live dashboard · Step 37

On 17 December the operator confirmed that phone detections appeared automatically in the [dashboard](dashboard37/). This check covered phone-to-laptop delivery. The earlier 224-frame run measured the original phone workflow. Panel latency, GPS accuracy and the number of distinct defects have not been measured in the field.

The dashboard keeps evidence on the presenter’s laptop. A reviewer can inspect the image, accept or flag the observation, and export the filtered history. The validation example is labeled separately and excluded from field reports.

## Presentation

The presenter reports recording a field demonstration on the team iPhone. The team will show its own phone for the live segment and keep the recording available for playback. The audience needs no individual access. The recording remains outside the repository. Confirm the displayed model from the recording before identifying it. See the [presenter guide](docs/DEPLOYMENT.md).

## Open evidence

The latest Step 23 log found no Step 19 receipt. The 428-image internal test therefore has no verified score here. Check for a completed receipt, a start marker or an active job on the original system before any test action. The source release never triggers a test job. No model should be tuned against that holdout.

Android Chrome, matched phone sessions for the two team detectors and an independently scored local sample remain unverified. There is no supported obstacle detector in this build. Live inference depends on a reachable inference host. See the [roadmap](ROADMAP.md) and [historical status](docs/history/PROJECT_STATUS.md).
