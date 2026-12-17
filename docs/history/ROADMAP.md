# RoadGuard AI roadmap

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17–18 December 2026 · Remaining acceptance checks

1. Check the existing Step 19 receipt and preserve the one-pass protocol. Step 23 reports file presence only. Investigate incomplete evidence before any action on the holdout.
2. Verify the Windows package and the three checkpoint checksums. Rehearse photo analysis with the known validation reference. Measure the two team models on matched, unseen scenes and keep Quito as a separate comparator.
3. Use an authorized private HTTPS address for iPhone Safari and Android Chrome. Record real processed FPS, median and p95 time to display, false alarms and misses. Verify camera permission denial, stop, restart, rotation and saving. Keep the actual trained RoadGuard model in the live demonstration.
4. Preserve reports and a recording from the rehearsal. State the generalization limits and any untested features at submission. No mountain hazard category is supported by this build. The earlier eligibility checks still apply.



Updated 14 December 2026. Submission is due 18 December. The Czech pavement detector is the primary objective. The progress note below supersedes earlier targets for work through 15 December.

<!-- RoadGuard 2026-12-14 Step 18 completed, Step 19 protocol -->

### Progress on 14 December

Steps 14–18 are complete. The selected detector is the original Step 16 YOLO11s at imgsz 640. Before the internal test, fix D00, D10 and D20 at 0.25 and D40 at 0.20. Keep class-aware NMS at 0.70 and match at IoU 0.50. Use a 0.001 confidence floor for AP. Test results are pending. Protect time for the mandatory smartphone demonstration.

- **14 December.** The no-Mosaic comparison is complete. Run the internal test once, retain the test evidence and transfer the private model package to an authorized team device. Review obstacle data separately. No obstacle class has qualified yet.
- **14–15 December.** Connect image upload and the mandatory phone camera to an authorized FastAPI inference host. Use the selected YOLO11s weights, then compare YOLO11n on matched mobile scenes. Keep the acceptance checks below unchanged.
- **16–18 December.** Protect the integrated evaluation, rehearsal and submission dates. Report remaining limits, including D40 misses and unsupported obstacle categories.

### Original schedule and acceptance checks

| Dates in December | Work | Evidence to retain |
| --- | --- | --- |
| 6 | Confirm JupyterLab access. Inspect the team Python environment, storage and scheduler. Check the fast-slice balance. If necessary, install the Academy-compatible PyTorch build and matching torchvision, then verify the debug slice. | Terminal output, package versions, successful debug job and budget source. |
| 7–8 | Check download sizes against free space. Acquire selected releases in the team workspace. Inspect annotation samples, decode images, check boxes, audit missing labels and duplicates, group related images, then freeze the split. | Source manifests and checksums, annotation overlays, class and source distributions, split manifest and dataset card. |
| 9–10 | Completed the Slurm pilot, checkpoint-resume check, 50-epoch YOLO11n baseline and matched YOLO26n comparison. | Pilot log, checkpoints, validation summaries and GPU timings. See [project status](../../PROJECT_STATUS.md). |
| 10–11 | Step 13 completed. Retain 640 px for the existing YOLO11n. Next, inspect the per-class AP in the saved validation receipt and review missed potholes and false alarms at the recorded threshold. | The 640/960 size-check log gives a −0.0186 change in mAP50–95 at 960 px and 28 D40 misses at either size. Retain annotated error examples and the selection rationale. |
| 11–13 | After the pavement review, audit the three obstacle dataset candidates below. In parallel, budget one larger pavement model for comparison with the selected lightweight model. Use the same frozen pavement split and a matched training and inference protocol. | Source audit and per-class inclusion decisions. Record both pavement checkpoints, configurations, validation results, memory and inference costs. |
| 12–14 | Freeze pavement model, resolution and operating point on validation evidence, then evaluate the chosen configuration once on the 428 labeled internal test images. Check independent Azerbaijan imagery if collected and labeled. Train a separate obstacle model only for eligible classes. | Per-class AP, precision, recall, confusion matrix, representative misses and false alarms. Keep external results and obstacle results separate from the Czech test score. |
| 14–15 | Connect image upload to FastAPI using the selected weights. Add the mandatory mobile rear-camera path on the authorized HTTPS endpoint. Integrate any qualified obstacle model into both modes. | Upload and live overlays from real trained checkpoints, model identifiers and two physical-phone session records. |
| 16 | Evaluate the integrated system on both phones. Exercise slow connections and user controls. Verify the demo can be reproduced and back up weights and results in an authorized location outside the Academy. Finish the English README and scientific report. | Device/browser versions, accuracy and latency tables, saved captures, outstanding failures, reproduction commands and backup locations. |
| 17 | Rehearse the live smartphone demonstration at the venue or on the intended network. Prepare English slides, speech, jury questions, demo recording and the planned CV/LinkedIn descriptions. | Rehearsal with the actual camera and trained model, supporting recording, results and submission checklist. |
| 18 | Demonstrate live phone inference and submit the evaluated system and required materials. | Demonstration on a physical phone, submitted revision and receipt. |

### Mobile camera acceptance

1. On a physical iPhone in Safari and an Android phone in Chrome, open the responsive HTTPS site. Tap **Start Live Detection**, grant camera permission and activate the rear camera through the browser Camera API. **Stop Live Detection** must release the stream. Check denial, restart and orientation changes.
2. Send sampled frames to FastAPI over a secure WebSocket or a measured, efficient equivalent. Use the actual trained RoadGuard weights. Return boxes, class names and confidence scores for the corresponding frames. Verify overlay alignment on a known road scene and on a live view after rotation.
3. Display live detection statistics, processed FPS, inference latency and an adjustable confidence threshold. Adapt the sampling rate or frame size to service capacity, bound the number of in-flight frames and discard stale results. Measure end-to-end delay from frame capture to displayed prediction as well as model time.
4. Count unique damage only after comparing tracked events with manually counted repeated views. Where tracking is unreliable, label counts as detections per frame. Let the user capture and save an annotated frame and its detection results. Request location permission separately, only if the user chooses to attach GPS.
5. Compare the lightweight and larger trained pavement checkpoints using matched scenes, phones, network and host. Report class-level validation accuracy, processed FPS, median and p95 capture-to-overlay delay, and behavior under load. Record the chosen model and why. If both detectors qualify, repeat latency and overlay checks with both active.
6. Rehearse on an authorized HTTPS endpoint reachable from both phones. Decide the deployment host during app development after testing permissions, connectivity and capacity. Consider ONNX and Core ML export of the best lightweight model for future offline iPhone work only after mandatory tests pass. Validate exported predictions against the original weights before reporting parity.

### Mountain-road data and evaluation

The first target is visible **Fallen Rock** and **Rock Debris** already on the road. **Landslide Debris**, **Fallen Tree** and **Road Debris** are candidates for inclusion per class. Detection describes current obstacles. Forecasting rockfalls or landslides is outside scope.

| Candidate source awaiting review | Question to answer before use |
| --- | --- |
| [Rocks Dataset](https://universe.roboflow.com/mannequin/rocks-9e3z8) | Do images show road obstruction, roadside rocks and usable localization labels? Can annotators consistently distinguish an individual rock from fragments? |
| [Road Debris Dataset, version 3](https://universe.roboflow.com/hind-althabi/road-debris-iya6s/dataset/3) | Which material or obstacle types are labeled? Do broad debris labels and annotation coverage support any of the proposed classes? |
| [Lost and Found Dataset](https://huggingface.co/datasets/iis-esslingen/LostAndFoundDataset) | What annotation geometry and class detail are available? Does the original license permit the intended use? Could generic obstacle labels support a separate evaluation? |

For each source, trace the original release and version, provenance, licensing and allowed training, demo and redistribution uses. Inspect images and labels together. Record geometry, missing objects, class definitions and counts, scene or sequence counts, negative scenes, camera viewpoint and mountainous-road coverage. Group related scenes, check duplicates and keep an independent obstacle holdout. Record any license or evidence gap before admitting a class.

Define a positive for rock hazards by occupancy of the drivable roadway. Include cliffs, rocks on verges and clear roads as hard negatives. Flag ambiguous road edges, occluded boundaries and mixed debris for review. Evaluate per-class precision, recall and AP on held-out scenes, review misses on small fragments, and measure false alarms on images with off-road rocks only. State sample sizes. Keep the obstacle model separate where labels are incomplete across tasks. Integrate only classes supported by both reliable training data and measured results.

If time or data are limiting, protect pavement evaluation, the phone benchmark and the live demonstration. Report unsupported obstacle classes and the missing evidence. Defer optional exports, prerecorded video, segmentation and tiling before reducing essential evaluation.
