# Engineering and research decisions

> Historical records through Step 23. For the latest release see [project status](../../PROJECT_STATUS.md).

## 17 December 2026 · Separate the benchmark from the field trial

Continue the original Step 19 protocol for the team YOLO11s. Keep the external Quito detector separate at 640 px and 0.25 for each class during the phone trial. Quito at D40 0.25 recovered the same number of labels as 0.20 with three fewer extra boxes. The threshold was chosen on validation data. Upstream RDD training overlap is possible.

Exclude D40_close from this trial. It matched zero D40 labels at 0.20, 0.35 and 0.50. At 0.20, the union of Quito and the team model added eight extra boxes over Quito alone and recovered no additional D40 labels. Keep the team YOLO11n as a latency comparator. Never sum detections across frames without verified tracking. Use the Windows host on an authorized private route with one frame in flight and a matched-frame overlay. No model, class mapping or split changes were applied.



<!-- RoadGuard 2026-12-14 Step 18 completed, Step 19 protocol -->

## 14 December 2026 · Selection after Step 18

- The selected detector is the original Step 16 YOLO11s at imgsz 640. Before the internal test, fix D00, D10 and D20 at 0.25 and D40 at 0.20. Keep class-aware NMS at 0.70 and match at IoU 0.50. Use a 0.001 confidence floor for AP. Test results are pending. Keep YOLO11n as the lightweight phone comparator.
- Keep YOLOX-Tiny outside the default inference path. On the cached validation records the filtered combination found 7 of 29 D40 targets with 32 false boxes and 24 D40-negative alarm frames. YOLO11s alone at 0.20 found 5 with 12 false boxes and 3 affected negative frames. The single detector had higher F1 (0.217 versus 0.206). This comparison covers these operating points only.
- D40 confidence 0.20 gave the highest validation F1 of the five tested YOLO11s thresholds. It caught 5 of 29 potholes with 12 extra boxes. At 0.25 the same model caught 4 with 8 extra boxes. Prioritize the measured balance of precision and recall for this class. Keep 0.25 in the validation comparison table.
- On the same 425 validation images, disabling Mosaic reduced mAP50 from 0.1952 to 0.1624, mAP50–95 from 0.0732 to 0.0596 and D40 AP50 from 0.1338 to 0.0850. Keep both runs. This single-seed experiment supports choosing the original weights for this release. Avoid general claims about Mosaic.
- Lock the selected checkpoint, evaluation code, thresholds and manifest before scoring. Preserve a cached pass and refuse accidental re-evaluation. Report the Czech internal holdout separately from future mobile or external tests.

## Earlier decisions

| Date | Decision | Reason and review condition |
| --- | --- | --- |
| 2026-12-06 | Verify local JupyterLab access before changing the shared environment. | The active VPN is user-reported. The team interpreter, account balance and scheduler need direct evidence. |
| 2026-12-06 | Run all GPU operations through Slurm. Start with a short debug allocation. | The Academy assigns GPU slices through the scheduler and reserves the notebook for light CPU work. |
| 2026-12-06 | Start with bounding-box detection and finalize classes after inspecting labels. | The published sources use different taxonomies. A repair or a manhole label alone cannot establish a defect. |
| 2026-12-06 | Select models using validation data and reserve labeled test images for final evaluation. | Comparing models on the same held-out groups makes the reported differences interpretable. |
| 2026-12-06 | Start the demo with image upload and local inference on trained weights. | This delivers a verifiable inference path without depending on public access to the private Academy server. |
| 2026-12-06 | Include YOLO26n as the first training candidate and YOLO11n as the comparison baseline. | Ultralytics lists YOLO26 as its latest released family. Benchmark both on pavement damage before selecting the model for the demo. The earlier YOLO11n environment test can proceed independently. [Ultralytics model catalog](https://docs.ultralytics.com/models/) |
| 2026-12-10 | Preserve the Czech data release, preprocessing, four class IDs, frozen split, environment, checkpoints and experiment outputs. Continue with Step 13. | Reuse completed work. Any proposed change to class mappings or split membership requires a technical justification and the team's prior approval. Use separate paths for future obstacle data, weights and evaluations. |
| 2026-12-10 | Use YOLO11n provisionally for the pavement resolution check. Select the final configuration using validation results. | B01 leads on aggregate validation mAP and GPU latency. C01 has higher D40 recall. Inspect misses and false alarms before fixing the operating point. Reserve the 428-image labeled test split for the final assessment. |
| 2026-12-10 | Keep upload-first delivery and require live smartphone inference in the final demonstration. | Upload provides the first integration test. Rear-camera inference needs a phone-reachable, trusted HTTPS origin and a measured inference service. Prerecorded video remains optional. |
| 2026-12-10 | Benchmark a lightweight and a larger trained pavement model on the same phone workflow. | The two completed models are both nano variants. A matched larger checkpoint, physical-device tests and end-to-end measurements are required for a mobile size comparison. Existing GPU timings cover only one part of that path. |
| 2026-12-10 | Plan to run FastAPI and the trained weights on an authorized team-controlled host reachable by both phones over trusted HTTPS. | Confirm host permission, model-use terms, reachability and capacity before deployment. If a suitable team endpoint is unavailable, seek an approved hosted inference service and repeat the phone tests there. Public Academy GPU hosting requires explicit authorization. |
| 2026-12-10 | Keep pavement and obstacle annotations separate. Prioritize Fallen Rock and Rock Debris located on the carriageway. | A pothole-only or obstacle-only label set can leave real objects unmarked and penalize correct detections. Admit obstacle classes only after the source audit and held-out evaluation. Return separately named detector outputs through one application. |
| 2026-12-10 | Count unique damage only where tracking has been validated. Make GPS opt-in and saves user-initiated. | Repeated frame detections can inflate totals. Expose per-frame counts where tracking is unreliable. Camera detection must work when location permission is declined. |
| 2026-12-10 | Step 13 complete. Keep 640 px for inference with the current YOLO11n baseline. | On the same 425 validation images, 640 px had higher mAP50, mAP50–95 and D40 AP50. At confidence 0.25 and matching IoU 0.50 both sizes produced 1 TP, 1 FP and 28 FN for D40. Review the misses before model selection. |
