# RoadGuard AI | Windows field trial

> Original private Step 23 instructions. These apply to the complete private kit on the presenter’s laptop. This source directory excludes weights, the manifest and the validation JPEG. For the presenter’s RTX session follow the [demo guide](../docs/DEPLOYMENT.md).

This is a private CPU build for an authorized team laptop. Keep the package, pairing code and team weights private. All three checkpoints are copied from the verified project. No retraining occurs.

## First start

1. Use Windows x64 and 64-bit Python 3.12. Extract the whole archive into a new, short local path such as `C:\RoadGuard23`. Check its SHA-256 against the Academy terminal if the transfer is in doubt. Use only your trusted project copy.
2. Double-click `SETUP.cmd` once. It downloads the CPU-only PyTorch stack and Python dependencies into a dedicated .venv folder. Allow internet access and several GB of space. This does not modify the Academy environment. Keep the package at the same path after setup. The exact installed versions are recorded in .venv/roadguard-installed.txt.
3. After SELF-CHECK PASSED, open `START.cmd`. The desktop browser opens on the loopback address. The console shows a temporary pairing code. If necessary, open http://127.0.0.1:8722 on the laptop and enter that code. Ctrl+C ends the host.
4. Pick Quito and check the supplied validation image. Expect a D40 score near 0.47. Use Compare models for a matched-frame comparison and then select Team 22's YOLO11s. The reference is a known validation example. It is not evidence of new-scene accuracy.
5. Test with a previously unseen JPEG or PNG. Camera access is a separate check below. The CPU host can still process saved local photos if the venue has no internet after setup.

## Private phone connection

Camera access requires a secure browser context. A phone's localhost refers to the phone. Use an authorized HTTPS route to the Windows host, never an Academy or JupyterLab address. The app accepts a private HTTPS reverse proxy to 127.0.0.1:8722 with the original path and X-RoadGuard header. The app sends a JPEG per request with at most one request in flight. Do not publish a public tunnel or expose JupyterLab.

An optional route is Tailscale Serve on a team-approved private network. Only use this if both devices are enrolled, certificate issuance is allowed and approved access controls restrict the intended audience. On Windows, review `tailscale serve status` first. Skip this route if a service is already configured on the same address. With the app open, run `tailscale serve 8722` in a separate PowerShell window. Open the displayed private HTTPS URL on the paired phone, enter the code from the app console and select Start Live Detection. Use Ctrl+C in the Serve window after testing, then check Serve status. No automatic sharing or certificate changes are performed by this kit. Follow the network owner’s instructions if prerequisites are missing.

Official references are [Tailscale Serve](https://tailscale.com/docs/reference/tailscale-cli/serve) and [MDN camera requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).

## Measurement

- The default team model is RoadGuard YOLO11s at 640. The team YOLO11n is a speed comparator. Both use confidence 0.25 for cracks and 0.20 for D40. Quito uses 0.25 for all classes. Moving the confidence slider changes every class until Reset. Confidence is an uncalibrated score. It says nothing about physical severity.
- A captured frame is presented together with its own boxes. The canvas shows processed frames. Counts are per frame because tracking has not been validated. Per-frame counts must never be summed into unique road defects. GPS is optional. JSON includes the device's measured position and its timestamp only when explicitly requested. Avoid including sensitive data.
- Stop, compare all three models on exactly the same JPEG and save JSON. The selected model's cached result is reused. Model time includes preprocessing and postprocessing on the host. Display time is an approximation from frame capture to the browser's render callback. FPS uses a rolling window. Median and p95 refer to the latest 300 processed frames at most. Session records exclude intervals with no processed frames from the sample count. Switching the model starts a new session.
- Use new, independently labeled scenes. Include clean asphalt, shadows, covers, repairs and wet surfaces. Count misses, off-target boxes and false-alarm images separately. Never score a frame that you selected for its prediction as independent validation. For real devices, retain at least one session with each team model on iPhone Safari and Android Chrome. Test permission denial, recovery, rotation, startup, stop, save and reconnection. No physical-phone results are asserted by this build.
- Preserve your original Step 19 protocol. The app does not run or inspect internal test images. Its image resizing, JPEG transport and real-time thresholds are distinct from the holdout AP pipeline.

## Provenance and limitations

Quito is a separate external detector from [daros10](https://huggingface.co/daros10/road-damage-yolov8s-quito-mobile/tree/859d0430db758ff68c49c2909cab9dce39a75562), whose repository lists AGPL-3.0. Keep upstream attribution. Review model, code and data license obligations before public sharing or service deployment. The two team checkpoints use Ultralytics. Their exact SHA-256 values are recorded in manifest.json. The included original Czech_001278.jpg validation image comes from Deeksha Arya, Hiroya Maeda, Yoshihide Sekimoto, Hiroshi Omata, Sanjay Kumar Ghosh, Durga Toshniwal and co-authors, [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) (2022), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

No mountain obstacle class has qualified for this build. The system identifies visible pavement damage only. Use it from a stationary position. It is an experimental inspection tool.
