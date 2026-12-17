# Presenter’s demo guide

Team 22 operates the phone and laptop. The audience can watch the screen without joining the network. Keep the field recording on the presentation laptop for offline playback.

## Field recording

Check that the clip plays with the laptop disconnected from the internet. Use the label **Recorded field demonstration**. Identify the model shown in the clip only after checking the model selector or the corresponding saved measurements. The separate 224-frame timing record belongs to the external Quito model. It does not establish which model appears in the video.

Keep the recording out of Git. Before projecting, check for faces, licence plates, location details, private URLs and pairing codes.

## Live phone segment

Use the verified Windows 23 installation and the existing RTX 4050 environment. The source archive excludes weights and the private runtime package. Skip startup if the corresponding service is already active.

1. Connect the authorized laptop and presenter’s phone to the existing private Tailscale network.
2. Run the following command from the directory containing the verified RTX helper on the laptop.

```powershell
py -3.12 .\roadguard_rtx.py --start
```

3. After the model checks pass, use the existing private HTTPS route. If the previous foreground route was stopped, start it from a separate PowerShell window.

```powershell
tailscale serve 8723
```

4. Open the printed HTTPS address in Safari. Enter the current pairing code privately. Keep both terminals off the projector.
5. Select **RoadGuard YOLO11s**. While stationary, aim at pavement, tap **Start Live Detection** and allow the camera. Show the processed frames, confidence and display time. Tap **Stop Live Detection** when done. Explain that counts apply to each individual frame and that missed damage is possible.
6. If connectivity fails, switch to the saved video and identify it as recorded. A known validation photo can also demonstrate inference locally on the laptop.
7. End only the foreground processes started for this session. Press **Ctrl+C** in the Serve window and then in the RTX host window.

The displayed results concern pavement damage. The recording illustrates model behavior on the photographed scene. See the [validation data](../EXPERIMENTS.md) for measured detection performance.
