# Presenter’s demo guide

Team 22 operates the phone and laptop. The audience can watch the screen without joining the network. Keep the field recording on the presentation laptop for offline playback.

## Field recording

Check that the clip plays with the laptop disconnected from the internet. Use the label **Recorded field demonstration**. Identify the model shown in the clip only after checking the model selector or the corresponding saved measurements. The separate 224-frame timing record belongs to the external Quito model. It does not establish which model appears in the video.

Keep the recording out of Git. Before projecting, check for faces, licence plates, location details, private URLs and pairing codes.

## Live phone segment

Use the verified Windows 23 installation and the existing RTX 4050 environment. The source archive excludes weights and the private runtime package. Skip startup if the corresponding service is already active.

1. Connect the authorized laptop and presenter’s phone to the existing private Tailscale network.
2. For the live dashboard, launch Panel 37 on the laptop. It includes the RTX host. Only one host can use port 8723 at a time. If you need to build the package first, follow the [panel instructions](../dashboard37/README.md).

```powershell
py -3.12 -I -B "$HOME\Downloads\RoadGuard_Panel37.pyz" --start
```

3. After the model checks pass, use the existing private HTTPS route. If the previous foreground route was stopped, start it from a separate PowerShell window.

```powershell
tailscale serve 8723
```

4. On the laptop, open [the local dashboard](http://127.0.0.1:8723/dashboard) if it did not open automatically. Enter **DASHBOARD CODE** if asked. On the phone, open the private HTTPS root in Safari, refresh the page and enter **PHONE CODE**. Keep both terminals off the projector. Check the dashboard for private observations before sharing the screen.
5. Select **RoadGuard YOLO11s**. While stationary, aim at pavement, tap **Start Live Detection** and allow the camera. Show the processed frames, confidence and display time. Tap **Stop Live Detection** when done. Explain that counts apply to each individual frame and that missed damage is possible.
6. Leave **Panelə avtomatik göndər** on for automatic delivery. Show the laptop panel as new detections arrive. Use **Təsdiqlə** for confirmed observations or **Yanlış siqnal** for false alarms. Use **Canlıya qayıt** to follow the latest frame again. Keep location sharing off for a public demonstration.
7. If connectivity fails, switch to the saved video and identify it as recorded. A known validation photo can also demonstrate inference locally on the laptop.
8. End only the foreground processes started for this session. Press **Ctrl+C** in the Serve window and then in the RTX host window.

## Rehearsal and privacy

For a repeatable check, select Quito YOLOv8s at its default threshold and tap **Check a validation image**. Confirm that the dashboard receives a **Sınaq** record. The sample is excluded from report totals. Switch back to the team detector before the live segment.

The dashboard stores images and optional GPS locally. Opening the map sends the selected coordinates to OpenStreetMap. Keep captures, reports, database files and codes out of Git. For the original camera-only workflow, use `py -3.12 .\roadguard_rtx.py --start` with Panel 37 stopped.

The displayed results concern pavement damage. The recording illustrates model behavior on the photographed scene. See the [validation data](../EXPERIMENTS.md) for measured detection performance.
