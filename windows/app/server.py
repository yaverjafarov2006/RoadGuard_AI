"""Private RoadGuard desktop host. Only open packages created from your trusted Team 22 project."""

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
HOME = APP.parent
os.environ.update(
    YOLO_OFFLINE="true",
    YOLO_AUTOINSTALL="false",
    YOLO_CONFIG_DIR=str(HOME / ".settings"),
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="2",
    OPENCV_IO_MAX_IMAGE_PIXELS="25000000",
)
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
import uvicorn

PORT = 8722
CODES = ["D00", "D10", "D20", "D40"]
LABELS = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
FILES = {
    "team-s": "roadguard_yolo11s.pt",
    "team-n": "roadguard_yolo11n.pt",
    "quito": "Quito_640.onnx",
}
TITLES = {
    "team-s": "RoadGuard YOLO11s",
    "team-n": "RoadGuard YOLO11n",
    "quito": "Quito YOLOv8s",
}
QUITO = "6d081436432f93aafebeb990f053cd181131898b5655ee8bb44ad039e67e7061"
cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)
MAX = 3 * 1024 * 1024
PIN = secrets.token_hex(6)
web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
models = {}
lock = threading.Lock()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def valid_box(c, score, b):
    return {
        "code": CODES[int(c)],
        "name": LABELS[int(c)],
        "confidence": float(score),
        "box": [round(float(v), 7) for v in b],
    }


class Quito:
    def __init__(self, path):
        check(digest(path) == QUITO, "Quito fingerprint mismatch")
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def __call__(self, im):
        h, w = im.shape[:2]
        r = 640 / max(h, w)
        a, b = max(1, round(w * r)), max(1, round(h * r))
        left, top = (640 - a) // 2, (640 - b) // 2
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[top : top + b, left : left + a] = cv2.resize(
            im, (a, b), interpolation=cv2.INTER_LINEAR
        )
        self.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True))
        raw = self.net.forward()
        check(
            raw.shape == (1, 8, 8400) and np.isfinite(raw).all(),
            "Unexpected Quito prediction tensor",
        )
        raw = raw[0]
        boxes = raw[:4].T.copy()
        boxes[:, :2] -= boxes[:, 2:] * 0.5
        classes = raw[4:].argmax(axis=0)
        scores = raw[4:].max(axis=0)
        result = []
        for cls in range(4):
            indices = np.flatnonzero((classes == cls) & (scores >= 0.05))
            if not len(indices):
                continue
            keep = cv2.dnn.NMSBoxes(
                boxes[indices].tolist(), scores[indices].tolist(), 0.0499, 0.70
            )
            for i in indices[np.asarray(keep, dtype=int).reshape(-1)]:
                x, y, bw, bh = map(float, boxes[i])
                v = np.clip(
                    (np.array([x, y, x + bw, y + bh]) - [left, top, left, top])
                    / [r * w, r * h, r * w, r * h],
                    0,
                    1,
                )
                if v[0] < v[2] and v[1] < v[3]:
                    result.append(valid_box(cls, scores[i], v))
        return sorted(result, key=lambda z: -z["confidence"])[:300]


class Team:
    def __init__(self, path):
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(2)
        self.net = YOLO(str(path), task="detect")
        check(
            self.net.names == dict(enumerate(CODES)),
            f"Unexpected team mapping in {path.name}",
        )

    def __call__(self, im):
        boxes = self.net.predict(
            im,
            imgsz=640,
            rect=True,
            conf=0.05,
            iou=0.70,
            max_det=300,
            device="cpu",
            half=False,
            save=False,
            verbose=False,
            augment=False,
        )[0].boxes
        return [
            valid_box(c, p, xy)
            for c, p, xy in zip(
                boxes.cls.tolist(),
                boxes.conf.tolist(),
                boxes.xyxyn.tolist(),
                strict=True,
            )
        ]


def load(only_quito=False):
    (HOME / ".settings").mkdir(exist_ok=True)
    manifest = json.loads((HOME / "manifest.json").read_text(encoding="utf-8"))
    check(manifest["classes"] == CODES, "Unexpected manifest classes")
    ref = HOME / "reference.jpg"
    check(digest(ref) == manifest["reference_sha256"], "Reference image differs")
    image = cv2.imread(str(ref))
    check(image is not None, "Reference cannot be decoded")
    for key, name in FILES.items():
        if only_quito and key != "quito":
            continue
        path = HOME / "weights" / name
        fingerprint = digest(path)
        check(
            fingerprint == manifest["weights"][key],
            f"Weight checksum mismatch for {name}",
        )
        detector = Quito(path) if key == "quito" else Team(path)
        rows = detector(image)
        if key == "quito":
            check(
                any(b["code"] == "D40" and 0.42 < b["confidence"] < 0.52 for b in rows),
                "Quito reference check failed. Verify OpenCV and weights.",
            )
        limits = {k: 0.25 for k in CODES}
        if key != "quito":
            limits["D40"] = 0.20
        models[key] = dict(
            detector=detector, title=TITLES[key], sha256=fingerprint, limits=limits
        )
        print("MODEL OK |", TITLES[key], fingerprint[:12], flush=True)


def infer(key, buf):
    if not lock.acquire(blocking=False):
        raise HTTPException(429, "Another frame is being processed")
    try:
        frame = cv2.imdecode(
            np.frombuffer(buf, dtype=np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if frame is None or max(frame.shape[:2]) > 1920:
            raise HTTPException(400, "Invalid frame or resolution")
        start = time.perf_counter()
        found = models[key]["detector"](frame)
        ms = (time.perf_counter() - start) * 1000
        return dict(
            model=key,
            width=frame.shape[1],
            height=frame.shape[0],
            ms=round(ms, 1),
            boxes=found,
        )
    finally:
        lock.release()


def auth(req):
    supplied = req.headers.get("x-roadguard", "")
    if not hmac.compare_digest(supplied.encode("utf-8"), PIN.encode("utf-8")):
        raise HTTPException(401, "Check the code in the Windows terminal")


@web.middleware("http")
async def headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Permissions-Policy": "camera=(self), geolocation=(self), microphone=()",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'",
        }
    )
    return resp


@web.get("/")
def index():
    return FileResponse(APP / "index.html")


@web.get("/app.js")
def client():
    return FileResponse(APP / "app.js", media_type="text/javascript")


@web.get("/style.css")
def css():
    return FileResponse(APP / "style.css")


@web.get("/api/models")
def catalogue(request: Request):
    auth(request)
    return {
        key: {k: v for k, v in m.items() if k != "detector"}
        for key, m in models.items()
    }


@web.get("/api/reference")
def reference(request: Request):
    auth(request)
    return FileResponse(HOME / "reference.jpg", media_type="image/jpeg")


@web.post("/api/detect/{key}")
async def detect(key: str, request: Request):
    auth(request)
    if key not in models:
        raise HTTPException(404, "Unknown model")
    if request.headers.get("content-type") != "image/jpeg":
        raise HTTPException(415, "JPEG required")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX:
            raise HTTPException(413, "Frame too large")
        body.extend(chunk)
    if not body.startswith(b"\xff\xd8\xff"):
        raise HTTPException(400, "Invalid JPEG")
    return await asyncio.to_thread(infer, key, body)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--quito-only", action="store_true", help="Explicit external-only diagnostic"
    )
    args = parser.parse_args()
    load(args.quito_only)
    if args.self_check:
        print("SELF-CHECK PASSED | inference only | no test evaluation")
        return
    url = f"http://127.0.0.1:{PORT}/"
    print(
        f"ROADGUARD READY | {url}\nPhone pairing code (private)  {PIN}\nKeep this window open. Stop with Ctrl+C.",
        flush=True,
    )
    if not args.no_browser:
        threading.Timer(1.6, webbrowser.open, args=[url + "#" + PIN]).start()
    uvicorn.run(
        web,
        host="127.0.0.1",
        port=PORT,
        access_log=False,
        proxy_headers=False,
        log_level="warning",
        timeout_keep_alive=15,
    )


if __name__ == "__main__":
    main()
