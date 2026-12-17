#!/usr/bin/env python3
#SBATCH --job-name=rg-field
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=rg-field-%j.out
"""RoadGuard AI · independent model screening. No training or checkpoint writes.

Run from the project directory. Requires installed NumPy and OpenCV DNN.
  python roadguard_field_check.py --prepare
  sbatch roadguard_field_check.py --val
  python roadguard_field_check.py --photos
The optional photo command reads local pictures in field_photos/ only.
Each run includes two separate detectors plus two experimental combinations.
Field_pair uses 0.20 for Quito D40 and 0.50 for the specialist.
Field_strict uses 0.20 and 0.65. Do not add these counts together.
"""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path.cwd()
SPLIT = ROOT / "data/processed/rdd2022_czech_split_v1"
RUN = ROOT / "runs/validation/field_candidates_v1"
CODES = ["D00", "D10", "D20", "D40"]
# Both URLs are pinned to immutable upstream revisions. Attribution and
# repository-declared terms are recorded in each run. Review before deployment.
MODELS = {
    "Quito_640": {
        "repo": "daros10/road-damage-yolov8s-quito-mobile",
        "commit": "859d0430db758ff68c49c2909cab9dce39a75562",
        "file": "best_640.onnx",
        "size": 44751170,
        "terms": "AGPL-3.0",
        "sha256": "6d081436432f93aafebeb990f053cd181131898b5655ee8bb44ad039e67e7061",
        "channels": 8,
        "classes": 4,
        "minimum": [0.25, 0.25, 0.25, 0.20],
    },
    "D40_close": {
        "repo": "subhodeepmoitra/pothole-detection-yolov8",
        "commit": "f829c25ade58a613e4a54ccc3c9759fc82b9e292",
        "file": "best.onnx",
        "size": 13288030,
        "terms": "MIT (repository metadata)",
        "sha256": "a8553eb1dd0113fa8d7c8985e21f3a50f8ee641e2fa2a4efc93b14c93932fc5b",
        "channels": 37,
        "classes": 1,
        "minimum": [0.50],
    },
}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, spec, prepare):
    path = RUN / "weights" / (name + ".onnx")

    def valid(p):
        return (
            p.is_file()
            and p.stat().st_size == spec["size"]
            and sha(p) == spec["sha256"]
        )

    if prepare and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = "https://huggingface.co/{repo}/resolve/{commit}/{file}".format(**spec)
        print("Checking", url, flush=True)
        errors = []
        for suffix in ("", "?download=true"):
            try:
                with tempfile.TemporaryDirectory(dir=path.parent) as d:
                    temp = Path(d) / "weights"
                    with (
                        urlopen(url + suffix, timeout=90) as src,
                        temp.open("xb") as dst,
                    ):
                        while data := src.read(1024 * 1024):
                            require(
                                dst.tell() + len(data) <= spec["size"],
                                "Oversized download",
                            )
                            dst.write(data)
                    require(valid(temp), "Incorrect model checksum")
                    os.link(temp, path)
                break
            except (OSError, ValueError) as err:
                errors.append(str(err))
        if not path.exists():
            raise RuntimeError(
                f"Download failed. Copy {url} to {path} and retry --prepare. {errors}"
            )
    require(
        valid(path),
        f"Missing or unexpected weights at {path}. Existing files preserved. Run --prepare.",
    )
    return path


class Detector:
    def __init__(self, path, model):
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.spec = model
        self.names = self.net.getUnconnectedOutLayersNames()

    def predict(self, im):
        h, w = im.shape[:2]
        r = 640 / max(h, w)
        a, b = max(1, round(w * r)), max(1, round(h * r))
        left, top = (640 - a) // 2, (640 - b) // 2
        padded = np.full((640, 640, 3), 114, dtype=np.uint8)
        padded[top : top + b, left : left + a] = cv2.resize(
            im, (a, b), interpolation=cv2.INTER_LINEAR
        )
        self.net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True))
        outputs = self.net.forward(self.names)
        candidates = [
            x[0] for x in outputs if x.shape == (1, self.spec["channels"], 8400)
        ]
        require(
            len(candidates) == 1 and np.isfinite(candidates[0]).all(),
            "Unexpected detector output",
        )
        # Pothole specialist has 32 additional mask coefficients. Use box output only.
        raw = candidates[0]
        nc = self.spec["classes"]
        classes = raw[4 : 4 + nc].argmax(axis=0)
        scores = raw[4 : 4 + nc].max(axis=0)
        boxes = raw[:4].T.copy()
        boxes[:, :2] -= boxes[:, 2:] * 0.5
        predictions = []
        for c in range(nc):
            ids = np.flatnonzero((classes == c) & (scores >= 0.05))
            if not len(ids):
                continue
            keep = cv2.dnn.NMSBoxes(
                boxes[ids].tolist(), scores[ids].tolist(), 0.0499, 0.70
            )
            for i in ids[np.asarray(keep, dtype=int).reshape(-1)]:
                x, y, bw, bh = map(float, boxes[i])
                coords = np.clip(
                    (np.array([x, y, x + bw, y + bh]) - [left, top, left, top])
                    / [r * w, r * h, r * w, r * h],
                    0,
                    1,
                )
                if coords[0] < coords[2] and coords[1] < coords[3]:
                    predictions.append(
                        {
                            "code": CODES[c if nc == 4 else 3],
                            "conf": float(scores[i]),
                            "xyxy": coords.tolist(),
                            "shown": bool(scores[i] >= self.spec["minimum"][c]),
                        }
                    )
        return sorted(predictions, key=lambda b: -b["conf"])[:300]


def iou(a, b):
    x, y, r, s = a
    X, Y, R, S = b
    z = max(0, min(r, R) - max(x, X)) * max(0, min(s, S) - max(y, Y))
    return z / ((r - x) * (s - y) + (R - X) * (S - Y) - z + 1e-12)


def match(data, threshold):
    tp = fp = fn = negative = alarm = 0
    for frame in data:
        gt = frame["truth"]
        detections = [
            p["xyxy"]
            for p in frame["predictions"]
            if p["code"] == "D40" and p["conf"] >= threshold
        ]
        hits = set()
        if gt:
            for box in detections:
                overlap = [iou(box, g) for g in gt]
                j = int(np.argmax(overlap))
                if overlap[j] >= 0.50:
                    hits.add(j)
        tp += len(hits)
        fp += len(detections) - len(hits)
        fn += len(gt) - len(hits)
        negative += int(not gt)
        alarm += int(not gt and bool(detections))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
        "negative_frames": negative,
        "alarm_frames": alarm,
    }


def validation():
    import yaml

    meta = yaml.safe_load((SPLIT / "data.yaml").read_text())
    require(
        meta["names"] == dict(enumerate(CODES)) and meta["val"] == "images/val",
        "Mapping mismatch",
    )
    manifest = SPLIT / "split_manifest.csv"
    control = ROOT / "runs/comparison/yolo11s_czech_v1/config.json"
    require(
        sha(manifest) == json.loads(control.read_text())["manifest_sha256"],
        "Manifest mismatch",
    )
    with manifest.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    require(
        len(rows) == len({r["image_id"] for r in rows}) == 425,
        "Expected 425 validation images",
    )
    samples = []
    for row in rows:
        stem = row["image_id"]
        require(
            stem.startswith("Czech_") and stem[6:].isdigit(), "Unexpected image name"
        )
        image = SPLIT / "images/val" / (stem + ".jpg")
        label = SPLIT / "labels/val" / (stem + ".txt")
        require(
            sha(image) == row["image_sha256"] and sha(label) == row["label_sha256"],
            f"Data changed at {stem}",
        )
        truth = []
        for line in label.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            if c == 3:
                truth.append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        samples.append((image, truth))
    require(
        sum(bool(g) for _, g in samples) == 23
        and sum(len(g) for _, g in samples) == 29,
        "Unexpected D40 count",
    )
    return samples


def overlay(im, boxes):
    h, w = im.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    result = cv2.resize(
        im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    h, w = result.shape[:2]
    for p in boxes:
        if not p["shown"]:
            continue
        x, y, r, s = np.rint(np.array(p["xyxy"]) * [w, h, w, h]).astype(int)
        color = (55, 206, 255) if p["code"] == "D40" else (189, 229, 82)
        cv2.rectangle(result, (x, y), (r, s), color, 2)
        label = f"{p['code']}  {p['conf']:.2f}"
        x = max(0, min(x, w - 117))
        y = max(22, y)
        cv2.rectangle(result, (x, y - 22), (x + 116, y), color, -1)
        cv2.putText(
            result,
            label,
            (x + 4, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (28, 28, 28),
            1,
            cv2.LINE_AA,
        )
    return result


def fuse(general, close, extra=0.50):
    """Keep Quito cracks and suppress overlapping D40 boxes across models."""
    cracks = [
        dict(p, source="Quito_640")
        for p in general
        if p["code"] != "D40" and p["shown"]
    ]
    base = [
        dict(p, source="Quito_640")
        for p in general
        if p["code"] == "D40" and p["conf"] >= 0.20
    ]
    specialist = [
        dict(p, source="D40_close", shown=True)
        for p in close
        if p["code"] == "D40" and p["conf"] >= extra
    ]
    keep = []
    for p in sorted(base + specialist, key=lambda r: -r["conf"]):
        if all(iou(p["xyxy"], k["xyxy"]) < 0.50 for k in keep):
            keep.append(p)
    return cracks + keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ["prepare", "photos", "val"]:
        group.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.val:
        require(
            os.getenv("SLURM_JOB_ID"),
            "Use sbatch roadguard_field_check.py --val on the Academy cluster",
        )
        samples = validation()
        mode = "val"
    elif args.photos:
        photo_dir = ROOT / "field_photos"
        require(
            photo_dir.is_dir() and not photo_dir.is_symlink(),
            "Create field_photos with JPEG or PNG files",
        )
        samples = [
            (p, None)
            for p in sorted(photo_dir.iterdir())
            if not p.is_symlink()
            and p.is_file()
            and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        require(bool(samples), "No JPEG or PNG in field_photos")
        mode = "photos"
    else:
        samples = [(SPLIT / "images/val/Czech_001278.jpg", None)]
        mode = "check"
    paths = {name: fetch(name, spec, args.prepare) for name, spec in MODELS.items()}
    run_id = hashlib.sha256(
        (
            mode
            + sha(Path(__file__))
            + cv2.__version__
            + "".join(p.name + sha(p) + str(gt) for p, gt in samples)
        ).encode()
    ).hexdigest()[:16]
    target = RUN / (mode + "-" + run_id)
    if (target / "report.json").is_file():
        print("Cached result", target / "report.json")
        print((target / "summary.txt").read_text())
        return
    require(not target.exists(), f"Existing folder preserved: {target}")
    # Write new, uniquely named results only. Camera images stay local.
    out = Path(tempfile.mkdtemp(prefix=mode + "-work-", dir=RUN))
    report = {
        "mode": mode,
        "models": MODELS,
        "opencv": cv2.__version__,
        "device": "CPU",
        "job": os.getenv("SLURM_JOB_ID"),
        "predictions": {},
        "D40": {},
        "warning": "Exploratory. Training overlap possible. Field_pair and Field_strict are exploratory post-processing settings. Scores are uncalibrated.",
    }
    summary = []
    for name, path in paths.items():
        net = Detector(path, MODELS[name])
        rows = []
        for idx, (p, gt) in enumerate(samples, 1):
            image = cv2.imread(str(p))
            require(image is not None, f"Cannot read {p.name}")
            t = time.perf_counter()
            boxes = net.predict(image)
            ms = round(1000 * (time.perf_counter() - t), 2)
            rows.append({"image": p.name, "truth": gt, "predictions": boxes, "ms": ms})
            if not args.val:
                preview = out / f"{idx:03}_{name}.jpg"
                require(
                    cv2.imwrite(str(preview), overlay(image, boxes)),
                    "Cannot save preview",
                )
                summary.append(
                    f"{name} | {p.name} | "
                    + (
                        ", ".join(
                            "{} {:.2f}".format(b["code"], b["conf"])
                            for b in boxes
                            if b["shown"]
                        )
                        or "no detections"
                    )
                )
            elif idx % 50 == 0:
                print(name, idx, "/", len(samples), flush=True)
        report["predictions"][name] = rows
        if args.val:
            report["D40"][name] = {}
            for threshold in (0.20, 0.35, 0.50):
                stats = match(rows, threshold)
                report["D40"][name][str(threshold)] = stats
                summary.append(
                    f"{name} D40 {threshold:.2f} | TP={stats['tp']} FP={stats['fp']} FN={stats['fn']} F1={stats['f1']:.3f} | alarm frames={stats['alarm_frames']}/402"
                )
    # Cache both raw model outputs. Fusion needs no third model invocation.
    reports = report["predictions"]
    for name, extra in [("Field_pair", 0.50), ("Field_strict", 0.65)]:
        rows = []
        for idx, ((p, gt), base, close) in enumerate(
            zip(samples, reports["Quito_640"], reports["D40_close"], strict=True), 1
        ):
            boxes = fuse(base["predictions"], close["predictions"], extra)
            rows.append({"image": p.name, "truth": gt, "predictions": boxes})
            if not args.val:
                pic = cv2.imread(str(p))
                require(
                    cv2.imwrite(str(out / f"{idx:03}_{name}.jpg"), overlay(pic, boxes)),
                    "Cannot save combined preview",
                )
                desc = ", ".join(
                    "{} {:.2f}".format(b["code"], b["conf"]) for b in boxes
                )
                summary.append(f"{name} | {p.name} | " + (desc or "no detections"))
        reports[name] = rows
        if args.val:
            stats = match(rows, 0.0)
            report["D40"][name] = {
                "thresholds": [0.2, extra],
                "cross_model_suppression_iou": 0.50,
                "stats": stats,
            }
            summary.append(
                f"{name} D40 0.20/{extra:.2f} | TP={stats['tp']} FP={stats['fp']} FN={stats['fn']} F1={stats['f1']:.3f} | alarm frames={stats['alarm_frames']}/402"
            )
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    out.rename(target)
    print("\n".join(summary))
    print("MODELS READY" if args.prepare else "CHECK COMPLETE", "|", target)
    print(
        "Candidate comparison only. No model replaced. No training. No internal test images used."
    )


if __name__ == "__main__":
    main()
