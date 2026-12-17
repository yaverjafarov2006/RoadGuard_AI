#!/usr/bin/env python3
#SBATCH --job-name=rg-y11-size
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-y11-size-%j.out
"""Paired validation of the frozen 640-trained YOLO11n at two inference sizes."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path.cwd().resolve()
BASE = Path("runs/baseline/yolo11n_czech_v1")
SPLIT = Path("data/processed/rdd2022_czech_split_v1")
OUT = Path("runs/validation/yolo11n_input_sizes_v1")
CODES = ("D00", "D10", "D20", "D40")
SIZES = (640, 960)
OPERATING_CONF = 0.25


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_inputs(project):
    import yaml
    from ultralytics.data.utils import IMG_FORMATS

    base = project / BASE
    split = project / SPLIT
    reference = read(base / "validation_summary.json")
    config = read(base / "baseline_config.json")
    comparison = read(project / "runs/comparison/yolo26n_czech_v1/comparison.json")
    weights = base / "fit/weights/best.pt"
    data = base / "train_val.yaml"
    manifest = split / "split_manifest.csv"
    spec = yaml.safe_load(data.read_text())
    if (reference["model"] != "YOLO11n" or reference["split"] != "val"
            or not (sha(weights) == reference["best_sha256"] == comparison["baseline_best_sha256"])
            or not (sha(manifest) == config["manifest_sha256"] == reference["manifest_sha256"] == comparison["manifest_sha256"])
            or sha(data) != config["yaml_sha256"] or Path(spec["path"]).resolve() != split
            or spec["val"] != "images/val" or spec.get("test") or spec["names"] != dict(enumerate(CODES))):
        raise ValueError("The checkpoint, validation configuration, or split differs from the completed comparison.")
    with manifest.open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["split"] == "val"]
    if len(rows) != 425:
        raise ValueError(f"Expected 425 validation images, found {len(rows)}")
    for kind, ext, key in (("images", ".jpg", "image_sha256"), ("labels", ".txt", "label_sha256")):
        folder = split / kind / "val"
        formats = IMG_FORMATS if kind == "images" else {"txt"}
        actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and p.suffix.lower()[1:] in formats}
        if actual != {r["image_id"] + ext for r in rows}:
            raise ValueError(f"Unexpected validation membership in {folder}")
        for row in rows:
            if sha(folder / (row["image_id"] + ext)) != row[key]:
                raise ValueError(f"Changed validation file: {row['image_id']}{ext}")
    return reference, config, weights, data


def evaluate_size(weights, data, root, size, settings, device):
    from ultralytics import YOLO

    args = dict(data=str(data), split="val", imgsz=size, batch=settings["batch"],
                workers=settings["workers"], device=device, half=False, plots=False, save_json=False,
                iou=settings["nms_iou"], project=str(root), exist_ok=True)
    model = YOLO(str(weights))
    if model.names != dict(enumerate(CODES)):
        raise ValueError("Unexpected checkpoint class order.")
    scores = model.val(name=f"ap_{size}", conf=settings["ap_conf"], **args)
    box = scores.box
    by_code = {CODES[int(k)]: {"AP50": float(a), "AP50_95": float(b)}
               for k, a, b in zip(box.ap_class_index, box.ap50, box.ap, strict=True)}
    if set(by_code) != set(CODES):
        raise ValueError("Expected validation targets for all four classes.")

    # Run matching again at the chosen operating threshold. Low-score detections
    # should not participate in the assignment of TP, FP and FN in this pass.
    total = {"images": 0, "positives": 0, "predictions": 0, "tp": 0}
    pothole = CODES.index("D40")

    def count_batch(validator):
        stats = validator.metrics.stats
        for i in range(total["images"], len(stats["target_cls"])):
            mask = stats["pred_cls"][i] == pothole
            total["positives"] += int((stats["target_cls"][i] == pothole).sum())
            total["predictions"] += int(mask.sum())
            total["tp"] += int(stats["tp"][i][mask, 0].sum())  # IoU 0.50
        total["images"] = len(stats["target_cls"])

    model.add_callback("on_val_batch_end", count_batch)
    model.val(name=f"operating_{size}", conf=OPERATING_CONF, **args)
    tp = total["tp"]
    return {"imgsz": size, "mAP50": float(box.map50), "mAP50_95": float(box.map),
            "per_class": by_code, "operating_images": total["images"],
            "D40": {"tp": tp, "fp": total["predictions"] - tp, "fn": total["positives"] - tp,
                    "precision": tp / total["predictions"] if total["predictions"] else 0.0,
                    "recall": tp / total["positives"] if total["positives"] else 0.0}}


def display(report):
    for row in report["results"]:
        counts = row["D40"]
        print(f"{row['imgsz']} px | val mAP50={row['mAP50']:.4f} | mAP50-95={row['mAP50_95']:.4f} | "
              f"D40 AP50={row['per_class']['D40']['AP50']:.4f} | D40 TP={counts['tp']} FP={counts['fp']} FN={counts['fn']}")
    print(f"SIZE CHECK COMPLETE | delta mAP50-95 (960 minus 640)={report['delta_mAP50_95']:+.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    project = parser.parse_args().project.resolve()
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        parser.error("Submit this file with sbatch in the Academy terminal.")
    config_dir = project / ".config/Ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(config_dir), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      MPLBACKEND="Agg", OMP_NUM_THREADS="2")
    import torch
    import ultralytics
    root = project / OUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("The size check is already running.")
        ref, cfg, weights, data = check_inputs(project)
        if str(torch.__version__) != ref["torch"] or ultralytics.__version__ != ref["ultralytics"]:
            raise ValueError("Use the team environment used for the baseline.")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU in the Slurm allocation.")
        settings = {"batch": cfg["training"]["batch"], "workers": 1, "ap_conf": ref["candidate_conf"],
                    "nms_iou": ref["nms_iou"], "D40_conf": OPERATING_CONF, "D40_match_iou": 0.5}
        identity = {"checkpoint_sha256": ref["best_sha256"], "manifest_sha256": ref["manifest_sha256"],
                    "sizes": list(SIZES), "settings": settings, "torch": str(torch.__version__),
                    "ultralytics": ultralytics.__version__, "split": "val"}
        receipt = root / "size_check.json"
        if receipt.exists():
            report = read(receipt)
            if report["identity"] != identity:
                raise ValueError(f"An earlier size check used different inputs: {receipt}")
        else:
            results = []
            for size in SIZES:
                print(f"Checking {size} px on the frozen validation split...", flush=True)
                row = evaluate_size(weights, data, root, size, settings, 0)
                if row["operating_images"] != 425 or row["D40"]["tp"] + row["D40"]["fn"] != 29:
                    raise ValueError("D40 accounting differs from the 425-image, 29-pothole validation set.")
                results.append(row)
            report = {"identity": identity, "job_id": job, "gpu": torch.cuda.get_device_name(0),
                      "results": results, "delta_mAP50_95": results[1]["mAP50_95"] - results[0]["mAP50_95"]}
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(receipt)
        display(report)


if __name__ == "__main__":
    main()
