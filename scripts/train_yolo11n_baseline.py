#!/usr/bin/env python3
#SBATCH --job-name=rg-y11-baseline
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=rg-y11-baseline-%j.out
"""RoadGuard B01. Run with --prepare on the login node, then submit with sbatch."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

PROJECT = Path.cwd().resolve()
SPLIT = Path("data/processed/rdd2022_czech_split_v1")
OUT = Path("runs/baseline/yolo11n_czech_v1")
WEIGHTS = Path("weights/yolo11n.pt")
URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
WEIGHT_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
CODES = ("D00", "D10", "D20", "D40")
TRAIN = dict(epochs=50, imgsz=640, batch=8, workers=2, seed=22, deterministic=True,
             optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
             patience=0, amp=False, cache=False, save=True, val=True, plots=False)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(project, root):
    import yaml
    from ultralytics.data.utils import IMG_FORMATS
    split = project / SPLIT
    manifest = split / "split_manifest.csv"
    checksum = digest(manifest)
    audit = json.loads((split / "split_audit.json").read_text())
    if checksum != audit["manifest_sha256"] or audit["matched_pairs_across_splits"]:
        raise ValueError("The frozen split and its audit disagree.")
    names = dict(enumerate(CODES))
    source_yaml = yaml.safe_load((split / "data.yaml").read_text())
    if source_yaml["names"] != names:
        raise ValueError("Unexpected class order in Step 9.")
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for s, count in (("train", 1976), ("val", 425)):
        chosen = [r for r in rows if r["split"] == s]
        if len(chosen) != count:
            raise ValueError(f"Unexpected size of the {s} split")
        for kind, ext, key in (("images", ".jpg", "image_sha256"), ("labels", ".txt", "label_sha256")):
            folder = split / kind / s
            formats = IMG_FORMATS if kind == "images" else {"txt"}
            files = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
                     if p.is_file() and p.suffix.lower()[1:] in formats}
            if files != {r["image_id"] + ext for r in chosen}:
                raise ValueError(f"Split membership has changed in {folder}")
            for r in chosen:
                path = folder / (r["image_id"] + ext)
                if digest(path) != r[key]:
                    raise ValueError(f"File differs from the frozen manifest: {path}")

    weights = project / WEIGHTS
    weights.parent.mkdir(exist_ok=True)
    if not weights.exists():
        print("Downloading official YOLO11n weights...", flush=True)
        with TemporaryDirectory(dir=weights.parent) as tmp:
            partial = Path(tmp) / weights.name
            with urlopen(URL, timeout=60) as src, partial.open("wb") as out:
                shutil.copyfileobj(src, out)
            if digest(partial) != WEIGHT_SHA:
                raise ValueError("Downloaded weights failed SHA-256 verification.")
            partial.replace(weights)
    if digest(weights) != WEIGHT_SHA:
        raise ValueError(f"Unexpected weights at {weights}")
    from ultralytics import YOLO
    if YOLO(str(weights)).task != "detect":
        raise ValueError("Expected a YOLO11n detection model.")

    # The baseline and its final validation share a YAML with just train and val.
    yaml_text = yaml.safe_dump(dict(path=str(split), train="images/train", val="images/val", names=names),
                               sort_keys=False)
    cfg = {"experiment": "B01", "manifest_sha256": checksum, "pretrained_sha256": WEIGHT_SHA,
           "pretrained_url": URL, "training": TRAIN, "yaml_sha256": hashlib.sha256(yaml_text.encode()).hexdigest()}
    config = root / "baseline_config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Existing B01 run uses a different frozen configuration.")
    tmp = root / "train_val.yaml.tmp"
    tmp.write_text(yaml_text)
    tmp.replace(root / "train_val.yaml")
    write_json(config, cfg)
    print("BASELINE READY | train=1976 val=425 | YOLO11n weights verified", flush=True)


def csv_epochs(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return [int(r["epoch"]) for r in csv.DictReader(f)]


def train(project, root, options, device, job):
    import torch
    import ultralytics
    from ultralytics import YOLO

    yml = root / "train_val.yaml"
    fit = root / "fit"
    last = fit / "weights/last.pt"
    best = fit / "weights/best.pt"
    csv_path = fit / "results.csv"
    config = json.loads((root / "baseline_config.json").read_text())
    if (config["training"] != options or
            digest(project / SPLIT / "split_manifest.csv") != config["manifest_sha256"] or
            digest(yml) != config["yaml_sha256"] or digest(project / WEIGHTS) != WEIGHT_SHA):
        raise ValueError("Prepared inputs have changed. Inspect them before training.")
    receipt = root / "validation_summary.json"
    if receipt.exists() and digest(best) == json.loads(receipt.read_text())["best_sha256"]:
        print(f"BASELINE COMPLETE | previously verified | {receipt}", flush=True)
        return

    gpu = device != "cpu"
    if gpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected one GPU allocated by Slurm.")
    print(f"B01 job={job} device={torch.cuda.get_device_name(0) if gpu else device} "
          f"torch={torch.__version__} ultralytics={ultralytics.__version__}", flush=True)

    epochs = options["epochs"]
    completed = 0
    if last.exists():
        # This is the local checkpoint produced by this run.
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        completed = int(ckpt["epoch"]) + 1
        if completed == 0:  # Ultralytics strips optimizer and epoch from a completed checkpoint.
            if csv_epochs(csv_path) != list(range(1, epochs + 1)):
                raise ValueError("A finalized checkpoint has an incomplete epoch history.")
            completed = epochs
        del ckpt
        if not 0 < completed <= epochs:
            raise ValueError("Checkpoint epoch is outside the configured training budget.")
    elif fit.exists():
        # Preserve an interrupted startup that did not yet produce an epoch checkpoint.
        fit.rename(root / f"before-first-checkpoint-{time.time_ns()}")

    if 0 < completed < epochs:
        # The metrics CSV may be one epoch ahead if a job ended between its CSV and checkpoint writes.
        lines = csv_path.read_bytes().splitlines(keepends=True)
        if csv_epochs(csv_path)[:completed] != list(range(1, completed + 1)):
            raise ValueError("Checkpoint and metrics history disagree.")
        if len(lines) > completed + 1:
            tmp = csv_path.with_suffix(".tmp")
            tmp.write_bytes(b"".join(lines[:completed + 1]))
            tmp.replace(csv_path)
    if completed < epochs:
        model = YOLO(str(last if completed else project / WEIGHTS))
        def start(trainer):
            if trainer.start_epoch != completed or trainer.epochs != epochs or trainer.save_dir.resolve() != fit:
                raise RuntimeError("Unexpected training directory or resume epoch.")
        def saved(trainer):
            # Include training, validation, and saving in the measured epoch duration.
            seconds = time.time() - trainer.epoch_time_start
            peak = f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if gpu else "CPU"
            print(f"B01 epoch {trainer.epoch + 1}/{epochs} | {seconds:.1f} s | peak {peak}", flush=True)
        model.add_callback("on_train_start", start)
        model.add_callback("on_model_save", saved)
        if completed:
            print(f"Continuing after epoch {completed}.", flush=True)
            model.train(resume=True, device=device)
        else:
            model.train(data=str(yml), project=str(root), name="fit", exist_ok=True, device=device, **options)
        del model

    if csv_epochs(csv_path) != list(range(1, epochs + 1)) or not best.is_file():
        raise RuntimeError("Training history or best checkpoint is incomplete.")
    metrics = YOLO(str(best)).val(data=str(yml), split="val", imgsz=options["imgsz"],
                                 batch=options["batch"], workers=options["workers"], device=device,
                                 half=False, conf=0.001, iou=0.7, plots=False,
                                 project=str(root), name="validation", exist_ok=True)
    box = metrics.box
    per_class = {CODES[int(k)]: {"precision": float(p), "recall": float(r), "AP50": float(a),
                                 "AP50_95": float(b)}
                 for k, p, r, a, b in zip(box.ap_class_index, box.p, box.r, box.ap50, box.ap, strict=True)}
    if set(per_class) != set(CODES) or not math.isfinite(float(box.map)):
        raise ValueError("Expected finite validation results for all four classes.")
    write_json(receipt, {"job_id": job, "epochs": epochs, "model": "YOLO11n", "split": "val",
                         "manifest_sha256": config["manifest_sha256"], "best_sha256": digest(best),
                         "torch": str(torch.__version__), "ultralytics": ultralytics.__version__,
                         "mAP50": float(box.map50), "mAP50_95": float(box.map), "per_class": per_class,
                         "candidate_conf": 0.001, "nms_iou": 0.7,
                         "precision_recall_convention": "Ultralytics confidence-curve operating point."})
    print(f"BASELINE COMPLETE | val mAP50={box.map50:.4f} | val mAP50-95={box.map:.4f}", flush=True)
    print(f"Best checkpoint: {best}\nValidation summary: {receipt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--project", type=Path, default=PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    job = os.getenv("SLURM_JOB_ID")
    if not args.prepare and not job:
        parser.error("Use --prepare on the login node, then submit with sbatch.")
    os.environ.update(YOLO_CONFIG_DIR=str(project / ".config/Ultralytics"), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", MPLBACKEND="Agg", OMP_NUM_THREADS="2")
    (project / ".config/Ultralytics").mkdir(parents=True, exist_ok=True)
    root = project / OUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".b01.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("B01 is already active. Check squeue --me.")
        if args.prepare:
            prepare(project, root)
        else:
            train(project, root, TRAIN, 0, job)


if __name__ == "__main__":
    main()
