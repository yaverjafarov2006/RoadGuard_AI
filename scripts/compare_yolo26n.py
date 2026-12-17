#!/usr/bin/env python3
#SBATCH --job-name=rg-y26-compare
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=rg-y26-compare-%j.out
"""Train C01 against the completed B01 configuration and evaluate on validation."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

DEFAULT_PROJECT = Path.cwd().resolve()
BASELINE = Path("runs/baseline/yolo11n_czech_v1")
OUTPUT = Path("runs/comparison/yolo26n_czech_v1")
SPLIT = Path("data/processed/rdd2022_czech_split_v1")
SOURCE_WEIGHTS = Path("weights/yolo26n.pt")
PRETRAINED_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
CODES = ("D00", "D10", "D20", "D40")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def epoch_rows(path):
    with path.open(newline="") as f:
        return [int(row["epoch"]) for row in csv.DictReader(f)]


def inputs(project, full_check):
    import torch
    import ultralytics
    import yaml
    base = project / BASELINE
    cfg = read(base / "baseline_config.json")
    ref = read(base / "validation_summary.json")
    split = project / SPLIT
    manifest = split / "split_manifest.csv"
    yml = base / "train_val.yaml"
    spec = yaml.safe_load(yml.read_text())
    if (cfg["experiment"] != "B01" or ref["model"] != "YOLO11n" or ref["split"] != "val"
            or ref["epochs"] != cfg["training"]["epochs"]
            or cfg["manifest_sha256"] != ref["manifest_sha256"]
            or digest(manifest) != ref["manifest_sha256"] or digest(yml) != cfg["yaml_sha256"]
            or Path(spec["path"]).resolve() != split or spec["train"] != "images/train"
            or spec["val"] != "images/val" or spec.get("test") or spec["names"] != dict(enumerate(CODES))):
        raise ValueError("Baseline and frozen data/configuration do not match.")
    if (digest(base / "fit/weights/best.pt") != ref["best_sha256"]
            or digest(project / SOURCE_WEIGHTS) != PRETRAINED_SHA):
        raise ValueError("Check the baseline checkpoint and the Step 10 pretrained YOLO26n weights.")
    if str(torch.__version__) != ref["torch"] or ultralytics.__version__ != ref["ultralytics"]:
        raise ValueError("Use the team environment that ran B01.")
    if full_check:
        from ultralytics.data.utils import IMG_FORMATS
        with manifest.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for name in ("train", "val"):
            selected = [r for r in rows if r["split"] == name]
            for kind, ext, key in (("images", ".jpg", "image_sha256"), ("labels", ".txt", "label_sha256")):
                folder = split / kind / name
                formats = IMG_FORMATS if kind == "images" else {"txt"}
                files = {p.relative_to(folder).as_posix() for p in folder.rglob("*")
                         if p.is_file() and p.suffix.lower()[1:] in formats}
                if files != {r["image_id"] + ext for r in selected}:
                    raise ValueError(f"Unexpected files in {folder}")
                for row in selected:
                    if digest(folder / (row["image_id"] + ext)) != row[key]:
                        raise ValueError(f"Changed {kind} for {row['image_id']}")
    return cfg, ref, yml


def fit_candidate(project, root, options, yml, device):
    import torch
    from ultralytics import YOLO
    fit = root / "fit"
    last, best = (fit / "weights" / name for name in ("last.pt", "best.pt"))
    history = fit / "results.csv"
    epochs = options["epochs"]
    completed = 0
    if last.is_file():
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        completed = ckpt["epoch"] + 1
        del ckpt
        if completed == 0:
            if epoch_rows(history) != list(range(1, epochs + 1)):
                raise ValueError("A finalized checkpoint does not match its epoch history.")
            completed = epochs
        if not 0 < completed <= epochs:
            raise ValueError("Invalid checkpoint epoch.")
        if epoch_rows(history)[:completed] != list(range(1, completed + 1)):
            raise ValueError("Incomplete checkpoint history.")
        lines = history.read_bytes().splitlines(keepends=True)
        if len(lines) > completed + 1:
            tmp = history.with_suffix(".tmp")
            tmp.write_bytes(b"".join(lines[:completed + 1]))
            tmp.replace(history)
    elif fit.exists():
        fit.rename(root / f"before-first-checkpoint-{time.time_ns()}")
    if completed < epochs:
        model = YOLO(str(last if completed else project / SOURCE_WEIGHTS))
        def on_start(trainer):
            if trainer.start_epoch != completed or trainer.epochs != epochs or trainer.save_dir.resolve() != fit:
                raise RuntimeError("Unexpected C01 training or resume state.")
        def on_save(trainer):
            peak = (f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device != "cpu" else "CPU")
            print(f"C01 epoch {trainer.epoch + 1}/{epochs} | {time.time() - trainer.epoch_time_start:.1f} s | peak {peak}", flush=True)
        model.add_callback("on_train_start", on_start)
        model.add_callback("on_model_save", on_save)
        if completed:
            model.train(resume=True, device=device)
        else:
            model.train(data=str(yml), device=device, project=str(root), name="fit", exist_ok=True, **options)
    if not best.is_file() or epoch_rows(history) != list(range(1, epochs + 1)):
        raise RuntimeError("C01 has not completed the requested epochs.")
    return best


def benchmark(checkpoints, paths, options, device):
    """Time single-image calls on the same decoded validation images after warm-up."""
    import cv2
    import torch
    from ultralytics import YOLO
    batch = [cv2.imread(str(path)) for path in paths]
    if any(im is None for im in batch):
        raise ValueError("Could not decode a latency sample.")
    reports = {}
    for name, checkpoint in checkpoints.items():
        detector = YOLO(str(checkpoint))
        args = dict(imgsz=options["imgsz"], device=device, batch=1, half=False,
                    conf=0.25, iou=0.7, verbose=False, save=False)
        for im in batch[:6]:
            detector.predict(im, **args)
        times = []
        for im in batch:
            if device != "cpu":
                torch.cuda.synchronize()
            start = time.perf_counter()
            detector.predict(im, **args)
            if device != "cpu":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        reports[name] = {"median_ms": statistics.median(times),
                         "p95_ms": sorted(times)[math.ceil(len(times) * 0.95) - 1],
                         "end2end_head": bool(getattr(detector.model, "end2end", False))}
    return reports


def run(project, root, cfg, ref, yml, device, job):
    import torch
    from ultralytics import YOLO
    receipt = root / "comparison.json"
    provenance = {"experiment": "C01", "manifest_sha256": cfg["manifest_sha256"],
                  "source_weights_sha256": PRETRAINED_SHA, "baseline_best_sha256": ref["best_sha256"],
                  "baseline_summary_sha256": digest(project / BASELINE / "validation_summary.json"),
                  "training": cfg["training"], "yaml_sha256": cfg["yaml_sha256"]}
    config = root / "comparison_config.json"
    if config.exists() and read(config) != provenance:
        raise ValueError("Existing C01 directory belongs to a different experiment.")
    write(config, provenance)
    if receipt.exists() and read(receipt)["candidate_sha256"] == digest(root / "fit/weights/best.pt"):
        print(f"COMPARISON COMPLETE | {receipt}", flush=True)
        return
    if device != "cpu" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected one visible GPU from Slurm.")
    options = cfg["training"]
    best = fit_candidate(project, root, options, yml, device)
    evaluated = YOLO(str(best)).val(data=str(yml), split="val", imgsz=options["imgsz"],
                   batch=options["batch"], workers=options["workers"], device=device, half=False,
                   conf=ref["candidate_conf"], iou=ref["nms_iou"], plots=False,
                   project=str(root), name="validation", exist_ok=True)
    box = evaluated.box
    per_class = {CODES[int(i)]: {"precision": float(p), "recall": float(r), "AP50": float(a),
                                 "AP50_95": float(b)} for i,p,r,a,b in
                 zip(box.ap_class_index, box.p, box.r, box.ap50, box.ap, strict=True)}
    if set(per_class) != set(CODES):
        raise ValueError("Validation metrics are missing a class.")
    candidate = {"mAP50": float(box.map50), "mAP50_95": float(box.map), "per_class": per_class}
    paths = sorted((project / SPLIT / "images/val").glob("*.jpg"))
    sample = random.Random(22).sample(paths, min(32, len(paths)))
    latency = benchmark({"YOLO11n": project / BASELINE / "fit/weights/best.pt", "YOLO26n": best},
                        sample, options, device)
    delta = {k: candidate[k] - ref[k] for k in ("mAP50", "mAP50_95")}
    write(receipt, {**provenance, "job_id": job, "split": "val", "candidate_sha256": digest(best),
                    "YOLO11n": {k:ref[k] for k in candidate}, "YOLO26n": candidate, "delta": delta,
                    "batch_one_predict": latency, "latency_images": [p.stem for p in sample],
                    "device": torch.cuda.get_device_name(0) if device != "cpu" else "CPU",
                    "ultralytics": ref["ultralytics"], "torch": ref["torch"]})
    for name, values in (("YOLO11n", ref), ("YOLO26n", candidate)):
        print(f"{name} | val mAP50={values['mAP50']:.4f} | val mAP50-95={values['mAP50_95']:.4f} "
              f"| D40 recall={values['per_class']['D40']['recall']:.4f} | median {latency[name]['median_ms']:.2f} ms")
    print(f"COMPARISON COMPLETE | delta mAP50-95={delta['mAP50_95']:+.4f} | {receipt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    job = os.environ.get("SLURM_JOB_ID")
    if not args.prepare and not job:
        parser.error("Use --prepare in the login terminal, then submit this file with sbatch.")
    directory = project / ".config/Ultralytics"
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(directory), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      MPLBACKEND="Agg", OMP_NUM_THREADS="2")
    root = project / OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("C01 is already active. See squeue --me.")
        cfg, ref, yml = inputs(project, args.prepare)
        if args.prepare:
            print(f"COMPARISON READY | YOLO26n | {cfg['training']['epochs']} epochs | frozen train/val verified")
        else:
            run(project, root, cfg, ref, yml, 0, job)


if __name__ == "__main__":
    main()
