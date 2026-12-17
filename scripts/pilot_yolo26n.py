#!/usr/bin/env python3
#SBATCH --job-name=rg-y26-pilot
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-y26-pilot-%j.out
"""Prepare on the login node with --prepare, then submit this file with sbatch."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

PROJECT = Path.cwd().resolve()
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
WEIGHTS_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
PILOT = Path("data/processed/rdd2022_czech_pilot_v1")
CODES = ("D00", "D10", "D20", "D40")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def select_groups(rows, counts, target, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    selected = []
    chosen = set()
    # Reserve examples of every class, using entire small groups.
    for code in CODES:
        if any(int(counts[r["image_id"]][code]) for r in selected):
            continue
        group = next(g for g in order if g not in chosen and len(groups[g]) <= target // 8
                     and any(int(counts[r["image_id"]][code]) for r in groups[g]))
        selected.extend(groups[group])
        chosen.add(group)
    for g in order:
        if g not in chosen and len(selected) + len(groups[g]) <= target:
            selected.extend(groups[g])
    if len(selected) != target:
        raise ValueError(f"Could select only {len(selected)} of {target} images in complete groups")
    return sorted(selected, key=lambda r: r["image_id"])


def prepare(project):
    base = project / "data/processed"
    full = base / "rdd2022_czech_split_v1"
    out = project / PILOT
    source = full / "split_manifest.csv"
    source_sha = digest(source)
    if source_sha != json.loads((full / "split_audit.json").read_text())["manifest_sha256"]:
        raise ValueError("Step 9 manifest differs from its audit.")
    rows = read_csv(source)
    counts = {r["image_id"]: r for r in read_csv(base / "rdd2022_czech_v1/images.csv")}
    selections = {s: select_groups([r for r in rows if r["split"] == s], counts, n, 22 + i)
                  for i, (s, n) in enumerate((("train", 160), ("val", 64)))}
    pilot_info = {"source_manifest_sha256": source_sha, "pretrained_sha256": WEIGHTS_SHA,
                  "selection_seed": {"train": 22, "val": 23}, "splits": {}}
    for s, entries in selections.items():
        pilot_info["splits"][s] = {
            "image_ids": [r["image_id"] for r in entries],
            "boxes": {c: sum(int(counts[r["image_id"]][c]) for r in entries) for c in CODES}}
    data_yaml = (f"path: {json.dumps(str(out))}\ntrain: images/train\nval: images/val\nnames:\n" +
                 "".join(f"  {i}: {code}\n" for i, code in enumerate(CODES)))
    with (base / ".rdd2022_czech_pilot_v1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=base, prefix=".pilot-") as tmp:
            stage = Path(tmp) / "dataset"
            exists = out.exists()
            dest = out if exists else stage
            for s, entries in selections.items():
                for kind, ext, key in (("images", ".jpg", "image_sha256"), ("labels", ".txt", "label_sha256")):
                    directory = dest / kind / s
                    if exists:
                        if {p.name for p in directory.iterdir()} != {r["image_id"] + ext for r in entries}:
                            raise ValueError(f"Existing pilot membership differs: {directory}")
                    else:
                        directory.mkdir(parents=True)
                    for r in entries:
                        name = r["image_id"] + ext
                        path = directory / name if exists else full / kind / s / name
                        if digest(path) != r[key]:
                            raise ValueError(f"File differs from Step 9: {path}")
                        if not exists:
                            os.link(path, directory / name)
            if exists:
                if json.loads((out / "pilot.json").read_text()) != pilot_info or (out / "data.yaml").read_text() != data_yaml:
                    raise ValueError(f"Existing pilot configuration differs: {out}")
            else:
                write_json(stage / "pilot.json", pilot_info)
                (stage / "data.yaml").write_text(data_yaml)
                stage.rename(out)
        weights = project / "weights/yolo26n.pt"
        weights.parent.mkdir(exist_ok=True)
        if not weights.exists():
            print("Downloading official YOLO26n weights (5.5 MB)...", flush=True)
            with TemporaryDirectory(dir=weights.parent) as tmp:
                pending = Path(tmp) / weights.name
                with urlopen(WEIGHTS_URL, timeout=45) as src, pending.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if digest(pending) != WEIGHTS_SHA:
                    raise ValueError("Downloaded weights failed SHA-256 verification.")
                pending.replace(weights)
        if digest(weights) != WEIGHTS_SHA:
            raise ValueError(f"Unexpected YOLO26n weights at {weights}.")
    from ultralytics import YOLO
    if YOLO(str(weights)).task != "detect":
        raise ValueError("Expected a YOLO26n detection model.")
    print("PILOT READY | train=160 val=64 | pretrained weights verified", flush=True)


class CheckpointSaved(Exception):
    """The first process exits after writing its resumable checkpoint."""


def train_phase(project, run, resume, device=0, image_size=640):
    import torch
    import ultralytics
    from ultralytics import YOLO

    gpu = device != "cpu"
    if gpu and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Expected one visible GPU in the Slurm allocation.")
    print(f"torch={torch.__version__} ultralytics={ultralytics.__version__} "
          f"device={torch.cuda.get_device_name(0) if gpu else 'CPU'}", flush=True)
    last = run / "weights/last.pt"
    start_at = 1 if resume else 0
    model = YOLO(str(last if resume else project / "weights/yolo26n.pt"))
    tic = 0.0

    def begin(trainer):
        nonlocal tic
        if trainer.start_epoch != start_at or trainer.epoch != start_at or trainer.epochs != 2:
            raise RuntimeError("Unexpected epoch or resume state.")
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        tic = time.monotonic()

    def saved(trainer):
        if trainer.save_dir.resolve() != run or not last.is_file():
            raise RuntimeError("Expected checkpoint was not saved.")
        if gpu:
            torch.cuda.synchronize()
        stats = {"epoch": trainer.epoch + 1, "resumed": resume,
                 "seconds_through_validation_and_save": round(time.monotonic() - tic, 2),
                 "peak_allocated_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3) if gpu else None}
        write_json(run / f"epoch_{trainer.epoch + 1}.json", stats)
        print(f"Epoch measurement: {stats}", flush=True)
        if not resume:
            raise CheckpointSaved

    model.add_callback("on_train_epoch_start", begin)
    model.add_callback("on_model_save", saved)
    if resume:
        model.train(resume=True, device=device)
    else:
        try:
            model.train(data=str(project / PILOT / "data.yaml"), epochs=2, imgsz=image_size,
                        batch=4, workers=1, device=device, seed=22, amp=False, plots=False,
                        cache=False, close_mosaic=0, save=True, val=True, exist_ok=True,
                        project=str(run.parent), name=run.name)
        except CheckpointSaved:
            print("Epoch 1 checkpoint saved. Starting a fresh process for epoch 2.", flush=True)
            return
        raise RuntimeError("First phase ended without the planned checkpoint.")


def finish(project, run, job):
    rows = read_csv(run / "results.csv")
    if [int(r["epoch"]) for r in rows] != [1, 2]:
        raise RuntimeError("Expected completed epochs 1 and 2 in results.csv.")
    for r in rows:
        for k, v in r.items():
            if not math.isfinite(float(v)):
                raise ValueError(f"Non-finite result: {k} at epoch {r['epoch']}")
    for name in ("best.pt", "last.pt"):
        if (run / "weights" / name).stat().st_size == 0:
            raise ValueError(f"Empty checkpoint: {name}")
    epochs = [json.loads((run / f"epoch_{i}.json").read_text()) for i in (1, 2)]
    if not epochs[1]["resumed"]:
        raise RuntimeError("Resume check did not pass.")
    source = json.loads((project / PILOT / "pilot.json").read_text())
    write_json(run / "pilot_summary.json", {"slurm_job_id": job, "epochs": epochs,
               "source_manifest_sha256": source["source_manifest_sha256"],
               "weights_sha256": WEIGHTS_SHA, "run_dir": str(run)})
    for stats in epochs:
        print(f"Epoch {stats['epoch']}: {stats['seconds_through_validation_and_save']} s, "
              f"peak allocated GPU memory {stats['peak_allocated_gpu_gib']} GiB")
    print(f"PILOT PASS | 2 epochs | checkpoint resume verified\nResults: {run}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--phase", choices=("first", "resume"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    project = args.project.resolve()
    directory = project / ".config/Ultralytics"
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_CONFIG_DIR=str(directory), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", MPLBACKEND="Agg", OMP_NUM_THREADS="2")
    if args.prepare:
        prepare(project)
        return
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        parser.error("Run with --prepare on the login node, then submit this file with sbatch.")
    run = project / "runs/pilot" / f"yolo26n-{job}"
    if args.phase:
        train_phase(project, run, args.phase == "resume")
        return
    if not (project / PILOT / "data.yaml").is_file() or digest(project / "weights/yolo26n.pt") != WEIGHTS_SHA:
        sys.exit("Prepare the pilot with --prepare before submitting.")
    if run.exists():
        sys.exit(f"Existing results for this job ID: {run}. Inspect them before a retry.")
    print(f"Pilot started | job {job} | results {run}", flush=True)
    for phase in ("first", "resume"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--project", str(project),
                        "--phase", phase], check=True)
    finish(project, run, job)


if __name__ == "__main__":
    main()
