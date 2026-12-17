#!/usr/bin/env python3
#SBATCH --job-name=rg-test19
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-test19-%j.out
"""Step 19. Freeze the Step 16 detector and score the Czech internal test once.

Run --prepare from the project root on CPU. Submit this script through Slurm.
A completed run prints its previous result. A cached pass can rebuild reports.
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import yaml

PROJECT = Path.cwd().resolve()
SPLIT = Path("data/processed/rdd2022_czech_split_v1")
BASE = Path("runs/baseline/yolo11n_czech_v1")
CONTROL = Path("runs/comparison/yolo11s_czech_v1")
TRIAL = Path("runs/comparison/yolo11s_czech_nomosaic_v1")
OUTPUT = Path("runs/final/yolo11s_czech_test_v1")
CODES = ("D00", "D10", "D20", "D40")
NAMES = ("Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole")
COUNTS = (147, 59, 24, 30)
THRESH = (0.25, 0.25, 0.25, 0.20)
COUNT = 428
MODELS = "RoadGuard_models_v1.zip"
REPORTS = "RoadGuard_test_v1.zip"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def immutable(path, data):
    if path.exists():
        require(read(path) == data, f"Conflicting record, preserved: {path}")
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        src = Path(tmp) / "record.json"
        src.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        os.link(src, path)


def pack(path, files):
    def check(file):
        with ZipFile(file) as archive:
            require(sorted(archive.namelist()) == sorted(files), f"Unexpected ZIP contents: {file}")
            for name, source in files.items():
                with archive.open(name) as stream:
                    require(
                        hashlib.file_digest(stream, "sha256").hexdigest() == sha(source),
                        f"ZIP mismatch: {name}",
                    )

    if path.exists():
        check(path)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "bundle.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for name, source in files.items():
                z.write(source, name)
        check(staged)
        os.link(staged, path)


def selection(p):
    """This phase checks signed-off validation evidence and the frozen manifest only."""
    import torch
    import ultralytics

    split, base, old, trial = p / SPLIT, p / BASE, p / CONTROL, p / TRIAL
    cfg = read(old / "config.json")
    prior = read(old / "comparison.json")
    ref = read(base / "validation_summary.json")
    exp = read(trial / "config.json")
    result = read(trial / "comparison.json")
    spec = yaml.safe_load((split / "data.yaml").read_text())
    audit = read(split / "split_audit.json")
    manifest = split / "split_manifest.csv"
    digest = sha(manifest)
    require(
        Path(spec["path"]).resolve() == split.resolve()
        and spec["test"] == "images/test"
        and spec["names"] == dict(enumerate(CODES))
        and spec["val"] == "images/val"
        and spec["train"] == "images/train",
        "Original dataset specification has changed.",
    )
    require(
        audit["matched_pairs_across_splits"] == 0
        and audit["internal_test_is_labeled"]
        and audit["splits"]["test"]["boxes_by_code"] == dict(zip(CODES, COUNTS))
        and digest
        == cfg["manifest_sha256"]
        == ref["manifest_sha256"]
        == audit["manifest_sha256"]
        == exp["inputs"]["manifest_sha256"],
        "Frozen split or manifest differs.",
    )
    with manifest.open(newline="") as src:
        rows = list(csv.DictReader(src))
    require(
        Counter(r["split"] for r in rows) == {"train": 1976, "val": 425, "test": COUNT}
        and len({r["image_id"] for r in rows}) == len(rows),
        "Unexpected split membership.",
    )
    for key in ("group_id", "image_sha256"):
        groups = {}
        for r in rows:
            require(groups.setdefault(r[key], r["split"]) == r["split"], f"Cross-split {key}.")
    test = {r["image_id"]: r for r in rows if r["split"] == "test"}
    require(
        all(name.startswith("Czech_") and name[6:].isdigit() for name in test), "Invalid image identifier."
    )
    champion = old / "fit/weights/best.pt"
    nano = base / "fit/weights/best.pt"
    require(
        sha(champion) == prior["best_sha256"] == exp["inputs"]["yolo11s_sha256"]
        and sha(nano) == ref["best_sha256"] == cfg["baseline_best_sha256"]
        and sha(old / "config.json") == prior["config_sha256"]
        and sha(old / "comparison.json") == exp["inputs"]["step16_sha256"]
        and sha(old / "fit/args.yaml") == exp["args_sha256"]
        and sha(trial / "config.json") == result["config_sha256"]
        and sha(trial / "fit/weights/best.pt") == result["best_sha256"],
        "Checkpoint or receipt mismatch.",
    )
    require(
        cfg["torch"] == str(torch.__version__)
        and cfg["ultralytics"] == ultralytics.__version__ == "8.4.59"
        and result["split"] == prior["split"] == ref["split"] == "val"
        and cfg["model"] == "YOLO11s"
        and cfg["training"]["imgsz"] == 640
        and cfg["training"]["batch"] == 8
        and exp["training"] == dict(cfg["training"], mosaic=0.0)
        and exp["old_mosaic"] == 1
        and exp["nms_iou"] == 0.70
        and exp["ap_conf"] == 0.001,
        "Configuration or runtime mismatch.",
    )
    winner = prior["models"]["YOLO11s"]
    for item, expected in [
        (winner, (0.1952, 0.0732, 0.1338)),
        (result["candidate"], (0.1624, 0.0596, 0.0850)),
    ]:
        actual = (item["mAP50"], item["mAP50_95"], item["per_class"]["D40"]["AP50"])
        require(
            tuple(round(v, 4) for v in actual) == expected,
            "Step 18 results differ from the recorded decision.",
        )
    require(
        result["control"]["counts"]["0.20"] == dict(tp=5, fp=12, fn=24)
        and result["candidate"]["counts"]["0.20"] == dict(tp=3, fp=8, fn=26),
        "Unexpected D40 validation evidence.",
    )
    models = {"weights/roadguard_yolo11s.pt": champion, "weights/roadguard_yolo11n.pt": nano}
    policy = dict(
        protocol="RoadGuard Czech internal test v1",
        split="test",
        images=COUNT,
        model="YOLO11s",
        checkpoint="weights/roadguard_yolo11s.pt",
        selection_step=16,
        comparator_note="YOLO11n is packaged for later mobile latency checks only.",
        classes=list(CODES),
        descriptions=list(NAMES),
        thresholds=dict(zip(CODES, THRESH)),
        input_size=640,
        batch=8,
        rect=True,
        half=False,
        tta=False,
        candidate_floor=0.001,
        nms_iou=0.70,
        match_iou=0.50,
        max_det=300,
        manifest_sha256=digest,
        model_sha256={n: sha(f) for n, f in models.items()},
        model_bytes={n: f.stat().st_size for n, f in models.items()},
        validation_receipt_sha256=sha(old / "comparison.json"),
        step18_sha256=sha(trial / "comparison.json"),
        train_history_sha256=sha(old / "fit/results.csv"),
        torch=cfg["torch"],
        ultralytics=cfg["ultralytics"],
        validation_jobs=[str(prior["job_id"]), str(result["job_id"])],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes().rstrip()).hexdigest(),
    )
    return policy, models, test


def isolated_test(split, tmp, rows):
    """Expose the original files via temporary links. Keep label caches outside the frozen folders."""
    for kind, ext, key in [("images", ".jpg", "image_sha256"), ("labels", ".txt", "label_sha256")]:
        folder = split / kind / "test"
        require(
            {f.name for f in folder.iterdir()} == {s + ext for s in rows}, f"Membership changed in {folder}"
        )
        dst = tmp / kind / "test"
        dst.mkdir(parents=True)
        for stem, row in rows.items():
            src = folder / (stem + ext)
            require(src.is_file() and sha(src) == row[key], f"File fingerprint changed: {src}")
            if kind == "images":
                with src.open("rb") as stream:
                    stream.seek(-2, 2)
                    require(stream.read(2) == b"\xff\xd9", f"JPEG would require repair: {src}")
            (dst / src.name).symlink_to(src.resolve())
    # The validator requires train and val keys. Only test data is exposed to this temporary view.
    yml = tmp / "one_pass.yaml"
    yml.write_text(
        yaml.safe_dump(
            dict(
                path=str(tmp),
                train="images/test",
                val="images/test",
                test="images/test",
                names=dict(enumerate(CODES)),
            )
        )
    )
    return yml


def pairs(iou, actual, predicted):
    """Replicate Ultralytics 8.4.59 same-class matching, then account for cross-class errors."""
    ij = np.argwhere((iou >= 0.50) & (actual[:, None] == predicted[None, :]))
    if len(ij) > 1:
        ij = ij[np.argsort(iou[ij[:, 0], ij[:, 1]])[::-1]]
        ij = ij[np.unique(ij[:, 1], return_index=True)[1]]
        ij = ij[np.unique(ij[:, 0], return_index=True)[1]]
    correct = ij.tolist()
    used_t = {a for a, b in correct}
    used_p = {b for a, b in correct}
    errors = []
    for _, a, b in sorted(
        (-float(iou[a, b]), int(a), int(b)) for a, b in np.argwhere(iou >= 0.5) if actual[a] != predicted[b]
    ):
        if a not in used_t and b not in used_p:
            errors.append([a, b])
            used_t.add(a)
            used_p.add(b)
    return correct, errors


def validator_class(records):
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.utils.metrics import box_iou

    class OnePass(DetectionValidator):
        def print_results(self):
            # Only report pre-selected thresholds, never validation-tool auto-optimized P/R.
            print(f"Native AP pass | {self.seen} images", flush=True)

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for i, pred in enumerate(preds):
                target = self._prepare_batch(i, batch)
                stem = Path(target["im_file"]).stem
                require(stem not in records, "Repeated test image.")
                threshold = pred["conf"].new_tensor(THRESH)[pred["cls"].long()]
                chosen = pred["conf"] >= threshold
                hit = {k: pred[k][chosen] for k in ("bboxes", "cls", "conf")}
                actual = target["cls"].long().cpu().numpy()
                guess = hit["cls"].long().cpu().numpy()
                ious = box_iou(target["bboxes"], hit["bboxes"]).cpu().numpy()
                correct, mistakes = pairs(ious, actual, guess)
                native = self._process_batch(hit, target)["tp"][:, 0]
                require(
                    sorted(b for a, b in correct) == np.flatnonzero(native).tolist(), "Point metric mismatch."
                )
                boxes = self.scale_preds(hit, target)["bboxes"].cpu().tolist()
                labels = self.scale_preds(target, target)["bboxes"].cpu().tolist()
                flags = self.metrics.stats["tp"][i - len(preds)][:, 0].astype(int).tolist()
                scores = pred["conf"].cpu().tolist()
                classes = pred["cls"].long().cpu().tolist()
                require(len(flags) == len(scores), "Missing prediction flags.")
                records[stem] = dict(
                    truth=actual.tolist(),
                    pred=guess.tolist(),
                    correct=correct,
                    errors=mistakes,
                    boxes=boxes,
                    labels=labels,
                    confidence=hit["conf"].cpu().tolist(),
                    candidates=list(zip(classes, scores, flags)),
                    tensor_hw=list(batch["img"].shape[-2:]),
                )

    return OnePass


def one_pass(weights, yml, workspace, device):
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    require(model.names == dict(enumerate(CODES)), "Checkpoint class order mismatch.")
    records = {}
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    metrics = model.val(
        validator=validator_class(records),
        data=str(yml),
        split="test",
        imgsz=640,
        batch=8,
        workers=1 if device != "cpu" else 0,
        rect=True,
        half=False,
        device=device,
        conf=0.001,
        iou=0.70,
        max_det=300,
        augment=False,
        plots=False,
        save_txt=False,
        save_json=False,
        cache=False,
        verbose=False,
        project=str(workspace),
        name="native",
        exist_ok=True,
    )
    box = metrics.box
    by_class = {
        CODES[int(k)]: dict(AP50=float(a), AP50_95=float(b))
        for k, a, b in zip(box.ap_class_index, box.ap50, box.ap, strict=True)
    }
    require(set(by_class) == set(CODES), "Missing class metrics.")
    return dict(
        records=records,
        ap=by_class,
        mAP50=float(box.map50),
        mAP50_95=float(box.map),
        device=torch.cuda.get_device_name(0) if device != "cpu" else "CPU",
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device != "cpu" else None,
        ms_per_image={k: float(v) for k, v in metrics.speed.items()},
    )


def points(tp, fp, fn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    )


def summarise(raw, expected):
    records = raw["records"]
    require(
        len(records) == COUNT and set(records) == set(expected), "Expected one record per frozen test image."
    )
    matrix = np.zeros((5, 5), dtype=int)
    negatives = alarms = 0
    for frame in records.values():
        t, p = frame["truth"], frame["pred"]
        links = frame["correct"] + frame["errors"]
        for a, b in links:
            matrix[t[a], p[b]] += 1
        for i, cls in enumerate(t):
            if not any(a == i for a, b in links):
                matrix[cls, 4] += 1
        for i, cls in enumerate(p):
            if not any(b == i for a, b in links):
                matrix[4, cls] += 1
        negatives += 3 not in t
        alarms += 3 not in t and 3 in p
    require(tuple(matrix.sum(axis=1)[:4]) == COUNTS, "Test targets do not match the Step 9 counts.")
    out = {}
    for i, code in enumerate(CODES):
        tp = int(matrix[i, i])
        out[code] = dict(
            **raw["ap"][code],
            confidence=THRESH[i],
            support=COUNTS[i],
            **points(tp, int(matrix[:, i].sum()) - tp, COUNTS[i] - tp),
        )
    micro = points(*(sum(x[key] for x in out.values()) for key in ("tp", "fp", "fn")))
    return {
        **{k: v for k, v in raw.items() if k not in ("records", "ap")},
        "images": len(records),
        "objects": sum(COUNTS),
        "classes": out,
        "micro": micro,
        "macro_f1": sum(c["f1"] for c in out.values()) / len(out),
        "D40_negative_frames": negatives,
        "D40_false_alarm_frames": alarms,
        "confusion_matrix": matrix.tolist(),
        "matrix_order": [*CODES, "background"],
        "matrix_axes": "rows actual, columns predicted. Same-class matches first, then cross-class IoU >= 0.50.",
        "tensor_hw": sorted({tuple(f["tensor_hw"]) for f in records.values()}),
    }


def csvfile(path, rows):
    with path.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)


def make_reports(p, root, temp, raw, report):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#20454c",
        }
    )
    colors = ["#075e65", "#ae5015", "#6554ab", "#be274b"]
    records = raw["records"]
    entries = [["image_id", "class", "outcome", "confidence", "x1", "y1", "x2", "y2"]]
    example = {}
    for stem, row in sorted(records.items()):
        gt = {a for a, b in row["correct"]}
        hit = {b for a, b in row["correct"]}
        for i, cls in enumerate(row["pred"]):
            event = "TP" if i in hit else "FP"
            entries.append([stem, CODES[cls], event, row["confidence"][i], *row["boxes"][i]])
            example.setdefault((cls, event), stem)
        for i, cls in enumerate(row["truth"]):
            if i not in gt:
                entries.append([stem, CODES[cls], "FN", "", *row["labels"][i]])
                example.setdefault((cls, "FN"), stem)
    csvfile(temp / "detection_events.csv", entries)
    matrix = np.asarray(report["confusion_matrix"])
    names = report["matrix_order"]
    csvfile(
        temp / "confusion_matrix.csv",
        [["actual / predicted", *names]] + [[k, *v] for k, v in zip(names, matrix)],
    )
    vals = report["classes"]
    csvfile(temp / "by_class.csv", [["class", *vals[CODES[0]]]] + [[k, *v.values()] for k, v in vals.items()])
    fig, (ax, pr) = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    fig.suptitle("RoadGuard AI  /  Czech internal test · YOLO11s", fontweight="bold", fontsize=15)
    ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=max(1, int(matrix.max())))
    ax.set(
        xticks=range(5),
        yticks=range(5),
        xticklabels=names,
        yticklabels=names,
        xlabel="Predicted",
        ylabel="Actual",
    )
    ax.set_title("Fixed operating point · IoU ≥ 0.50")
    for a, b in np.ndindex((5, 5)):
        ax.text(
            b,
            a,
            str(matrix[a, b]) if (a, b) != (4, 4) else "–",
            ha="center",
            va="center",
            color="white" if matrix[a, b] > 0.70 * matrix.max() else "#102f36",
            fontweight="bold",
        )
    for i, code in enumerate(CODES):
        preds = sorted(
            ((s, flag) for row in records.values() for k, s, flag in row["candidates"] if k == i),
            key=lambda x: -x[0],
        )
        if preds:
            n = np.cumsum([v for s, v in preds])
            pr.step(
                n / COUNTS[i],
                n / np.arange(1, len(n) + 1),
                where="post",
                color=colors[i],
                lw=1.6,
                label=f"{code}   AP50 {vals[code]['AP50']:.3f}",
            )
        pr.scatter(vals[code]["recall"], vals[code]["precision"], s=36, color=colors[i], zorder=5)
    pr.set(xlim=(-0.02, 1.015), ylim=(-0.02, 1.015), xlabel="Recall", ylabel="Precision")
    pr.set_title("Precision and recall · dots mark fixed thresholds")
    pr.grid(alpha=0.18)
    if pr.get_legend_handles_labels()[0]:
        pr.legend(loc="upper right", frameon=False)
    fig.savefig(temp / "test_metrics.png", dpi=170)
    plt.close(fig)
    history = p / CONTROL / "fit/results.csv"
    with history.open(newline="") as stream:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(stream)]
    if rows:
        losses = [k[6:] for k in rows[0] if k.startswith("train/") and "val/" + k[6:] in rows[0]]
        if losses:
            fig, axes = plt.subplots(
                1, len(losses), figsize=(4 * len(losses), 3.6), squeeze=False, layout="constrained"
            )
            for ax, k in zip(axes[0], losses):
                for prefix, color in [("train", colors[0]), ("val", colors[1])]:
                    ax.plot(
                        [int(r["epoch"]) for r in rows],
                        [float(r[prefix + "/" + k]) for r in rows],
                        label=prefix,
                        color=color,
                    )
                ax.set(title=k, xlabel="Epoch")
                ax.legend(frameon=False)
                ax.grid(alpha=0.18)
            fig.suptitle("Selected YOLO11s · Step 16 loss history", fontweight="bold")
            fig.savefig(temp / "training_curves.png", dpi=155)
            plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(12, 16), layout="constrained")
    fig.suptitle("Test examples  /  green = labels, gold = detections of the named class", fontweight="bold")
    for k, code in enumerate(CODES):
        for j, event in enumerate(["TP", "FP", "FN"]):
            ax = axes[k, j]
            ax.axis("off")
            stem = example.get((k, event))
            ax.set_title(f"{code} · {event}   {stem or 'No such event'}", fontsize=11)
            if not stem:
                continue
            with Image.open(p / SPLIT / "images/test" / (stem + ".jpg")) as im:
                ax.imshow(np.asarray(im.convert("RGB")))
            row = records[stem]
            for typ, key, color, style in [
                ("truth", "labels", "#65ffbc", "-"),
                ("pred", "boxes", "#ffbf33", "--"),
            ]:
                for cls, (x, y, r, b) in zip(row[typ], row[key]):
                    if cls == k:
                        ax.add_patch(
                            Rectangle((x, y), r - x, b - y, fill=False, edgecolor=color, lw=2, ls=style)
                        )
    fig.savefig(temp / "test_examples.jpg", dpi=125)
    plt.close(fig)
    notes = [
        "# RoadGuard AI · Czech internal test",
        "",
        "The frozen Step 16 YOLO11s was evaluated once on the internal labeled Czech holdout.",
        "No other checkpoint was evaluated on this holdout. Grouping by visual similarity cannot guarantee route independence.",
        "These results do not establish performance in Azerbaijan, on phones or for mountain obstacles.",
        "",
        f"Images {report['images']}, annotated objects {report['objects']}.",
        f"mAP50 {report['mAP50']:.4f}, mAP50–95 {report['mAP50_95']:.4f}, micro F1 {report['micro']['f1']:.4f}.",
        "",
        "| Class | Objects | Confidence | AP50 | AP50–95 | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in vals.items():
        notes.append(
            f"| {k} | {v['support']} | {v['confidence']:.2f} | {v['AP50']:.4f} | {v['AP50_95']:.4f} | "
            f"{v['tp']} | {v['fp']} | {v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |"
        )
    notes.extend(
        [
            "",
            "Ultralytics AP uses candidates down to 0.001 and class-aware NMS at 0.70. "
            "Counts use IoU at least 0.50 and the preselected thresholds. Zero precision is recorded if no boxes are predicted.",
            "Rows of the confusion matrix are ground truth. Same-class matches take priority. Remaining cross-class overlaps "
            "are paired by descending IoU. A wrong classification contributes both an FP and an FN.",
            "TP and FP coordinates describe predictions. FN coordinates describe unmatched annotations. Units are original image pixels.",
            "Examples show the first image ID with each event. A frame can contain several outcomes. Keep the examples within the team.",
            "Source imagery and annotations by Arya et al., [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1), "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Colored overlays were added.",
            "The reported timings are batched server measurements. End-to-end phone timings remain separate.",
        ]
    )
    (temp / "README.md").write_text("\n".join(notes) + "\n")
    (temp / "test_summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    files = {f.name: f for f in temp.iterdir() if f.is_file()}
    files["selection.json"] = root / "selection.json"
    files["step16_history.csv"] = history
    files["step18_comparison.json"] = p / TRIAL / "comparison.json"
    files["evaluate_pavement_final.py"] = Path(__file__)
    pack(p / REPORTS, files)


def display(r):
    print(
        f"FINAL TEST | YOLO11s | images={r['images']} objects={r['objects']} | "
        f"mAP50={r['mAP50']:.4f} mAP50-95={r['mAP50_95']:.4f}"
    )
    for code, c in r["classes"].items():
        print(
            f"{code} conf={c['confidence']:.2f} | AP50={c['AP50']:.4f} AP50-95={c['AP50_95']:.4f} "
            f"| TP={c['tp']} FP={c['fp']} FN={c['fn']} P={c['precision']:.3f} R={c['recall']:.3f} F1={c['f1']:.3f}"
        )
    print(
        f"Micro F1={r['micro']['f1']:.3f} | Macro F1={r['macro_f1']:.3f} "
        f"| D40 false alarm images={r['D40_false_alarm_frames']}/{r['D40_negative_frames']}"
    )
    print(
        f"Evaluation tensor sizes={r['tensor_hw']} | inference={r['ms_per_image']['inference']:.2f} ms/image"
    )
    print(f"FINAL TEST COMPLETE | {REPORTS} | {MODELS}", flush=True)


def execute(p, root, prepare):
    policy, models, expected = selection(p)
    freeze = root / "selection.json"
    cache = root / "one_pass.json"
    started = root / "started.json"
    summary = root / "test_summary.json"
    if prepare:
        immutable(freeze, policy)
    require(
        freeze.is_file() and read(freeze) == policy,
        "Missing or changed selection. Preserve the frozen configuration.",
    )
    signature = sha(freeze)
    if summary.exists():
        result = read(summary)
        require(
            result["selection_sha256"] == signature
            and result["archive_sha256"] == sha(p / REPORTS)
            and result["model_bundle_sha256"] == sha(p / MODELS),
            "Existing final evidence differs. No new test.",
        )
        print("Returning stored evidence. No new inference.")
        display(result)
        return
    if prepare:
        pack(p / MODELS, {**models, "selection.json": freeze})
        print(f"MODELS READY | {p / MODELS} | both trained checkpoints verified")
        print(f"FROZEN | YOLO11s Step 16 | D00/D10/D20=0.25 D40=0.20 | test={len(expected)}")
        if cache.exists():
            print("Stored predictions found. Only reporting remains.")
        elif started.exists():
            sys.exit(
                "An earlier pass started without a complete cache. Inspect its log. No automatic retest."
            )
        return
    require((p / MODELS).is_file(), "Missing model bundle. Run the preparation first.")
    if not cache.exists():
        require(
            not started.exists() and not (p / REPORTS).exists(),
            "An earlier pass exists. Automatic retesting is blocked.",
        )
        import torch

        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one allocated GPU.")
        with tempfile.TemporaryDirectory(dir=root, prefix="validator-") as tmp:
            temp = Path(tmp)
            yml = isolated_test(p / SPLIT, temp, expected)
            job = os.environ["SLURM_JOB_ID"]
            immutable(started, dict(job_id=job, selection_sha256=signature))
            raw = one_pass(models[policy["checkpoint"]], yml, temp, 0)
            raw.update(job_id=job, selection_sha256=signature)
            immutable(cache, raw)
        print("One inference pass saved. Computing fixed metrics.", flush=True)
    raw = read(cache)
    require(
        raw["selection_sha256"] == signature and read(started)["job_id"] == raw["job_id"],
        "Cache identity changed.",
    )
    result = summarise(raw, expected)
    result["raw_sha256"] = sha(cache)
    result["model_bundle_sha256"] = sha(p / MODELS)
    if not (p / REPORTS).exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            make_reports(p, root, Path(tmp), raw, result)
    with ZipFile(p / REPORTS) as z:
        require(
            z.testzip() is None
            and json.loads(z.read("test_summary.json")) == json.loads(json.dumps(result))
            and json.loads(z.read("selection.json")) == policy,
            "Archive mismatch. Original was preserved.",
        )
    result["archive_sha256"] = sha(p / REPORTS)
    immutable(summary, result)
    display(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--project", type=Path, default=PROJECT)
    args = parser.parse_args()
    if not args.prepare and not os.environ.get("SLURM_JOB_ID"):
        parser.error("Use --prepare on CPU and sbatch to evaluate.")
    project = args.project.resolve()
    os.environ.update(
        YOLO_CONFIG_DIR=str(project / ".config/Ultralytics"),
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="2",
    )
    root = project / OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another Step 19 process is active.")
        execute(project, root, args.prepare)


if __name__ == "__main__":
    main()
