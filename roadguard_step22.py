"""RoadGuard AI | Step 22. Audit saved validation predictions with the Python standard library.

Run from the project root. Never launches inference, training, Slurm or a network request.
The new report is exploratory. It does not change any saved weights, splits or thresholds.
"""
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

SPLIT = Path("data/processed/rdd2022_czech_split_v1")
VAL = Path("runs/validation")
FIELD = VAL / "field_candidates_v1/val-036eb99446548ff8/report.json"
PAIR = VAL / "d40_locator_pair_v1"
BASE = Path("runs/comparison/yolo11s_czech_v1")
CODES = ("D00", "D10", "D20", "D40")
GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)
QUITO = "6d081436432f93aafebeb990f053cd181131898b5655ee8bb44ad039e67e7061"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlap(a, b):
    x, y, r, s = a
    X, Y, R, S = b
    z = max(0, min(r, R) - max(x, X)) * max(0, min(s, S) - max(y, Y))
    return z / max((r-x)*(s-y) + (R-X)*(S-Y) - z, 1e-12)


def same_boxes(a, b):
    return len(a) == len(b) and all(
        len(u) == len(v) == 4 and all(abs(x-y) < 1e-6 for x, y in zip(u, v))
        for u, v in zip(a, b)
    )


def labels():
    manifest = SPLIT / "split_manifest.csv"
    key = sha(manifest)
    check(read(BASE / "config.json")["manifest_sha256"] == key, "Manifest differs from Step 16")
    with manifest.open(encoding="utf-8", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["split"] == "val"]
    gt = {c: {} for c in CODES}
    for row in rows:
        name = row["image_id"]
        check(name.startswith("Czech_") and name[6:].isdigit() and name not in gt["D40"], "Invalid ID")
        path = SPLIT / "labels/val" / (name + ".txt")
        check(sha(path) == row["label_sha256"], "Changed validation label " + name)
        for c in CODES:
            gt[c][name] = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            c, x, y, w, h = map(float, line.split())
            check(c in range(4) and w > 0 and h > 0, "Invalid annotation")
            gt[CODES[int(c)]][name].append([x-w/2, y-h/2, x+w/2, y+h/2])
    counts = [sum(map(len, gt[c].values())) for c in CODES]
    check(len(rows) == 425 and counts == [147, 59, 24, 29], "Validation inventory differs")
    check(sum(bool(v) for v in gt["D40"].values()) == 23, "D40 image count differs")
    return key, gt


def box(score, xyxy):
    check(len(xyxy) == 4 and 0 <= score <= 1 and all(math.isfinite(v) for v in xyxy),
          "Invalid prediction")
    return (score, xyxy)


def load_quito(gt):
    doc = read(FIELD)
    check(doc["mode"] == "val" and doc["models"]["Quito_640"]["sha256"] == QUITO,
          "Unexpected Step 21 inputs")
    rows = doc["predictions"]["Quito_640"]
    q = {c: {} for c in CODES}
    for row in rows:
        name = Path(row["image"]).stem
        check(name in gt["D40"] and name not in q["D40"] and same_boxes(gt["D40"][name], row["truth"]),
              "Step 21 label or image mismatch at " + name)
        for c in CODES:
            q[c][name] = []
        for p in row["predictions"]:
            q[p["code"]][name].append(box(p["conf"], p["xyxy"]))
    check(set(q["D40"]) == set(gt["D40"]), "Incomplete Step 21 cache")
    return q, doc.get("job")


def load_team(manifest, gt):
    path = PAIR / "predictions.json"
    meta = read(PAIR / "comparison.json")
    check(sha(path) == meta["predictions_sha256"], "Step 17 prediction checksum mismatch")
    cache = read(path)
    info = cache["inputs"]
    check(info == meta["inputs"] and info["manifest_sha256"] == manifest and info["split"] == "val"
          and info["step16_sha256"] == sha(BASE / "comparison.json"), "Step 17 input mismatch")
    out = {}
    for row in cache["records"]:
        n = row["id"]
        check(n in gt and n not in out and same_boxes(gt[n], row["truth"]), "Step 17 ID or labels differ")
        out[n] = [box(p[0], p[1:]) for p in row["YOLO11s"]]
    check(out.keys() == gt.keys(), "Incomplete YOLO11s cache")
    return out


def select(preds, conf):
    return {k: [p for p in v if p[0] >= conf] for k, v in preds.items()}


def score(gt, preds):
    # Same convention as Steps 17 and 21. Each prediction votes for its best
    # label at IoU >= 0.50. Additional votes for the same label count as FP.
    hits = set()
    alarms = []
    extra = total = negative = 0
    for key, targets in gt.items():
        total += len(targets)
        boxes = preds[key]
        if not targets:
            negative += 1
            if boxes:
                alarms.append(key)
        found = set()
        for _, xy in boxes:
            if targets:
                vals = [overlap(xy, g) for g in targets]
                if max(vals) >= 0.5:
                    found.add(vals.index(max(vals)))
        hits.update((key, j) for j in found)
        extra += len(boxes) - len(found)
    tp = len(hits)
    return dict(tp=tp, fp=extra, fn=total-tp, precision=tp/max(1, tp+extra),
                recall=tp/max(1, total), f1=2*tp/max(1, total+tp+extra),
                negative_frames=negative, alarm_frames=len(alarms), alarm_ids=sorted(alarms)), hits


def line(title, s):
    return (f"{title} | TP={s['tp']} FP={s['fp']} FN={s['fn']} | "
            f"P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} | "
            f"alarms={s['alarm_frames']}/{s['negative_frames']}")


def compare(gt, q, team):
    # Fixed two-model rules. No confidence calibration across detectors is assumed.
    matched = {n: [a for a in q[n] if any(overlap(a[1], b[1]) >= .50 for b in team[n])] for n in gt}
    union = {n: q[n] + [b for b in team[n] if not any(overlap(a[1], b[1]) >= .50 for a in q[n])]
             for n in gt}
    a, ha = score(gt, q)
    b, hb = score(gt, team)
    full = {(name, j) for name in gt for j in range(len(gt[name]))}
    hits = dict(both=sorted(ha & hb), quito_only=sorted(ha-hb), team_only=sorted(hb-ha),
                missed_by_both=sorted(full - (ha | hb)))
    stats = {"YOLO11s 0.20": b, "Quito 0.20": a, "Union (Quito first)": score(gt, union)[0],
             "Agreement only": score(gt, matched)[0]}
    return hits, stats


def audit():
    manifest, gt = labels()
    quito, job = load_quito(gt)
    inputs = dict(manifest=manifest, step21=sha(FIELD), step21_job=job, step22_code=sha(Path(__file__)))
    lines = ["STEP 22 | cached validation only | 425 images | match IoU >= 0.50"]
    fixed = {}
    for c in CODES:
        t = .20 if c == "D40" else .25
        fixed[c] = score(gt[c], select(quito[c], t))[0]
        lines.append(line(f"Quito {c} {t:.2f}", fixed[c]))
    truth, q = gt["D40"], quito["D40"]
    sweep = {f"{t:.2f}": score(truth, select(q, t))[0] for t in GRID}
    for t, ref in [("0.20", (10, 16, 19, 10)), ("0.35", (6, 8, 23, 4))]:
        check(tuple(sweep[t][k] for k in ("tp", "fp", "fn", "alarm_frames")) == ref,
              f"Step 21 mismatch for Quito {t}. No selection made.")
    lines.append("D40 threshold check | exploratory")
    for t, s in sweep.items():
        if t not in ("0.20", "0.35"):
            lines.append(line("Quito " + t, s))
    best = max(sweep, key=lambda t: (sweep[t]["f1"], -sweep[t]["alarm_frames"], -sweep[t]["fp"]))
    lines.append(line("Grid peak " + best, sweep[best]))
    result = dict(inputs=inputs, quito_fixed=fixed, d40_sweep=sweep, exploratory_grid_peak=best,
                  caveat="Validation only. Training overlap possible. The Step 19 baseline is unchanged.")
    if (PAIR / "predictions.json").is_file() and (PAIR / "comparison.json").is_file():
        team = load_team(manifest, truth)
        inputs["step17"] = sha(PAIR / "predictions.json")
        hits, stats = compare(truth, select(q, .20), select(team, .20))
        check(tuple(stats["YOLO11s 0.20"][k] for k in ("tp", "fp", "fn", "alarm_frames")) == (5, 12, 24, 3),
              "YOLO11s cache differs from Step 17")
        result.update(paired_d40=stats, matched_label_ids=hits)
        lines.append("D40 overlap at 0.20 | " + " ".join(f"{k}={len(v)}" for k, v in hits.items()))
        lines.extend(line(k, s) for k, s in stats.items())
    else:
        lines.append("Step 17 cache missing. Only Quito was scored. No inference launched.")
    return result, lines


def main():
    result, lines = audit()
    encoded = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    root = Path("reports/step22")
    root.mkdir(parents=True, exist_ok=True)
    dest = root / ("validation_" + hashlib.sha256(encoded).hexdigest()[:16] + ".json")
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root) as td:
            scratch = Path(td) / "report.json"
            scratch.write_bytes(encoded)
            try:
                os.link(scratch, dest)
            except FileExistsError:
                pass
    check(dest.read_bytes() == encoded, "Existing report differs and was preserved")
    print(*lines, sep="\n")
    print("STEP 22 COMPLETE |", dest.resolve())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        sys.exit(f"STEP 22 STOPPED | {exc}")
