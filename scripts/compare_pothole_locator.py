#!/usr/bin/env python3
#SBATCH --job-name=rg-d40-pair
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-d40-pair-%j.out
"""Step 17. Paired D40 validation, with per-object overlap and frame false alarms.

Source model: Gaurav Sen, coding-parrot/pothole-reporter, ml/detector.
The Czech source was used in upstream validation. Results are exploratory.
This adapter runs only the pinned single-class ONNX graph, with local OpenCV.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np

PROJECT = Path.cwd().resolve()
SOURCE_COMMIT = '36cfbf31730f818ec9b7d15a3c701f4034177a99'
MODEL_SHA = '7ee1835ccf139f408cbc409fcf6d0d64d94e4a90ecc57e796940ca97be09dee9'
MODEL_BYTES = 20242570
URL = (f'https://raw.githubusercontent.com/coding-parrot/pothole-reporter/{SOURCE_COMMIT}/'
       'ml/detector/lambda/build/package/model/model.onnx')
STEP16 = Path('runs/comparison/yolo11s_czech_v1')
EXP = Path('runs/validation/d40_locator_pair_v1')
MODEL = Path('weights/external/pothole-det-20261009-tiny.onnx')
THRESHOLDS = (0.25, 0.30, 0.20, 0.10, 0.05)
SIZE = 640


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare_model(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print('Downloading the pinned YOLOX-Tiny ONNX file...', flush=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            partial = Path(tmp) / 'model.onnx'
            with urlopen(URL, timeout=90) as response:
                partial.write_bytes(response.read(MODEL_BYTES + 1))
            if partial.stat().st_size != MODEL_BYTES or digest(partial) != MODEL_SHA:
                raise ValueError('Downloaded ONNX bytes differ from the published model.')
            os.link(partial, path)
    if digest(path) != MODEL_SHA:
        raise ValueError(f'Existing model hash mismatch: {path}')


def preprocess(image):
    height, width = image.shape[:2]
    ratio = SIZE / max(width, height)
    scaled_w, scaled_h = max(1, int(ratio * width)), max(1, int(ratio * height))
    # YOLOX uses unscaled BGR pixels with top-left placement, unlike standard YOLO11.
    padded = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    padded[:scaled_h, :scaled_w] = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32), ratio


def overlaps(box, candidates):
    lo = np.maximum(box[:2], candidates[:, :2])
    hi = np.minimum(box[2:], candidates[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    area = (box[2:] - box[:2]).prod()
    other = (candidates[:, 2:] - candidates[:, :2]).prod(axis=1)
    return intersection / np.maximum(area + other - intersection, 1e-12)


def decode(raw, shape, ratio):
    if raw.shape != (1, 8400, 6) or not np.isfinite(raw).all():
        raise ValueError(f'Unexpected locator output {raw.shape}')
    rows = raw[0]
    scores = rows[:, 4] * rows[:, 5]
    rows = rows[scores >= 0.05]
    if not len(rows):
        return []
    scores = rows[:, 4] * rows[:, 5]
    center, radius = rows[:, :2] / ratio, rows[:, 2:4] / (2 * ratio)
    boxes = np.column_stack((center - radius, center + radius))
    order = np.argsort(-scores, kind='stable')
    kept = []
    while len(order) and len(kept) < 20:
        index = order[0]
        kept.append(index)
        remaining = order[1:]
        order = remaining[overlaps(boxes[index], boxes[remaining]) <= 0.65]
    height, width = shape[:2]
    normalized = np.clip(boxes / [width, height, width, height], 0, 1)
    return [[float(scores[i]), *normalized[i].tolist()] for i in kept
            if np.all(normalized[i, 2:] > normalized[i, :2])]


def locate(net, image):
    data, ratio = preprocess(image)
    net.setInput(data)
    return decode(net.forward(), image.shape, ratio)


def match(truth, predictions, threshold):
    """One-to-one D40 matches, highest IoU per prediction then best confidence per label."""
    found = sorted((p for p in predictions if p[0] >= threshold), key=lambda p: -p[0])
    hits = set()
    if truth:
        targets = np.array(truth, dtype=np.float64)
        for pred in found:
            vals = overlaps(np.asarray(pred[1:]), targets)
            best = int(vals.argmax())
            if vals[best] >= 0.50:
                hits.add(best)
    return hits, len(found) - len(hits)


def score(records, key, threshold):
    successful = set()
    fp_count = positives = negative_frames = false_alarm_frames = frames_with_hit = 0
    for frame in records:
        gt = frame['truth']
        matched, extra = match(gt, frame[key], threshold)
        positives += len(gt)
        successful.update((frame['id'], idx) for idx in matched)
        fp_count += extra
        frames_with_hit += bool(matched)
        if not gt:
            negative_frames += 1
            false_alarm_frames += extra > 0
    tp = len(successful)
    summary = dict(tp=tp, fp=fp_count, fn=positives - tp,
                   precision=tp / (tp + fp_count) if tp + fp_count else None,
                   recall=tp / positives if positives else 0.0,
                   negative_frames=negative_frames, false_alarm_frames=false_alarm_frames,
                   positive_frames_with_match=frames_with_hit)
    return summary, successful


def validate_pair(records, reference):
    if len(records) != 425 or len({r['id'] for r in records}) != 425:
        raise ValueError('Expected exactly 425 distinct validation images.')
    if sum(len(r['truth']) for r in records) != 29 or sum(bool(r['truth']) for r in records) != 23:
        raise ValueError('Expected 29 D40 objects in 23 validation images.')
    rows = []
    for threshold in THRESHOLDS:
        ours, a = score(records, 'YOLO11s', threshold)
        theirs, b = score(records, 'YOLOX-Tiny', threshold)
        rows.append(dict(conf=threshold, YOLO11s=ours, **{'YOLOX-Tiny': theirs},
                         both=len(a & b), ours_only=len(a - b), locator_only=len(b - a)))
    current = rows[0]['YOLO11s']
    verified = all(current[k] == reference[k] for k in ('tp', 'fp', 'fn'))
    # A different score calibration may produce the same recall on different objects.
    _, primary = score(records, 'YOLO11s', 0.25)
    _, specialist = score(records, 'YOLOX-Tiny', 0.10)
    extra = [dict(image_id=stem, d40_label_index=i) for stem, i in sorted(specialist - primary)]
    cross = dict(both=len(primary & specialist), only_yolo11s=len(primary - specialist),
                 only_yolox=len(extra), additional_labels=extra)
    return dict(step16_match=verified, step16_counts=reference, rows=rows, cross_threshold=cross)


def snapshot(project):
    from validate_yolo11n_sizes import check_inputs, SPLIT, CODES, read
    import torch
    import ultralytics
    ref, cfg, _, data = check_inputs(project)
    root = project / STEP16
    config = read(root / 'config.json')
    run = read(root / 'comparison.json')
    best = root / 'fit/weights/best.pt'
    if (run['split'] != 'val' or config['model'] != 'YOLO11s'
            or config['manifest_sha256'] != ref['manifest_sha256']
            or config['training'] != cfg['training'] or config['training']['imgsz'] != SIZE
            or run['config_sha256'] != digest(root / 'config.json') or run['best_sha256'] != digest(best)
            or config['yaml_sha256'] != digest(data) or config['torch'] != str(torch.__version__)
            or config['ultralytics'] != ultralytics.__version__ or CODES[3] != 'D40'):
        raise ValueError('The Step 16 model, environment or validation split differs.')
    stamp = dict(onnx_sha256=MODEL_SHA, source_commit=SOURCE_COMMIT,
                 step16_sha256=digest(root/'comparison.json'), manifest_sha256=ref['manifest_sha256'],
                 yolo11s_sha256=run['best_sha256'], opencv=cv2.__version__, split='val')
    return project / SPLIT, best, data, run, stamp, ref['nms_iou']


def extract_ours(folder, best, data, nms):
    import torch
    from ultralytics import YOLO
    from validate_yolo11n_sizes import CODES
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected a Slurm debug slice.')
    detector = YOLO(str(best))
    if detector.names != dict(enumerate(CODES)):
        raise ValueError('Unexpected checkpoint class order.')
    # New image-level evidence at a lower floor. Keep the Step 16 metrics intact.
    detector.val(data=str(data), split='val', imgsz=SIZE, batch=8, workers=1, device=0,
                 half=False, conf=0.05, iou=nms, plots=False, save_json=False,
                 save_txt=True, save_conf=True, project=str(folder), name='y11s', exist_ok=True)


def collect(split, folder, net):
    from review_yolo11n_d40 import boxes
    paths = sorted((split / 'images/val').glob('*.jpg'))
    stems = {p.stem for p in paths}
    files = {}
    for txt in (folder / 'y11s/labels').glob('*.txt'):
        names = [txt.stem] if txt.stem in stems else [s for s in stems if txt.stem.endswith('_' + s)]
        if len(names) != 1 or names[0] in files:
            raise ValueError(f'Unmatched prediction file {txt.name}')
        files[names[0]] = txt
    if not files:
        raise ValueError('No Step 17 YOLO11s predictions saved.')
    records = []
    for i, path in enumerate(paths, 1):
        label = split / 'labels/val' / (path.stem + '.txt')
        truth = [list(box) for cls, box, _ in boxes(label) if cls == 3]
        preds = boxes(files[path.stem], predictions=True) if path.stem in files else []
        ours = [[conf, *box] for cls, box, conf in preds if cls == 3]
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if frame is None:
            raise ValueError(f'Cannot decode {path}')
        records.append({'id': path.stem, 'truth': truth, 'YOLO11s': ours, 'YOLOX-Tiny': locate(net, frame)})
        if i % 50 == 0:
            print(f'Paired images {i}/{len(paths)}', flush=True)
    return records


def display(report, path):
    for row in report['rows']:
        for name in ('YOLO11s', 'YOLOX-Tiny'):
            r = row[name]
            precision = 'n/a' if r['precision'] is None else f"{r['precision']:.3f}"
            print(f"{name} conf={row['conf']:.2f} | TP={r['tp']} FP={r['fp']} FN={r['fn']} "
                  f"| P={precision} R={r['recall']:.3f} "
                  f"| false alarm images={r['false_alarm_frames']}/{r['negative_frames']}")
    first = report['rows'][0]
    print(f"PAIRED 0.25 | both={first['both']} YOLO11s_only={first['ours_only']} "
          f"YOLOX_only={first['locator_only']}")
    cross = report['cross_threshold']
    print(f"COMPLEMENT 11s@0.25 vs Tiny@0.10 | both={cross['both']} "
          f"YOLO11s_only={cross['only_yolo11s']} YOLOX_only={cross['only_yolox']}")
    if not report['step16_match']:
        sys.exit(f"REVIEW REQUIRED | Step 16 count mismatch. See {path}")
    print(f'D40 PAIR COMPLETE | exploratory validation only | {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--project', type=Path, default=PROJECT)
    args = parser.parse_args()
    project = args.project.resolve()
    job = os.environ.get('SLURM_JOB_ID')
    if not args.prepare and not job:
        parser.error('Use --prepare first, then sbatch.')
    sys.path.insert(0, str(project / 'scripts'))
    os.environ.update(YOLO_CONFIG_DIR=str(project/'.config/Ultralytics'), YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', OMP_NUM_THREADS='2')
    cv2.setNumThreads(2)
    root = project / EXP
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Step 17 is active. Check squeue --me.')
        split, best, data, run, stamp, nms = snapshot(project)
        report_path = root / 'comparison.json'
        records_path = root / 'predictions.json'
        if report_path.exists():
            report = json.loads(report_path.read_text())
            if report['inputs'] != stamp or report['predictions_sha256'] != digest(records_path):
                raise ValueError('Saved comparison inputs or predictions differ.')
            display(report, report_path)
            return
        model = project / MODEL
        if args.prepare:
            prepare_model(model)
        if not model.is_file() or digest(model) != MODEL_SHA:
            raise ValueError('Use --prepare to verify the external model.')
        net = cv2.dnn.readNetFromONNX(str(model))
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        if args.prepare:
            image = cv2.imread(str(next((split/'images/val').glob('*.jpg'))))
            locate(net, image)
            print('D40 PAIR READY | ONNX verified | val only', flush=True)
            return
        with TemporaryDirectory(dir=root) as tmp:
            folder = Path(tmp)
            if records_path.exists():
                saved = json.loads(records_path.read_text())
                if saved['inputs'] != stamp:
                    raise ValueError('Saved predictions belong to different inputs.')
                records = saved['records']
            else:
                extract_ours(folder, best, data, nms)
                records = collect(split, folder, net)
                staged = folder / 'predictions.json'
                staged.write_text(json.dumps(dict(inputs=stamp, records=records), allow_nan=False))
                staged.replace(records_path)
            reference = run['models']['YOLO11s']['D40_at_0.25']
            report = validate_pair(records, reference)
            report.update(inputs=stamp, job_id=job, predictions_sha256=digest(records_path),
                          caveat='RDD2022 Czech contributed to the upstream validation pool.',
                          settings=dict(imgsz=SIZE, match_iou=0.50, yolox_nms=0.65, yolo11s_nms=nms))
            staged = folder / 'comparison.json'
            staged.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            staged.replace(report_path)
        display(report, report_path)


if __name__ == '__main__':
    main()
