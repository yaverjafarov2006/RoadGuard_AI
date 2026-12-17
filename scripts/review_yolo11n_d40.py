#!/usr/bin/env python3
#SBATCH --job-name=rg-d40-review
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-d40-review-%j.out
"""Export per-image D40 validation evidence for the existing 640 px baseline."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path.cwd().resolve()
D40 = 3
COLORS = {'TP': '#38ef91', 'FP': '#ffb429', 'FN': '#fc5773'}
FIELDS = ['image_id', 'case', 'box_source', 'x1', 'y1', 'x2', 'y2', 'confidence',
          'match_iou', 'image_width', 'image_height', 'other_class_iou50', 'multiple_candidate_matches']


def boxes(path, predictions=False):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) != (6 if predictions else 5):
            raise ValueError(f'Unexpected box in {path}: {line}')
        cls = int(values[0])
        x, y, w, h = map(float, values[1:5])
        score = float(values[5]) if predictions else None
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            raise ValueError(f'Invalid box in {path}: {line}')
        result.append((cls, (x-w/2, y-h/2, x+w/2, y+h/2), score))
    return result


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    common = width * height
    return common / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common)


def cases(truth, preds, threshold, names):
    gt = [box for cls, box, _ in truth if cls == D40]
    detected = [(box, conf) for cls, box, conf in preds if cls == D40]
    pairs = [(g, p, iou(a, b)) for g, a in enumerate(gt) for p, (b, _) in enumerate(detected)]
    hits = [(g, p, v) for g, p, v in pairs if v >= threshold]
    # Use the largest IoU for an example with competing matches. Flag it for visual review.
    ambiguous = len({g for g, _, _ in hits}) < len(hits) or len({p for _, p, _ in hits}) < len(hits)
    assigned, used = {}, set()
    for g, p, overlap in sorted(hits, key=lambda hit: -hit[2]):
        if g not in assigned and p not in used:
            assigned[g] = (p, overlap)
            used.add(p)
    events = []
    for g, a in enumerate(gt):
        if g in assigned:
            p, v = assigned[g]
            events.append(('TP', 'label', a, detected[p][1], v, ''))
        else:
            overlaps = [names[c] for c, b, _ in preds if c != D40 and iou(a, b) >= threshold]
            events.append(('FN', 'label', a, None, None, '|'.join(sorted(set(overlaps)))))
    for p, (b, conf) in enumerate(detected):
        if p not in used:
            events.append(('FP', 'prediction', b, conf, None, ''))
    return events, ambiguous


def pixel_box(box, w, h):
    x1, y1, x2, y2 = box
    return (max(0, min(w-1, math.floor(x1*w))), max(0, min(h-1, math.floor(y1*h))),
            max(0, min(w-1, math.ceil(x2*w))), max(0, min(h-1, math.ceil(y2*h))))


def build_evidence(split, saved, folder, threshold, names):
    from PIL import Image, ImageDraw, ImageOps
    frames = folder / 'frames'
    frames.mkdir()
    counts = dict.fromkeys(COLORS, 0)
    rows = []
    tiles = []
    images = sorted((split / 'images/val').glob('*.jpg'))
    stems = {p.stem for p in images}
    pred_files = {}
    for pred_file in saved.glob('*.txt'):
        # Some exports prefix the image name with its split-relative directory.
        matches = ([pred_file.stem] if pred_file.stem in stems else
                   [stem for stem in stems if pred_file.stem.endswith('_' + stem)])
        if len(matches) != 1 or matches[0] in pred_files:
            raise ValueError(f'Unrecognized or duplicate prediction file: {pred_file}')
        pred_files[matches[0]] = pred_file
    for path in images:
        gt = boxes(split / 'labels/val' / (path.stem + '.txt'))
        preds = boxes(pred_files[path.stem], predictions=True) if path.stem in pred_files else []
        events, ambiguous = cases(gt, preds, threshold, names)
        if not events:
            continue
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
        w, h = image.size
        draw = ImageDraw.Draw(image)
        # White lines show the actual D40 model outputs, including the matched prediction.
        for cls, box, score in preds:
            if cls == D40:
                bounds = pixel_box(box, w, h)
                draw.rectangle(bounds, outline='white', width=2)
                draw.text((bounds[0], max(0, bounds[1]-13)), f'D40 {score:.2f}',
                          fill='white', stroke_width=1, stroke_fill='black')
        frame_name = path.stem + '.jpg'
        for label, source, box, conf, overlap, other in events:
            counts[label] += 1
            bounds = pixel_box(box, w, h)
            rows.append((path.stem, label, source, *bounds, conf, overlap, w, h, other, ambiguous))
            draw.rectangle(bounds, outline=COLORS[label], width=2)
            draw.text((bounds[0]+2, bounds[1]+2), label, fill=COLORS[label], stroke_width=1, stroke_fill='black')
            tiles.append((label, (box[2]-box[0])*(box[3]-box[1]), frame_name, bounds))
        image.save(frames / frame_name, quality=94)
    with (folder / 'd40_objects.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        writer.writerows(rows)

    missed = sorted(t for t in tiles if t[0] == 'FN')
    selected = [t for t in tiles if t[0] in ('TP', 'FP')][:4]
    if missed:
        indices = sorted({round(i*(len(missed)-1)/5) for i in range(6)})
        selected.extend(missed[i] for i in indices)
    if selected:
        sheet = Image.new('RGB', (800, 40 + 236*((len(selected)+1)//2)), '#17212b')
        pen = ImageDraw.Draw(sheet)
        pen.text((8, 10), 'D40   TP: matched   FP: extra prediction   FN: missed label   |   Context crops', fill='white')
        for i, (label, _, name, (x1, y1, x2, y2)) in enumerate(selected):
            with Image.open(frames / name) as image:
                margin = max(38, (x2-x1)//2, (y2-y1)//2)
                crop = image.crop((max(0, x1-margin), max(0, y1-margin),
                                   min(image.width, x2+margin+1), min(image.height, y2+margin+1)))
                crop.thumbnail((390, 200))
            x, y = 400*(i%2), 40+236*(i//2)
            sheet.paste(crop, (x+(400-crop.width)//2, y))
            pen.text((x+6, y+204), f'{label}   {name}', fill=COLORS[label])
        sheet.save(folder / 'd40_preview.jpg', quality=94)
    return len(images), counts


def show(folder, report):
    c = report['counts']
    print(f"D40 REVIEW COMPLETE | {report['images']} val images | TP={c['TP']} FP={c['FP']} FN={c['FN']}")
    print(f"Preview: {folder / 'd40_preview.jpg'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT)
    project = parser.parse_args().project.resolve()
    job = os.environ.get('SLURM_JOB_ID')
    if not job:
        parser.error('Submit this script with sbatch in the project directory.')
    os.environ.update(YOLO_CONFIG_DIR=str(project / '.config/Ultralytics'), YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', OMP_NUM_THREADS='2')
    # Slurm runs its spooled copy. Resolve the existing project helper by project path.
    sys.path.insert(0, str(project / 'scripts'))
    from validate_yolo11n_sizes import check_inputs, sha, read, OUT, SPLIT, CODES, OPERATING_CONF
    import torch
    import ultralytics
    from ultralytics import YOLO

    ref, cfg, weights, data = check_inputs(project)
    receipt = project / OUT / 'size_check.json'
    size = read(receipt)
    identity = size['identity']
    args = identity['settings']
    if (identity['split'] != 'val' or identity['checkpoint_sha256'] != ref['best_sha256']
            or identity['manifest_sha256'] != ref['manifest_sha256']
            or identity['torch'] != str(torch.__version__) or identity['ultralytics'] != ultralytics.__version__
            or args['D40_conf'] != OPERATING_CONF or args['D40_match_iou'] != 0.5
            or args['nms_iou'] != ref['nms_iou'] or args['batch'] != cfg['training']['batch']):
        raise ValueError('Step 13 and the current input settings differ.')
    result = next(row for row in size['results'] if row['imgsz'] == 640)
    expected = {k: result['D40'][k.lower()] for k in COLORS}
    parent = project / 'runs/validation'
    final = parent / 'yolo11n_d40_review_v1'
    receipt_hash = sha(receipt)
    with (parent / '.yolo11n_d40_review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            report = read(final / 'review.json')
            if report['size_check_sha256'] != receipt_hash or report['counts'] != expected:
                raise ValueError(f'A different review already exists at {final}')
            show(final, report)
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected a single Slurm GPU.')
        with tempfile.TemporaryDirectory(prefix='.d40-review-', dir=parent) as tmp:
            folder = Path(tmp) / 'review'
            folder.mkdir()
            model = YOLO(str(weights))
            if model.names != dict(enumerate(CODES)):
                raise ValueError('Unexpected model classes.')
            model.val(data=str(data), split='val', imgsz=640, batch=args['batch'], workers=args['workers'],
                      device=0, half=False, conf=args['D40_conf'], iou=args['nms_iou'], plots=False,
                      save_json=False, save_txt=True, save_conf=True, project=str(folder), name='predictions',
                      exist_ok=True)
            n, counts = build_evidence(project / SPLIT, folder / 'predictions/labels', folder,
                                       args['D40_match_iou'], CODES)
            if n != result['operating_images'] or counts != expected:
                evidence = Path(tempfile.mkdtemp(prefix='d40-unverified-', dir=parent)) / 'review'
                folder.rename(evidence)
                raise ValueError(f'Step 13 expected {expected} on {result["operating_images"]} images. '
                                 f'Observed {counts} on {n}. Inspect the saved evidence at {evidence}.')
            report = dict(size_check_sha256=receipt_hash, checkpoint_sha256=ref['best_sha256'],
                          manifest_sha256=ref['manifest_sha256'], job_id=job, imgsz=640, split='val',
                          settings=args, images=n, counts=counts, per_class_ap=result['per_class'])
            (folder / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
            folder.rename(final)
        show(final, report)


if __name__ == '__main__':
    main()
