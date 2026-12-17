#!/usr/bin/env python3
#SBATCH --job-name=rg-d40-conf
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=rg-d40-conf-%j.out
"""Compare two additional confidence thresholds with the recorded D40 baseline."""
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path.cwd().resolve()


def measure(yolo, weights, data, work, conf, settings, codes, expected_images, positives):
    model = yolo(str(weights))
    if model.names != dict(enumerate(codes)):
        raise ValueError('Unexpected class mapping.')
    d40 = codes.index('D40')
    seen = targets = predictions = matched = 0

    def count(validator):
        nonlocal seen, targets, predictions, matched
        stats = validator.metrics.stats
        for i in range(seen, len(stats['target_cls'])):
            mask = stats['pred_cls'][i] == d40
            targets += int((stats['target_cls'][i] == d40).sum())
            predictions += int(mask.sum())
            matched += int(stats['tp'][i][mask, 0].sum())  # first IoU column is 0.50
        seen = len(stats['target_cls'])

    model.add_callback('on_val_batch_end', count)
    model.val(data=str(data), split='val', imgsz=640, batch=settings['batch'],
              workers=settings['workers'], device=0, half=False, conf=conf,
              iou=settings['nms_iou'], plots=False, save_json=False, save_txt=False,
              project=str(work), name='val', exist_ok=True)
    if (seen, targets) != (expected_images, positives):
        raise ValueError(f'Validation counts changed: {seen} images and {targets} D40 labels.')
    return dict(tp=matched, fp=predictions-matched, fn=targets-matched)


def display(conf, counts):
    tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
    precision = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/(tp+fn) if tp+fn else 0.0
    print(f'D40 conf={conf:.2f} | TP={tp} FP={fp} FN={fn} | P={precision:.3f} R={recall:.3f}', flush=True)


def main(project):
    job = os.environ.get('SLURM_JOB_ID')
    if not job:
        sys.exit('Submit with sbatch in the Academy terminal.')
    os.environ.update(YOLO_CONFIG_DIR=str(project / '.config/Ultralytics'), YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', OMP_NUM_THREADS='2')
    sys.path.insert(0, str(project / 'scripts'))
    from validate_yolo11n_sizes import check_inputs, read, sha, CODES, OUT
    import torch
    import ultralytics
    from ultralytics import YOLO

    ref, cfg, weights, data = check_inputs(project)
    source = project / OUT / 'size_check.json'
    receipt = read(source)
    identity = receipt['identity']
    settings = identity['settings']
    if (identity['checkpoint_sha256'] != ref['best_sha256'] or identity['split'] != 'val'
            or identity['manifest_sha256'] != ref['manifest_sha256'] or identity['torch'] != str(torch.__version__)
            or identity['ultralytics'] != ultralytics.__version__ or settings['D40_conf'] != 0.25
            or settings['D40_match_iou'] != 0.50 or settings['batch'] != cfg['training']['batch']
            or settings['nms_iou'] != ref['nms_iou']):
        raise ValueError('Step 13 identity or validation settings differ.')
    baseline = next(row for row in receipt['results'] if row['imgsz'] == 640)
    baseline_counts = baseline['D40']
    results = [(0.25, baseline_counts)]
    fingerprint = sha(source)
    root = project / 'runs/validation/yolo11n_d40_thresholds_v1'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for conf in (0.10, 0.05):
            path = root / f'conf_{conf:.2f}.json'
            if path.exists():
                record = read(path)
                if record['size_check_sha256'] != fingerprint or record['confidence'] != conf:
                    raise ValueError(f'Existing receipt has different inputs: {path}')
            else:
                if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                    raise RuntimeError('Expected one allocated GPU.')
                with tempfile.TemporaryDirectory(dir=root) as scratch:
                    counts = measure(YOLO, weights, data, Path(scratch), conf, settings, CODES,
                                     baseline['operating_images'], baseline_counts['tp'] + baseline_counts['fn'])
                    record = dict(size_check_sha256=fingerprint, job_id=job, confidence=conf,
                                  imgsz=640, split='val', match_iou=0.5, counts=counts)
                    tmp = Path(scratch) / 'counts.json'
                    tmp.write_text(json.dumps(record, indent=2) + '\n')
                    tmp.replace(path)
            results.append((conf, record['counts']))
    for conf, counts in results:
        display(conf, counts)
    print('D40 THRESHOLD CHECK COMPLETE', flush=True)


if __name__ == '__main__':
    main(PROJECT)
