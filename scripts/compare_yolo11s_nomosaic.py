#!/usr/bin/env python3
#SBATCH --job-name=rg-no-mosaic
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=rg-no-mosaic-%j.out
"""RoadGuard Step 18. Inspect saved D40 predictions, then optionally change just mosaic.

--prepare runs on CPU. The only training entry point is the Slurm batch script.
No original dataset, comparison run, external weights or class definitions are written.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PROJECT = Path.cwd().resolve()
EXP = Path('runs/comparison/yolo11s_czech_nomosaic_v1')
SCRIPT = 'compare_yolo11s_nomosaic.py'
THRESHOLDS = (0.25, 0.20)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def keep(path, value):
    """Create a complete JSON receipt once without replacing other work."""
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Input or result differs from the existing record in {path}')
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        draft = Path(staging) / 'record.json'
        draft.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        os.link(draft, path)


def scheduler_info(project, previous_id):
    """Read-only job history. Elapsed time is not an account balance."""
    try:
        data = subprocess.run(['sacct', '-X', '-n', '-P', '-j', f'{previous_id},184',
                               '-o', 'JobIDRaw,State,ElapsedRaw,AllocTRES'],
                              capture_output=True, text=True, timeout=12, check=True).stdout
        found = False
        for line in data.splitlines():
            parts = line.split('|')
            if len(parts) >= 3 and parts[0] in (str(previous_id), '184') and parts[2].isdigit():
                print(f'ACCOUNTING | job={parts[0]} state={parts[1]} elapsed={int(parts[2])/60:.1f} min')
                found = True
        if not found:
            print('ACCOUNTING | no job history returned')
    except (OSError, subprocess.SubprocessError):
        print('ACCOUNTING | sacct unavailable')
    print(f'STORAGE | filesystem free={shutil.disk_usage(project).free/2**30:.1f} GiB | team quota separate')
    print('BUDGET | remaining fast balance unknown from job history')


def when_ready(history, prior_args):
    with history.open(newline='') as stream:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    if [int(r['epoch']) for r in rows] != list(range(1, 51)):
        raise ValueError('Expected 50 completed Step 16 epochs.')
    try:
        elapsed = float(rows[-1]['time'])
    except (ValueError, KeyError):
        elapsed = None
    if elapsed is not None and (not math.isfinite(elapsed) or elapsed <= 0):
        elapsed = None
    value = float(prior_args['mosaic'])
    if not 0.0 <= value <= 1.0:
        raise ValueError('Unexpected Step 16 mosaic setting.')
    # The original Step 16 request was two hours. Use the recorded cumulative time if available.
    minutes = max(20, math.ceil(1.30 * elapsed / 60 + 8)) if elapsed else 120
    return value, elapsed, minutes


def combine(records, pair):
    """Keep original YOLO11s boxes. Cross-model suppression has priority by source."""
    from review_yolo11n_d40 import iou
    merged = []
    for row in records:
        a = [p for p in row['YOLO11s'] if p[0] >= 0.25]
        b = [p for p in row['YOLOX-Tiny'] if p[0] >= 0.10]
        extras = [p for p in b if all(iou(p[1:], q[1:]) <= 0.50 for q in a)]
        merged.append(dict(id=row['id'], truth=row['truth'], union=a+b, filtered=a+extras))
    result = {}
    for mode in ('union', 'filtered'):
        stats, _ = pair.score(merged, mode, 0.0)
        stats['f1'] = 2*stats['tp'] / (2*stats['tp'] + stats['fp'] + stats['fn'])
        result[mode] = stats
    return result


def load_inputs(project, pair):
    import yaml
    from compare_yolo11s import PRETRAINED, verify_train
    from validate_yolo11n_sizes import BASE
    split, _, data, prior, stamp, nms = pair.snapshot(project)
    source = project / 'weights/yolo11s.pt'
    old = project / pair.STEP16
    control = read(old/'config.json')
    opts = control['training']
    baseline = read(project / BASE / 'validation_summary.json')
    if (sha(source) != PRETRAINED or control['pretrained_sha256'] != PRETRAINED or
            baseline['candidate_conf'] != 0.001 or nms != 0.70 or
            yaml.safe_load(data.read_text())['train'] != 'images/train' or
            any(opts[k] != v for k, v in dict(epochs=50, seed=22, imgsz=640, batch=8).items())):
        raise ValueError('Step 16 inputs changed. Keep the original files.')
    old_args = old/'fit/args.yaml'
    settings = yaml.safe_load(old_args.read_text())
    if any(settings.get(k) != v for k,v in opts.items() if k != 'mosaic'):
        raise ValueError('Step 16 saved arguments differ from its training configuration.')
    value, elapsed, minutes = when_ready(old/'fit/results.csv', settings)
    path = project / pair.EXP
    report = read(path/'comparison.json')
    predictions = path/'predictions.json'
    if (not report['step16_match'] or report['inputs'] != stamp or
            sha(predictions) != report['predictions_sha256'] or
            report['settings']['match_iou'] != 0.50):
        raise ValueError('Step 17 input fingerprints or matching protocol changed.')
    payload = read(predictions)
    records = payload['records']
    if payload['inputs'] != stamp or set(r['id'] for r in records) != {p.stem for p in (split/'images/val').glob('*.jpg')}:
        raise ValueError('Step 17 prediction membership changed.')
    reference = prior['models']['YOLO11s']
    checked = pair.validate_pair(records, reference['D40_at_0.25'])
    if any(checked[k] != report[k] for k in checked):
        raise ValueError('The cached predictions no longer reproduce Step 17.')
    points = {}
    for t in THRESHOLDS:
        results = next(item['YOLO11s'] for item in report['rows'] if item['conf'] == t)
        points[f'{t:.2f}'] = {k:results[k] for k in ('tp','fp','fn')}
    if points != {'0.25':{'tp':4,'fp':8,'fn':25},'0.20':{'tp':5,'fp':12,'fn':24}}:
        raise ValueError('Unexpected Step 17 YOLO11s counts.')
    replay = dict(inputs=stamp, predictions_sha256=report['predictions_sha256'],
                  step17_job=report['job_id'], thresholds={'YOLO11s':0.25,'YOLOX-Tiny':0.10},
                  iou=0.50, control=points, **combine(records, pair))
    identity = dict(model='YOLO11s',split='val',inputs=stamp,step17_sha256=sha(path/'comparison.json'),
                    source_sha256=PRETRAINED, args_sha256=sha(old_args), yaml_sha256=sha(data),
                    old_mosaic=value,training=dict(opts, mosaic=0.0),
                    code_sha256=sha(Path(__file__)), ap_conf=0.001, nms_iou=nms,
                    evaluation_conf=list(THRESHOLDS), comparison_job=str(prior['job_id']))
    if value > 0:
        verify_train(split, sha)
    return identity, replay, source, data, reference, elapsed, minutes


def show_results(report):
    base, trial = report['control'], report['candidate']
    for label, result in [('YOLO11s original',base),('YOLO11s mosaic=0',trial)]:
        print(f"{label} | mAP50={result['mAP50']:.4f} mAP50-95={result['mAP50_95']:.4f} "
              f"| D40 AP50={result['per_class']['D40']['AP50']:.4f}")
        for threshold, c in result['counts'].items():
            print(f"  D40 conf={threshold} | TP={c['tp']} FP={c['fp']} FN={c['fn']} "
                  f"| F1={2*c['tp']/(2*c['tp']+c['fp']+c['fn']):.3f}")
    print(f"Delta mAP50-95={trial['mAP50_95']-base['mAP50_95']:+.4f}")
    print(f"NO MOSAIC COMPLETE | val only | {EXP}/comparison.json", flush=True)


def evaluate(root, data, weights, cfg):
    from ultralytics import YOLO
    from validate_yolo11n_sizes import CODES
    from check_d40_thresholds import measure
    opts = cfg['training']
    detector = YOLO(str(weights))
    if detector.names != dict(enumerate(CODES)):
        raise ValueError('Unexpected class order.')
    box = detector.val(data=str(data), split='val', imgsz=640, batch=opts['batch'],
                       workers=opts['workers'], device=0, half=False, conf=cfg['ap_conf'],
                       iou=cfg['nms_iou'], plots=False, project=str(root),
                       name='val_ap', exist_ok=True).box
    metrics = dict(mAP50=float(box.map50),mAP50_95=float(box.map),
                   per_class={CODES[int(i)]:dict(AP50=float(a),AP50_95=float(b))
                              for i,a,b in zip(box.ap_class_index,box.ap50,box.ap,strict=True)})
    if set(metrics['per_class']) != set(CODES):
        raise ValueError('Missing validation class.')
    del detector, box
    settings = dict(batch=opts['batch'],workers=opts['workers'],nms_iou=cfg['nms_iou'])
    metrics['counts'] = {f'{t:.2f}':measure(YOLO, weights, data, root/f'point_{t:.2f}', t,
                                             settings, CODES, 425, 29) for t in THRESHOLDS}
    return metrics


def execute(project, root, prepare, pair):
    cfg, replay, source, data, reference, elapsed, minutes = load_inputs(project, pair)
    keep(root/'d40_replay.json', replay)
    for method in ('union', 'filtered'):
        r = replay[method]
        print(f"CACHED {method} | TP={r['tp']} FP={r['fp']} FN={r['fn']} F1={r['f1']:.3f} "
              f"| false alarm images={r['false_alarm_frames']}/{r['negative_frames']}")
    print(f"STEP 16 | mosaic={cfg['old_mosaic']:g} | 50 epochs | "
          + (f'training time={elapsed/60:.1f} min' if elapsed else 'training time unavailable'))
    if cfg['old_mosaic'] == 0:
        print('SKIP TRAINING | Mosaic was already off. Keep the current control.')
        return
    config = root/'config.json'
    if prepare:
        keep(config, cfg)
    if not config.exists() or read(config) != cfg:
        raise ValueError('Use the matching --prepare before the Slurm job.')
    receipt = root/'comparison.json'
    if receipt.exists():
        saved = read(receipt)
        if saved['config_sha256'] != sha(config) or saved['best_sha256'] != sha(root/'fit/weights/best.pt'):
            raise ValueError('The completed result and files disagree.')
        show_results(saved)
        return
    if prepare:
        scheduler_info(project, cfg['comparison_job'])
        if minutes > 120:
            print('REVIEW TIME | estimate exceeds the previous two-hour allocation. No job submitted.')
            return
        print(f"STEP 18 READY | suggested request={minutes} min | 1 x 2g.20gb | no job submitted")
        print(f"After checking the fast balance, run from the project directory:")
        print(f"sbatch --time={minutes} scripts/{SCRIPT}")
        return
    import torch
    import yaml
    from compare_yolo11s import fit
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one allocated Slurm GPU.')
    wall_start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    # A separate directory and pretrained start ensure the control is never fine-tuned.
    if (root/'fit').exists() and not (root/'fit/weights/last.pt').is_file():
        raise RuntimeError('Partial run without last.pt. Retain its files and inspect before recovery.')
    prior_args = yaml.safe_load((project/pair.STEP16/'fit/args.yaml').read_text())
    weights = fit(root, source, data, cfg['training'])
    current = yaml.safe_load((root/'fit/args.yaml').read_text())
    omit = {'project','name','save_dir','mosaic','model','resume','device'}
    changed = sorted(k for k in (set(prior_args)|set(current))-omit if prior_args.get(k)!=current.get(k))
    if current['mosaic'] != 0 or changed:
        raise RuntimeError(f'Check resolved training parameters before comparison: {changed}')
    metrics = evaluate(root, data, weights, cfg)
    result = dict(split='val', job_id=os.environ['SLURM_JOB_ID'],
                  config_sha256=sha(config), best_sha256=sha(weights),
                  device=torch.cuda.get_device_name(0),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  current_job_seconds=time.monotonic()-wall_start,
                  control=dict(reference, counts=replay['control']), candidate=metrics)
    keep(receipt, result)
    show_results(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--project', type=Path, default=PROJECT)
    args = parser.parse_args()
    if not args.prepare and not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use --prepare on CPU. Submit the actual experiment through Slurm.')
    project = args.project.resolve()
    sys.path.insert(0,str(project/'scripts'))
    os.environ.update(YOLO_CONFIG_DIR=str(project/'.config/Ultralytics'),YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false',MPLBACKEND='Agg',OMP_NUM_THREADS='2')
    import compare_pothole_locator as pair
    root = project/EXP
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Another Step 18 process is active. No changes to it.')
        execute(project, root, args.prepare, pair)


if __name__=='__main__':
    main()
