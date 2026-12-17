#!/usr/bin/env python3
#SBATCH --job-name=rg-y11s
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=rg-y11s-%j.out
"""Train the larger YOLO11 pavement comparator using the frozen B01 protocol."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen

PROJECT = Path.cwd().resolve()
NAME = 'yolo11s.pt'
PRETRAINED = '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5'
URLS = ('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt',
        'https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s.pt')


def prepare_weights(path, digest):
    if path.exists():
        if digest(path) != PRETRAINED:
            raise ValueError(f'Existing weights differ from the published YOLO11s hash: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        partial = Path(tmp) / NAME
        for url in URLS:
            try:
                with urlopen(url, timeout=90) as response, partial.open('wb') as out:
                    shutil.copyfileobj(response, out)
                if digest(partial) != PRETRAINED:
                    raise ValueError('SHA-256 mismatch')
            except (OSError, ValueError) as err:
                errors.append(f'{url}: {err}')
                continue
            os.link(partial, path)
            return
    raise RuntimeError('Could not obtain verified weights. ' + ' | '.join(errors))


def verify_train(split, digest):
    from ultralytics.data.utils import IMG_FORMATS
    with (split / 'split_manifest.csv').open(newline='') as src:
        rows = [row for row in csv.DictReader(src) if row['split'] == 'train']
    if len(rows) != 1976:
        raise ValueError('Expected the frozen 1,976-image training split.')
    for kind, ext, key in [('images', '.jpg', 'image_sha256'), ('labels', '.txt', 'label_sha256')]:
        folder = split / kind / 'train'
        allowed = IMG_FORMATS if kind == 'images' else {'txt'}
        files = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
                 if p.is_file() and p.suffix.lower()[1:] in allowed}
        if files != {r['image_id'] + ext for r in rows}:
            raise ValueError(f'Changed membership in {folder}')
        for row in rows:
            if digest(folder / (row['image_id'] + ext)) != row[key]:
                raise ValueError(f'Changed training file: {kind}/{row["image_id"]}{ext}')


def fit(root, source, yaml_path, options):
    import torch
    from ultralytics import YOLO
    from train_yolo11n_baseline import csv_epochs
    folder = root / 'fit'
    history = folder / 'results.csv'
    last = folder / 'weights/last.pt'
    best = folder / 'weights/best.pt'
    expected = list(range(1, options['epochs'] + 1))
    done = 0
    if last.exists():
        ckpt = torch.load(last, map_location='cpu', weights_only=False)
        done = int(ckpt['epoch']) + 1
        del ckpt
        if done == 0 and csv_epochs(history) == expected:
            done = len(expected)
        if not 1 <= done <= len(expected) or csv_epochs(history)[:done] != expected[:done]:
            raise ValueError('Candidate checkpoint epoch and metrics history disagree.')
        if len(csv_epochs(history)) > done:
            tmp = history.with_suffix('.tmp')
            tmp.write_bytes(b''.join(history.read_bytes().splitlines(keepends=True)[:done + 1]))
            tmp.replace(history)
    elif folder.exists():
        folder.rename(root / f'before-first-checkpoint-{time.time_ns()}')
    if done < len(expected):
        detector = YOLO(str(last if done else source))
        def check_start(trainer):
            if trainer.save_dir.resolve() != folder or trainer.start_epoch != done or trainer.epochs != len(expected):
                raise RuntimeError('Unexpected output directory or resume state.')
        detector.add_callback('on_train_start', check_start)
        if done:
            detector.train(resume=True, device=0)
        else:
            detector.train(data=str(yaml_path), project=str(root), name='fit', exist_ok=True, device=0, **options)
    if not best.is_file() or csv_epochs(history) != expected:
        raise RuntimeError(f'Incomplete candidate run at {folder}')
    return best


def display(report, path):
    for name, item in report['models'].items():
        c = item['D40_at_0.25']
        print(f"{name} | mAP50={item['mAP50']:.4f} mAP50-95={item['mAP50_95']:.4f} "
              f"| D40 AP50={item['per_class']['D40']['AP50']:.4f} "
              f"TP={c['tp']} FP={c['fp']} FN={c['fn']} | median={report['latency'][name]['median_ms']:.2f} ms", flush=True)
    print(f'YOLO11s COMPARISON COMPLETE | {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--project', type=Path, default=PROJECT)
    args = parser.parse_args()
    if not args.prepare and not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use --prepare on the login node, then submit this file with sbatch.')
    project = args.project.resolve()
    sys.path.insert(0, str(project / 'scripts'))  # Slurm executes its spooled copy.
    os.environ.update(YOLO_CONFIG_DIR=str(project / '.config/Ultralytics'), YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false', MPLBACKEND='Agg', OMP_NUM_THREADS='2')
    import torch
    import ultralytics
    from ultralytics import YOLO
    import yaml
    from validate_yolo11n_sizes import BASE, SPLIT, OUT, CODES, check_inputs, sha, read
    from compare_yolo26n import benchmark, write
    from check_d40_thresholds import measure

    root = project / 'runs/comparison/yolo11s_czech_v1'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit('Another YOLO11s comparison or preparation is active.')
        ref, cfg, nano_weights, data = check_inputs(project)
        options = cfg['training']
        if (ref['ultralytics'] != ultralytics.__version__ or ref['torch'] != str(torch.__version__)
                or options['epochs'] != 50 or options['imgsz'] != 640 or options['batch'] != 8
                or yaml.safe_load(data.read_text())['train'] != 'images/train'):
            raise ValueError('Expected the B01 environment and configuration.')
        split = project / SPLIT
        verify_train(split, sha)
        source = project / 'weights' / NAME
        if args.prepare:
            prepare_weights(source, sha)
        if not source.is_file() or sha(source) != PRETRAINED:
            raise ValueError('Run --prepare to obtain the official YOLO11s weights.')
        sizes_file = project / OUT / 'size_check.json'
        sizes = read(sizes_file)
        ident = sizes['identity']
        settings = ident['settings']
        if (ident['split'] != 'val' or ident['checkpoint_sha256'] != ref['best_sha256']
                or ident['manifest_sha256'] != ref['manifest_sha256'] or settings['D40_conf'] != 0.25
                or settings['D40_match_iou'] != 0.5 or settings['nms_iou'] != ref['nms_iou']
                or settings['batch'] != options['batch']):
            raise ValueError('Size-check receipt does not match the frozen baseline.')
        previous = next(x for x in sizes['results'] if x['imgsz'] == 640)
        baseline = {k: ref[k] for k in ('mAP50', 'mAP50_95', 'per_class')}
        baseline['D40_at_0.25'] = {k: previous['D40'][k] for k in ('tp', 'fp', 'fn')}
        comparison_file = project / 'runs/comparison/yolo26n_czech_v1/comparison.json'
        paths = [split/'images/val'/(stem+'.jpg') for stem in read(comparison_file)['latency_images']]
        if len(paths) != 32 or len(set(paths)) != 32 or any(p.parent != split/'images/val' or not p.is_file() for p in paths):
            raise ValueError('Latency sample differs from the prior comparison.')
        provenance = dict(model='YOLO11s', pretrained_sha256=PRETRAINED, training=options,
                          manifest_sha256=cfg['manifest_sha256'], yaml_sha256=cfg['yaml_sha256'],
                          baseline_best_sha256=ref['best_sha256'], baseline_summary_sha256=sha(project/BASE/'validation_summary.json'),
                          size_check_sha256=sha(sizes_file), latency_images=[p.stem for p in paths],
                          torch=ref['torch'], ultralytics=ref['ultralytics'])
        config = root / 'config.json'
        if config.exists():
            if read(config) != provenance:
                raise ValueError('The existing candidate run uses different inputs.')
        elif args.prepare and not (root/'fit').exists() and not (root/'comparison.json').exists():
            write(config, provenance)
        else:
            raise ValueError('Missing candidate configuration. Use --prepare in a fresh candidate directory.')
        if args.prepare:
            print('YOLO11s READY | train=1976 val=425 | 50 epochs | 640 px', flush=True)
            return
        receipt = root / 'comparison.json'
        if receipt.exists():
            saved = read(receipt)
            if saved['config_sha256'] != sha(config) or saved['best_sha256'] != sha(root/'fit/weights/best.pt'):
                raise ValueError('The existing comparison receipt differs from the checkpoint or config.')
            display(saved, receipt)
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Expected a single Slurm GPU.')
        best = fit(root, source, data, options)
        detector = YOLO(str(best))
        if detector.names != dict(enumerate(CODES)):
            raise ValueError('Unexpected candidate classes.')
        scores = detector.val(data=str(data), split='val', imgsz=640, batch=options['batch'],
                              workers=options['workers'], device=0, half=False, conf=ref['candidate_conf'],
                              iou=ref['nms_iou'], plots=False, project=str(root), name='val_ap', exist_ok=True)
        box = scores.box
        metrics = dict(mAP50=float(box.map50), mAP50_95=float(box.map),
                       per_class={CODES[int(i)]:dict(AP50=float(a), AP50_95=float(b), precision=float(p), recall=float(r))
                                  for i, a, b, p, r in zip(box.ap_class_index, box.ap50, box.ap, box.p, box.r, strict=True)})
        if set(metrics['per_class']) != set(CODES):
            raise ValueError('Missing per-class AP.')
        del detector, scores, box
        nano_counts = baseline['D40_at_0.25']
        metrics['D40_at_0.25'] = measure(YOLO, best, data, root/'val_d40', 0.25, settings, CODES,
                                         previous['operating_images'], nano_counts['tp'] + nano_counts['fn'])
        latency = benchmark({'YOLO11n': nano_weights, 'YOLO11s': best}, paths, options, 0)
        report = dict(config_sha256=sha(config), best_sha256=sha(best), job_id=os.environ['SLURM_JOB_ID'],
                      device=torch.cuda.get_device_name(0), split='val', models={'YOLO11n': baseline, 'YOLO11s': metrics},
                      latency=latency, latency_images=[p.stem for p in paths])
        write(receipt, report)
        display(report, receipt)


if __name__ == '__main__':
    main()
