"""Freeze a grouped train/validation/internal-test split of the Step 8 Czech pool."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

CODES = ("D00", "D10", "D20", "D40")
SPLITS = ("train", "val", "test")
RATIOS = np.array((0.70, 0.15, 0.15))
SEED = 22
SOURCE_SHA = "94c65a4e6cfed187b193ba967f0a2b16bd4287dfe313d0962f3711afce75bf1d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pool(pool):
    audit = json.loads((pool / "audit.json").read_text())
    if audit["source_archive_sha256"] != SOURCE_SHA or audit["source_split"] != "Czech/train":
        raise ValueError("Expected the verified Step 8 Czech training pool.")
    with (pool / "images.csv").open(newline="") as source:
        rows = sorted(csv.DictReader(source), key=lambda row: row["image_id"])
    ids = [r["image_id"] for r in rows]
    if len(ids) != 2829 or len(set(ids)) != len(ids):
        raise ValueError("Step 8 must contain 2,829 distinct image IDs.")
    features, visual_hashes, thumbnails, label_hashes = [], [], [], []
    for row in rows:
        stem = row["image_id"]
        jpg = (pool / "images" / f"{stem}.jpg").read_bytes()
        if sha(jpg) != row["sha256_jpeg"]:
            raise ValueError(f"Changed source image: {stem}")
        label = (pool / "labels" / f"{stem}.txt").read_bytes()
        label_hashes.append(sha(label))
        counts = [int(row[c]) for c in CODES]
        objects = Counter(int(line.split()[0]) for line in label.decode().splitlines())
        if objects != Counter({i: n for i, n in enumerate(counts) if n}):
            raise ValueError(f"Labels disagree with the Step 8 counts: {stem}")
        features.append([1, int(not sum(counts)), *[int(n > 0) for n in counts], *counts])
        with Image.open(io.BytesIO(jpg)) as image:
            w, h = image.size
            # Omit the windshield edge and most of the dashboard shared by this camera.
            scene = image.crop((0, h // 4, w, 7 * h // 8))
            gray = np.asarray(scene.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            bits = np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()
            visual_hashes.append(int.from_bytes(bits, "big"))
            thumb = scene.convert("RGB").resize((24, 16), Image.Resampling.BILINEAR)
            thumbnails.append(np.asarray(thumb, dtype=np.int16))
    return (rows, np.array(features), visual_hashes, np.stack(thumbnails),
            label_hashes, set(audit["preview_ids"]))


def group_images(rows, hashes, thumbs):
    n = len(rows)
    parent = list(range(n))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = sorted((root(i), root(j)))
        parent[b] = a

    seen = {}
    exact_pairs = []
    for j, row in enumerate(rows):
        digest = row["sha256_jpeg"]
        if digest in seen:
            exact_pairs.append((seen[digest], j))
            join(seen[digest], j)
        else:
            seen[digest] = j

    # Error between cell means lower-bounds pixel error. This pruning retains every
    # eligible pair. Each 4x4 average is an exact binary fraction.
    cells = thumbs.reshape(n, 4, 4, 6, 4, 3).mean(axis=(2, 4)).reshape(n, -1)
    near_pairs = []
    for j in range(1, n):
        candidates = np.flatnonzero(np.abs(cells[:j] - cells[j]).mean(axis=1) <= 22)
        if not candidates.size:
            continue
        errors = np.abs(thumbs[candidates] - thumbs[j]).mean(axis=(1, 2, 3))
        for idx, distance in zip(candidates, errors):
            i = int(idx)
            if distance <= 10 or (distance <= 22 and (hashes[i] ^ hashes[j]).bit_count() <= 12):
                near_pairs.append((i, j))
                join(i, j)
    return [root(i) for i in range(n)], exact_pairs, near_pairs


def allocate(groups, features, forced):
    members = defaultdict(list)
    for idx, group in enumerate(groups):
        members[group].append(idx)
    vectors = {g: features[indices].sum(axis=0) for g, indices in members.items()}
    target = RATIOS[:, None] * features.sum(axis=0)
    totals = np.zeros_like(target)
    assigned = {}
    for g in sorted(forced):
        assigned[g] = 0
        totals[0] += vectors[g]

    def cost(split, vector):
        return float(np.square((vector - target[split]) / np.maximum(1, target[split])).sum())

    rng = random.Random(SEED)
    free = [g for g in sorted(members) if g not in forced]
    rng.shuffle(free)
    free.sort(key=lambda g: len(members[g]), reverse=True)
    for g in free:
        vec = vectors[g]
        s = min(range(3), key=lambda s: cost(s, totals[s] + vec) - cost(s, totals[s]))
        totals[s] += vec
        assigned[g] = s
    # Keep whole groups together while improving image, background, and class balance.
    for _ in range(10):
        changed = False
        rng.shuffle(free)
        for g in free:
            src = assigned[g]
            vec = vectors[g]
            removal = cost(src, totals[src] - vec) - cost(src, totals[src])
            dst = min((s for s in range(3) if s != src),
                      key=lambda s: cost(s, totals[s] + vec) - cost(s, totals[s]))
            if removal + cost(dst, totals[dst] + vec) - cost(dst, totals[dst]) < -1e-12:
                totals[src] -= vec
                totals[dst] += vec
                assigned[g] = dst
                changed = True
        if not changed:
            break
    return [assigned[g] for g in groups]


def freeze(project):
    base = project.resolve() / "data/processed"
    pool = base / "rdd2022_czech_v1"
    out = base / "rdd2022_czech_split_v1"
    print("Reading Step 8 images and labels...", flush=True)
    rows, features, hashes, colors, label_sha, preview = read_pool(pool)
    groups, exact, near = group_images(rows, hashes, colors)
    forced = {g for r, g in zip(rows, groups) if r["image_id"] in preview}
    chosen = allocate(groups, features, forced)
    if any(chosen[i] != chosen[j] for i, j in exact + near):
        raise ValueError("Matched images crossed a split.")
    lookup = {r["image_id"]: s for r, s in zip(rows, chosen)}
    if any(lookup[stem] != 0 for stem in preview):
        raise ValueError("Preview images must remain in training.")

    summary = {}
    for s, name in enumerate(SPLITS):
        totals = features[np.array(chosen) == s].sum(axis=0)
        if min(totals[-4:]) <= 0 or not totals[1]:
            raise ValueError(f"Missing class or empty-label examples in {name}")
        summary[name] = {"images": int(totals[0]), "empty_labels": int(totals[1]),
                         "boxes_by_code": dict(zip(CODES, map(int, totals[-4:])))}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("image_id", "split", "group_id", "image_sha256", "label_sha256"))
    for r, s, g, digest in zip(rows, chosen, groups, label_sha):
        writer.writerow((r["image_id"], SPLITS[s], rows[g]["image_id"], r["sha256_jpeg"], digest))
    manifest = buf.getvalue().encode()
    report = {"source_archive_sha256": SOURCE_SHA, "seed": SEED, "target_ratios": RATIOS.tolist(),
              "source_split": "Czech/train", "internal_test_is_labeled": True,
              "policy": "Union of equal SHA-256 and near scene crops; 24x16 RGB MAE <=10, or <=22 and 64-bit dHash distance <=12.",
              "limitation": "Visual grouping is a proxy. Route independence is unverified.",
              "preview_ids_in_train": sorted(preview), "groups": len(set(groups)),
              "exact_file_links": len(exact), "near_pairs": len(near), "matched_pairs_across_splits": 0,
              "splits": summary, "manifest_sha256": sha(manifest)}
    config = (f"path: {json.dumps(str(out))}\ntrain: images/train\nval: images/val\ntest: images/test\n"
              + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CODES)))
    metadata = {"split_manifest.csv": manifest, "data.yaml": config.encode(),
                "split_audit.json": (json.dumps(report, indent=2) + "\n").encode()}
    with (base / ".rdd2022_czech_split_v1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        exists = out.exists()
        with TemporaryDirectory(dir=base, prefix=".split-") as tmp:
            # Hard links preserve disk space. The Step 8 image and label pool is read-only input.
            stage = Path(tmp) / out.name
            dest = out if exists else stage
            for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
                for s, split in enumerate(SPLITS):
                    directory = dest / kind / split
                    names = [r["image_id"] + ext for r, pick in zip(rows, chosen) if pick == s]
                    if exists:
                        if {p.name for p in directory.iterdir()} != set(names):
                            raise ValueError(f"Existing split differs at {directory}")
                    else:
                        directory.mkdir(parents=True)
                    for filename in names:
                        src, dst = pool / kind / filename, directory / filename
                        if exists:
                            if not dst.samefile(src) and dst.read_bytes() != src.read_bytes():
                                raise ValueError(f"Existing split file differs: {dst}")
                        else:
                            os.link(src, dst)
            for filename, content in metadata.items():
                path = dest / filename
                if exists:
                    if path.read_bytes() != content:
                        raise ValueError(f"Existing split metadata differs: {path}")
                else:
                    path.write_bytes(content)
            if not exists:
                stage.rename(out)
    for key, data in summary.items():
        print(f"{key}: {data['images']} images | " + str(data['boxes_by_code']))
    print(f"Matched pairs across splits: 0 (checked {len(near)} visual pairs)")
    print(f"SPLIT READY | {out / 'data.yaml'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    freeze(parser.parse_args().project)
