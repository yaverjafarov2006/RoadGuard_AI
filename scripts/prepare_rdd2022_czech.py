"""Prepare and audit the labeled RDD2022 Czech pool before assigning splits."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

ARCHIVE_SHA256 = "94c65a4e6cfed187b193ba967f0a2b16bd4287dfe313d0962f3711afce75bf1d"
CODES = ("D00", "D10", "D20", "D40")
NAMES = ("Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole")
COLORS = ("#fcd34d", "#60dcff", "#9afb94", "#ff858f")
VERSION = 1


def convert_xml(content, filename, size):
    root = ET.fromstring(content)
    width, height = size
    xml_size = tuple(int(root.findtext(f"size/{key}")) for key in ("width", "height"))
    if root.findtext("filename") != filename or xml_size != size:
        raise ValueError(f"{filename}: XML filename or dimensions disagree with the JPEG")
    labels = []
    for obj in root.findall("object"):
        code = obj.findtext("name")
        if code not in CODES:
            raise ValueError(f"{filename}: unknown class {code!r}")
        left, top, right, bottom = (
            float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")
        )
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"{filename}: invalid source box {(left, top, right, bottom)}")
        # Preserve the supplied edges, including boxes touching pixel coordinate zero.
        labels.append((CODES.index(code), (left + right) / (2 * width),
                       (top + bottom) / (2 * height), (right - left) / width,
                       (bottom - top) / height))
    return labels


def preview_sheet(folder, examples):
    tile = 432
    header = 44
    sheet = Image.new("RGB", (tile * 2, (tile + header) * 2), "#17202b")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 19)
    except OSError:
        font = ImageFont.load_default()
    for idx, code in enumerate(CODES):
        stem = examples[idx][1]
        col, row = idx % 2 * tile, idx // 2 * (tile + header)
        draw.text((col + 12, row + 9), f"{code}   {NAMES[idx]}   |   {stem}", fill="white", font=font)
        with Image.open(folder / "images" / f"{stem}.jpg") as image:
            thumb = image.resize((tile, tile), Image.Resampling.LANCZOS)
        overlay = ImageDraw.Draw(thumb)
        # Decode the saved YOLO label to verify what a downstream reader will see.
        for line in (folder / "labels" / f"{stem}.txt").read_text().splitlines():
            class_id, cx, cy, w, h = map(float, line.split())
            corners = ((cx - w / 2) * tile, (cy - h / 2) * tile,
                       (cx + w / 2) * tile, (cy + h / 2) * tile)
            overlay.rectangle(corners, outline=COLORS[int(class_id)], width=3)
        sheet.paste(thumb, (col, row + header))
    sheet.save(folder / "label_preview.jpg", quality=92)


def build(archive, folder):
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    totals = Counter()
    empty = 0
    examples = {}
    seen_hashes = set()
    with ZipFile(archive) as z, (folder / "images.csv").open("w", newline="") as stream:
        names = z.namelist()
        images = sorted(n for n in names if n.startswith("Czech/train/images/") and n.endswith(".jpg"))
        xmls = [n for n in names if n.startswith("Czech/train/annotations/xmls/") and n.endswith(".xml")]
        expected = {f"Czech/train/annotations/xmls/{Path(n).stem}.xml" for n in images}
        if len(images) != 2829 or len(expected) != len(images) or set(xmls) != expected or len(xmls) != len(expected):
            raise ValueError("Unexpected training image/XML membership in the Czech archive")
        manifest = csv.writer(stream)
        manifest.writerow(["image_id", "sha256_jpeg", "width", "height", "objects", *CODES])
        for name in images:
            stem = Path(name).stem
            content = z.read(name)
            with Image.open(io.BytesIO(content)) as image:
                image.load()
                if image.getexif().get(274, 1) != 1:
                    raise ValueError(f"{name}: rotated JPEG needs explicit coordinate handling")
                size = image.size
            labels = convert_xml(z.read(f"Czech/train/annotations/xmls/{stem}.xml"), Path(name).name, size)
            (folder / "images" / f"{stem}.jpg").write_bytes(content)
            (folder / "labels" / f"{stem}.txt").write_text("".join(
                f"{cls} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for cls, x, y, w, h in labels
            ))
            digest = hashlib.sha256(content).hexdigest()
            seen_hashes.add(digest)
            counts = Counter(CODES[label[0]] for label in labels)
            manifest.writerow([stem, digest, *size, len(labels), *(counts[code] for code in CODES)])
            totals.update(counts)
            empty += int(not labels)
            for cls, _, _, w, h in labels:
                # Prefer a single clearly visible example of each class for the contact sheet.
                score = (len(labels) != 1, abs(math.log(w * h / 0.06)), stem)
                if cls not in examples or score < examples[cls][0]:
                    examples[cls] = (score, stem)

    preview_sheet(folder, examples)
    report = {
        "version": VERSION, "source_archive_sha256": ARCHIVE_SHA256,
        "source_split": "Czech/train", "image_count": len(images),
        "annotated_images": len(images) - empty, "images_with_empty_xml": empty,
        "object_count": sum(totals.values()), "objects_by_code": dict(totals),
        "classes": [{"id": i, "code": code, "name": NAMES[i]} for i, code in enumerate(CODES)],
        "duplicate_jpeg_files_by_sha256": len(images) - len(seen_hashes),
        "coordinate_conversion": "Source edges divided by decoded width and height; no pixel offset.",
        "preview_ids": [examples[i][1] for i in range(len(CODES))],
    }
    (folder / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def prepare(project):
    archive = project / "data/raw/RDD2022/RDD2022_Czech.zip"
    out = project / "data/processed/rdd2022_czech_v1"
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive checksum differs from the verified Czech release.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / ".rdd2022_czech_v1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with TemporaryDirectory(dir=out.parent, prefix=".czech-") as temp:
            stage = Path(temp) / out.name
            report = build(archive, stage)
            if out.exists():
                # Compare reruns without overwriting local edits. The preview may vary by font.
                def files(folder):
                    return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}
                generated = files(stage)
                if files(out) != generated or any((out / p).read_bytes() != (stage / p).read_bytes()
                                                  for p in generated if p.name != "label_preview.jpg"):
                    raise ValueError(f"Existing output differs from this conversion. Inspect {out}")
            else:
                stage.rename(out)
    print(f"READY: {report['image_count']} images, {report['object_count']} boxes, "
          f"{report['images_with_empty_xml']} empty labels")
    print(f"Preview: {out / 'label_preview.jpg'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    try:
        prepare(parser.parse_args().project)
    except (OSError, ValueError) as exc:
        sys.exit(f"Dataset preparation failed: {exc}")
