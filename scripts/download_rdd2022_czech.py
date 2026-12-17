"""Retrieve the Czech entries of the published RDD2022 ZIP and inventory them."""

import argparse
from collections import Counter, OrderedDict
import fcntl
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from http.client import HTTPException
import time
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile


URL = "https://api.figshare.com/v2/file/download/38030910"
SOURCE_SIZE = 13_264_172_619  # Size returned by the publisher for version 1.
PROJECT = Path.cwd().resolve()
PUBLISHED_COUNTS = {"train": 2829, "test": 709}
BLOCK = 4 * 1024**2
TRANSFER_LIMIT = 1024**3


def read_range(start, end):
    # Figshare redirects this public file link to storage. Range survives the redirect.
    request = Request(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                if response.status != 206:
                    host = urlsplit(response.geturl()).hostname
                    kind = response.headers.get("Content-Type", "unspecified")
                    delay = response.headers.get("Retry-After", "")
                    detail = f"HTTP {response.status} from {host}; Content-Type={kind}; Retry-After={delay or 'none'}."
                    if (response.status == 202 and attempt < 2 and delay.isdecimal()
                            and int(delay) <= 30 and not response.headers.get("x-amzn-waf-action")):
                        print(f"{detail} Waiting as requested.", flush=True)
                        response.close()
                        time.sleep(int(delay))
                        continue
                    raise ValueError(f"{detail} No archive bytes read from this response.")
                header = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header, re.I)
                if not match or tuple(map(int, match.groups())) != (start, end, SOURCE_SIZE):
                    raise ValueError(f"Unexpected byte range from Figshare: {header!r}")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Incomplete range in Figshare response.")
                return data, int(match[3])
        except (HTTPError, OSError, HTTPException) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)


class PublishedZip(io.RawIOBase):
    """Expose a multi-GB ZIP to zipfile using a few cached HTTP ranges."""

    def __init__(self):
        super().__init__()
        _, self.size = read_range(0, 0)
        self.position = 0
        self.received = 1
        self.cache = OrderedDict()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Unsupported seek mode.")
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before start of ZIP.")
        self.position = position
        return self.position

    def read(self, n=-1):
        stop = self.size if n < 0 else min(self.size, self.position + n)
        pieces = []
        while self.position < stop:
            start = self.position // BLOCK * BLOCK
            if start not in self.cache:
                end = min(start + BLOCK, self.size) - 1
                if self.received + end - start + 1 > TRANSFER_LIMIT:
                    raise ValueError("The Czech files exceed the 1 GiB range-read budget. Stopping.")
                block, total = read_range(start, end)
                if total != self.size:
                    raise ValueError("Figshare archive size changed during download.")
                self.received += len(block)
                self.cache[start] = block
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(start)
            block = self.cache[start]
            length = min(stop - self.position, len(block) - (self.position - start))
            pieces.append(block[self.position - start:self.position - start + length])
            self.position += length
        return b"".join(pieces)


def inventory(path):
    images = {split: Counter() for split in PUBLISHED_COUNTS}
    annotations = {split: Counter() for split in PUBLISHED_COUNTS}
    objects = Counter()
    empty = 0
    invalid_boxes = 0
    with ZipFile(path) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"ZIP integrity check failed at {failed}")
        for entry in archive.infolist():
            member = PurePosixPath(entry.filename.replace("\\", "/"))
            if entry.is_dir() or "__MACOSX" in member.parts or member.name.startswith("."):
                continue
            parts = {part.lower() for part in member.parts}
            split = next((s for s in PUBLISHED_COUNTS if s in parts), None)
            if split is None:
                continue
            suffix = member.suffix.lower()
            if suffix in (".jpg", ".jpeg"):
                images[split][member.stem] += 1
            elif suffix == ".xml":
                annotations[split][member.stem] += 1
                with archive.open(entry) as source:
                    root = ET.parse(source).getroot()
                if root.tag != "annotation":
                    raise ValueError(f"Unexpected XML root in {entry.filename}")
                if split == "train":
                    labels = root.findall("object")
                    empty += int(not labels)
                    for label in labels:
                        objects[(label.findtext("name") or "(missing name)").strip()] += 1
                        try:
                            x1, y1, x2, y2 = (float(label.findtext("bndbox/" + k, "")) for k in
                                              ("xmin", "ymin", "xmax", "ymax"))
                            valid = x1 < x2 and y1 < y2
                        except ValueError:
                            valid = False
                        invalid_boxes += int(not valid)
    if not images["train"] or not images["test"] or not annotations["train"]:
        raise ValueError("Expected Czech train/test JPEGs and train XML files. Inspect the archive layout.")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    counts = {s: c.total() for s, c in images.items()}
    return {
        "dataset": "RDD2022 Czech", "dataset_doi": "10.6084/m9.figshare.21431547.v1",
        "archive_bytes": path.stat().st_size, "archive_sha256": digest, "zip_crc": "passed",
        "published_image_counts": PUBLISHED_COUNTS, "images": counts,
        "published_counts_match": counts == PUBLISHED_COUNTS,
        "xml_files": {s: c.total() for s, c in annotations.items()},
        "train_images_without_xml": sorted(images["train"].keys() - annotations["train"].keys()),
        "train_xml_without_image": sorted(annotations["train"].keys() - images["train"].keys()),
        "duplicate_image_stems": {s: sorted(k for k, n in c.items() if n > 1) for s, c in images.items()},
        "duplicate_xml_stems": {s: sorted(k for k, n in c.items() if n > 1) for s, c in annotations.items()},
        "train_xml_with_no_objects": empty, "raw_train_object_counts": dict(sorted(objects.items())),
        "train_boxes_with_missing_or_unordered_coordinates": invalid_boxes,
    }


def czech_entries(archive):
    selected = []
    for entry in archive.infolist():
        name = PurePosixPath(entry.filename.replace("\\", "/"))
        if entry.is_dir() or any(part.startswith(".") or part == "__MACOSX" for part in name.parts):
            continue
        parts = [p.casefold() for p in name.parts]
        if "czech" in parts and name.suffix.lower() in (".xml", ".jpg", ".jpeg"):
            relative = PurePosixPath(*name.parts[parts.index("czech"):])
            selected.append((entry, str(relative)))
    return sorted(selected, key=lambda pair: pair[0].header_offset)


def download(path):
    with PublishedZip() as remote, ZipFile(remote) as source:
        selected = czech_entries(source)
        if not selected:
            roots = sorted({p.split("/")[0] for p in source.namelist()})[:10]
            raise ValueError(f"No Czech JPEG/XML entries found. Top-level entries: {roots}")
        if len({name for _, name in selected}) != len(selected):
            raise ValueError("Duplicate selected paths in the source ZIP.")
        required = sum(entry.file_size + len(name.encode()) * 2 + 160 for entry, name in selected)
        if shutil.disk_usage(path.parent).free < required:
            raise OSError(f"Need approximately {required:,} bytes of free disk for the Czech ZIP.")
        print(f"Figshare: selected {len(selected):,} Czech JPEG/XML files from the ZIP directory.", flush=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temp:
            partial = Path(temp.name)
        try:
            with ZipFile(partial, "w") as output:
                for i, (entry, name) in enumerate(selected, start=1):
                    # Copy file contents only. Verify input CRC through zipfile and use stable ZIP metadata.
                    with source.open(entry) as src, output.open(name, "w") as dst:
                        shutil.copyfileobj(src, dst, length=256 * 1024)
                    if i % 1000 == 0:
                        print(f"Copied {i:,}/{len(selected):,} files", flush=True)
            report = inventory(partial)
            report.update(source_url=URL, source_file_id=38030910, source_archive_bytes=remote.size,
                          transfer_bytes=remote.received, archive_kind="locally packaged original Czech JPEG/XML files")
            partial.replace(path)
            return report
        finally:
            partial.unlink(missing_ok=True)


def prepare(project):
    raw = project / "data/raw/RDD2022"
    raw.mkdir(parents=True, exist_ok=True)
    (project / ".config/Ultralytics").mkdir(parents=True, exist_ok=True)
    reports = project / "reports"
    reports.mkdir(exist_ok=True)
    path = raw / "RDD2022_Czech.zip"
    manifest = reports / "rdd2022_czech_inventory.json"
    with (raw / ".czech-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            print(f"Checking existing archive: {path}", flush=True)
            report = inventory(path)
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if previous["archive_sha256"] != report["archive_sha256"]:
                    raise ValueError("Existing archive differs from the saved inventory. Inspect both files.")
                report = {**previous, **report}
        else:
            print(f"Downloading to {path}", flush=True)
            report = download(path)
        pending = manifest.with_suffix(".json.tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n")
        pending.replace(manifest)
    print("RDD2022 Czech inventory")
    print("ZIP integrity: PASS")
    print(f"Images: train={report['images']['train']}, test={report['images']['test']}")
    print(f"XML files: train={report['xml_files']['train']}, test={report['xml_files']['test']}")
    print("Matches published image counts:", report["published_counts_match"])
    print("Training images without XML:", len(report["train_images_without_xml"]))
    print("Training XMLs without objects:", report["train_xml_with_no_objects"])
    print("Raw object counts:", report["raw_train_object_counts"])
    print("Archive SHA-256:", report["archive_sha256"])
    print("Report:", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=PROJECT)
    args = parser.parse_args()
    try:
        prepare(args.project)
    except (OSError, URLError, HTTPException, BadZipFile, ValueError, ET.ParseError) as error:
        sys.exit(f"Dataset preparation failed: {error}")
