"""Labelled photo sets in images/ (train3, train4, ...): each folder has labels.csv with
filename,label,split and the photos in train/ and test/. Folders that are exact copies of an
earlier one are skipped, so no photo is counted twice.

Usage:
    python training/image_sets.py --prep         # cut out each number -> training/image_strips
    python training/image_sets.py --test         # app on every test photo, writes a score
    python training/image_sets.py --test --split train
    python training/image_sets.py --folders all --prep    # every folder, not only FOLDERS
    python training/image_sets.py --test --tag after      # also writes image_results_after.csv
    python training/image_sets.py --summary after         # score per folder from that file
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chalk_ocr import BOX_PAD, DigitReader, make_offline_reader, straighten  # noqa: E402

IMAGES = ROOT / "images"
STRIPS = ROOT / "training" / "image_strips"
HEAT_LENGTHS = (6, 7)  # some sets also have 4-10 digit numbers; heat numbers are 6 or 7


# Sets trained on so far (the 1 Dec run); the before/after test scores use the same photos.
# None = every folder in images/
FOLDERS = ["train3", "train4"]


def photos(split=None):
    """(path, label, split) for every labelled photo, duplicate folders skipped."""
    seen = set()
    # labels.csv in the folder itself, or one per split folder (train/labels.csv + train/images/)
    for labels_csv in sorted([*IMAGES.glob("*/labels.csv"), *IMAGES.glob("*/*/labels.csv")]):
        if FOLDERS is not None and folder_of(labels_csv) not in FOLDERS:
            continue
        digest = hashlib.md5(labels_csv.read_bytes()).hexdigest()
        if digest in seen:
            print(f"skipping {labels_csv.parent.name}: same photos as an earlier folder")
            continue
        seen.add(digest)
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                # Two layouts: filename + split columns, or image_path like "train/x.jpg"
                if "image_path" in row:
                    rel = Path(row["image_path"])
                    row_split = rel.parts[0]
                elif "image" in row:
                    rel, row_split = Path("images") / row["image"], labels_csv.parent.name
                else:
                    rel, row_split = Path(row["split"]) / row["filename"], row["split"]
                if split and row_split != split:
                    continue
                path = labels_csv.parent / rel
                if path.exists():
                    yield path, (row.get("label") or row.get("billet_number")
                                   or row["digit_label"]), row_split


def folder_of(path):
    """The images/ folder a photo or labels.csv belongs to, e.g. train10_chalk."""
    return path.relative_to(IMAGES).parts[0]


def load(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


DETECT_SIDE = 450  # finding the box at the app's 1000 px took ~8 s a photo; the photos are only ~300 px


def prep(split="train", shard=0, shards=1):
    """Find the number in each photo with EasyOCR, as the app does, and save the strip. A strip
    the current model reads with the wrong length or 3+ wrong digits has a bad box: dropped."""
    import easyocr
    ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
    reader = DigitReader()
    kept = dropped = 0
    for i, (path, label, split) in enumerate(photos(split), 1):
        if i % shards != shard or len(label) not in HEAT_LENGTHS:
            continue
        if any((STRIPS / split).glob(f"{folder_of(path)}_{path.stem}_*.png")):
            continue  # cut on an earlier run
        gray = cv2.cvtColor(load(path), cv2.COLOR_BGR2GRAY)
        k = 1000 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        gh, gw = gray.shape
        s = DETECT_SIDE / 1000
        horizontal, _ = ocr.detect(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        boxes = [[v / s for v in b] for b in horizontal[0]]
        if not boxes:
            dropped += 1
            continue
        # One number per photo, sometimes found in pieces: join the boxes on the tallest one's line
        x0, x1, y0, y1 = max(boxes, key=lambda b: b[3] - b[2])
        mid = (y0 + y1) / 2
        line = [b for b in boxes if b[2] < mid < b[3]]
        x0, x1 = min(b[0] for b in line), max(b[1] for b in line)
        y0, y1 = min(b[2] for b in line), max(b[3] for b in line)
        pad = BOX_PAD * (y1 - y0)
        x0, x1 = max(x0 - pad, 0), min(x1 + pad, gw - 1)
        strip = straighten(gray, np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        got, _ = reader.read_strip(strip)
        if len(got) != len(label) or sum(a != b for a, b in zip(got, label)) > 2:
            dropped += 1
            continue
        out = STRIPS / split / f"{folder_of(path)}_{path.stem}_{label}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", strip)[1].tofile(str(out))
        kept += 1
        if i % 200 == 0:
            print(f"{i} photos, {kept} kept, {dropped} dropped", flush=True)
    print(f"done: {kept} strips saved in {STRIPS}, {dropped} photos dropped (box not found or cut)")


def load_strips(split, folders=None):
    """(strip, label) pairs saved by --prep for one split, optionally only from some folders."""
    samples = []
    for p in sorted((STRIPS / split).glob("*.png")):
        if folders and not any(p.name.startswith(f + "_billet") for f in folders):
            continue
        strip = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        samples.append((strip, p.stem.rsplit("_", 1)[1]))
    return samples


def test(split, shard=0, shards=1, tag=""):
    app_read = make_offline_reader()
    total = right = 0
    misses = []
    results = []
    for i, (path, label, _) in enumerate(photos(split), 1):
        if i % shards != shard or len(label) not in HEAT_LENGTHS:
            continue
        texts = [m.text for m in app_read(load(path))]
        total += 1
        results.append([folder_of(path), path.name, label, " ".join(texts),
                        int(label in texts)])
        if label in texts:
            right += 1
        else:
            misses.append(f"{path.relative_to(ROOT)}  real {label}  app {' '.join(texts) or '-'}")
        if total % 100 == 0:
            print(f"{total} photos, {right / total:.0%} right so far", flush=True)
    part = f"_{shard}" if shards > 1 else ""
    if tag:
        with open(ROOT / "training" / f"image_results_{tag}{part}.csv", "w", newline="") as f:
            csv.writer(f).writerows(results)
    out = ROOT / "training" / f"image_misses_{split}{part}.txt"
    out.write_text("\n".join(misses) + "\n")
    print(f"{split}: {total} photos, app right on {right} ({right / max(total, 1):.0%})")
    print(f"missed numbers listed in {out}")


def summary(tag):
    """Score per folder from the image_results_<tag>*.csv files written by --test --tag."""
    per = {}
    for p in sorted((ROOT / "training").glob(f"image_results_{tag}*.csv")):
        with open(p, newline="") as f:
            for folder, _, _, _, ok in csv.reader(f):
                n = per.setdefault(folder, [0, 0])
                n[0] += 1
                n[1] += int(ok)
    for folder, (n, ok) in sorted(per.items()):
        print(f"{folder:<8} {n:>4} photos  app right {ok:>4} ({ok / n:.0%})")
    n, ok = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
    print(f"{'total':<8} {n:>4} photos  app right {ok:>4} ({ok / max(n, 1):.0%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prep", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--split", default="test")
    parser.add_argument("--prep-split", default="train", help='split --prep cuts, or "all"')
    parser.add_argument("--shard", default="0/1", help="i/n: this run cuts every n-th photo")
    parser.add_argument("--folders", help='"all", or folder names joined by commas')
    parser.add_argument("--tag", default="")
    parser.add_argument("--summary", metavar="TAG")
    parser.add_argument("--lengths", help='number lengths to use, e.g. "4-10" (default 6-7)')
    args = parser.parse_args()
    if args.lengths:
        lo, hi = map(int, args.lengths.split("-"))
        HEAT_LENGTHS = tuple(range(lo, hi + 1))
    if args.folders:
        FOLDERS = None if args.folders == "all" else args.folders.split(",")
    if args.summary:
        summary(args.summary)
    shard, shards = map(int, args.shard.split("/"))
    if shards > 1:
        import torch
        torch.set_num_threads(2)
    if args.prep:
        prep(None if args.prep_split == "all" else args.prep_split, shard, shards)
    if args.test:
        test(args.split, shard, shards, args.tag)
