"""Read every photo in some image folders with the offline reader and save what it read.

For each photo it writes the photo with the results panel to <out>/<folder>/<photo>.jpg, and
one line per number to <out>/readings.csv, so a person can look through them and mark mistakes.

Usage:
    python training/read_folders.py images/vyzag1_real1 images/billets_snapshot
    python training/read_folders.py --out training/folder_check images/*/
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chalk_ocr import make_offline_reader, render_result  # noqa: E402

PHOTO_TYPES = {".jpg", ".jpeg", ".png"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "training" / "folder_check"))
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    read = make_offline_reader()
    photos = [p for f in args.folders for p in sorted(Path(f).iterdir())
              if p.suffix.lower() in PHOTO_TYPES]
    with open(out / "readings.csv", "w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["folder", "photo", "row", "column", "number read", "confidence",
                       "correct? (fill in)"])
        for i, photo in enumerate(photos, 1):
            print(f"\r{i}/{len(photos)} photos", end="", flush=True)
            image = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            markings = read(image)
            for m in markings:
                rows.writerow([photo.parent.name, photo.name, m.row, m.column, m.text,
                               m.confidence, ""])
            (out / photo.parent.name).mkdir(exist_ok=True)
            ok, data = cv2.imencode(".jpg", render_result(image, markings))
            data.tofile(str(out / photo.parent.name / (photo.stem + ".jpg")))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
