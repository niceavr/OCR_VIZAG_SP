"""Test the offline reader on every labelled photo in training/real.

Two scores per photo set (train / test split):
  boxes - the strip reader on the boxes you drew in chalk_trainer.py (what the trainer shows)
  app   - the full app reader on the whole photo (what chalk_app.py shows): EasyOCR must find
          the number by itself, then it is read and voted on
A number counts as right only when every digit matches.

Usage:
    python training/test_all.py            # all photos
    python training/test_all.py --limit 20 # quick look
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chalk_ocr import DigitReader, make_offline_reader, straighten  # noqa: E402

REAL_DIR = ROOT / "training" / "real"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    strip_reader = DigitReader()
    app_read = make_offline_reader()
    score = defaultdict(lambda: [0, 0, 0])  # split -> [numbers, boxes right, app right]
    misses = []
    bad_labels = []
    paths = sorted(REAL_DIR.glob("*.labels.json"))
    if args.limit:
        paths = paths[:args.limit]
    for n, labels_path in enumerate(paths, 1):
        labels = json.loads(labels_path.read_text())
        split = labels.get("_split", "test")
        stem = labels_path.name[:-len(".labels.json")]
        photo = next(REAL_DIR.glob(stem + ".*[gG]"))
        image = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_COLOR)
        k = 1000 / max(image.shape[:2])
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=k, fy=k,
                          interpolation=cv2.INTER_CUBIC)
        quads = json.loads((REAL_DIR / f"{stem}.boxes.json").read_text())
        app_texts = [m.text for m in app_read(image)]
        for idx, value in labels.items():
            if idx.startswith("_"):
                continue
            text, upside_down = value[:2]
            if len(text) not in (6, 7):  # heat numbers are 6 or 7 digits: this box is wrong
                bad_labels.append(f"{photo.name}: box {idx} labelled {text}")
                continue
            strip = straighten(gray, np.float32(quads[int(idx)]))
            if upside_down:
                strip = cv2.rotate(strip, cv2.ROTATE_180)
            boxes_ok = strip_reader.read_strip(strip)[0] == text
            app_ok = text in app_texts
            s = score[split]
            s[0] += 1
            s[1] += boxes_ok
            s[2] += app_ok
            if not app_ok:
                misses.append(f"{photo.name}: wanted {text}, app read {app_texts}")
        print(f"{n}/{len(paths)} photos", end="\r", flush=True)

    print()
    for split, (total, boxes_ok, app_ok) in sorted(score.items()):
        print(f"{split:5} {total:4} numbers   boxes you drew: {boxes_ok / total:4.0%}   "
              f"app on whole photo: {app_ok / total:4.0%}")
    out = ROOT / "training" / "test_misses.txt"
    out.write_text("\n".join(misses), encoding="utf-8")
    print(f"numbers the app missed are listed in {out}")
    out = ROOT / "training" / "bad_labels.txt"
    out.write_text("\n".join(bad_labels), encoding="utf-8")
    print(f"{len(bad_labels)} boxes skipped (not 6 or 7 digits), listed in {out}")


if __name__ == "__main__":
    main()
