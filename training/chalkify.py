"""Turn the font-written photo sets in images/ into chalk-handwriting ones.

The font digits are rubbed out (inpainted) and the same number is written again in the same
place with handwritten MNIST/EMNIST digits made to look like chalk (as in train_chalk.py), in
the colour the font digits had, so each photo keeps its lighting. The originals are not
touched: images/train2 -> images/train2_chalk, same labels.csv and train/validation/test.

Usage:
    python training/chalkify.py train2 train5 train6 train7 train8
    python training/chalkify.py train2 --limit 12     # a few, plus a preview sheet to look at
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from train_chalk import ChalkStrips  # noqa: E402

IMAGES = ROOT / "images"


def digit_mask(img):
    """Mask of the font digits: bright, thick strokes; small specks and glints are dropped."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (h // 6 | 1, h // 6 | 1))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    _, bw = cv2.threshold(top, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
    mask = np.zeros_like(bw)
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if hh >= 0.07 * h and area >= 0.0008 * bw.size and hh < 0.5 * h and w < 0.4 * bw.shape[1]:
            mask[labels == i] = 255
    return mask


def write_chalk(gen, img, mask, text, rng):
    ys, xs = np.nonzero(mask)
    colour = np.median(img[mask > 0], axis=0)
    clean = cv2.inpaint(img, cv2.dilate(mask, np.ones((9, 9), np.uint8)), 7, cv2.INPAINT_TELEA)
    return draw_chalk(gen, clean, (xs.min(), xs.max(), ys.min(), ys.max()), colour, text, rng)


def draw_chalk(gen, clean, box, colour, text, rng, strength=1.0):
    """Write text in chalk inside box (x0, x1, y0, y1) of a photo, in the given BGR colour."""
    img = clean
    x0, x1, y0, y1 = box
    dh = int((y1 - y0) * rng.uniform(0.85, 1.0))
    sizes = rng.uniform(0.85, 1.12, len(text))
    glyphs = [gen.digit(int(c), rng, int(dh * f)) for c, f in zip(text, sizes)]
    inner = sum(g.shape[1] - 2 * p for g, p in glyphs)
    if inner > 0.9 * (x1 - x0):  # wide handwriting: shrink so the number fits the font's place
        dh = int(dh * 0.9 * (x1 - x0) / inner)
        glyphs = [gen.digit(int(c), rng, int(dh * f)) for c, f in zip(text, sizes)]
        inner = sum(g.shape[1] - 2 * p for g, p in glyphs)
    gap = max((x1 - x0) - inner, 0) / max(len(text) - 1, 1)
    pad = max(p for _, p in glyphs)
    canvas = np.zeros((img.shape[0] + 4 * pad, img.shape[1] + 4 * pad), np.float32)
    x, slope = x0 + pad, rng.uniform(-0.06, 0.06)
    for g, p in glyphs:
        y = int((y0 + y1) / 2 + 2 * pad - g.shape[0] / 2 + slope * (x - x0) + rng.normal(0, dh * 0.04))
        xi = int(x)
        if 0 <= y and 0 <= xi and y + g.shape[0] <= canvas.shape[0] and xi + g.shape[1] <= canvas.shape[1]:
            region = canvas[y:y + g.shape[0], xi:xi + g.shape[1]]
            np.maximum(region, g, out=region)
        x += g.shape[1] - 2 * p + gap
    canvas = canvas[2 * pad:2 * pad + img.shape[0], pad:pad + img.shape[1]]
    # Chalk strokes are thinner than the bold fonts at this size: thicken to the photo's scale
    w = max(int(dh / 40), 1)
    canvas = cv2.dilate(canvas, np.ones((w, w), np.uint8))
    grain = cv2.GaussianBlur(rng.random(canvas.shape).astype(np.float32), (0, 0), rng.uniform(0.7, 2))
    grain = (grain - grain.min()) / (grain.max() - grain.min() + 1e-6)
    canvas = canvas * np.clip(1 - rng.uniform(0, 0.6) * (1 - grain) ** 2 * 2, 0, 1)
    canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.5, 1.2))[..., None] * strength
    out = clean.astype(np.float32) * (1 - canvas) + colour[None, None, :] * canvas
    return np.clip(out, 0, 255).astype(np.uint8)


def convert(folder, limit, gen, rng):
    src, dst = IMAGES / folder, IMAGES / f"{folder}_chalk"
    with open(src / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    dst.mkdir(exist_ok=True)
    shutil.copy(src / "labels.csv", dst / "labels.csv")
    for name in ("README.txt",):
        if (src / name).exists():
            (dst / name).write_text("Chalk-handwriting version of ../" + folder + " made by "
                                    "training/chalkify.py: font digits rubbed out and rewritten "
                                    "with handwritten MNIST/EMNIST digits drawn as chalk.\n\n"
                                    + (src / name).read_text(errors="ignore"))
    done = failed = 0
    previews = []
    for row in rows:
        rel = Path(row["image_path"])
        img = cv2.imdecode(np.fromfile(str(src / rel), np.uint8), cv2.IMREAD_COLOR)
        mask = digit_mask(img)
        out_path = dst / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ys = np.nonzero(mask)[0]
        if img is None or not mask.any() or ys.max() - ys.min() > 0.5 * img.shape[0]:
            failed += 1
            continue
        out = write_chalk(gen, img, mask, row["label"], rng)
        cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_path))
        done += 1
        if limit:
            previews.append(np.vstack([cv2.resize(img, (320, 200)), cv2.resize(out, (320, 200))]))
    if failed:
        # Keep labels.csv to the photos that were written
        with open(dst / "labels.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(r for r in rows if (dst / r["image_path"]).exists())
    print(f"{folder} -> {dst.name}: {done} written, {failed} skipped (digits not found)", flush=True)
    return previews


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    gen = ChalkStrips(seed=7)
    rng = np.random.default_rng(7)
    sheet = []
    for folder in args.folders:
        sheet += convert(folder, args.limit, gen, rng)
    if sheet:
        rows = [np.hstack(sheet[i:i + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[i:i + 4])))
                for i in range(0, len(sheet), 4)]
        cv2.imwrite(str(ROOT / "training" / "chalkify_preview.jpg"), np.vstack(rows))
        print("preview: training/chalkify_preview.jpg")
