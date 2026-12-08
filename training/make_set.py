"""Make a new photo set in images/ from the real billet photos: on each real *train* photo
(training/real, "_split": "train") a new number is written in chalk with handwritten digits on a
flat face with no writing on it, then the photo is cut around it and made into day, night, blur,
close, far, tilted versions. Real *test* photos are never used, so the test score stays fair.

Usage:
    python training/make_set.py train9_chalk 1000
    python training/make_set.py train9_chalk 16 --preview    # a few, plus a sheet to look at
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from chalkify import draw_chalk  # noqa: E402
from train_chalk import ChalkStrips  # noqa: E402

REAL_DIR = ROOT / "training" / "real"
IMAGES = ROOT / "images"
CACHE = ROOT / "training" / "make_set_backgrounds"  # where the writing is on each real photo


def backgrounds():
    """(photo at 1000 px, mask of all its writing, boxes to write in) per real train photo.
    The boxes are the ones drawn by hand round the real numbers, so they are on the billets'
    front faces. The mask covers them and every bit of text EasyOCR finds (other numbers,
    "FE500D" grade marks), so a cut never shows writing other than the new number."""
    import easyocr
    ocr = None
    out = []
    for labels_path in sorted(REAL_DIR.glob("*.labels.json")):
        if json.loads(labels_path.read_text()).get("_split", "test") != "train":
            continue
        stem = labels_path.name[:-len(".labels.json")]
        photo = next(REAL_DIR.glob(stem + ".*[gG]"))
        img = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_COLOR)
        k = 1000 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        quads = json.loads((REAL_DIR / f"{stem}.boxes.json").read_text())
        cached = CACHE / f"{stem}_mask.png"
        if cached.exists():
            mask = cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros(img.shape[:2], np.uint8)
            for q in quads:
                cv2.fillPoly(mask, [np.int32(q)], 255)
            ocr = ocr or easyocr.Reader(["en"], gpu=False, verbose=False)
            horizontal, free = ocr.detect(img, text_threshold=0.5, low_text=0.3)
            for x0, x1, y0, y1 in horizontal[0]:
                cv2.rectangle(mask, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
            for q in free[0]:
                cv2.fillPoly(mask, [np.int32(q)], 255)
            mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
            CACHE.mkdir(exist_ok=True)
            cv2.imwrite(str(cached), mask)
        spots = []
        for q in quads:
            q = np.float32(q)
            top = q[1] - q[0]
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            if (15 < y1 - y0 < 120 and abs(top[1]) < 0.15 * abs(top[0]) and x0 > 2 and y0 > 2
                    and x1 < img.shape[1] - 2 and y1 < img.shape[0] - 2):
                spots.append((q, (x0, x1, y0, y1)))
        if spots:
            out.append((img, mask, spots))
    return out


def heat_number(rng):
    """4 to 10 digits, any length equally likely; 6-7 digit ones often start 32 like the real ones."""
    n = int(rng.integers(4, 11))
    if n in (6, 7) and rng.random() < 0.6:
        return "32" + "".join(str(d) for d in rng.integers(0, 10, n - 2))
    return str(rng.integers(1, 10)) + "".join(str(d) for d in rng.integers(0, 10, n - 1))


def lighting(img, kind, rng):
    f = img.astype(np.float32)
    h, w = f.shape[:2]
    if kind == "day":
        f = 255 * (f / 255) ** rng.uniform(0.6, 1.0) * rng.uniform(1.0, 1.25)
        if rng.random() < 0.4:  # sun from one side
            g = np.linspace(rng.uniform(0.7, 1), rng.uniform(1, 1.4), w)[None, :, None]
            f = f * (g if rng.random() < 0.5 else g[:, ::-1])
    elif kind == "night":
        f = 255 * (f / 255) ** rng.uniform(1.4, 2.4) * rng.uniform(0.35, 0.7)
        f = f * np.float32([rng.uniform(0.5, 0.8), rng.uniform(0.75, 0.95), 1.0])  # sodium lamps
        if rng.random() < 0.5:  # torch or phone flash on the number
            yy, xx = np.mgrid[0:h, 0:w]
            cx, cy = w * rng.uniform(0.35, 0.65), h * rng.uniform(0.35, 0.65)
            r = max(h, w) * rng.uniform(0.3, 0.7)
            f = f * (1 + rng.uniform(0.8, 2.0) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2))[..., None]
        f = f + rng.normal(0, rng.uniform(5, 14), f.shape)
    elif kind == "indoor":
        f = f * rng.uniform(0.7, 0.95) * np.float32([1.05, 1.0, 0.92])
        f = f + rng.normal(0, rng.uniform(2, 6), f.shape)
    elif kind == "shadow":
        pts = np.int32([[rng.integers(0, w), 0], [rng.integers(0, w), h], [w, h], [w, 0]])
        m = np.zeros((h, w), np.float32)
        cv2.fillPoly(m, [pts], 1)
        m = cv2.GaussianBlur(m, (0, 0), max(h, w) * 0.03)
        f = f * (1 - rng.uniform(0.35, 0.6) * m[..., None])
    return np.clip(f, 0, 255).astype(np.uint8)


def blur(img, kind, rng):
    if kind == "soft":
        return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 1.8))
    if kind == "motion":
        n = int(rng.integers(5, 11))
        k = np.zeros((n, n), np.float32)
        k[n // 2, :] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((n / 2, n / 2), rng.uniform(0, 180), 1), (n, n))
        return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    return img


def rub_out(img, quad, rng):
    """The old chalk number in quad rubbed out: filled from around it, with the face's own grain."""
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(quad)], 255)
    m = cv2.dilate(m, np.ones((7, 7), np.uint8))
    clean = cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)
    ring = cv2.dilate(m, np.ones((25, 25), np.uint8)) & ~m
    std = img[ring > 0].astype(np.float32).std(0) if ring.any() else np.float32([8, 8, 8])
    grain = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), 0.8)
    grain = grain / (grain.std() + 1e-6) * np.minimum(std, 25) * 0.8
    soft = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 2)[..., None]
    return np.clip(clean + grain * soft, 0, 255).astype(np.uint8)


def make_one(bg, gen, rng):
    img, mask, spots = bg
    text = heat_number(rng)
    quad, (x0, x1, y0, y1) = spots[rng.integers(len(spots))]
    # The new number goes where a real one was, on the billet's front face, at most as wide
    box_w = (x1 - x0) * rng.uniform(0.85, 1.05)
    h = min(y1 - y0, box_w / (0.6 * len(text)))
    width = min(box_w, h * rng.uniform(0.6, 0.8) * len(text))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - width / 2, cx + width / 2, cy - h / 2, cy + h / 2)
    img = rub_out(img, quad, rng)
    # Other writing must not show: only this box's own spot is allowed in the cut
    own = np.zeros_like(mask)
    cv2.fillPoly(own, [np.int32(quad)], 255)
    mask = mask & ~cv2.dilate(own, np.ones((31, 31), np.uint8))
    colour = np.float32([rng.uniform(205, 255)] * 3)
    written = draw_chalk(gen, img, box, colour, text, rng, strength=rng.uniform(0.85, 1.0))
    ys, xs = np.nonzero(np.abs(written.astype(np.int16) - img).max(2) > 25)
    if len(xs) < 50:
        return None  # the digits did not fit where they were put
    chalk = np.float32([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]])
    img = written

    distance = rng.choice(["close", "medium", "far"], p=[0.35, 0.4, 0.25])
    side = width * {"close": rng.uniform(1.5, 1.9), "medium": rng.uniform(1.9, 3.0),
                    "far": rng.uniform(3.2, 5.5)}[distance]
    angle = rng.normal(0, 6)  # tilt and a little perspective, as a hand-held phone gives
    hw, hh = side / 2, side * rng.uniform(0.6, 0.85) / 2
    H, W = mask.shape
    fit = min(1.0, (min(cx, W - cx) - 4) / (hw * 1.1), (min(cy, H - cy) - 4) / (hh * 1.1))
    hw, hh = hw * fit, hh * fit  # never past the photo's edge
    # No other writing in the picture: shrink the cut until it has none
    while hw > width * 0.75 and mask[int(max(cy - hh, 0)):int(cy + hh),
                                     int(max(cx - hw, 0)):int(cx + hw)].any():
        hw, hh = hw * 0.9, hh * 0.9
    hw = max(hw, width * 0.75)
    hh = max(hh, h * 1.1)
    r = max(hw, hh) * 1.1  # the cut is tilted: check a little wider
    if mask[int(max(cy - r * hh / hw, 0)):int(cy + r * hh / hw), int(max(cx - r, 0)):int(cx + r)].any():
        return None  # other writing would show
    ratio = 2 * hw / width
    distance = "close" if ratio < 1.8 else "medium" if ratio < 3.1 else "far"
    src = np.float32([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
    rot = cv2.getRotationMatrix2D((cx, cy), angle, 1)
    src = np.hstack([src, np.ones((4, 1), np.float32)]) @ rot.T.astype(np.float32)
    src = src + rng.normal(0, 2 * hw * 0.015, src.shape).astype(np.float32)
    if src.min() < 0 or (src[:, 0] > W - 1).any() or (src[:, 1] > H - 1).any():
        return None  # the tilted cut would reach past the photo's edge
    out_w = int(rng.uniform(480, 900))
    out_h = int(out_w * hh / hw)
    dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    m = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    corners = cv2.perspectiveTransform(chalk[None], m)[0]
    margin = 0.02 * out_w
    if (corners.min(0) < margin).any() or (corners[:, 0] > out_w - margin).any() or (corners[:, 1] > out_h - margin).any():
        return None  # part of the number would be cut off
    img = cv2.warpPerspective(img, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    light = rng.choice(["day", "night", "indoor", "shadow"], p=[0.35, 0.3, 0.2, 0.15])
    img = lighting(img, light, rng)
    blurred = rng.choice(["none", "soft", "motion"], p=[0.5, 0.3, 0.2])
    img = blur(img, blurred, rng)
    return img, text, light, blurred, distance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("count", type=int)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(9)
    gen = ChalkStrips(seed=9)
    bgs = backgrounds()
    print(f"{len(bgs)} real train photos used as backgrounds", flush=True)
    dst = IMAGES / args.folder
    rows, sheet = [], []
    for i in range(args.count):
        split = "test" if i % 10 == 9 else "validation" if i % 10 == 8 else "train"
        made = None
        while made is None:
            made = make_one(bgs[rng.integers(len(bgs))], gen, rng)
        img, text, light, blurred, distance = made
        rel = f"{split}/billet_{i + 1:04d}_{text}.jpg"
        (dst / split).mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(50, 95))])[1].tofile(str(dst / rel))
        rows.append([rel, text, light, blurred, distance])
        if args.preview:
            sheet.append(cv2.resize(img, (320, 220)))
        if (i + 1) % 100 == 0:
            print(f"{i + 1} photos", flush=True)
    with open(dst / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "label", "lighting", "blur", "distance"])
        w.writerows(rows)
    (dst / "README.txt").write_text(
        "Made by training/make_set.py: a new 4-10 digit number written in chalk (handwritten "
        "MNIST/EMNIST digits, no fonts) on a flat, unwritten face of a real billet train photo, then cut close/medium/far, tilted, and made "
        "day/night/indoor/shadow and sharp/soft/motion blurred. 8 train : 1 validation : 1 test.\n")
    if sheet:
        rows_img = [np.hstack(sheet[i:i + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[i:i + 4])))
                    for i in range(0, len(sheet), 4)]
        cv2.imwrite(str(ROOT / "training" / "make_set_preview.jpg"), np.vstack(rows_img))
        print("preview: training/make_set_preview.jpg")
    print(f"{args.count} photos in {dst}")


if __name__ == "__main__":
    main()
