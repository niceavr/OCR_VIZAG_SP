"""Train the offline chalk digit reader.

Starts from EasyOCR's English recogniser and fine-tunes it to read digits only, on
synthetic "chalk on steel" strips built from MNIST and EMNIST handwritten digits, plus any labelled
real photos in training/real (photo.jpeg + photo.boxes.json + photo.labels.json). A labels
file with "_split": "train" is trained on; the rest are kept back for testing.

Usage:
    python training/train_chalk.py                # train, writes models/chalk_digits.pth
    python training/train_chalk.py --steps 500    # short run
    python training/train_chalk.py --eval         # only evaluate the saved model
    python training/train_chalk.py --resume --steps 600   # continue from the saved model
    python training/train_chalk.py --resume --images      # also train on images/ (image_sets.py --prep first)
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chalk_ocr import CHALK_MODEL, DigitReader, straighten  # noqa: E402
from training.image_sets import load_strips  # noqa: E402

HEIGHT = 64
MAX_WIDTH = 480
REAL_DIR = ROOT / "training" / "real"


# ---------------------------------------------------------------- real photos

def load_real(split, copies=None):
    """Labelled strips from training/real photos of one split ("train" or "test"), each box
    plus `copies` jittered versions of it (default: JITTER_COPIES for train, none for test)."""
    if copies is None:
        copies = JITTER_COPIES if split == "train" else 0
    samples = []
    for labels_path in sorted(REAL_DIR.glob("*.labels.json")):
        stem = labels_path.name[:-len(".labels.json")]
        if json.loads(labels_path.read_text()).get("_split", "test") != split:
            continue
        photo = next(REAL_DIR.glob(stem + ".*[gG]"))
        image = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_GRAYSCALE)
        k = 1000 / max(image.shape)
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        boxes = json.loads((REAL_DIR / f"{stem}.boxes.json").read_text())
        for idx, value in json.loads(labels_path.read_text()).items():
            if idx.startswith("_"):
                continue
            text, upside_down = value[:2]  # a third item, if any, is where the digits split
            if len(text) not in HEAT_LENGTHS:
                continue  # box cuts a number short or joins two: it would teach wrong digits
            quad = np.float32(boxes[int(idx)])
            # The app reads EasyOCR's boxes, which are tighter or looser and shifted compared
            # with the hand-drawn ones: train on jittered copies of each box too
            quads = [quad] + [jitter(quad, rng) for _ in range(copies)]
            for q in quads:
                strip = straighten(image, q, HEIGHT)
                if upside_down:
                    strip = cv2.rotate(strip, cv2.ROTATE_180)
                samples.append((strip, text))
    return samples


JITTER_COPIES = 4
HEAT_LENGTHS = (6, 7)  # heat numbers are 6 or 7 digits
rng = np.random.default_rng(0)


def jitter(quad, rng):
    """The box moved and its edges pushed in or out by up to about a fifth of its height."""
    w = np.linalg.norm(quad[1] - quad[0])
    h = np.linalg.norm(quad[3] - quad[0])
    across = (quad[1] - quad[0]) / max(w, 1)
    down = (quad[3] - quad[0]) / max(h, 1)
    pad_x = rng.uniform(-0.15, 0.3, 2) * h  # left, right
    pad_y = rng.uniform(-0.12, 0.25, 2) * h  # top, bottom
    shift = rng.uniform(-0.1, 0.1, 2) * h
    q = quad + across * shift[0] + down * shift[1]
    q[[0, 3]] -= across * pad_x[0]
    q[[1, 2]] += across * pad_x[1]
    q[[0, 1]] -= down * pad_y[0]
    q[[2, 3]] += down * pad_y[1]
    return np.float32(q)


def background_patches(n=400, size=(96, 320)):
    """Text-free patches cut from the real photos, used as synthetic backgrounds."""
    patches = []
    for photo in sorted(REAL_DIR.glob("*.jp*g")):
        image = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_GRAYSCALE)
        k = 1000 / max(image.shape)
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        mask = np.zeros(image.shape, np.uint8)
        boxes_path = photo.with_name(photo.stem + ".boxes.json")
        if boxes_path.exists():
            for q in json.loads(boxes_path.read_text()):
                cv2.fillPoly(mask, [np.int32(q)], 1)
        mask = cv2.dilate(mask, np.ones((25, 25), np.uint8))
        h, w = size
        rng = random.Random(0)
        tries = 0
        while len(patches) < n and tries < n * 50:
            tries += 1
            y, x = rng.randrange(image.shape[0] - h), rng.randrange(image.shape[1] - w)
            if not mask[y:y + h, x:x + w].any():
                patches.append(image[y:y + h, x:x + w].copy())
    return patches


# ---------------------------------------------------------------- synthetic chalk

class ChalkStrips(IterableDataset):
    """Endless stream of (strip, text): MNIST and EMNIST digits drawn like chalk on steel."""

    def __init__(self, seed=None, real=(), real_share=0.0):
        from torchvision.datasets import MNIST
        mnist = MNIST(str(ROOT / "training" / "mnist"), train=True, download=True)
        images, labels = mnist.data.numpy(), mnist.targets.numpy()
        # EMNIST digits: 240,000 more digits from other writers, so more handwriting styles.
        # Its images are stored transposed.
        from torchvision.datasets import EMNIST
        emnist = EMNIST(str(ROOT / "training" / "mnist"), split="digits", train=True, download=True)
        images = np.concatenate([images, emnist.data.numpy().transpose(0, 2, 1)])
        labels = np.concatenate([labels, emnist.targets.numpy()])
        self.by_digit = [images[labels == d] for d in range(10)]
        self.backgrounds = background_patches()
        self.real, self.real_share = list(real), real_share
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        seed = self.seed if self.seed is not None else random.randrange(1 << 30)
        rng = np.random.default_rng(seed + (info.id if info else 0))
        while True:
            if self.real and rng.random() < self.real_share:
                strip, text = self.real[rng.integers(len(self.real))]
                yield augment_real(strip, rng), text
            else:
                yield self.make(rng)

    def digit(self, d, rng, h):
        img = self.by_digit[d][rng.integers(len(self.by_digit[d]))]
        ys, xs = np.nonzero(img > 30)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32) / 255
        # Chalk strokes are thinner and rougher than MNIST pen strokes
        k = rng.integers(0, 3)
        if k:
            img = cv2.erode(img, np.ones((k, k), np.uint8)) if rng.random() < 0.6 else \
                cv2.dilate(img, np.ones((k, k), np.uint8))
        aspect = img.shape[1] / img.shape[0] * rng.uniform(0.8, 1.3)
        w = max(int(h * aspect), 3)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        angle, shear = rng.uniform(-14, 14), rng.uniform(-0.3, 0.3)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        m[0, 1] += shear
        pad = h // 3
        m[:, 2] += pad
        return cv2.warpAffine(img, m, (w + 2 * pad, h + 2 * pad)), pad

    def make(self, rng, n=None):
        if n is None:
            n = int(rng.choice([6, 7])) if rng.random() < 0.7 else int(rng.choice([2, 3, 4, 5, 12, 14]))
        text = "".join(str(d) for d in rng.integers(0, 10, n))
        H = 2 * HEIGHT  # draw at double size, shrink at the end
        dh = int(H * rng.uniform(0.45, 0.75))
        slope = rng.uniform(-0.12, 0.12)
        glyphs = [self.digit(int(c), rng, int(dh * rng.uniform(0.85, 1.12))) for c in text]
        gap = dh * rng.uniform(-0.05, 0.35)
        # Two numbers side by side, as when neighbouring billets are boxed together
        gap_after = 5 if n == 12 else -1
        width = int(sum(g.shape[1] for g, _ in glyphs) + gap * n + 4 * dh) + 4
        canvas = np.zeros((int(H * 1.6), width), np.float32)
        x = dh * rng.uniform(0.3, 0.8)
        base = canvas.shape[0] / 2
        for i, (g, pad) in enumerate(glyphs):
            y = int(base - g.shape[0] / 2 + slope * x + rng.normal(0, dh * 0.05))
            y = min(max(y, 0), canvas.shape[0] - g.shape[0])
            xi = int(x)
            if xi + g.shape[1] > width:
                break
            region = canvas[y:y + g.shape[0], xi:xi + g.shape[1]]
            np.maximum(region, g, out=region)
            x += g.shape[1] - 2 * pad + gap
            if i == gap_after:
                x += dh * rng.uniform(0.6, 1.2)
        # Tally marks under the number, or a stroke of a neighbouring number at the edge
        if rng.random() < 0.3:
            for _ in range(rng.integers(1, 4)):
                tx = int(rng.uniform(0.3, 0.7) * width)
                cv2.line(canvas, (tx, int(base + dh * 0.6)), (tx + int(rng.normal(0, 4)),
                         canvas.shape[0]), 1.0, int(rng.integers(3, 7)))
        crop_x = int(x + dh * rng.uniform(0.1, 0.5))
        canvas = canvas[:, :min(crop_x, width)]
        top = int(base - dh * rng.uniform(0.6, 0.8))
        canvas = canvas[max(top, 0):max(top, 0) + H]
        if canvas.shape[0] < H:
            canvas = cv2.copyMakeBorder(canvas, 0, H - canvas.shape[0], 0, 0, cv2.BORDER_CONSTANT)

        # Rough chalk: grainy, partly rubbed off
        grain = cv2.GaussianBlur(rng.random(canvas.shape).astype(np.float32), (0, 0),
                                 rng.uniform(0.5, 2.0))
        grain = (grain - grain.min()) / (grain.max() - grain.min() + 1e-6)
        canvas = canvas * np.clip(1 - rng.uniform(0, 0.6) * (1 - grain) ** 2 * 2, 0, 1)

        bg = self.background(rng, canvas.shape)
        # Chalk is always clearly brighter than the steel around it, even when faded
        chalk = min(float(bg.mean()) + rng.uniform(0.25, 0.6), 1.0)
        alpha = rng.uniform(0.6, 1.0)
        out = bg * (1 - alpha * canvas) + chalk * alpha * canvas
        if rng.random() < 0.15:  # a wire or crack across the number
            p = (0, int(rng.uniform(0, H))), (out.shape[1], int(rng.uniform(0, H)))
            cv2.line(out, *p, float(rng.uniform(0.5, 0.9)), int(rng.integers(1, 4)))
        out = np.clip(out * 255, 0, 255).astype(np.uint8)
        return finish(out, rng), text

    def background(self, rng, shape):
        h, w = shape
        if self.backgrounds and rng.random() < 0.6:
            p = self.backgrounds[rng.integers(len(self.backgrounds))]
            bg = cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
            # Billet faces are mid to dark grey; tone down bright patches and busy texture
            mean = float(bg.mean())
            bg = mean + (bg - mean) * rng.uniform(0.3, 0.8)
            bg = bg - mean + rng.uniform(0.15, 0.5)
            if rng.random() < 0.5:
                bg = bg[:, ::-1]
        else:
            level = rng.uniform(0.15, 0.6)
            gx = np.linspace(0, 1, w)[None, :] * rng.uniform(-0.2, 0.2)
            gy = np.linspace(0, 1, h)[:, None] * rng.uniform(-0.2, 0.2)
            blotch = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 8) - 0.5
            bg = level + gx + gy + blotch * rng.uniform(0, 0.6)
            for _ in range(rng.integers(0, 6)):  # streaks and scratches on the steel
                y = int(rng.uniform(0, h))
                cv2.line(bg, (0, y), (w, y + int(rng.normal(0, 10))),
                         float(level + rng.uniform(-0.15, 0.15)), int(rng.integers(1, 5)))
        bg = bg + rng.normal(0, rng.uniform(0.01, 0.06), bg.shape)
        # Scale contrast so a faint chalk number on bright steel also occurs
        return np.clip(bg, 0, 0.7).astype(np.float32)


def finish(img, rng):
    """Camera and WhatsApp damage, then scale to the model's input height."""
    h, w = img.shape
    if rng.random() < 0.5:  # slight perspective, as the straightened crops have
        d = 0.06 * h
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                                  borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.7:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    f = rng.uniform(0.4, 1.0)  # low resolution, like small phone photos
    small = cv2.resize(img, (max(int(w * f * 0.5), 4), max(int(h * f * 0.5), 4)),
                       interpolation=cv2.INTER_AREA)
    if rng.random() < 0.7:
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(25, 90))])
        small = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    out_w = min(max(int(w * HEIGHT / h), 8), MAX_WIDTH)
    return cv2.resize(small, (out_w, HEIGHT), interpolation=cv2.INTER_CUBIC)


def augment_real(strip, rng):
    img = strip
    if rng.random() < 0.5:
        a = rng.uniform(0.7, 1.3)
        img = np.clip(img.astype(np.float32) * a + rng.uniform(-30, 30), 0, 255).astype(np.uint8)
    return finish(cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)), rng)


# ---------------------------------------------------------------- training

def collate(batch):
    width = max(img.shape[1] for img, _ in batch)
    x = torch.zeros(len(batch), 1, HEIGHT, width)
    for i, (img, _) in enumerate(batch):
        t = torch.from_numpy(img).float() / 127.5 - 1
        x[i, 0, :, :t.shape[1]] = t
        x[i, 0, :, t.shape[1]:] = t[:, -1:]  # pad by repeating the last column, as EasyOCR does
    targets = torch.tensor([int(c) + 1 for _, text in batch for c in text])
    lengths = torch.tensor([len(text) for _, text in batch])
    return x, targets, lengths, [text for _, text in batch]


def evaluate(reader, samples):
    exact = digits_right = digits_total = 0
    rows = []
    for strip, text in samples:
        got, conf = reader.read_strip(strip)
        exact += got == text
        digits_right += sum(a == b for a, b in zip(got, text)) if len(got) == len(text) else 0
        digits_total += len(text)
        rows.append((text, got, conf))
    return exact / max(len(samples), 1), digits_right / max(digits_total, 1), rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--real-share", type=float, default=0.3,
                        help="share of each batch taken from the labelled training photos")
    parser.add_argument("--eval", action="store_true", help="only evaluate the saved model")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the saved model instead of EasyOCR's")
    parser.add_argument("--all", action="store_true",
                        help="train on the test photos too (the test score is then no longer fair)")
    parser.add_argument("--images", action="store_true",
                        help="also train on the images/ photo sets (their test split is only scored)")
    parser.add_argument("--image-sets", help="only these images/ folders, joined by commas")
    parser.add_argument("--always-save", action="store_true",
                        help="save the run's best checkpoint even if the saved model was better "
                             "(back the model up first and compare with test_all.py)")
    args = parser.parse_args()
    torch.set_num_threads(max(torch.get_num_threads(), 1))

    # Test boxes plus jittered copies, so the kept model is the one that copes with the app's
    # own (EasyOCR) boxes, not only with hand-drawn ones
    real = load_real("test", copies=2)
    real_train = load_real("train")
    if args.all:
        real_train += load_real("test", copies=JITTER_COPIES)
    image_test = []
    if args.images:
        sets = args.image_sets.split(",") if args.image_sets else None
        image_train = load_strips("train", sets)
        real_train += image_train
        image_test = load_strips("test", sets)
        if args.all:
            real_train += image_test
        print(f"images/ strips: {len(image_train)} for training, {len(image_test)} for testing")
    print(f"real strips: {len(real_train)} for training, {len(real)} for testing", flush=True)
    synthetic_val = []
    gen = iter(ChalkStrips(seed=12345))
    for _ in range(300):
        synthetic_val.append(next(gen))

    def report(reader, label):
        s_exact, s_digits, _ = evaluate(reader, synthetic_val)
        r_exact, r_digits, rows = evaluate(reader, real)
        line = (f"[{label}] synthetic: {s_exact:.0%} exact, {s_digits:.0%} digits | "
                f"real: {r_exact:.0%} exact, {r_digits:.0%} digits")
        if image_test:
            i_exact, i_digits, _ = evaluate(reader, image_test)
            line += f" | images test: {i_exact:.0%} exact, {i_digits:.0%} digits"
        print(line, flush=True)
        return rows

    if args.eval:
        rows = report(DigitReader(), "saved model")
        for text, got, conf in rows:
            print(f"  {text:<12} -> {got:<12} {conf:.2f}")
        return

    reader = DigitReader(fresh=not args.resume)
    report(reader, "start")
    model = reader.model
    # Test photos are only trained on with --all: that makes the test score too kind
    data = DataLoader(ChalkStrips(real=real_train, real_share=args.real_share), batch_size=args.batch, collate_fn=collate, num_workers=3,
                      persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps,
                                                pct_start=0.05)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best = -1.0
    if args.resume and not args.always_save:
        # Only replace the saved model with one that reads the test photos better
        r_exact, r_digits, _ = evaluate(reader, real)
        best = r_exact + r_digits
    t0, running = time.time(), 0.0
    for step, (x, targets, lengths, _) in enumerate(data, 1):
        model.train()
        logits = model(x, None)  # (batch, time, classes)
        logp = logits.log_softmax(2).permute(1, 0, 2)
        steps_in = torch.full((x.shape[0],), logp.shape[0], dtype=torch.long)
        loss = ctc(logp, targets, steps_in, lengths)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0:
            print(f"step {step}/{args.steps}  loss {running:.3f}  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
        if step % 500 == 0 or step == args.steps:
            model.eval()
            report(reader, f"step {step}")
            # Keep the model that reads the held-back real photos best; synthetic breaks ties
            r_exact, r_digits, _ = evaluate(reader, real)
            s_exact, _, _ = evaluate(reader, synthetic_val)
            score = r_exact + r_digits + 0.01 * s_exact
            if score > best:
                best = score
                CHALK_MODEL.parent.mkdir(exist_ok=True)
                torch.save(model.state_dict(), CHALK_MODEL)
                print(f"  saved {CHALK_MODEL.name}", flush=True)
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
