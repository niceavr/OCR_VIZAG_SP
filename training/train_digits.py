"""Train the one-digit classifier that names each digit split out of a chalk number.

Real digits come from the labelled photos in training/real (the same files train_chalk.py
uses; a box's third label item, when present, says where its digits split). Synthetic chalk
digits drawn from MNIST are mixed in so the model does not just memorise the few real ones.
The model is saved only when it names the test photos' digits better than both the strip
reader alone and the previously saved classifier, so training never makes reading worse.

Usage:
    python training/train_digits.py               # train, writes models/chalk_single_digit.pth
    python training/train_digits.py --steps 500   # short run
"""

import argparse
import json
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
sys.path.insert(0, str(ROOT / "training"))
from chalk_ocr import (DIGIT_MODEL, DIGIT_SIZE, DigitClassifier, DigitReader,  # noqa: E402
                       crop_digits, digit_cuts, make_digit_net, split_digits, straighten)
from train_chalk import HEIGHT, REAL_DIR, ChalkStrips  # noqa: E402


def load_boxes(split, reader):
    """Labelled number boxes of one split: list of (strip, text, digit images)."""
    boxes = []
    for labels_path in sorted(REAL_DIR.glob("*.labels.json")):
        labels = json.loads(labels_path.read_text())
        if labels.get("_split", "test") != split:
            continue
        stem = labels_path.name[:-len(".labels.json")]
        photo = next(REAL_DIR.glob(stem + ".*[gG]"))
        image = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_GRAYSCALE)
        k = 1000 / max(image.shape)
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        quads = json.loads((REAL_DIR / f"{stem}.boxes.json").read_text())
        for idx, value in labels.items():
            if idx.startswith("_"):
                continue
            text, upside_down = value[:2]
            strip = straighten(image, np.float32(quads[int(idx)]), HEIGHT)
            if upside_down:
                strip = cv2.rotate(strip, cv2.ROTATE_180)
            if len(value) > 3:  # a box per digit, each resized by hand
                pieces = crop_digits(strip, value[3])
            else:
                if len(value) > 2:
                    cuts = value[2]
                else:  # older labels: split where the strip reader sees the digits
                    cuts = digit_cuts(strip.shape[1], len(text), reader.read_positions(strip)[2])
                pieces = split_digits(strip, cuts)
            boxes.append((strip, text, pieces))
    return boxes


def to_digits(boxes):
    """(digit image, digit) pairs from labelled boxes."""
    return [(img, int(ch)) for strip, text, pieces in boxes for img, ch in zip(pieces, text)]


def augment(img, rng):
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(0.85, 1.15))
    m[:, 2] += rng.uniform(-3, 3, 2)
    img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    return np.clip(img, 0, 255).astype(np.uint8)


class Digits(IterableDataset):
    """Endless stream of (digit image, digit): real ones augmented, plus synthetic chalk."""

    def __init__(self, real, real_share):
        self.real, self.real_share = real, real_share
        self.strips = ChalkStrips()

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(int(time.time() * 1000) % (1 << 30) + (info.id if info else 0))
        while True:
            if self.real and rng.random() < self.real_share:
                img, d = self.real[rng.integers(len(self.real))]
                yield augment(img, rng), d
                continue
            # Draw three digits and keep the middle one, so neighbours' edges show like in
            # real splits; sometimes a lone digit
            n = 3 if rng.random() < 0.7 else 1
            strip, text = self.strips.make(rng, n=n)
            pieces = split_digits(strip, digit_cuts(strip.shape[1], len(text)))
            i = len(text) // 2
            if i < len(pieces):
                yield augment(pieces[i], rng), int(text[i])


def collate(batch):
    x = torch.from_numpy(np.stack([img for img, _ in batch])).float().div(127.5).sub(1)[:, None]
    return x, torch.tensor([d for _, d in batch])


def accuracy(classifier, digits):
    if not digits:
        return 0.0
    text, _ = classifier.classify([img for img, _ in digits])
    return sum(int(c) == d for c, (_, d) in zip(text, digits)) / len(digits)


def strip_reader_accuracy(reader, boxes):
    """Share of test digits the strip reader alone gets right (wrong length = all wrong)."""
    right = total = 0
    for strip, text, _ in boxes:
        got = reader.read_strip(strip)[0]
        if len(got) == len(text):
            right += sum(a == b for a, b in zip(got, text))
        total += len(text)
    return right / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--real-share", type=float, default=0.5)
    args = parser.parse_args()

    reader = DigitReader()
    train = to_digits(load_boxes("train", reader))
    test_boxes = load_boxes("test", reader)
    test = to_digits(test_boxes)
    print(f"real digits: {len(train)} for training, {len(test)} for testing", flush=True)

    baseline = strip_reader_accuracy(reader, test_boxes)
    best = baseline
    print(f"strip reader alone: {baseline:.0%} of test digits right", flush=True)
    if DIGIT_MODEL.exists():
        saved = accuracy(DigitClassifier(), test)
        print(f"saved digit model: {saved:.0%} of test digits right", flush=True)
        best = max(best, saved)

    classifier = DigitClassifier(Path("unused"))  # fresh weights
    model = classifier.model
    data = DataLoader(Digits(train, args.real_share), batch_size=args.batch, collate_fn=collate,
                      num_workers=3, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    t0, running, saved_any = time.time(), 0.0, False
    for step, (x, y) in enumerate(data, 1):
        model.train()
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            acc = accuracy(classifier, test)
            print(f"step {step}/{args.steps}  loss {running:.3f}  test digits {acc:.0%}  "
                  f"{(time.time() - t0) / step:.2f}s/step", flush=True)
            if acc > best:
                best = acc
                DIGIT_MODEL.parent.mkdir(exist_ok=True)
                torch.save(model.state_dict(), DIGIT_MODEL)
                saved_any = True
                print(f"  saved {DIGIT_MODEL.name}", flush=True)
        if step >= args.steps:
            break
    if not saved_any:
        print("not better than what is already used: nothing saved", flush=True)


if __name__ == "__main__":
    main()
