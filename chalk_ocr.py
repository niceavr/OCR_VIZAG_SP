"""Read handwritten chalk markings (e.g. heat numbers on steel billets) from
camera frames or image files and display them as text.

Recognition is done by Claude's vision model, which copes with rough steel
surfaces, uneven lighting and slanted handwriting far better than classic OCR.
With --offline it uses EasyOCR on this machine instead: no API key or network
needed, but expect noticeably more misread or missed digits.

Usage:
    python chalk_ocr.py                         # window with Upload / Camera buttons
    python chalk_ocr.py photo1.jpg photo2.jpg   # read image files
    python chalk_ocr.py --camera                # live camera, SPACE to read
    python chalk_ocr.py --offline photo1.jpg    # local EasyOCR, no API key
"""

import argparse
import base64
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, List, Literal

import anthropic
import cv2
import numpy as np
from pydantic import BaseModel

MODEL = "claude-opus-5-5"
MAX_SIDE = 1568  # longest edge sent to the model; larger images gain nothing
MIN_SIDE = 1092  # small photos (e.g. WhatsApp-compressed) are upscaled to this
KEY_FILE = Path.home() / ".chalk_ocr_key"  # API key saved from the app window
CHALK_MODEL = Path(__file__).resolve().parent / "models" / "chalk_digits.pth"  # offline reader
DIGIT_MODEL = CHALK_MODEL.with_name("chalk_single_digit.pth")  # one-digit classifier
DIGIT_SIZE = (32, 48)  # (width, height) each split-out digit is scaled to
ORIENT_LENGTH_WEIGHT = 1.0
PREFIX_DIGITS = 0
ORIENT_BY_PREFIX = True
UPRIGHT_BIAS = 0.05
EXTRA_CROPS = ()  # (0.85, 1.2) gave +2 of 558 numbers for twice the reading time (8 Dec)
BOX_PAD = 0.15  # widen detected boxes by this share of their height: EasyOCR cuts tall end digits
DETECT_SIDE = 1000  # longest edge EasyOCR looks for numbers at: 700 is 1.6x faster but 86.7% vs 92.1% right (8 Dec)

PROMPT = """This photo shows objects (typically steel billets stacked in rows) \
with numbers or text handwritten on them in chalk.

Read every handwritten chalk number you can see. Look closely at each object \
in turn, including faded, smudged or slanted writing. For each number give:
- text: exactly what is written, character for character. Do not guess digits \
you cannot see; write "?" for each unreadable digit. If the number is cut off \
by the image edge, give only the digits that are visible.
- row: stack row counting from the top, starting at 1 (use 1 if there are no rows).
- column: position within that row counting from the left, starting at 1. \
Count every object in the row, including ones cut off at the edges.
- confidence: "high" if every digit is clear, "medium" if one or two digits \
are uncertain, "low" if the number is mostly unclear.
- cut_off: true if part of the number is outside the image.
- tally: tally or count marks written near the number, such as "I", "II" or \
"III"; empty string if there are none. Do not include these in text.
- note: a few words on anything that affects reading, e.g. "slanted, faded", \
"5 unclear", "cut off at right edge"; empty string if the number is clear.

Ignore printed labels, stamps and anything not written in chalk."""


class Marking(BaseModel):
    text: str
    row: int
    column: int
    confidence: Literal["high", "medium", "low"]
    cut_off: bool = False
    tally: str = ""
    note: str = ""


class Reading(BaseModel):
    markings: List[Marking]


def encode_image(image: np.ndarray) -> str:
    h, w = image.shape[:2]
    if max(h, w) > MAX_SIDE:
        scale = MAX_SIDE / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    elif max(h, w) < MIN_SIDE:
        # Thin chalk strokes in small photos read better when enlarged first
        scale = MIN_SIDE / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("could not encode image")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def read_markings(client: anthropic.Anthropic, image: np.ndarray) -> List[Marking]:
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                             "data": encode_image(image)}},
                {"type": "text", "text": PROMPT},
            ],
        }],
        output_format=Reading,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined to read this image")
    if response.parsed_output is None:
        raise RuntimeError(f"no readable result (stop reason: {response.stop_reason})")
    return sorted(response.parsed_output.markings, key=lambda m: (m.row, m.column))


def save_api_key(key: str) -> None:
    """Remember a Claude API key for later runs and use it in this one."""
    KEY_FILE.write_text(key.strip(), encoding="utf-8")
    os.environ["ANTHROPIC_API_KEY"] = key.strip()


def has_credentials() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY") and KEY_FILE.exists():
        os.environ["ANTHROPIC_API_KEY"] = KEY_FILE.read_text(encoding="utf-8").strip()
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or (Path.home() / ".config" / "anthropic").exists())


def make_claude_reader() -> Callable[[np.ndarray], List[Marking]]:
    client = anthropic.Anthropic()
    return lambda image: read_markings(client, image)


def straighten(gray: np.ndarray, quad: np.ndarray, height: int = 64) -> np.ndarray:
    """Cut one detected text box (4 corners) out of a grayscale image as a horizontal strip."""
    m, width = strip_transform(quad, height)
    return cv2.warpPerspective(gray, m, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def strip_transform(quad: np.ndarray, height: int = 64):
    """The perspective matrix straighten uses (image -> strip pixels) and the strip width."""
    quad = np.float32(quad)
    if quad[1][0] < quad[0][0]:  # make the box run left to right
        quad = quad[[2, 3, 0, 1]]
    ux = (quad[1] - quad[0]) / max(np.linalg.norm(quad[1] - quad[0]), 1e-6)
    uy = (quad[3] - quad[0]) / max(np.linalg.norm(quad[3] - quad[0]), 1e-6)
    w = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    h = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    pad = 0.1 * h
    src = np.float32([quad[0] - (ux + uy) * pad, quad[1] + (ux - uy) * pad,
                      quad[2] + (ux + uy) * pad, quad[3] - (ux - uy) * pad])
    width = max(int(height * (w + 2 * pad) / max(h + 2 * pad, 1)), 8)
    m = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [width, 0], [width, height],
                                                     [0, height]]))
    return m, width


class DigitReader:
    """EasyOCR's recogniser cut down to digits; fine-tuned on chalk by training/train_chalk.py."""

    def __init__(self, fresh: bool = False):
        import torch
        from easyocr.model.vgg_model import Model

        self.torch = torch
        self.model = Model(input_channel=1, output_channel=256, hidden_size=256, num_class=11)
        if fresh or not CHALK_MODEL.exists():
            # Start from EasyOCR's English model, keeping only the blank and digit outputs
            state = torch.load(Path.home() / ".EasyOCR" / "model" / "english_g2.pth",
                               map_location="cpu")
            state = {k.removeprefix("module."): v for k, v in state.items()}
            state["Prediction.weight"] = state["Prediction.weight"][:11]
            state["Prediction.bias"] = state["Prediction.bias"][:11]
        else:
            state = torch.load(CHALK_MODEL, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()

    def read_strip(self, strip: np.ndarray):
        """Read a light-on-dark grayscale strip; returns (digits, confidence 0-1)."""
        text, conf, _ = self.read_positions(strip)
        return text, conf

    def read_positions(self, strip: np.ndarray):
        """Like read_strip, plus the x position (in strip pixels) where each digit was seen."""
        torch = self.torch
        width = min(max(int(strip.shape[1] * 64 / strip.shape[0]), 8), 480)
        img = cv2.resize(strip, (width, 64), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(img).float().div(127.5).sub(1)[None, None]
        with torch.no_grad():
            probs = self.model(x, None).softmax(2)[0]
        best, idx = probs.max(1)
        step = strip.shape[1] / len(idx)  # strip pixels per model output column
        text, conf, xs, prev = "", [], [], 0
        for t, (p, i) in enumerate(zip(best.tolist(), idx.tolist())):
            if i != prev and i != 0:
                text += str(i - 1)
                conf.append(p)
                xs.append((t + 0.5) * step)
            prev = i
        return text, float(np.prod(conf)) ** (1 / len(conf)) if conf else 0.0, xs


def digit_cuts(width: int, n: int, xs=None) -> List[float]:
    """Left/right edges of n digits across a strip: halfway between the digit positions the
    reader saw (xs), or an even split when there are none or their count is not n."""
    if n <= 0:
        return []
    if xs is None or len(xs) != n:
        return [width * i / n for i in range(n + 1)]
    if n == 1:
        return [0.0, float(width)]
    mids = [(a + b) / 2 for a, b in zip(xs, xs[1:])]
    first = max(xs[0] - (mids[0] - xs[0]), 0.0)
    last = min(xs[-1] + (xs[-1] - mids[-1]), float(width))
    return [first] + mids + [last]


def split_digits(strip: np.ndarray, cuts: List[float]) -> List[np.ndarray]:
    """Cut a strip at the given edges into single digits, each scaled to DIGIT_SIZE."""
    out = []
    for a, b in zip(cuts, cuts[1:]):
        pad = 0.15 * (b - a)  # a little overlap: chalk digits lean into their neighbours
        x0, x1 = max(int(a - pad), 0), min(int(np.ceil(b + pad)), strip.shape[1])
        out.append(cv2.resize(strip[:, x0:max(x1, x0 + 1)], DIGIT_SIZE,
                              interpolation=cv2.INTER_AREA))
    return out


class DigitClassifier:
    """Small CNN that names one split-out digit; trained by training/train_digits.py."""

    def __init__(self, path: Path = DIGIT_MODEL):
        import torch
        self.torch = torch
        self.model = make_digit_net()
        if path.exists():
            self.model.load_state_dict(torch.load(path, map_location="cpu"))
        self.model.eval()

    def classify(self, digits: List[np.ndarray]):
        """Returns (text, per-digit confidences)."""
        if not digits:
            return "", []
        torch = self.torch
        x = torch.from_numpy(np.stack(digits)).float().div(127.5).sub(1)[:, None]
        with torch.no_grad():
            probs = self.model(x).softmax(1)
        conf, idx = probs.max(1)
        return "".join(str(i) for i in idx.tolist()), conf.tolist()


def make_digit_net():
    from torch import nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                             nn.MaxPool2d(2))

    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(128 * 6 * 4, 128), nn.ReLU(),
                         nn.Linear(128, 10))


def make_offline_reader() -> Callable[[np.ndarray], List[Marking]]:
    """Return a reader that runs on this machine. EasyOCR finds the numbers; they are read
    by the chalk-trained digit model when models/chalk_digits.pth exists, else by EasyOCR."""
    import easyocr  # imported lazily: pulls in PyTorch and takes a few seconds
    import torch

    print("Loading EasyOCR model...")
    ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
    # Finding numbers ran ~40% faster with all CPU cores and channels_last, same boxes (8 Dec test)
    torch.set_num_threads(os.cpu_count() or 4)
    detector = ocr.detector.to(memory_format=torch.channels_last)
    forward = detector.forward
    detector.forward = lambda x: forward(x.contiguous(memory_format=torch.channels_last))
    digit_reader = DigitReader() if CHALK_MODEL.exists() else None
    # The digit classifier named test digits worse than the strip reader alone (76% vs 92%),
    # so the app reads like chalk_trainer.py does: strip reader only
    classifier = None

    def read_variant(strip: np.ndarray):
        """Read a strip: the strip model finds the digits; the digit classifier, when trained,
        names each one."""
        text, conf, xs = digit_reader.read_positions(strip)
        if classifier is None or not text:
            return text, conf
        named, confs = classifier.classify(split_digits(strip, digit_cuts(strip.shape[1],
                                                                           len(text), xs)))
        return named, float(np.prod(confs)) ** (1 / len(confs))
    clahe = cv2.createCLAHE(2.0, (4, 4))
    base_side = 500  # images are normalised to this size, so the pixel tolerances below hold
    digits = 6       # usual heat number length; re-estimated for each photo by find_trained

    def tophat(gray: np.ndarray, size: int) -> np.ndarray:
        # Keeps thin bright strokes (chalk) and drops the larger-scale steel texture
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        return cv2.normalize(cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel), None, 0, 255,
                             cv2.NORM_MINMAX)

    def variants(gray: np.ndarray):
        # Each variant gets different digits right; voting across them beats any single one
        for scale in (2, 3, 4):
            g = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            th = tophat(g, 15 * scale)
            yield scale, g
            yield scale, th if scale == 3 else 255 - th

    def vote(reads: List[str]):
        """Digit-by-digit vote over reads of the most common length; returns text, agreement."""
        lengths = Counter(len(r) for r in reads)
        length = max(lengths, key=lambda n: (lengths[n], n == digits))
        same = [r for r in reads if len(r) == length]
        text, shares = "", []
        for i in range(length):
            ch, n = Counter(r[i] for r in same).most_common(1)[0]
            shares.append(n / len(reads))
            # A digit the reads disagree on is shown as "?" rather than guessed
            text += ch if n / len(reads) > 0.5 else "?"
        return text, min(shares, default=0.0)

    def read_three(strip: np.ndarray):
        return [read_variant(v) for v in
                (strip, clahe.apply(strip), cv2.GaussianBlur(strip, (3, 3), 0))]

    def find_trained(image: np.ndarray):
        """Detect each number, straighten it and read it with the chalk-trained model."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        k = 1000 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=k, fy=k,
                          interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        gh, gw = gray.shape
        # Finding the numbers is the slow part, so it runs on a smaller copy; the boxes are
        # scaled back up and the digits are still read from the 1000-pixel photo
        d = DETECT_SIDE / 1000
        small = gray if d == 1 else cv2.resize(gray, None, fx=d, fy=d,
                                               interpolation=cv2.INTER_AREA)
        horizontal, free = ocr.detect(small)
        quads = []
        for box in horizontal[0]:
            x0, x1, y0, y1 = (v / d for v in box)
            pad = BOX_PAD * (y1 - y0)
            x0, x1 = max(x0 - pad, 0), min(x1 + pad, gw - 1)
            quads.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        quads += [np.float32(p) / d for p in free[0]]
        nonlocal digits
        reads_per_box = []
        for q in quads:
            strip = straighten(gray, q)
            # Some numbers are chalked upside down: read both ways round and keep the surer one.
            # A heat number has 6 or 7 digits, so a way round that gives that length wins
            # (judging by confidence alone read 325190 upside down as 061528)
            ways = []
            for flip, bias in ((False, UPRIGHT_BIAS), (True, 0.0)):
                reads = read_three(cv2.rotate(strip, cv2.ROTATE_180) if flip else strip)
                heat_like = np.mean([len(t) in (6, 7) for t, _ in reads])
                ways.append((ORIENT_LENGTH_WEIGHT * heat_like + np.mean([c for _, c in reads])
                             + bias, reads, flip))
            ways.sort(key=lambda w: -w[0])
            reads_per_box.append((q, ways[0][1:], ways[1][1:]))

        # Numbers in one photo start with the same two digits ("32", "26"): a box whose chosen
        # way round does not, but whose other way round does, was turned the wrong way
        def head(reads):
            text = vote([t for t, _ in reads])[0]
            return text[:2] if len(text) >= 4 else ""
        heads = Counter(head(r) for _, (r, _), _ in reads_per_box)
        heads.pop("", None)
        common, n = heads.most_common(1)[0] if heads else ("", 0)
        if not (ORIENT_BY_PREFIX and n >= 2 and n / len(reads_per_box) >= 0.5):
            common = None
        chosen = []
        for q, way, other in reads_per_box:
            if common is not None and head(way[0]) != common and head(other[0]) == common:
                way = other
            reads, flip = way
            # Also read the box cut a little taller and shorter: a box that is slightly off
            # clips or crowds the digits, and the extra votes outvote such one-digit misreads
            for k in EXTRA_CROPS:
                c = q.mean(0)
                s = straighten(gray, np.float32(c + (q - c) * [1, k]))
                reads = reads + read_three(cv2.rotate(s, cv2.ROTATE_180) if flip else s)
            chosen.append((q, reads))
        reads_per_box = chosen

        # Heat numbers are 6 or 7 digits depending on the plant: use whichever this photo has
        lengths = Counter(len(t) for _, reads in reads_per_box for t, _ in reads
                          if len(t) in (6, 7))
        digits = max(lengths, key=lambda n: (lengths[n], n == 6)) if lengths else 6

        found = []  # (x, y, height, text, agreement, votes, read_as, cut_off)
        for q, reads in reads_per_box:
            text, agree = vote([t for t, _ in reads])
            if np.mean([c for _, c in reads]) < 0.5:
                agree *= 0.7  # the model itself is unsure
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            at_edge = x0 < 3 or y0 < 3 or x1 > gw - 3 or y1 > gh - 3
            n = round(len(text) / digits)
            if n >= 2 and abs(len(text) - n * digits) <= 1:
                # Neighbouring numbers detected as one box: split the string evenly
                step = len(text) / n
                parts = [text[round(i * step):round((i + 1) * step)] for i in range(n)]
            else:
                parts = [text]
            for j, part in enumerate(parts):
                cut_off = at_edge and len(part) < digits
                if len(part) < (2 if cut_off else 4):  # short stray marks are noise
                    continue
                found.append((x0 + (j + 0.5) * (x1 - x0) / len(parts), (y0 + y1) / 2,
                              float(np.linalg.norm(q[3] - q[0])), part, agree,
                              sum(t == text for t, _ in reads), "", cut_off))
        return found

    def find_easyocr(image: np.ndarray):
        """Read the whole photo with EasyOCR in several variants and vote."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        k = base_side / max(gray.shape)
        gray = cv2.resize(gray, None, fx=k, fy=k,
                          interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)

        detections = []  # (x, y, height, text, conf) in normalised coordinates
        for scale, v in variants(gray):
            for box, text, conf in ocr.readtext(v, allowlist="0123456789",
                                                text_threshold=0.4, low_text=0.25):
                xs = [p[0] / scale for p in box]
                ys = [p[1] / scale for p in box]
                x0, x1, y, h = min(xs), max(xs), sum(ys) / 4, max(ys) - min(ys)
                n = round(len(text) / digits)
                if n >= 2 and abs(len(text) - n * digits) <= 1:
                    # Neighbouring numbers read as one string: split it evenly
                    step = len(text) / n
                    for i in range(n):
                        detections.append((x0 + (i + 0.5) * (x1 - x0) / n, y, h,
                                           text[round(i * step):round((i + 1) * step)], conf))
                elif len(text) >= 4:
                    detections.append(((x0 + x1) / 2, y, h, text, conf))

        # Group reads of the same number from different variants by position
        clusters = []
        for d in sorted(detections, key=lambda d: -d[4]):
            for c in clusters:
                if abs(c[0][0] - d[0]) < 25 and abs(c[0][1] - d[1]) < 15:
                    c.append(d)
                    break
            else:
                clusters.append([d])

        found = []  # (x, y, height, text, agreement, votes)
        for c in clusters:
            full = [d for d in c if len(d[3]) == digits]
            if len(full) < 2:  # a single read is too often noise
                continue
            votes = [Counter() for _ in range(digits)]
            for d in full:
                for i, ch in enumerate(d[3]):
                    votes[i][ch] += d[4]
            shares = [v.most_common(1)[0][1] / sum(v.values()) for v in votes]
            # A digit the variants disagree on is shown as "?" rather than guessed
            text = "".join(v.most_common(1)[0][0] if s >= 0.6 else "?"
                           for v, s in zip(votes, shares))
            found.append((c[0][0], c[0][1], float(np.median([d[2] for d in c])),
                          text, min(shares), len(full), "", False))
        return found

    def read(image: np.ndarray) -> List[Marking]:
        found = find_trained(image) if digit_reader else find_easyocr(image)
        if not found:
            return []

        # Heat numbers in one photo share their leading digits (e.g. "325"). Where most numbers
        # agree on them, a different leading digit is almost always a misread (chalk 3 as 1 or 7).
        # Only the first 3 digits: past that, numbers in one photo really differ (2517350 and
        # 2517750 side by side), and "fixing" them turned real 7s into 3s
        full = [f[3] for f in found if len(f[3]) == digits and not f[7]]
        prefix = ""
        for i in range(min(PREFIX_DIGITS, digits - 2)):
            column = Counter(t[i] for t in full if t[i] != "?")
            ch, n = column.most_common(1)[0] if column else ("", 0)
            if len(full) < 3 or n / len(full) < 0.6:
                break
            prefix += ch
        if prefix:
            for i, f in enumerate(found):
                if len(f[3]) != digits or f[7]:
                    continue
                head = f[3][:len(prefix)]
                # Only fix one wrong digit; more than that is a different number or noise
                if sum(a != b for a, b in zip(head, prefix) if a != "?") <= 1:
                    fixed = prefix + f[3][len(prefix):]
                    if fixed != f[3]:
                        found[i] = f[:3] + (fixed,) + f[4:6] + (f[3], f[7])

        solid = {f[3] for f in found
                 if f[4] >= 0.9 and f[5] >= 3 and "?" not in f[3] and not f[6]}

        # Group into rows: a new row starts when the vertical gap exceeds a typical text height
        found.sort(key=lambda f: f[1])
        row_gap = float(np.median([f[2] for f in found]))
        rows = [[found[0]]]
        for f in found[1:]:
            if f[1] - rows[-1][-1][1] > row_gap:
                rows.append([])
            rows[-1].append(f)

        markings = []
        for r, row in enumerate(rows, 1):
            for c, (_, _, _, text, agree, n, read_as, cut_off) in enumerate(
                    sorted(row, key=lambda f: f[0]), 1):
                # One digit away from another clear number in the same photo: likely a misread
                near = sorted(s for s in solid
                              if s != text and sum(a != b for a, b in zip(s, text)) == 1)
                if "?" in text or agree < 0.75:
                    level = "low"
                elif text in solid and not near and not read_as:
                    level = "high"
                else:
                    level = "medium"
                notes = [f"read as {read_as}" if read_as else "",
                         f"may be {' or '.join(near)}" if near else ""]
                note = ", ".join(x for x in notes if x)
                markings.append(Marking(text=text, row=r, column=c, confidence=level,
                                        cut_off=cut_off, note=note))
        return markings

    def read_close_up(image: np.ndarray) -> List[Marking]:
        """A photo that is one number filling the frame: read all of it as one strip, without
        looking for the number first (finding it in so little picture often fails)."""
        strip = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        flipped = cv2.rotate(strip, cv2.ROTATE_180)
        if digit_reader.read_strip(flipped)[1] > digit_reader.read_strip(strip)[1]:
            strip = flipped
        reads = [read_variant(v) for v in
                 (strip, clahe.apply(strip), cv2.GaussianBlur(strip, (3, 3), 0))]
        text, agree = vote([t for t, _ in reads])
        if len(text) < 4:
            return []
        sure = agree == 1 and min(c for _, c in reads) >= 0.9 and "?" not in text
        level = "high" if sure else "low" if "?" in text or agree < 0.75 else "medium"
        return [Marking(text=text, row=1, column=1, confidence=level)]

    if digit_reader:
        read.close_up = read_close_up
        read.find = find_trained  # numbers with positions (1000-px photo), for bloom counting
    return read


def is_close_up(image: np.ndarray) -> bool:
    """A small, wide picture: one number cut out of a photo rather than a whole billet face."""
    h, w = image.shape[:2]
    return max(h, w) <= 800 and w >= 1.8 * h


def read_photo(reader: Callable[[np.ndarray], List[Marking]], image: np.ndarray,
               heat_list: set) -> List[Marking]:
    """Read a photo and match it to the heat list. A close-up is also read as one whole strip,
    and whichever way gives the surer answer is kept."""
    markings = match_heat_list(reader(image), heat_list)
    close_up = getattr(reader, "close_up", None)
    if close_up is None or not is_close_up(image):
        return markings
    whole = match_heat_list(close_up(image), heat_list)
    rank = {"high": 2, "medium": 1, "low": 0}

    def sureness(ms):
        return max((rank[m.confidence] for m in ms), default=-1)

    return whole if sureness(whole) > sureness(markings) else markings


HEAT_LIST = Path(__file__).resolve().parent / "heat_numbers.txt"


def load_heat_list(path: Path = HEAT_LIST) -> set:
    """Heat numbers expected today: every 6 or 7 digit number in a text or CSV file."""
    import re
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()
    return set(re.findall(r"(?<!\d)\d{6,7}(?!\d)", text))


def digit_distance(read: str, heat: str, part: bool = False) -> int:
    """Digits to change, add or drop to turn read into heat ("?" matches any digit). With
    part, read may be just a piece of heat (number cut off at the photo edge)."""
    prev = [0] * (len(heat) + 1) if part else list(range(len(heat) + 1))
    for i, a in enumerate(read, 1):
        cur = [i]
        for j, b in enumerate(heat, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b and a != "?")))
        prev = cur
    return min(prev) if part else prev[-1]


def match_heat_list(markings: List[Marking], expected: set) -> List[Marking]:
    """Snap each reading to the expected heat number it is closest to. An exact match is sure;
    so is one digit wrong, missing or extra when every other heat number is at least 3 digits
    away. Anything less clear is offered to a person to confirm, because a new heat number
    missing from the list would otherwise be saved as an old one a digit away."""
    if not expected:
        return markings
    out = []
    for m in markings:
        if m.text in expected:
            out.append(m.model_copy(update={"confidence": "high"}))
            continue
        dist = {e: digit_distance(m.text, e, part=m.cut_off) for e in expected}
        best = min(dist.values())
        closest = [e for e, d in dist.items() if d == best]
        runner_up = min((d for d in dist.values() if d > best), default=99)
        if m.cut_off and len(closest) == 1 and best <= 1 and runner_up >= best + 2:
            m = m.model_copy(update={"text": closest[0], "confidence": "medium", "cut_off": False,
                                     "note": f"read part {m.text}, matched to heat list"})
        elif m.cut_off:
            pass  # a piece of a number: leave it for a person
        elif best <= 1 and len(closest) == 1 and runner_up >= best + 2:
            m = m.model_copy(update={"text": closest[0], "confidence": "high",
                                     "note": f"read as {m.text}, matched to heat list"})
        elif best <= 1 and len(closest) == 1:
            m = m.model_copy(update={"text": closest[0], "confidence": "medium",
                                     "note": f"read as {m.text}, fixed from heat list"})
        elif best == 2 and len(closest) == 1:
            m = m.model_copy(update={"text": closest[0], "confidence": "medium",
                                     "note": f"read as {m.text}, may be {closest[0]}"})
        else:
            hint = (f"may be {' or '.join(sorted(closest)[:3])}" if best <= 2
                    else "not in heat list")
            m = m.model_copy(update={"confidence": "low", "note": hint})
        out.append(m)
    return out


def format_markings(markings: List[Marking]) -> str:
    """Per-row tables followed by a summary of pieces per number."""
    if not markings:
        return "(no chalk markings found)"

    lines = []
    for row in sorted({m.row for m in markings}):
        lines.append(f"Row {row}")
        lines.append(f"  {'Col':<4} {'Number':<10} {'Tally':<6} Note")
        for m in sorted((m for m in markings if m.row == row), key=lambda m: m.column):
            notes = [n for n in (m.note, "cut off" if m.cut_off and "cut" not in m.note else "",
                                 "" if m.confidence == "high" else f"{m.confidence} confidence") if n]
            lines.append(f"  {m.column:<4} {m.text:<10} {m.tally:<6} {', '.join(notes)}")
        lines.append("")

    # Only complete, clearly read numbers count as confirmed pieces
    confirmed = Counter(m.text for m in markings
                        if not m.cut_off and m.confidence == "high" and "?" not in m.text)
    unconfirmed = Counter(m.text for m in markings
                          if not m.cut_off and (m.confidence != "high" or "?" in m.text))
    # A cut-off number counts as "likely the same" when its visible digits fit exactly one number
    likely, unmatched = Counter(), []
    for m in markings:
        if not m.cut_off:
            continue
        matches = [n for n in confirmed if n.startswith(m.text) or n.endswith(m.text)]
        if len(matches) == 1:
            likely[matches[0]] += 1
        else:
            unmatched.append(m.text)

    lines.append("Summary")
    for number in sorted(confirmed):
        n = confirmed[number]
        extra = f"  (+{likely[number]} cut off, likely the same)" if likely[number] else ""
        lines.append(f"  {number:<10} {n} piece{'s' if n > 1 else ''}{extra}")
    if unconfirmed:
        lines.append("  Not sure: " + ", ".join(
            f"{t} x{n}" if n > 1 else t for t, n in sorted(unconfirmed.items())))
    if unmatched:
        lines.append("  Cut off, can't tell: " + ", ".join(unmatched))
    return "\n".join(lines)


def span_corners(span: List[float], pad: float = 0.0) -> np.ndarray:
    """Corners of one digit box [x0, x1, y0, y1, angle, flip] (strip pixels; angle in degrees
    turns the box clockwise about its centre; the last two may be left out): top-left,
    top-right, bottom-right, bottom-left. pad widens the box sideways."""
    x0, x1, y0, y1 = span[:4]
    t = np.radians(span[4] if len(span) > 4 else 0.0)
    turn = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    hw, hh = (x1 - x0) / 2 + pad, (y1 - y0) / 2
    local = np.float32([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    return local @ turn.T + np.float32([(x0 + x1) / 2, (y0 + y1) / 2])


def crop_digits(strip: np.ndarray, spans: List[List[float]]) -> List[np.ndarray]:
    """Cut one box per digit (see span_corners) out of a strip, each scaled to DIGIT_SIZE, with
    the same sideways overlap as split_digits. A flipped box's digit is turned upright."""
    out = []
    h, w = strip.shape[:2]
    for span in spans:
        x0, x1, y0, y1 = span[:4]
        pad = 0.15 * (x1 - x0)
        if len(span) > 4 and span[4]:  # turned box: cut it out along its own sides
            tl, tr, _, bl = span_corners(span, pad)
            m = cv2.getAffineTransform(np.float32([tl, tr, bl]), np.float32(
                [[0, 0], [DIGIT_SIZE[0], 0], [0, DIGIT_SIZE[1]]]))
            piece = cv2.warpAffine(strip, m, DIGIT_SIZE, flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        else:
            a, b = max(int(x0 - pad), 0), min(int(np.ceil(x1 + pad)), w)
            top, bottom = max(int(y0), 0), min(int(np.ceil(y1)), h)
            piece = cv2.resize(strip[top:max(bottom, top + 1), a:max(b, a + 1)], DIGIT_SIZE,
                               interpolation=cv2.INTER_AREA)
        if len(span) > 5 and span[5]:
            piece = cv2.rotate(piece, cv2.ROTATE_180)
        out.append(piece)
    return out


CONF_COLORS = {"high": (80, 200, 80), "medium": (0, 190, 255), "low": (60, 60, 230)}


def render_result(image: np.ndarray, markings: List[Marking], panel_width: int = 360) -> np.ndarray:
    """Return the image with a results panel on the right."""
    h, w = image.shape[:2]
    target_h = 720
    view = cv2.resize(image, (int(w * target_h / h), target_h))
    panel = np.full((target_h, panel_width, 3), 30, np.uint8)
    cv2.putText(panel, f"Markings read: {len(markings)}", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    y = 76
    for i, m in enumerate(markings, 1):
        if y > target_h - 16:
            cv2.putText(panel, "... (see console)", (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 200, 200), 1)
            break
        cv2.putText(panel, f"{i:>2}. R{m.row}C{m.column}  {m.text}", (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, CONF_COLORS[m.confidence], 2)
        y += 32
    return np.hstack([view, panel])


def run_files(reader: Callable[[np.ndarray], List[Marking]], paths: List[str], show: bool) -> None:
    for path in paths:
        # imdecode handles non-ASCII paths on Windows, unlike imread
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f"\n{path}: could not open image", file=sys.stderr)
            continue
        print(f"\n{Path(path).name}")
        markings = reader(image)
        print(format_markings(markings))
        if show:
            cv2.imshow("Chalk OCR - press any key", render_result(image, markings))
            cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_camera(reader: Callable[[np.ndarray], List[Marking]], camera: int) -> None:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")
    window = "Chalk OCR - SPACE: read, q: quit"
    print("SPACE to read the current frame, q or Esc to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                sys.exit("Camera stopped delivering frames")
            preview = frame.copy()
            cv2.putText(preview, "SPACE: read   q: quit", (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                cv2.putText(preview, "Reading...", (12, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow(window, preview)
                cv2.waitKey(1)
                try:
                    markings = reader(frame)
                except (anthropic.APIError, RuntimeError) as e:
                    print(f"Read failed: {e}", file=sys.stderr)
                    continue
                print("\n" + format_markings(markings))
                cv2.imshow("Result - press any key", render_result(frame, markings))
                cv2.waitKey(0)
                cv2.destroyWindow("Result - press any key")
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read handwritten chalk markings as text")
    parser.add_argument("images", nargs="*", help="image files to read")
    parser.add_argument("--camera", type=int, nargs="?", const=0, default=None,
                        help="read from a camera instead (optional index, default 0)")
    parser.add_argument("--no-window", action="store_true",
                        help="print results only, don't open an image window")
    parser.add_argument("--offline", action="store_true",
                        help="use local EasyOCR instead of Claude (no API key, lower accuracy)")
    args = parser.parse_args()

    if args.camera is None and not args.images:
        from chalk_app import run_app  # no files given: open the upload window
        run_app(offline=args.offline)
        return

    if args.offline:
        try:
            reader = make_offline_reader()
        except ImportError:
            sys.exit("EasyOCR is not installed: pip install easyocr")
        print("Offline mode: results are less reliable than the Claude reader.")
    else:
        if not has_credentials():
            sys.exit("No Claude API credentials found. Set ANTHROPIC_API_KEY "
                     "(get a key at https://console.anthropic.com), or use --offline.")
        reader = make_claude_reader()

    try:
        if args.camera is not None:
            run_camera(reader, args.camera)
        else:
            run_files(reader, args.images, show=not args.no_window)
    except anthropic.AuthenticationError:
        sys.exit("Authentication failed: set ANTHROPIC_API_KEY to a valid Claude API key.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Claude API; check the network connection.")


if __name__ == "__main__":
    main()
