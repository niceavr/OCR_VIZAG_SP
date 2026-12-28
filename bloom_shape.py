"""Finds blooms in a photo by the shape of their end (no chalk needed).

OWLv2 (google/owlv2-base-patch16-ensemble) proposes boxes in the photo; a box is a bloom end when it
looks like one of the example bloom ends more than like any "not a bloom" example
(models/bloom_face_query.npz, made by `python bloom_shape.py learn`) and is about bloom-end sized.
It is a first guess: the person checks the marks."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
QUERY = ROOT / "models" / "bloom_face_query.npz"
MODEL = "google/owlv2-base-patch16-ensemble"
SIMILAR = 0.85  # how much a box must look like an example bloom end (cosine similarity)
MARGIN = 0.05   # ... and by how much more than like a "not a bloom" example

# example bloom ends (x1, y1, x2, y2) in the photos the user sent on 21 Dec 2026: near square ends and
# far red ends; NOT_BLOOM = machine parts that were wrongly taken for blooms
A = r"C:\Users\NICE\Downloads\WhatsApp Image 2026-12-21 at 6.26.09 PM.jpeg"
B = r"C:\Users\NICE\Downloads\WhatsApp Image 2026-12-21 at 6.23.26 PM.jpeg"
EXAMPLES = {
    A: [(947, 740, 1040, 825), (545, 785, 650, 870), (645, 380, 688, 412), (728, 378, 770, 408),
        (772, 378, 812, 405), (1170, 730, 1240, 800)],
    B: [(828, 730, 915, 820), (420, 830, 535, 930)],
}
NOT_BLOOM = {
    A: [(80, 705, 145, 765), (160, 745, 230, 805), (140, 750, 200, 815)],
}


class ShapeFinder:
    def __init__(self):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.proc = Owlv2Processor.from_pretrained(MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL).eval()
        if QUERY.exists():
            q = np.load(QUERY)
            self.bloom, self.not_bloom = q["bloom"], q["not_bloom"]

    def boxes(self, bgr):
        """All proposed boxes (x1, y1, x2, y2 in photo pixels) and their unit-length embeddings."""
        from PIL import Image
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        side = max(rgb.size)  # OWLv2 pads the photo to a square
        inp = self.proc(images=rgb, return_tensors="pt")
        with self.torch.no_grad():
            fm = self.model.image_embedder(pixel_values=inp.pixel_values)[0]
            b, h, w, d = fm.shape
            feats = fm.reshape(b, h * w, d)
            _, emb = self.model.class_predictor(feats)
            box = self.model.box_predictor(feats, fm)[0].numpy()
        emb = emb[0].numpy()
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        cx, cy, bw, bh = box.T * side
        return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), emb

    def find(self, bgr):
        """Centres (x, y) of the bloom ends found, left to right."""
        xy, emb = self.boxes(bgr)
        sim = (emb @ self.bloom.T).max(1)
        not_sim = (emb @ self.not_bloom.T).max(1) if len(self.not_bloom) else np.full(len(emb), -1.0)
        long_side = max(bgr.shape[:2])
        keep = []
        for i in np.argsort(-sim):
            if sim[i] < SIMILAR:
                break
            if sim[i] < not_sim[i] + MARGIN:
                continue
            x1, y1, x2, y2 = xy[i]
            w, h = x2 - x1, y2 - y1
            # a bloom end is roughly square and between 2 % and 15 % of the photo across
            if not (0.02 * long_side < max(w, h) < 0.15 * long_side and 0.4 < w / max(h, 1) < 2.5):
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            # one mark per bloom: skip a box whose centre is inside one already kept, or the other way
            if any(k[0] <= cx <= k[2] and k[1] <= cy <= k[3] or x1 <= (k[0] + k[2]) / 2 <= x2
                   and y1 <= (k[1] + k[3]) / 2 <= y2 for k in keep):
                continue
            keep.append((x1, y1, x2, y2))
        return sorted(((k[0] + k[2]) / 2, (k[1] + k[3]) / 2) for k in keep)


def _pick(finder, examples):
    """The embedding of the proposed box that best covers each example box."""
    picked = []
    for path, faces in examples.items():
        xy, emb = finder.boxes(cv2.imread(path))
        for f in faces:
            x1, y1 = np.maximum(xy[:, 0], f[0]), np.maximum(xy[:, 1], f[1])
            x2, y2 = np.minimum(xy[:, 2], f[2]), np.minimum(xy[:, 3], f[3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            area = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1]) + (f[2] - f[0]) * (f[3] - f[1])
            picked.append(emb[int(np.argmax(inter / (area - inter)))])
    return np.array(picked)


def learn():
    """Store the example and "not a bloom" embeddings in models/bloom_face_query.npz."""
    finder = ShapeFinder()
    bloom, not_bloom = _pick(finder, EXAMPLES), _pick(finder, NOT_BLOOM)
    np.savez(QUERY, bloom=bloom, not_bloom=not_bloom)
    print(f"saved {QUERY}: {len(bloom)} bloom ends, {len(not_bloom)} not-a-bloom")


if __name__ == "__main__":
    if sys.argv[1:] == ["learn"]:
        learn()
