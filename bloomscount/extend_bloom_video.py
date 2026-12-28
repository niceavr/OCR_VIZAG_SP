"""Extend the real plant clip so that 10 blooms pass on the conveyor.

The clip shows one full bloom cycle: a new bloom rises from the bottom of the
conveyor line, pushes up and stops with its tail at y~365.  We
1. stabilise frames 100..end to frame 440 (camera was hand held),
2. reuse the real frames 150..end (phase B) for every cycle, and
3. before each cycle synthesise the missing entry (phase A): the new bloom,
   cut from frame 150, slides in from the bottom edge over the empty conveyor.

usage: python extend_bloom_video.py [source.mp4] [blooms ...]
       e.g. python extend_bloom_video.py clip.mp4 8 12 14 15
"""
import sys
import cv2
import numpy as np

SRC = r"C:\Users\NICE\Downloads\WhatsApp Video 2026-12-21 at 6.24.02 PM.mp4"
OUT = r"D:\ocr_sp\bloomscount\test_video_{}_blooms.mp4"
N_BLOOMS = 10
REF, FIRST = 440, 100     # stabilise frames FIRST.. to frame REF
FS = 150                  # first real frame of a cycle
HEAD_FS = 410             # new bloom's top end at frame FS
X0, X1 = 215, 248         # conveyor columns holding the bloom
EMPTY_Y = 380             # below this row the conveyor is empty at the end
SPEED = 2.47              # px per frame, measured from the clip

src = sys.argv[1] if len(sys.argv) > 1 else SRC
counts = [int(a) for a in sys.argv[2:]] or [N_BLOOMS]

cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(f)
cap.release()
H, W = frames[0].shape[:2]

# --- 1. stabilise ----------------------------------------------------------
print("stabilising ...")
sift = cv2.SIFT_create(4000)
feat_mask = np.full((H, W), 255, np.uint8)
feat_mask[:, 190:290] = 0                      # ignore the moving bloom
ref_gray = cv2.cvtColor(frames[REF], cv2.COLOR_BGR2GRAY)
kr, dr = sift.detectAndCompute(ref_gray, feat_mask)
matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
stab = {}
for i in range(FIRST, len(frames)):
    k, d = sift.detectAndCompute(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), feat_mask)
    m = matcher.match(d, dr)
    p1 = np.float32([k[x.queryIdx].pt for x in m])
    p2 = np.float32([kr[x.trainIdx].pt for x in m])
    M, _ = cv2.findHomography(p1, p2, cv2.RANSAC, 2.5)
    stab[i] = cv2.warpPerspective(frames[i], M, (W, H), borderMode=cv2.BORDER_REPLICATE)

LAST = len(frames) - 1
start = stab[FS].astype(np.float32)
end = stab[LAST].astype(np.float32)

# bloom sprite: the new bloom in frame FS, rows HEAD_FS.., soft-edged columns
alpha = np.zeros((H, W), np.float32)
alpha[HEAD_FS - 4:, X0:X1] = 1
alpha = cv2.GaussianBlur(alpha, (0, 0), 1.5)[..., None]

# --- 2/3. write the cycles -------------------------------------------------
entry = int(round((H - HEAD_FS) / SPEED))      # frames for the bloom to slide in
entry_frames = []                              # phase A: synthetic entry
for t in range(entry):
    a = (t + 1) / entry
    bg = end * (1 - a) + start * a             # drift slowly towards frame FS
    bg[EMPTY_Y:, X0 - 6:X1 + 6] = end[EMPTY_Y:, X0 - 6:X1 + 6]
    shift = int(round((entry - 1 - t) * SPEED))
    spr = np.zeros_like(start)
    msk = np.zeros_like(alpha)
    if shift < H:
        spr[shift:] = start[:H - shift]
        msk[shift:] = alpha[:H - shift]
    frame = bg * (1 - msk) + spr * msk
    entry_frames.append(np.clip(frame, 0, 255).astype(np.uint8))

for n_blooms in counts:
    path = OUT.format(n_blooms)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for _ in range(int(fps)):                  # 1 s of empty conveyor first
        out.write(stab[LAST])
    for n in range(n_blooms):
        for f in entry_frames:
            out.write(f)
        for i in range(FS, LAST + 1):          # phase B: real footage
            out.write(stab[i])
    out.release()
    total = int(fps) + n_blooms * (entry + LAST - FS + 1)
    print(f"saved {path}  ({total / fps:.0f}s, {n_blooms} blooms)")
