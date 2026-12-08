"""Training window for the offline chalk reader: open a photo, and each number found is shown
split into its digits. Check every digit, type the right one where it is wrong, save. After 10
saved photos press Train and the one-digit model is trained on them (training/train_digits.py).
On the photo every digit has its own red box, and each one can be resized on its own: drag its
sides or corners. A picked digit's box can also be moved, turned and flipped upside down.
Number boxes can be moved, resized, turned, flipped and deleted.

Usage:
    python chalk_trainer.py
"""

import json
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import chalk_ocr
from chalk_app import IMAGE_TYPES

ROOT = Path(__file__).resolve().parent
REAL_DIR = ROOT / "training" / "real"
STATE_FILE = REAL_DIR / "trainer_state.json"  # photos saved since the last training run
PHOTOS_PER_TRAINING = 10
TEST_EVERY = 5      # every 5th saved photo is kept back to measure accuracy honestly
TRAIN_STEPS = 3000
SIDE = 1000         # train_chalk.py reads photos at this size, so boxes are stored at it too
UNCHECKED, RIGHT, WRONG = "#c8c8c8", "#2e9e44", "#e03030"  # digit tile border colours
DIGIT_BOXES = ("#ff3030", "#ffb000")  # neighbouring digit boxes on the photo alternate colour
STRIP_H = 64        # height of the strips straighten cuts (its default)
MAX_ZOOM = 12
CURSORS = {"corner": "sizing", "size": "sizing", "side_h": "sb_h_double_arrow",
           "side_v": "sb_v_double_arrow", "move": "fleur", "new": "crosshair",
           "rotate": "exchange", "dmove": "fleur"}
TURN_STEP = 5    # degrees one turn button press turns a box
HANDLE_GAP = 22  # canvas pixels between a picked digit's top side and its turn handle
# What dragging each part of a digit box changes in its span [x0, x1, y0, y1]
CORNER_FIELDS = ((0, 2), (1, 2), (1, 3), (0, 3))  # top-left, top-right, bottom-right, ...
SIDE_FIELDS = ((2,), (1,), (3,), (0,))             # top, right, bottom, left
MIN_DIGIT = 4  # strip pixels


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {"since_training": 0, "saved": 0}


class TrainerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.ocr = None
        self.digits = None
        self.ready = threading.Event()
        self.image = None   # colour photo resized to SIDE
        self.gray = None
        self.source = None  # path of the open photo
        self.rows = []      # one dict per box: quad, entry var, flip var, thumbnail label
        self.scale = 1.0    # photo pixels -> canvas pixels
        self.zoom = 1.0     # 1 = whole photo fits the canvas
        self.offset = np.zeros(2, np.float32)  # photo pixel at the canvas's top-left corner
        self.view_key = None  # what the shown photo was rendered for, to skip re-rendering
        self.selected = None  # row whose box is picked on the photo
        self.digit = None     # index of the picked digit in the picked row
        self.drag = None
        self.pan = None
        self.state = load_state()
        self.training = False

        root.title("Chalk Reader - Training")
        width, height = int(root.winfo_screenwidth() * 0.9), int(root.winfo_screenheight() * 0.85)
        root.geometry(f"{width}x{height}")
        if sys.platform == "win32":
            root.state("zoomed")  # fill the screen above the taskbar

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.open_btn = ttk.Button(bar, text="Open Image", command=self.open_image)
        self.open_btn.pack(side="left")
        self.save_btn = ttk.Button(bar, text="Save (correct)", command=self.save, state="disabled")
        self.save_btn.pack(side="left", padx=8)
        self.train_btn = ttk.Button(bar, text="Train", command=self.train)
        self.train_btn.pack(side="left")
        self.count = ttk.Label(bar, text="")
        self.count.pack(side="left", padx=12)
        self.status = ttk.Label(bar, text="Loading models...", foreground="gray")
        self.status.pack(side="right")

        ttk.Label(root, padding=(8, 0), foreground="gray", text=(
            "Each number is split into digits. Press \u2713 under a right digit, \u2717 under a "
            "wrong one and type the right digit (All \u2713 marks the whole number right). "
            "Digits missing or extra? Fix the whole number in the big box. Not a number? Empty "
            "the big box. Upside down? Tick Flip.\n"
            "On the photo each digit has its own red box. Click a number to pick it, drag it to "
            "move it, drag its white corner dots to resize the whole number. To resize one digit's "
            "red box, drag its sides or its small coloured corner dots. Delete key or ✕ removes a "
            "box. Number missed? Drag a new box on an "
            "empty spot. Mouse wheel zooms, right-button drag moves the photo.\n"
            "Click a digit inside the picked number to pick that digit: drag its white centre "
            "dot to move it, its round handle to turn it, or use the buttons above the photo. "
            "Keys: arrows move the digit, [ ] turn it, F flips it."),
            wraplength=width - 40).pack(fill="x")

        body = ttk.PanedWindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=8)
        left = ttk.Frame(body)
        body.add(left, weight=1)
        tools = ttk.Frame(left)
        tools.pack(fill="x", pady=(0, 4))
        ttk.Label(tools, text="Number:").pack(side="left")
        self.number_tools = [
            ttk.Button(tools, text="⟲ Turn", command=lambda: self.turn_number(-TURN_STEP)),
            ttk.Button(tools, text="Turn ⟳", command=lambda: self.turn_number(TURN_STEP)),
            ttk.Button(tools, text="Flip", command=self.flip_number)]
        for b in self.number_tools:
            b.pack(side="left", padx=2)
        ttk.Label(tools, text="   Digit:").pack(side="left")
        self.digit_tools = [
            ttk.Button(tools, text="⟲ Turn", command=lambda: self.turn_digit(-TURN_STEP)),
            ttk.Button(tools, text="Turn ⟳", command=lambda: self.turn_digit(TURN_STEP)),
            ttk.Button(tools, text="Flip", command=self.flip_digit),
            ttk.Button(tools, text="Reset", command=self.reset_digit)]
        for b in self.digit_tools:
            b.pack(side="left", padx=2)
        self.tool_info = ttk.Label(tools, text="", foreground="gray")
        self.tool_info.pack(side="left", padx=8)
        self.canvas = tk.Canvas(left, background="#222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag_move)
        self.canvas.bind("<ButtonRelease-1>", self.drag_end)
        self.canvas.bind("<Motion>", self.hover)
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-3>", lambda e: setattr(self, "pan", (e.x, e.y)))
        self.canvas.bind("<B3-Motion>", self.pan_move)
        self.canvas.bind("<ButtonRelease-3>", lambda e: setattr(self, "pan", None))
        self.canvas.bind("<Delete>", lambda e: self.selected and self.remove_row(self.selected))
        self.canvas.bind("<Configure>", lambda e: self.draw())
        for key, (dx, dy) in {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1),
                              "Down": (0, 1)}.items():
            self.canvas.bind(f"<{key}>", lambda e, dx=dx, dy=dy: self.nudge_digit(dx, dy))
        self.canvas.bind("<bracketleft>", lambda e: self.turn_digit(-1))
        self.canvas.bind("<bracketright>", lambda e: self.turn_digit(1))
        self.canvas.bind("<f>", lambda e: self.flip_digit())
        self.canvas.bind("<F>", lambda e: self.flip_digit())

        right = ttk.Frame(body)
        body.add(right, weight=1)
        self.holder = holder = tk.Canvas(right, highlightthickness=0)
        scroll = ttk.Scrollbar(right, orient="vertical", command=holder.yview)
        self.list = ttk.Frame(holder)
        self.list.bind("<Configure>", lambda e: holder.configure(scrollregion=holder.bbox("all")))
        holder.create_window((0, 0), window=self.list, anchor="nw")
        holder.configure(yscrollcommand=scroll.set)
        holder.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.log = tk.Text(root, height=7, font=("Consolas", 9))
        self.log.pack(fill="x", padx=8, pady=(0, 8))

        self.update_count()
        self.update_tools()
        threading.Thread(target=self.load_models, daemon=True).start()

    # ------------------------------------------------------------- models

    def load_models(self) -> None:
        import easyocr
        self.ocr = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.digits = chalk_ocr.DigitReader()
        self.ready.set()
        self.root.after(0, self.status.config, {"text": "Ready"})

    def read_box(self, quad: np.ndarray):
        """Read one box the way round the model is surer of; returns (text, upside_down)."""
        strip = chalk_ocr.straighten(self.gray, quad)
        text, conf = self.digits.read_strip(strip)
        flipped_text, flipped_conf = self.digits.read_strip(cv2.rotate(strip, cv2.ROTATE_180))
        return (flipped_text, True) if flipped_conf > conf else (text, False)

    def strip_of(self, row) -> np.ndarray:
        strip = chalk_ocr.straighten(self.gray, row["quad"])
        return cv2.rotate(strip, cv2.ROTATE_180) if row["flip"].get() else strip

    # ------------------------------------------------------------- photo

    def open_image(self) -> None:
        path = filedialog.askopenfilename(title="Choose a photo", filetypes=IMAGE_TYPES)
        if not path:
            return
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.status.config(text=f"Could not open {Path(path).name}")
            return
        k = SIDE / max(image.shape[:2])
        self.image = cv2.resize(image, None, fx=k, fy=k,
                                interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.source = Path(path)
        self.zoom, self.offset, self.view_key = 1.0, np.zeros(2, np.float32), None
        self.clear_rows()
        self.draw()
        self.status.config(text="Finding numbers...")
        self.open_btn.config(state="disabled")
        self.save_btn.config(state="disabled")

        def work():
            self.ready.wait()
            horizontal, free = self.ocr.detect(self.gray)
            quads = [np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                     for x0, x1, y0, y1 in horizontal[0]] + [np.float32(p) for p in free[0]]
            reads = [self.read_box(q) for q in quads]
            self.root.after(0, self.show_reads, quads, reads)

        threading.Thread(target=work, daemon=True).start()

    def show_reads(self, quads, reads) -> None:
        for q, (text, flipped) in zip(quads, reads):
            self.add_row(q, text, flipped)
        self.status.config(text=f"{len(quads)} boxes found" if quads else
                           "No numbers found: drag boxes around them on the photo")
        self.open_btn.config(state="normal")
        self.save_btn.config(state="normal")
        self.draw()

    def to_canvas(self, pts) -> np.ndarray:
        return (np.float32(pts) - self.offset) * self.scale

    def to_image(self, x: float, y: float) -> np.ndarray:
        return np.float32([x, y]) / self.scale + self.offset

    def draw(self) -> None:
        self.canvas.delete("overlay")
        if self.image is None:
            self.canvas.delete("all")
            self.view_key = None
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        h, w = self.image.shape[:2]
        self.scale = min(cw / w, ch / h) * self.zoom
        # Keep the photo on screen: no panning past its edges
        view = np.float32([cw, ch]) / self.scale
        self.offset = np.clip(self.offset, 0, np.maximum(np.float32([w, h]) - view, 0))
        key = (cw, ch, self.scale, *self.offset.tolist())
        if key != self.view_key:  # render only the visible part, and only when the view moved
            self.view_key = key
            x0, y0 = (int(v) for v in self.offset)
            x1, y1 = (min(int(np.ceil(o + v)) + 1, n)
                      for o, v, n in zip(self.offset, view, (w, h)))
            crop = cv2.cvtColor(self.image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            size = (max(int((x1 - x0) * self.scale), 1), max(int((y1 - y0) * self.scale), 1))
            self.photo = ImageTk.PhotoImage(Image.fromarray(crop).resize(size, Image.LANCZOS))
            self.canvas.delete("photo")
            self.canvas.create_image(*self.to_canvas([x0, y0]), image=self.photo, anchor="nw",
                                     tags="photo")  # Tk drops images not referenced from Python

        for i, row in enumerate(self.rows):
            picked = row is self.selected
            digits = self.digit_boxes(row) if row["text"].get().strip() else []
            for j, box in enumerate(digits):
                self.canvas.create_polygon(self.to_canvas(box).flatten().tolist(), fill="",
                                           outline=DIGIT_BOXES[j % 2], width=3 if picked else 2,
                                           tags="overlay")
            quad = self.to_canvas(row["quad"])
            if picked or not digits:
                self.canvas.create_polygon(quad.flatten().tolist(), fill="", tags="overlay",
                                           outline="cyan" if picked else "#808080",
                                           width=1 if digits else 2, dash=(4, 3) if digits else ())
            if picked:
                for j, box in enumerate(digits):
                    for x, y in self.to_canvas(box):
                        self.canvas.create_rectangle(x - 3, y - 3, x + 3, y + 3, tags="overlay",
                                                     fill=DIGIT_BOXES[j % 2], outline="black")
                for x, y in quad:
                    self.canvas.create_rectangle(x - 5, y - 5, x + 5, y + 5, fill="white",
                                                 outline="black", tags="overlay")
                handles = self.digit_handles(row)
                if handles:  # the picked digit: thicker outline, centre dot and turn handle
                    j, box, centre, top, knob = handles
                    self.canvas.create_polygon(box.flatten().tolist(), fill="", width=4,
                                               outline=DIGIT_BOXES[j % 2], tags="overlay")
                    self.canvas.create_line(*top, *knob, fill="white", width=2, tags="overlay")
                    x, y = knob
                    self.canvas.create_oval(x - 6, y - 6, x + 6, y + 6, fill="#40c0ff",
                                            outline="black", tags="overlay")
                    x, y = centre
                    self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4, fill="white",
                                                 outline="black", tags="overlay")
            x, y = quad.min(0)
            self.canvas.create_text(x, y - 4, text=str(i), anchor="sw", tags="overlay",
                                    fill="cyan" if picked else "yellow", font=("Arial", 12, "bold"))

    # ------------------------------------------------------------- digit boxes on the photo

    def to_photo(self, row, pts) -> np.ndarray:
        """Strip pixels (as the digits are read, so after Flip) -> photo pixels."""
        m, width = chalk_ocr.strip_transform(row["quad"], STRIP_H)
        pts = np.float32(pts).reshape(-1, 2)
        if row["flip"].get():
            pts = np.float32([width, STRIP_H]) - pts
        return cv2.perspectiveTransform(pts[None], np.linalg.inv(m))[0]

    def strip_point(self, row, point: np.ndarray) -> np.ndarray:
        """Where a photo point falls on the row's strip, in strip pixels (after Flip)."""
        m, width = chalk_ocr.strip_transform(row["quad"], STRIP_H)
        p = cv2.perspectiveTransform(np.float32(point)[None, None], m)[0, 0]
        return np.float32([width, STRIP_H]) - p if row["flip"].get() else p

    def digit_boxes(self, row) -> list:
        """Each digit's box as 4 photo corners: top-left, top-right, bottom-right, bottom-left."""
        return [self.to_photo(row, chalk_ocr.span_corners(span)) for span in row["spans"]]

    def picked_digit(self):
        """(row, digit index) of the picked digit, or None."""
        row, j = self.selected, self.digit
        if row is None or j is None or j >= len(row["spans"]):
            return None
        return row, j

    def digit_handles(self, row):
        """The picked digit's (index, box, centre, top-side middle, turn handle) on the canvas.
        The handle sits on the digit's top as it is read, so on the bottom side when flipped."""
        picked = self.picked_digit()
        if picked is None or picked[0] is not row:
            return None
        j = picked[1]
        box = self.to_canvas(self.to_photo(row, chalk_ocr.span_corners(row["spans"][j])))
        centre = box.mean(0)
        top = (box[2] + box[3]) / 2 if row["spans"][j][5] else (box[0] + box[1]) / 2
        out = top - centre
        knob = top + out / max(float(np.linalg.norm(out)), 1e-6) * HANDLE_GAP
        return j, box, centre, top, knob

    def hit(self, x: float, y: float):
        """What is under the mouse: (kind, row, index) with kind corner/cut/move/new."""
        p = np.float32([x, y])
        row = self.selected
        if row is not None:  # only the picked number shows handles
            handles = self.digit_handles(row)
            if handles:
                j, _, centre, _, knob = handles
                if np.linalg.norm(knob - p) < 9:
                    return "rotate", row, j
                if np.linalg.norm(centre - p) < 7:
                    return "dmove", row, j
            # The nearest corner dot wins: the number's white ones or a digit's coloured ones
            best, found = 9.0, None
            d = np.linalg.norm(self.to_canvas(row["quad"]) - p, axis=1)
            if d.min() < best:
                best, found = d.min(), ("corner", row, int(d.argmin()))
            boxes = [self.to_canvas(b) for b in self.digit_boxes(row)]
            for j, box in enumerate(boxes):
                d = np.linalg.norm(box - p, axis=1)
                if d.min() < best:
                    best, found = d.min(), ("size", row, (j, CORNER_FIELDS[int(d.argmin())]))
            if found:
                return found
            for j, box in enumerate(boxes):
                for side in range(4):
                    a, b = box[side], box[(side + 1) % 4]
                    t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-6), 0, 1)
                    if np.linalg.norm(a + t * (b - a) - p) < 5:
                        # The way the side runs on screen picks the cursor, so it is right for
                        # tilted and flipped boxes too
                        kind = "side_v" if abs(b - a)[0] > abs(b - a)[1] else "side_h"
                        return kind, row, (j, SIDE_FIELDS[side])
        for row in sorted(self.rows, key=lambda r: r is not self.selected):
            if cv2.pointPolygonTest(self.to_canvas(row["quad"]), (float(x), float(y)),
                                    False) >= 0:
                return "move", row, None
        return "new", None, None

    def select(self, row) -> None:
        if row is not self.selected:
            self.digit = None
        if self.selected is not None:
            self.selected["label"].config(foreground="")
        self.selected = row
        self.update_tools()
        if row is None:
            return
        row["label"].config(foreground="#0078d4")
        # Scroll the list so the picked number is in view
        self.list.update_idletasks()
        total = max(self.list.winfo_height(), 1)
        top, bottom = self.holder.yview()
        y0, y1 = row["frame"].winfo_y() / total, \
            (row["frame"].winfo_y() + row["frame"].winfo_height()) / total
        if y0 < top or y1 > bottom:
            self.holder.yview_moveto(y0)

    def hover(self, event) -> None:
        if self.image is not None and self.drag is None and self.pan is None:
            self.canvas.config(cursor=CURSORS[self.hit(event.x, event.y)[0]])

    def wheel(self, event) -> None:
        if self.image is None:
            return
        point = self.to_image(event.x, event.y)  # keep this photo point under the mouse
        self.zoom = float(np.clip(self.zoom * 1.25 ** (event.delta / 120), 1, MAX_ZOOM))
        h, w = self.image.shape[:2]
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        self.offset = point - np.float32([event.x, event.y]) / (min(cw / w, ch / h) * self.zoom)
        self.draw()

    def pan_move(self, event) -> None:
        if self.pan is None or self.image is None:
            return
        self.offset -= np.float32([event.x - self.pan[0], event.y - self.pan[1]]) / self.scale
        self.pan = (event.x, event.y)
        self.draw()

    # ------------------------------------------------------------- box list

    def clear_rows(self) -> None:
        for row in self.rows:
            row["frame"].destroy()
        self.rows = []
        self.selected = self.digit = None
        self.update_tools()

    def remove_row(self, row) -> None:
        # By identity: rows hold numpy arrays, so list.remove's == comparison raises
        self.rows = [r for r in self.rows if r is not row]
        row["frame"].destroy()
        if row is self.selected:
            self.selected = self.digit = None
            self.update_tools()
        for i, r in enumerate(self.rows):  # numbers on the photo follow the list
            r["label"].config(text=str(i))
        self.draw()

    def add_row(self, quad: np.ndarray, text: str, flipped: bool):
        frame = ttk.Frame(self.list, padding=(0, 6))
        frame.pack(fill="x")
        row = {"quad": np.float32(quad), "frame": frame, "spans": [], "tiles": [], "busy": False,
               "marks": [], "boxes": [],  # per digit: checked yet? and its tile frame
               "text": tk.StringVar(value=text), "flip": tk.BooleanVar(value=flipped)}
        top = ttk.Frame(frame)
        top.pack(fill="x")
        row["label"] = ttk.Label(top, text=str(len(self.rows)), width=3,
                                 font=("Arial", 11, "bold"), cursor="hand2")
        row["label"].pack(side="left")
        row["label"].bind("<Button-1>", lambda e: (self.select(row), self.draw()))
        ttk.Entry(top, textvariable=row["text"], width=12, font=("Consolas", 14)).pack(side="left")
        ttk.Checkbutton(top, text="Flip", variable=row["flip"],
                        command=lambda: self.resplit(row)).pack(side="left", padx=4)
        ttk.Button(top, text="All \u2713", width=6,
                   command=lambda: self.mark_all(row)).pack(side="left")
        ttk.Button(top, text="✕", width=3,
                   command=lambda: self.remove_row(row)).pack(side="left", padx=(4, 0))
        row["strip"] = tk.Canvas(top, height=48, width=260, highlightthickness=0)
        row["strip"].pack(side="left", padx=4)
        row["digits"] = ttk.Frame(frame)
        row["digits"].pack(fill="x", padx=(24, 0), pady=(2, 0))
        row["text"].trace_add("write", lambda *_: self.number_changed(row))
        self.rows.append(row)
        self.resplit(row)
        return row

    def resplit(self, row) -> None:
        """Work out where the number's digits are and show one tile per digit."""
        strip = self.strip_of(row)
        n = len(row["text"].get().strip())
        found, _, xs = self.digits.read_positions(strip)
        cuts = chalk_ocr.digit_cuts(strip.shape[1], n, xs if len(found) == n else None)
        # Per digit [x0, x1, y0, y1, angle, flip], see chalk_ocr.span_corners
        row["spans"] = [[a, b, 0.0, float(STRIP_H), 0.0, False] for a, b in zip(cuts, cuts[1:])]
        self.update_tools()
        row["marks"] = []  # new split: every digit needs checking again
        self.show_digits(row)
        self.draw()

    def show_digits(self, row) -> None:
        """Show the row's strip and one tile per digit; ticks given before are kept."""
        strip = self.strip_of(row)
        k = 48 / strip.shape[0]
        small = cv2.resize(strip, (max(int(strip.shape[1] * k), 1), 48))[:, :260]
        row["strip_img"] = ImageTk.PhotoImage(Image.fromarray(small))
        c = row["strip"]
        c.delete("all")
        c.create_image(0, 0, image=row["strip_img"], anchor="nw")
        for j, span in enumerate(row["spans"]):
            c.create_polygon((chalk_ocr.span_corners(span) * k).flatten().tolist(), fill="",
                             outline=DIGIT_BOXES[j % 2], width=2)

        for child in row["digits"].winfo_children():
            child.destroy()
        text = row["text"].get().strip()
        kept = row["marks"] if len(row["marks"]) == len(text) else []
        row["tiles"], row["marks"], row["boxes"] = [], [], []
        for i, (img, ch) in enumerate(zip(chalk_ocr.crop_digits(strip, row["spans"]), text)):
            tile = tk.Frame(row["digits"], background=UNCHECKED, padx=2, pady=2)
            tile.pack(side="left", padx=1)
            photo = ImageTk.PhotoImage(Image.fromarray(img).resize((34, 51)))
            label = tk.Label(tile, image=photo, borderwidth=0)
            label.image = photo  # Tk drops images not referenced from Python
            label.pack()
            var = tk.StringVar(value=ch)
            entry = ttk.Entry(tile, textvariable=var, width=2, justify="center",
                              font=("Consolas", 14))
            entry.pack()
            buttons = tk.Frame(tile, background=UNCHECKED)
            buttons.pack(fill="x")
            tk.Button(buttons, text="\u2713", width=2, foreground=RIGHT, relief="flat",
                      command=lambda i=i: self.mark(row, i, RIGHT)).pack(side="left")
            tk.Button(buttons, text="\u2717", width=2, foreground=WRONG, relief="flat",
                      command=lambda i=i, e=entry: self.mark_wrong(row, i, e)).pack(side="right")
            var.trace_add("write", lambda *_, i=i, var=var: self.digit_changed(row, i, var))
            row["tiles"].append(var)
            row["marks"].append(None)
            row["boxes"].append((tile, buttons))
        for i, colour in enumerate(kept):
            if colour:
                self.mark(row, i, colour)

    def mark(self, row, i: int, colour: str) -> None:
        row["marks"][i] = colour
        for widget in row["boxes"][i]:
            widget.config(background=colour)

    def mark_all(self, row) -> None:
        for i, colour in enumerate(row["marks"]):
            if colour != WRONG:  # a digit marked wrong must be typed in first
                self.mark(row, i, RIGHT)

    def mark_wrong(self, row, i: int, entry) -> None:
        self.mark(row, i, WRONG)
        entry.focus_set()
        entry.select_range(0, "end")

    def digit_changed(self, row, i: int, var: tk.StringVar) -> None:
        if row["busy"]:
            return
        typed = [c for c in var.get() if c.isdigit()]
        text = list(row["text"].get().strip())
        if not typed or i >= len(text):
            return
        text[i] = typed[-1]  # the newest digit typed into the tile wins
        row["busy"] = True
        var.set(typed[-1])
        row["text"].set("".join(text))
        row["busy"] = False
        self.mark(row, i, RIGHT)  # corrected by hand, so now right

    def number_changed(self, row) -> None:
        self.draw()
        if row["busy"]:
            return
        text = row["text"].get().strip()
        if len(text) != len(row["tiles"]):
            self.resplit(row)  # digits added or removed: split the strip again
            return
        row["busy"] = True
        for var, ch in zip(row["tiles"], text):
            var.set(ch)
        row["busy"] = False

    # ------------------------------------------------------------- editing boxes on the photo

    def drag_start(self, event) -> None:
        if self.image is None:
            return
        self.canvas.focus_set()  # so the Delete key reaches the canvas
        kind, row, k = self.hit(event.x, event.y)
        if kind == "new" and not self.ready.is_set():
            return  # a new box is read straight away, which needs the models
        self.select(row)
        if kind in ("rotate", "dmove"):
            self.digit = k
        elif kind in ("size", "side_h", "side_v"):
            self.digit = k[0]
        elif kind == "move":  # clicking inside a digit's box picks that digit
            for j, box in enumerate(self.digit_boxes(row)):
                if cv2.pointPolygonTest(self.to_canvas(box), (float(event.x), float(event.y)),
                                        False) >= 0:
                    self.digit = j
                    break
        self.update_tools()
        self.drag = {"kind": kind, "row": row, "k": k, "start": (event.x, event.y),
                     "last": self.to_image(event.x, event.y), "moved": False}
        self.draw()

    def drag_move(self, event) -> None:
        d = self.drag
        if not d:
            return
        if d["kind"] == "new":
            self.canvas.delete("drag")
            self.canvas.create_rectangle(*d["start"], event.x, event.y, outline="cyan",
                                         width=2, tags="drag")
            return
        point, row = self.to_image(event.x, event.y), d["row"]
        if d["kind"] == "move":
            row["quad"] += point - d["last"]
        elif d["kind"] == "corner":
            old = chalk_ocr.strip_transform(row["quad"], STRIP_H)[1]
            row["quad"][d["k"]] = point
            new = chalk_ocr.strip_transform(row["quad"], STRIP_H)[1]
            for span in row["spans"]:  # digit boxes stretch with the number's box
                span[0], span[1] = span[0] * new / old, span[1] * new / old
        elif d["kind"] == "rotate":
            span = row["spans"][d["k"]]
            v = self.strip_point(row, point) - chalk_ocr.span_corners(span).mean(0)
            # The handle points out of the digit's top: up the strip, or down when flipped
            angle = np.degrees(np.arctan2(-v[0], v[1]) if span[5] else np.arctan2(v[0], -v[1]))
            span[4] = round(float(angle), 1)
            self.update_tools()
        elif d["kind"] == "dmove":
            self.move_digit(row, d["k"], self.strip_point(row, point)
                            - self.strip_point(row, d["last"]))
        else:  # one side or corner of one digit's box, along the box's own (turned) sides
            j, fields = d["k"]
            self.resize_digit(row, j, fields, self.strip_point(row, point))
        d["last"], d["moved"] = point, True
        self.draw()

    def resize_digit(self, row, j: int, fields, p: np.ndarray) -> None:
        """Move the given edges (span fields 0-3) of digit j's box to strip point p, keeping
        the other edges where they are."""
        span = row["spans"][j]
        t = np.radians(span[4])
        turn = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        centre = np.float32([(span[0] + span[1]) / 2, (span[2] + span[3]) / 2])
        local = turn.T @ (p - centre)  # p in the box's own unturned frame
        hw, hh = (span[1] - span[0]) / 2, (span[3] - span[2]) / 2
        edges = [-hw, hw, -hh, hh]
        for f in fields:
            axis = f // 2
            if f % 2 == 0:  # left or top: stays before the right or bottom
                edges[f] = float(min(local[axis], edges[f + 1] - MIN_DIGIT))
            else:
                edges[f] = float(max(local[axis], edges[f - 1] + MIN_DIGIT))
        centre = centre + turn @ np.float32([(edges[0] + edges[1]) / 2, (edges[2] + edges[3]) / 2])
        hw, hh = (edges[1] - edges[0]) / 2, (edges[3] - edges[2]) / 2
        span[:4] = [float(centre[0] - hw), float(centre[0] + hw),
                    float(centre[1] - hh), float(centre[1] + hh)]
        if not span[4]:  # an unturned box stays on the strip, as before
            width = float(chalk_ocr.strip_transform(row["quad"], STRIP_H)[1])
            span[0], span[2] = max(span[0], 0.0), max(span[2], 0.0)
            span[1], span[3] = min(span[1], width), min(span[3], float(STRIP_H))

    def move_digit(self, row, j: int, delta: np.ndarray) -> None:
        """Shift digit j's box by delta strip pixels; its centre stays on the strip."""
        span = row["spans"][j]
        width = float(chalk_ocr.strip_transform(row["quad"], STRIP_H)[1])
        cx, cy = (span[0] + span[1]) / 2, (span[2] + span[3]) / 2
        dx = float(np.clip(cx + delta[0], 0, width) - cx)
        dy = float(np.clip(cy + delta[1], 0, STRIP_H) - cy)
        span[:4] = [span[0] + dx, span[1] + dx, span[2] + dy, span[3] + dy]

    # ------------------------------------------------------------- tool buttons and keys

    def update_tools(self) -> None:
        number = self.selected is not None
        picked = self.picked_digit()
        for b in self.number_tools:
            b.config(state="normal" if number else "disabled")
        for b in self.digit_tools:
            b.config(state="normal" if picked else "disabled")
        if picked:
            row, j = picked
            span = row["spans"][j]
            n = next(i for i, r in enumerate(self.rows) if r is row)  # by identity, see remove_row
            info = f"digit {j + 1} of number {n}"
            info += f"   turned {span[4]:+.0f}°" + ("   flipped" if span[5] else "")
        elif number:
            info = "click a digit inside the number to pick it"
        else:
            info = "click a number on the photo"
        self.tool_info.config(text=info)

    def digit_edited(self, row) -> None:
        self.update_tools()
        self.show_digits(row)  # digit pictures from the changed box
        self.draw()

    def turn_digit(self, step: float) -> None:
        picked = self.picked_digit()
        if picked:
            span = picked[0]["spans"][picked[1]]
            span[4] = (span[4] + step + 180) % 360 - 180
            self.digit_edited(picked[0])

    def flip_digit(self) -> None:
        picked = self.picked_digit()
        if picked:
            span = picked[0]["spans"][picked[1]]
            span[5] = not span[5]
            self.digit_edited(picked[0])

    def reset_digit(self) -> None:
        picked = self.picked_digit()
        if picked:
            span = picked[0]["spans"][picked[1]]
            span[4], span[5] = 0.0, False
            self.digit_edited(picked[0])

    def nudge_digit(self, dx: int, dy: int) -> None:
        """Arrow keys: move the picked digit one photo pixel the way the arrow points on screen."""
        picked = self.picked_digit()
        if picked:
            row, j = picked
            centre = self.to_photo(row, chalk_ocr.span_corners(row["spans"][j])).mean(0)
            self.move_digit(row, j, self.strip_point(row, centre + np.float32([dx, dy]))
                            - self.strip_point(row, centre))
            self.digit_edited(row)

    def turn_number(self, step: float) -> None:
        row = self.selected
        if row is None:
            return
        t = np.radians(step)
        turn = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        centre = row["quad"].mean(0)
        row["quad"] = (row["quad"] - centre) @ turn.T + centre
        self.digit_edited(row)

    def flip_number(self) -> None:
        row = self.selected
        if row is not None:
            row["flip"].set(not row["flip"].get())
            self.resplit(row)

    def drag_end(self, event) -> None:
        d, self.drag = self.drag, None
        if not d:
            return
        if d["kind"] != "new":
            if d["moved"]:
                self.show_digits(d["row"])  # digit pictures from the changed box
            return
        (x0, y0), (x1, y1) = d["start"], (event.x, event.y)
        self.canvas.delete("drag")
        if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
            return
        (x0, y0), (x1, y1) = self.to_image(x0, y0), self.to_image(x1, y1)
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        text, flipped = self.read_box(quad)
        self.select(self.add_row(quad, text, flipped))
        self.draw()

    # ------------------------------------------------------------- save and train

    def save(self) -> None:
        labels, boxes = {}, []
        unchecked = [str(n) for n, row in enumerate(self.rows)
                     if row["text"].get().strip() and any(m != RIGHT for m in row["marks"])]
        if unchecked:
            messagebox.showerror("Check every digit", "Not all digits are checked in number "
                                 f"{', '.join(unchecked)}.\nPress \u2713 or \u2717 under each "
                                 "digit (or All \u2713), or empty the big box if it is not a "
                                 "number.")
            return
        for row in self.rows:
            text = row["text"].get().strip()
            if not text:
                continue
            if not text.isdigit():
                messagebox.showerror("Digits only", f'"{text}" has letters or spaces.\n'
                                     "Type digits only, or leave the box empty to skip it.")
                return
            spans = row["spans"]
            # The edges older training code splits at, then each digit's own box
            cuts = [spans[0][0]] + [(a[1] + b[0]) / 2 for a, b in zip(spans, spans[1:])] \
                + [spans[-1][1]]
            labels[str(len(boxes))] = [text, row["flip"].get(),
                                       [round(float(x), 1) for x in cuts],
                                       [[round(float(v), 1) for v in span] for span in spans]]
            boxes.append(row["quad"].tolist())
        if not labels:
            messagebox.showinfo("Nothing to save", "No box has a number typed in it.")
            return

        self.state["saved"] += 1
        split = "test" if self.state["saved"] % TEST_EVERY == 0 else "train"
        stem = "user_" + time.strftime("%Y%m%d_%H%M%S")
        REAL_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", self.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(
            str(REAL_DIR / f"{stem}.jpg"))
        (REAL_DIR / f"{stem}.boxes.json").write_text(json.dumps(boxes))
        (REAL_DIR / f"{stem}.labels.json").write_text(json.dumps(
            {"_source": self.source.name, "_split": split, **labels}, indent=2))
        if split == "train":
            self.state["since_training"] += 1
        STATE_FILE.write_text(json.dumps(self.state))

        self.status.config(text=f"Saved {len(labels)} numbers"
                                + (" (kept for testing)" if split == "test" else ""))
        self.image = None
        self.clear_rows()
        self.draw()
        self.save_btn.config(state="disabled")
        self.update_count()

    def update_count(self) -> None:
        n = self.state["since_training"]
        self.count.config(text=f"New photos: {n} / {PHOTOS_PER_TRAINING}")
        ok = n >= PHOTOS_PER_TRAINING and not self.training
        self.train_btn.config(state="normal" if ok else "disabled")

    def train(self) -> None:
        if not messagebox.askyesno("Train", "Training takes about 30-40 minutes.\n"
                                   "Keep this window open. Start now?"):
            return
        self.training = True
        self.update_count()
        self.status.config(text="Training...")
        self.log.delete("1.0", "end")
        cmd = [sys.executable, "-u", str(ROOT / "training" / "train_digits.py"),
               "--steps", str(TRAIN_STEPS)]

        def work():
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, errors="replace")
            for line in proc.stdout:
                if "warn" in line.lower() or "quantize" in line:
                    continue
                self.root.after(0, self.log_line, line)
            self.root.after(0, self.training_done, proc.wait())

        threading.Thread(target=work, daemon=True).start()

    def log_line(self, line: str) -> None:
        self.log.insert("end", line)
        self.log.see("end")

    def training_done(self, code: int) -> None:
        self.training = False
        if code == 0:
            self.state["since_training"] = 0
            STATE_FILE.write_text(json.dumps(self.state))
            self.status.config(text="Training finished")
            saved = "  saved " in self.log.get("1.0", "end")
            messagebox.showinfo("Training finished",
                                "New model saved: it names the test photos' digits better."
                                if saved else
                                "The new model was not better on the test photos, "
                                "so the old one is kept. Add more photos and train again.")
        else:
            self.status.config(text="Training failed: see the log below")
        self.update_count()


def main() -> None:
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    TrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
