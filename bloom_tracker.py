"""Bloom Heat Number OCR & Furnace Entry Tracking - desktop console.

Run:  python bloom_tracker.py        (F11 = full screen, double-click a camera = enlarge)

The COUNT BLOOMS button (top right) opens a page that counts blooms passing on the conveyor in an
uploaded video (or live camera): drag on the video to draw a count area, every new bloom coming into
it adds one (conveyor_counts.csv). RESET COUNT starts again at 0.

Settings live in tracker_config.json:
  * database  - MySQL login. If the 'bloom_tracking' database does not exist yet
                it is created from database/schema.sql on first start. If MySQL
                cannot be reached the console runs in DEMO mode without saving.
  * cameras   - "source" empty = simulated view; a USB index ("0", "1") or an
                RTSP / HTTP URL shows the real camera.
"""
import csv
import json
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pymysql
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QIcon, QImage, QPixmap, QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QPushButton, QScrollArea,
                               QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "tracker_config.json"
SCHEMA = ROOT / "database" / "schema.sql"
CONVEYOR_CSV = ROOT / "conveyor_counts.csv"
ZONE_FILE = ROOT / "conveyor_zone.json"
VIDEO_TYPES = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".3gp")

# Designs. Each one differs in colours AND look:
#   pal    page, card, inner box, line, text, quiet text, accent, dark accent
#   grad   gradient (left, middle, right) for the header band, the count card and big buttons
#   head   "white" bar, colour "band" or dark "navy" bar on top
#   tiles  number cards: "icon" (white with an icon box), "filled" (colour gradient), "outline" (colour edge)
#   radius corner roundness, shadow soft shadow (True) or thin line (False)
#   cams   camera colours (Lift-1, Lift-2, furnaces); multi = each number card its own colour (else the accent)
#   optional: vivid = strong card colours, scene "real" = camera-like pictures, thead = table header colours
# The chosen one is kept as "theme" in tracker_config.json; the Design button in the header switches it.
THEMES = {
    "Industrial": dict(pal=("#e8eef6", "#ffffff", "#f3f6fb", "#d9e2ee", "#13213b", "#5d6b85", "#1e6fd9", "#1559b5"),
                       grad=("#1e5bd8", "#2a74e6", "#3b8cf0"), head="navy", tiles="filled", radius=12, shadow=True,
                       cams=("#0f8a7e", "#0f8a7e", "#e8730c"), multi=True, vivid=True, scene="real",
                       thead=("#1d4e75", "#ffffff")),
    "Navy": dict(pal=("#f4f6fa", "#ffffff", "#f6f8fc", "#e6eaf2", "#24324f", "#7482a0", "#4a7bd6", "#3a66b8"),
                 grad=("#5585dc", "#6b97e4", "#86acec"),
                 head="white", tiles="icon", radius=14, shadow=True, cams=("#e6a447", "#5b8def", "#e27585"), multi=True),
    "Aurora": dict(pal=("#f6f4fb", "#ffffff", "#f4f1fb", "#e7e2f4", "#2a2342", "#776f92", "#8b6cf0", "#6d4fd1"),
                   grad=("#7c6cf0", "#a66be8", "#e57fb3"),
                   head="band", tiles="filled", radius=20, shadow=True, cams=("#a78bfa", "#e98fbf", "#f2a37a"), multi=True),
    "Emerald": dict(pal=("#f2f7f5", "#ffffff", "#f1f6f4", "#dce9e3", "#1f3a31", "#6c8a80", "#1f9d74", "#177a5a"),
                    grad=("#1f9d74", "#2bb38a", "#58c9a4"),
                    head="white", tiles="outline", radius=10, shadow=False, cams=("#d9a93a", "#2bb38a", "#e07a5f"), multi=False),
    "Sunset": dict(pal=("#fdf7f1", "#ffffff", "#fbf1e8", "#f1e1d3", "#3d2a22", "#94796b", "#ef8a4b", "#cf682c"),
                   grad=("#f6a85d", "#f08a6b", "#e46f97"),
                   head="band", tiles="filled", radius=22, shadow=True, cams=("#f6a85d", "#e46f97", "#f08a6b"), multi=True),
    "Ocean": dict(pal=("#f1f8fb", "#ffffff", "#eef6fa", "#d8e9f1", "#173a4a", "#66879a", "#1597b8", "#0f7894"),
                  grad=("#16a3c4", "#2bb7c9", "#5fd0d1"),
                  head="white", tiles="icon", radius=16, shadow=True, cams=("#2bb7c9", "#4f86d8", "#f2a65a"), multi=True),
    "Royal": dict(pal=("#f6f4fa", "#ffffff", "#f3f0f9", "#e5def2", "#2c2045", "#7a6d96", "#7450c8", "#5a3aa6"),
                  grad=("#6b46c1", "#8a5fd6", "#b583e6"),
                  head="white", tiles="filled", radius=12, shadow=True, cams=("#e2b64a", "#8a5fd6", "#e5799b"), multi=False),
    "Lime": dict(pal=("#f4f5f4", "#ffffff", "#f4f5f5", "#e2e4e4", "#1f2326", "#737a80", "#6fa514", "#557f0e"),
                 grad=("#7cb518", "#97c93a", "#b5d96a"),
                 head="white", tiles="outline", radius=6, shadow=False, cams=("#7cb518", "#3aa0d8", "#f2a33a"), multi=True),
    "Crimson": dict(pal=("#faf5f5", "#ffffff", "#f7f0f0", "#ecdede", "#2a1d1f", "#836a6d", "#d23a4f", "#ac2a3d"),
                    grad=("#c8304a", "#dd4a5e", "#ef7080"),
                    head="band", tiles="icon", radius=8, shadow=True, cams=("#d23a4f", "#4a5d85", "#f0a04b"), multi=True),
    "Forest": dict(pal=("#f6f3ec", "#fffdf8", "#f3efe5", "#e5dece", "#2c3a2a", "#7d8571", "#4f7a3a", "#3d612c"),
                   grad=("#4f7a3a", "#6b9150", "#93ae6b"),
                   head="white", tiles="icon", radius=14, shadow=True, cams=("#c9a45c", "#6b9150", "#c56b4a"), multi=True),
    "Candy": dict(pal=("#f3f7fd", "#ffffff", "#eef4fc", "#dbe6f5", "#22344f", "#7488a6", "#5b9be6", "#3f7fcc"),
                  grad=("#7fb6ef", "#9fa8f1", "#c69ded"),
                  head="band", tiles="filled", radius=24, shadow=True, cams=("#5b9be6", "#b392f0", "#f2a6a0"), multi=True),
    "Amber": dict(pal=("#f7f7f5", "#ffffff", "#f5f5f2", "#e4e4df", "#1d1d1b", "#76766f", "#e0a10a", "#9a6c00"),
                  grad=("#f2b51d", "#f5c445", "#f8d778"),
                  head="white", tiles="outline", radius=4, shadow=False, cams=("#e0a10a", "#5a6472", "#e2654f"), multi=False),
}
BG = SURFACE = SURFACE2 = BORDER = TEXT = MUTED = GOLD = GOLD2 = ""   # filled in by apply_theme()
ON_ACCENT = "#ffffff"                                                # text on a coloured tag or button
HEAD_GRAD = ("", "", "")
HEAD_MODE, TILE_MODE, RADIUS, SHADOW, CAMS, MULTI = "white", "icon", 14, True, ("", "", ""), True
VIVID, SCENE, THEAD = False, "soft", None
# strong card colours for designs with vivid=True
VIVID_COLS = {"#5b8def": "#1e63d6", "#3f9e6a": "#16a34a", "#d4962e": "#f08a12", "#dc6464": "#e0303a",
              "#9583d6": "#7b4fd8", "#ef8a4c": "#f36b16"}
PANEL_TITLES = []   # (label, title, icon, on colour card) - redrawn when the design changes
ICON_FONTS = ["Segoe Fluent Icons", "Segoe MDL2 Assets"]
FIRE, CYAN, WARN = "#ef8a4c", "#4fa6d8", "#d4962e"
GREEN, RED, VIOLET, PINK = "#3f9e6a", "#dc6464", "#9583d6", "#d77aa5"
BLUE = "#5b8def"
TITLE_FONTS = ["Segoe UI Semibold", "Segoe UI"]
HUD_FONTS = ["Bahnschrift", "Segoe UI"]
CHALK_FONTS = ["Segoe Print", "Comic Sans MS"]
DEMO_HEATS = ["H7236", "H7237", "H7240"]
FLOW = ["PLC Trigger", "Camera Images", "OCR", "Heat DB Check", "Manual Review", "Serial & Archive",
        "Furnace / Gate", "Reports"]
SIM_W, SIM_H = 480, 270


def font(families, px, weight=QFont.Bold, spacing=0.0):
    f = QFont()
    f.setFamilies(families)
    f.setPixelSize(max(1, int(px)))
    f.setWeight(weight)
    if spacing:
        f.setLetterSpacing(QFont.AbsoluteSpacing, spacing)
    return f


def qc(hex_color, alpha=255):
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


def card(p, r, radius=None, fill=None):
    """Card in the design's style: soft shadow under it, or a thin line round it."""
    radius = RADIUS if radius is None else radius
    p.setPen(Qt.NoPen)
    if SHADOW:
        for i, a in ((6, 6), (4, 9), (2, 12)):
            p.setBrush(QColor(30, 45, 80, a))
            p.drawRoundedRect(r.adjusted(-i / 2, -i / 4, i / 2, i), radius + i / 2, radius + i / 2)
    else:
        p.setPen(QPen(QColor(BORDER), 1))
    p.setBrush(fill if fill is not None else QColor(SURFACE))
    p.drawRoundedRect(r, radius, radius)
    p.setPen(Qt.NoPen)


def apply_theme(name):
    """Make design `name` the current colours (unknown name = the first design)."""
    global BG, SURFACE, SURFACE2, BORDER, TEXT, MUTED, GOLD, GOLD2, HEAD_GRAD
    global HEAD_MODE, TILE_MODE, RADIUS, SHADOW, CAMS, MULTI, VIVID, SCENE, THEAD
    name = name if name in THEMES else next(iter(THEMES))
    d = THEMES[name]
    BG, SURFACE, SURFACE2, BORDER, TEXT, MUTED, GOLD, GOLD2 = d["pal"]
    HEAD_GRAD, HEAD_MODE, TILE_MODE = d["grad"], d["head"], d["tiles"]
    RADIUS, SHADOW, CAMS, MULTI = d["radius"], d["shadow"], d["cams"], d["multi"]
    VIVID, SCENE, THEAD = d.get("vivid", False), d.get("scene", "soft"), d.get("thead")
    return name


def cam_col(cam):
    """A camera's colour in the current design: Lift-1, Lift-2, furnaces."""
    return CAMS[0 if cam["where"] == "LIFT-1" else 1 if cam["where"] == "LIFT-2" else 2]


# ---------------------------------------------------------------- data ----
@dataclass
class Bloom:
    true_heat: str
    heat: str
    conf: int
    valid: str                      # MATCH / MISMATCH / LOW_CONFIDENCE / NOT_FOUND
    seed: int = field(default_factory=lambda: random.randrange(100000))
    sn: str = ""
    gate_key: str = ""              # "1A" = Furnace-1 Gate A
    furnace: str = "-"
    time: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    db_id: int | None = None
    review_id: int | None = None


@dataclass
class Stage:
    bloom: Bloom
    t0: float = field(default_factory=time.time)
    counted: bool = False


class Db:
    """Thin MySQL layer. Every call is a no-op when MySQL is not reachable."""

    def __init__(self, cfg):
        self.conn, self.error, self.lock = None, "", threading.Lock()
        try:
            self.conn = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)), user=cfg["user"],
                                        password=cfg["password"], autocommit=True, connect_timeout=3,
                                        charset="utf8mb4")
            with self.conn.cursor() as c:
                c.execute("SHOW DATABASES LIKE %s", (cfg["database"],))
                if not c.fetchone():
                    self._create_schema(c)
            self.conn.select_db(cfg["database"])
        except Exception as e:      # wrong password, server down ...
            self.conn, self.error = None, str(e)

    @staticmethod
    def _create_schema(cur):
        lines = [l for l in SCHEMA.read_text(encoding="utf-8").splitlines() if not l.strip().startswith("--")]
        for stmt in "\n".join(lines).split(";"):
            if stmt.strip():
                cur.execute(stmt)

    @property
    def online(self):
        return self.conn is not None

    def _run(self, sql, args=(), fetch=False):
        if not self.conn:
            return None
        try:
            with self.lock, self.conn.cursor() as c:
                c.execute(sql, args)
                return c.fetchall() if fetch else c.lastrowid
        except Exception as e:
            print("DB error:", e)
            return None

    def heats(self):
        return [r[0] for r in self._run("SELECT heat_number FROM heat_master", fetch=True) or []]

    def today_counts(self):
        rows = self._run("SELECT furnace_name, gate_name, entries_today FROM v_today_furnace_counts", fetch=True)
        return {f"{f[-1]}{g[-1]}": int(n) for f, g, n in rows or []}

    def recent(self):
        rows = self._run("""
            SELECT b.serial_no, COALESCE(b.final_heat_number, v.ocr_heat_number), v.best_confidence, v.result,
                   f.furnace_name, g.gate_name, DATE_FORMAT(b.detected_at, '%%H:%%i:%%s')
            FROM blooms b
            LEFT JOIN heat_validations v ON v.bloom_id = b.bloom_id
            LEFT JOIN furnace_entries e ON e.bloom_id = b.bloom_id
            LEFT JOIN furnaces f ON f.furnace_id = e.furnace_id
            LEFT JOIN furnace_gates g ON g.gate_id = e.gate_id
            ORDER BY b.bloom_id DESC LIMIT 30""", fetch=True) or []
        out = []
        for sn, heat, conf, result, fur, gate, t in rows:
            b = Bloom(heat or "?", heat or "?", int(conf or 0), "MATCH" if sn else (result or "MISMATCH"))
            b.sn, b.time = sn or "", t
            b.furnace = f"{fur} / {gate}" if fur else "-"
            out.append(b)
        return out

    def save_bloom(self, b, seq):
        ok = b.valid == "MATCH"
        bid = self._run("INSERT INTO blooms (sequence_no, station_id, final_heat_number, status) VALUES (%s, 2, %s, %s)",
                        (seq, b.heat if ok else None, "VALIDATED" if ok else "IN_REVIEW"))
        if bid:
            self._run("INSERT INTO heat_validations (bloom_id, ocr_heat_number, result, best_confidence) "
                      "VALUES (%s, %s, %s, %s)", (bid, b.heat, b.valid, b.conf))
        return bid

    def set_serial(self, b, status):
        if b.db_id:
            self._run("UPDATE blooms SET serial_no=%s, final_heat_number=%s, status=%s WHERE bloom_id=%s",
                      (b.sn, b.heat, status, b.db_id))

    def add_review(self, b):
        if b.db_id:
            reason = "MISMATCH" if b.valid == "MISMATCH" else "LOW_CONFIDENCE" if b.valid == "LOW_CONFIDENCE" else "NOT_FOUND"
            b.review_id = self._run("INSERT INTO manual_reviews (bloom_id, reason, ocr_value) VALUES (%s, %s, %s)",
                                    (b.db_id, reason, b.heat))

    def close_review(self, b, decision):
        if b.review_id:
            self._run("UPDATE manual_reviews SET decision=%s, corrected_value=%s, reviewed_at=NOW() WHERE review_id=%s",
                      (decision, b.true_heat if decision != "REJECTED" else None, b.review_id))
        if decision == "REJECTED" and b.db_id:
            self._run("UPDATE blooms SET status='REJECTED' WHERE bloom_id=%s", (b.db_id,))

    def add_entry(self, b, cam_code):
        if not b.db_id:
            return True
        ok = self._run("""
            INSERT INTO furnace_entries (bloom_id, furnace_id, gate_id, heat_number, verified_by_gate_camera, gate_camera_id)
            SELECT %s, g.furnace_id, g.gate_id, %s, 1, (SELECT camera_id FROM cameras WHERE camera_code=%s)
            FROM furnace_gates g WHERE g.furnace_id=%s AND g.gate_name=%s""",
                       (b.db_id, b.heat, cam_code, int(b.gate_key[0]), "Gate " + b.gate_key[1]))
        self._run("UPDATE blooms SET status='IN_FURNACE' WHERE bloom_id=%s", (b.db_id,))
        return ok is not None

    def add_alarm(self, kind, sev, msg, b=None):
        self._run("INSERT INTO alarms (alarm_type, severity, message, bloom_id) VALUES (%s, %s, %s, %s)",
                  (kind, sev, msg, b.db_id if b else None))


# -------------------------------------------------------------- engine ----
class Engine(QObject):
    """Drives the line: PLC trigger -> lift cameras -> OCR -> heat check -> furnace gate."""
    changed = Signal()

    def __init__(self, db, cameras):
        super().__init__()
        self.db, self.cameras = db, cameras
        self.blooms, self.reviews, self.alarms = [], [], []
        self.gates = {"1A": 0, "1B": 0, "2A": 0, "2B": 0}
        self.stage = {"L1": None, "L2": None, "F1": None, "F2": None}
        self.step = self.active = 0
        self.serial = self.seq = 120
        self.heats = db.heats() or DEMO_HEATS
        if db.online:
            self.gates.update(db.today_counts())
            self.blooms = db.recent()
            self.alarm("i", None, "System started · MySQL connected")
        else:
            for _ in range(6):
                b = Bloom(*self._pick_heat(), conf=random.randint(88, 99), valid="MATCH")
                self.place(b)
                self.gates[b.gate_key] += 1
                self.blooms.insert(0, b)
            self.alarm("w", None, "MySQL not connected — running in DEMO mode")
        self.cycle_timer = QTimer(self, interval=800, timeout=self.cycle)
        self.cycle_timer.start()

    def _pick_heat(self):
        h = random.choice(self.heats)
        return h, h

    def new_bloom(self):
        heat = random.choice(self.heats)
        conf = random.randint(60, 99)
        misread = random.random() < 0.12
        read = heat[:-1] + "?" if misread else heat
        if misread:
            valid = "MISMATCH"
        elif conf < 75:
            valid = "LOW_CONFIDENCE"
        else:
            valid = "MATCH" if read in self.heats else "NOT_FOUND"
        return Bloom(heat, read, conf, valid)

    def alarm(self, sev, kind, msg, b=None):
        self.alarms.insert(0, (sev, msg, datetime.now().strftime("%H:%M:%S")))
        del self.alarms[30:]
        if kind:
            self.db.add_alarm(kind, {"c": "CRITICAL", "w": "WARNING", "i": "INFO"}[sev], msg, b)

    def place(self, b, status="VALIDATED"):
        b.gate_key = random.choice(list(self.gates))
        if b.db_id:
            b.sn = f"S/N {b.db_id:06d}"
        else:
            self.serial += 1
            b.sn = f"S/N {self.serial:06d}"
        b.furnace = f"Furnace-{b.gate_key[0]} / Gate {b.gate_key[1]}"
        self.db.set_serial(b, status)

    def count(self, b):
        cam = next(c["id"] for c in self.cameras if c.get("furnace") == int(b.gate_key[0]))
        if self.db.add_entry(b, cam):
            self.gates[b.gate_key] += 1
        else:
            self.alarm("c", "DUPLICATE_ENTRY", f"Duplicate furnace entry blocked: {b.sn}", b)

    def enter_furnace(self, b):
        slot = "F" + b.gate_key[0]
        prev = self.stage[slot]
        if prev and not prev.counted:
            self.count(prev.bloom)
        self.stage[slot] = Stage(b)

    def cycle(self):
        self.active = self.step
        self.step = (self.step + 1) % len(FLOW)
        if self.step != 1:
            return
        b = self.new_bloom()
        self.seq += 1
        self.stage["L1"] = Stage(b)
        QTimer.singleShot(1600, lambda: self._move(b, "L1", "L2"))
        QTimer.singleShot(3200, lambda: self._move(b, "L2", None))
        QTimer.singleShot(4200, lambda: self._decide(b))

    def _move(self, b, src, dst):
        if self.stage[src] and self.stage[src].bloom is b:
            self.stage[src] = None
        if dst:
            self.stage[dst] = Stage(b)

    def _decide(self, b):
        self.blooms.insert(0, b)
        del self.blooms[60:]
        b.db_id = self.db.save_bloom(b, self.seq)
        if b.valid == "MATCH":
            self.place(b)
            QTimer.singleShot(1700, lambda: self.enter_furnace(b))
        else:
            self.reviews.append(b)
            self.db.add_review(b)
            kind = "HEAT_MISMATCH" if b.valid in ("MISMATCH", "NOT_FOUND") else "OCR_LOW_CONF"
            text = "Heat mismatch" if kind == "HEAT_MISMATCH" else "Low OCR confidence"
            self.alarm("w", kind, f'{text}: read "{b.heat}" ({b.conf}%)', b)
        self.changed.emit()

    def tick(self):
        for slot in ("F1", "F2"):
            st = self.stage[slot]
            if not st:
                continue
            p = (time.time() - st.t0) / 2.0
            if p >= 0.55 and not st.counted:
                st.counted = True
                self.count(st.bloom)
                self.changed.emit()
            if p >= 1:
                self.stage[slot] = None

    def approve(self, b):
        self.reviews.remove(b)
        b.heat, b.valid = b.true_heat, "MATCH"
        self.db.close_review(b, "CORRECTED")
        self.place(b, "APPROVED")
        self.enter_furnace(b)
        self.alarm("i", None, f"Review approved: {b.heat} → {b.sn}")
        self.changed.emit()

    def reject(self, b):
        self.reviews.remove(b)
        self.db.close_review(b, "REJECTED")
        self.alarm("c", "HEAT_MISMATCH", f'Bloom rejected by reviewer (OCR read "{b.heat}")', b)
        self.changed.emit()


class Capture(threading.Thread):
    """Reads a real camera in the background; reconnects if the stream drops."""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = int(source) if str(source).isdigit() else source
        self.frame = None
        self.start()

    def run(self):
        while True:
            cap = cv2.VideoCapture(self.source)
            while cap.isOpened():
                ok, f = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                h, w, _ = rgb.shape
                self.frame = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            cap.release()
            self.frame = None
            time.sleep(2)


# ------------------------------------------------------- camera drawing ----
def draw_frame(p, img, W):
    """Real camera frame, cropped to fill the view."""
    s = max(W / img.width(), SIM_H / img.height())
    w, h = img.width() * s, img.height() * s
    p.drawImage(QRectF((W - w) / 2, (SIM_H - h) / 2, w, h), img)


def draw_sim_bg(p, cam, W):
    """Light background in the camera's colour, with a fine dot grid like a viewfinder."""
    H, col = SIM_H, cam_col(cam)
    p.fillRect(QRectF(0, 0, W, H), Qt.white)
    g = QLinearGradient(0, 0, W, H)
    g.setColorAt(0, qc(col, 30))
    g.setColorAt(1, qc(col, 6))
    p.fillRect(QRectF(0, 0, W, H), g)
    p.setPen(Qt.NoPen)
    p.setBrush(qc(col, 34))
    for y in range(18, H, 24):
        for x in range(18, int(W), 24):
            p.drawEllipse(QPointF(x, y), 1.2, 1.2)


def draw_cam_icon(p, cx, cy, col):
    """Round badge in the camera's colour with a white camera drawn in it."""
    p.save()
    p.translate(cx, cy)
    p.scale(1.5, 1.5)
    cx = cy = 0
    g = QLinearGradient(cx - 34, cy - 34, cx + 34, cy + 34)
    g.setColorAt(0, QColor(col).lighter(125))
    g.setColorAt(1, QColor(col))
    p.setPen(Qt.NoPen)
    p.setBrush(qc(col, 40))
    p.drawEllipse(QPointF(cx, cy), 44, 44)
    p.setBrush(g)
    p.drawEllipse(QPointF(cx, cy), 34, 34)
    p.setBrush(Qt.white)
    p.drawRoundedRect(QRectF(cx - 17, cy - 9, 34, 22), 5, 5)
    p.drawRoundedRect(QRectF(cx - 7, cy - 14, 14, 7), 2, 2)
    p.setBrush(QColor(col))
    p.drawEllipse(QPointF(cx, cy + 2), 7, 7)
    p.setBrush(Qt.white)
    p.drawEllipse(QPointF(cx, cy + 2), 3, 3)
    p.restore()


def draw_rollers(p, W):
    """Camera-like view of the lift: dark bay with steel rollers across the bottom."""
    H = SIM_H
    g = QLinearGradient(0, 0, 0, H)
    g.setColorAt(0, QColor("#4a5058"))
    g.setColorAt(.5, QColor("#2b3036"))
    g.setColorAt(1, QColor("#1a1d21"))
    p.fillRect(QRectF(0, 0, W, H), g)
    lamp = QRadialGradient(W / 2, -30, W * .55)
    lamp.setColorAt(0, QColor(255, 236, 200, 70))
    lamp.setColorAt(1, QColor(255, 236, 200, 0))
    p.fillRect(QRectF(0, 0, W, H), lamp)
    p.setPen(Qt.NoPen)
    for i, y in enumerate(range(120, H + 10, 24)):     # rollers, wider towards the camera
        h = 12 + i * 1.6
        rg = QLinearGradient(0, y, 0, y + h)
        rg.setColorAt(0, QColor("#8a9098"))
        rg.setColorAt(.45, QColor("#40454c"))
        rg.setColorAt(1, QColor("#1c1f23"))
        p.setBrush(rg)
        p.drawRoundedRect(QRectF(-10, y, W + 20, h), h / 2, h / 2)
    for x in (0, W - 22):                               # side frames
        fg = QLinearGradient(x, 0, x + 22, 0)
        fg.setColorAt(0, QColor("#30353b"))
        fg.setColorAt(1, QColor("#15181b"))
        p.fillRect(QRectF(x, 0, 22, H), fg)


def draw_furnace(p, W, doors, gates, fn, st):
    """Camera-like view of the furnace front: dark wall with two glowing doors and their counts."""
    H = SIM_H
    p.fillRect(QRectF(0, 0, W, H), QColor("#2a221e"))
    p.setPen(QPen(QColor("#3a2f29"), 1.5))
    for i in range(12):
        p.drawLine(QPointF(0, i * 24), QPointF(W, i * 24))
        for x in range(-40 + (i % 2) * 30, int(W), 60):
            p.drawLine(QPointF(x, i * 24), QPointF(x, i * 24 + 24))
    b = st.bloom if st else None
    for gn, dx in doors.items():
        r = QRectF(dx + 6, 44, 180, 158)
        glow = QRadialGradient(r.center().x(), r.bottom() + 40, 260)
        glow.setColorAt(0, QColor(255, 150, 40, 110))
        glow.setColorAt(1, QColor(255, 150, 40, 0))
        p.fillRect(QRectF(0, 0, W, H), glow)
        g = QRadialGradient(r.center().x(), r.bottom() - 10, 190)
        g.setColorAt(0, QColor(255, 250, 200, int(235 + random.random() * 20)))
        g.setColorAt(.35, QColor("#ffc233"))
        g.setColorAt(.7, QColor("#f0650e"))
        g.setColorAt(1, QColor("#7a2008"))
        p.setPen(QPen(QColor("#15100d"), 6))
        p.setBrush(g)
        p.drawRoundedRect(r, 6, 6)
        hit = b and b.gate_key[1] == gn and st.counted
        if hit:
            p.setPen(QPen(QColor(GREEN), 4))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-5, -5, 5, 5), 9, 9)
        tag = QRectF(r.center().x() - 70, 8, 140, 32)      # "GATE A: 2" above the door
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 120))
        p.drawRoundedRect(tag, 16, 16)
        p.setPen(Qt.white)
        p.setFont(font(HUD_FONTS, 20, QFont.Bold, 1))
        p.drawText(tag, Qt.AlignCenter, f"GATE {gn}: {gates[f'{fn}{gn}']}")
        if hit:
            plus = QRectF(r.right() - 58, r.y() - 6, 64, 32)
            p.setBrush(QColor(GREEN))
            p.drawRoundedRect(plus, 16, 16)
            p.setPen(Qt.white)
            p.drawText(plus, Qt.AlignCenter, "+1")


def draw_lift(p, cam, st, frame, W):
    H, rear, col = SIM_H, cam.get("rear", False), cam_col(cam)
    if frame is not None:
        draw_frame(p, frame, W)
    elif SCENE == "real":
        draw_rollers(p, W)
    else:
        draw_sim_bg(p, cam, W)
    if not st:
        if frame is None and SCENE == "real":
            p.setFont(font(HUD_FONTS, 22, QFont.Bold, 1))
            tw = p.fontMetrics().horizontalAdvance("WAITING FOR BLOOM") + 40
            tag = QRectF(W / 2 - tw / 2, 50, tw, 40)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 130))
            p.drawRoundedRect(tag, 20, 20)
            p.setPen(Qt.white)
            p.drawText(tag, Qt.AlignCenter, "WAITING FOR BLOOM")
        elif frame is None:
            draw_cam_icon(p, W / 2, H / 2 - 40, col)
            p.setPen(QColor(TEXT))
            p.setFont(font(HUD_FONTS, 32, QFont.Bold, .5))
            p.drawText(QRectF(0, H / 2 + 34, W, 40), Qt.AlignCenter, "Waiting for bloom")
            p.setPen(QColor(MUTED))
            p.setFont(font(HUD_FONTS, 20, QFont.DemiBold, .5))
            p.drawText(QRectF(0, H / 2 + 74, W, 28), Qt.AlignCenter, "Lift idle  ·  PLC ready")
        return "Idle", ""

    b, age = st.bloom, time.time() - st.t0
    s = 150
    x, y = W / 2 - s / 2, H / 2 - s / 2 + 22
    if frame is None:
        y += (1 - min(1, age / .45)) * H * .7          # bloom rising on the lift
        rnd = random.Random(b.seed + (7 if rear else 0))
        card(p, QRectF(x, y, s, s), 12, QColor("#5d6268"))
        fg = QLinearGradient(x, y, x + s, y + s)
        fg.setColorAt(0, QColor("#8f959b" if not rear else "#7d8288"))
        fg.setColorAt(1, QColor("#4f545a"))
        p.setBrush(fg)
        p.drawRoundedRect(QRectF(x, y, s, s), 12, 12)
        for _ in range(60):                           # rust specks
            p.setBrush(QColor(150 + int(rnd.random() * 60), 70 + int(rnd.random() * 30), 30, int((.12 + rnd.random() * .25) * 255)))
            r = 1 + rnd.random() * 3.5
            p.drawEllipse(QPointF(x + 6 + rnd.random() * (s - 12), y + 6 + rnd.random() * (s - 12)), r, r)
        p.save()
        p.translate(W / 2, y + s / 2)
        p.rotate((rnd.random() - .5) * 10)
        p.setFont(font(CHALK_FONTS, 38))
        p.setPen(QColor(250, 250, 244, 245))
        p.drawText(QRectF(-s / 2 - 20, -30, s + 40, 60), Qt.AlignCenter, b.true_heat)
        p.restore()

    roi = QRectF(x - 10, y - 10, s + 20, s + 20)
    if age < .9:                                      # capture + scan sweep
        sy = y + age / .9 * s
        g = QLinearGradient(0, sy - 14, 0, sy + 2)
        g.setColorAt(0, qc(col, 0))
        g.setColorAt(1, qc(col, 150))
        p.fillRect(QRectF(x - 10, sy - 14, s + 20, 16), g)
        p.setPen(QPen(QColor(col), 2.5, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(roi, 14, 14)
        return "Capturing…", "hot"
    ok = b.valid == "MATCH"
    res = QColor(GREEN if ok else RED)
    conf = max(50, b.conf - 3) if rear else b.conf
    p.setPen(QPen(res, 3))
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(roi, 14, 14)
    label = f"{'✓' if ok else '!'}  {b.heat}  ·  {conf}%"
    p.setFont(font(HUD_FONTS, 20, QFont.Bold, .5))
    lw = p.fontMetrics().horizontalAdvance(label) + 32
    tag = QRectF(W / 2 - lw / 2, y - 48, lw, 32)
    p.setPen(Qt.NoPen)
    p.setBrush(res)
    p.drawRoundedRect(tag, 13, 13)
    p.setPen(Qt.white)
    p.drawText(tag, Qt.AlignCenter, label)
    return f"OCR {b.heat} ({conf}%)", "hot" if ok else "warn"


def draw_gate(p, cam, st, frame, gates, W):
    H, fn = SIM_H, cam["furnace"]
    off = (W - SIM_W) / 2
    doors = {"A": 36 + off, "B": 252 + off}           # left edge of each gate card (192 wide)
    b = st.bloom if st else None
    pr = min(1.0, (time.time() - st.t0) / 2.0) if st else 0
    if frame is not None:
        draw_frame(p, frame, W)
        for gn, dx in doors.items():                  # live picture: just a count tag per gate
            tag = QRectF(dx + 35, 12, 100, 26)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 230))
            p.drawRoundedRect(tag, 13, 13)
            p.setPen(QColor("#ea580c"))
            p.setFont(font(HUD_FONTS, 15, QFont.Bold))
            p.drawText(tag, Qt.AlignCenter, f"{gn}: {gates[f'{fn}{gn}']}")
    elif SCENE == "real":
        draw_furnace(p, W, doors, gates, fn, st)
    else:
        draw_sim_bg(p, cam, W)
        for gn, dx in doors.items():                  # one glowing card per furnace gate
            r = QRectF(dx, 26, 192, 196)
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            g.setColorAt(0, QColor("#f7b27a"))
            g.setColorAt(.5, QColor("#f09a72"))
            g.setColorAt(1, QColor("#e5807c"))
            card(p, r, 18, g)
            glow = QRadialGradient(r.center().x(), r.bottom(), 120)
            glow.setColorAt(0, QColor(255, 247, 200, int(90 + random.random() * 50)))
            glow.setColorAt(1, QColor(255, 247, 200, 0))
            p.setBrush(glow)
            p.drawRoundedRect(r, 18, 18)
            hit = b and b.gate_key[1] == gn and st.counted
            if hit:
                p.setPen(QPen(Qt.white, 4))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), 21, 21)
            p.setPen(Qt.white)
            p.setFont(font(HUD_FONTS, 26, QFont.Bold, 1.5))
            p.drawText(r.adjusted(0, 12, 0, 0), Qt.AlignHCenter | Qt.AlignTop, "GATE " + gn)
            p.setFont(font(HUD_FONTS, 86, QFont.Bold))
            p.drawText(r.adjusted(0, 8, 0, 8), Qt.AlignCenter, str(gates[f"{fn}{gn}"]))
            p.setPen(QColor(255, 255, 255, 230))
            p.setFont(font(HUD_FONTS, 19, QFont.Bold, .5))
            p.drawText(r.adjusted(0, 0, 0, -12), Qt.AlignHCenter | Qt.AlignBottom, "entries today")
            if hit:
                plus = QRectF(r.right() - 58, r.y() - 6, 64, 32)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(GREEN))
                p.drawRoundedRect(plus, 13, 13)
                p.setPen(Qt.white)
                p.setFont(font(HUD_FONTS, 20, QFont.Bold))
                p.drawText(plus, Qt.AlignCenter, "+1")
    idle = f"A: {gates[f'{fn}A']}  ·  B: {gates[f'{fn}B']}"
    if not st:
        return idle, ""
    if pr < .85:                                      # the bloom slides up into its gate
        cx = doors[b.gate_key[1]] + 96
        by = 252 - pr / .85 * 30
        p.setFont(font(HUD_FONTS, 19, QFont.Bold, .5))
        bw = p.fontMetrics().horizontalAdvance(b.heat) + 34
        pill_r = QRectF(cx - bw / 2, by - 16, bw, 32)
        card(p, pill_r, 16, QColor("#475569"))
        p.setPen(Qt.white)
        p.drawText(pill_r, Qt.AlignCenter, b.heat)
    return f"Gate {b.gate_key[1]} · {b.heat} {'counted ✔' if st.counted else 'entering…'}", "hot"


def draw_hud(p, cam, W):
    """Thin viewfinder corners in the camera's colour."""
    H = SIM_H
    p.setPen(QPen(qc(cam_col(cam), 170), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    L, m = 16, 10
    for x, y, dx, dy in ((m, m, 1, 1), (W - m, m, -1, 1), (m, H - m, 1, -1), (W - m, H - m, -1, -1)):
        p.drawPolyline([QPointF(x, y + dy * L), QPointF(x, y), QPointF(x + dx * L, y)])


# ------------------------------------------------------------- widgets ----
class CameraTile(QWidget):
    doubleClicked = Signal(object)

    def __init__(self, cam, engine):
        super().__init__()
        self.cam, self.engine = cam, engine
        self.capture = Capture(cam["source"]) if str(cam.get("source", "")).strip() else None
        self.setMinimumSize(240, 160)

    def mouseDoubleClickEvent(self, e):
        self.doubleClicked.emit(self)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        r = QRectF(self.rect()).adjusted(5, 4, -5, -8)
        frame = self.capture.frame if self.capture else None
        st = self.engine.stage[self.cam["slot"]]
        card(p, r)

        # video area (inset in the card), scaled from the 480x270 drawing space
        top, bottom = 34, 28
        vid = QRectF(r.x() + 8, r.y() + top, r.width() - 16, r.height() - top - bottom)
        clip = QPainterPath()
        clip.addRoundedRect(vid, max(3, RADIUS - 5), max(3, RADIUS - 5))
        p.save()
        p.setClipPath(clip)
        p.fillRect(vid, QColor(SURFACE2))
        # fixed 270 px drawing height; the width stretches so the view fills the tile
        s = vid.height() / SIM_H
        W = vid.width() / s
        if W < SIM_W:
            s, W = vid.width() / SIM_W, SIM_W
        p.save()
        p.translate(vid.x(), vid.y() + (vid.height() - SIM_H * s) / 2)
        p.scale(s, s)
        p.setClipRect(QRectF(0, 0, W, SIM_H))
        if self.cam["type"] == "lift":
            text, cls = draw_lift(p, self.cam, st, frame, W)
        else:
            text, cls = draw_gate(p, self.cam, st, frame, self.engine.gates, W)
        draw_hud(p, self.cam, W)
        p.restore()
        p.restore()

        # title: a coloured badge with the camera id, then where it looks
        bar = QRectF(r.x(), r.y(), r.width(), top)
        p.save()
        tclip = QPainterPath()
        tclip.addRoundedRect(r, RADIUS, RADIUS)
        p.setClipPath(tclip)
        tg = QLinearGradient(bar.topLeft(), bar.topRight())
        tg.setColorAt(0, qc(cam_col(self.cam), 45))
        tg.setColorAt(1, qc(cam_col(self.cam), 0))
        p.fillRect(bar.adjusted(0, 0, 0, -4), tg)
        p.restore()
        p.setFont(font(HUD_FONTS, 12, QFont.Bold, .5))
        bw = p.fontMetrics().horizontalAdvance(self.cam["id"]) + 16
        badge = QRectF(bar.x() + 10, bar.center().y() - 10, bw, 20)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(cam_col(self.cam)))
        p.drawRoundedRect(badge, 6, 6)
        p.setPen(Qt.white)
        p.drawText(badge, Qt.AlignCenter, self.cam["id"])
        p.setPen(QColor(TEXT))
        p.setFont(font(HUD_FONTS, 14, QFont.Bold, .3))
        view = self.cam['view'].replace(" VIEW", "")
        title = self.cam['where'] if self.cam["type"] == "gate" else f"{self.cam['where']} · {view}"
        tr = bar.adjusted(bw + 18, 0, -64, 0)
        p.drawText(tr, Qt.AlignVCenter | Qt.AlignLeft, p.fontMetrics().elidedText(title, Qt.ElideRight, int(tr.width())))
        p.setFont(font(HUD_FONTS, 11, QFont.DemiBold, 1))
        p.setPen(QColor(RED) if int(time.time() * 2) % 2 else qc(RED, 90))
        p.drawText(bar.adjusted(0, 0, -12, 0), Qt.AlignVCenter | Qt.AlignRight, "● REC")
        # footer
        foot = QRectF(r.x(), r.bottom() - bottom, r.width(), bottom)
        p.setFont(font(HUD_FONTS, 12, QFont.Normal, .5))
        p.setPen(QColor(MUTED))
        live = "LIVE" if frame is not None else ("NO SIGNAL" if self.capture else "SIM")
        info_font = p.font()
        p.setFont(font(HUD_FONTS, 12, QFont.DemiBold, .5))
        tw = p.fontMetrics().horizontalAdvance(text) + 18   # status pill on the right; the info gets what is left
        st_col = QColor({"hot": GREEN, "warn": RED}.get(cls, GREEN if text == "Idle" else GOLD2))
        pill_r = QRectF(foot.right() - 12 - tw, foot.center().y() - 11, tw, 22)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(st_col.name(), 34))
        p.drawRoundedRect(pill_r, 11, 11)
        p.setPen(st_col)
        p.drawText(pill_r, Qt.AlignCenter, text)
        p.setFont(info_font)
        p.setPen(QColor(MUTED))
        room = int(foot.width() - tw - 36)
        p.drawText(foot.adjusted(12, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft,
                   p.fontMetrics().elidedText(f"{self.cam['info']} · {live}", Qt.ElideRight, max(0, room)))

        # green while working, red on a problem
        if cls:
            p.setPen(QPen(QColor({"hot": GREEN, "warn": RED}[cls]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r, RADIUS, RADIUS)


def glyph(p, rect, code, color, px):
    """Draw one icon from the Windows icon font."""
    p.setFont(font(ICON_FONTS, px, QFont.Normal))
    p.setPen(QColor(color))
    p.drawText(rect, Qt.AlignCenter, chr(code))


def glyph_icon(code, color="#ffffff", on_color=None, px=18):
    """The same icon as a QIcon, for a button (on_color = while the button is selected)."""
    icon = QIcon()
    for col, state in ((color, QIcon.Off), (on_color or color, QIcon.On)):
        pm = QPixmap(px * 2, px * 2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        glyph(p, QRectF(0, 0, px * 2, px * 2), code, col, px * 1.6)
        p.end()
        icon.addPixmap(pm, QIcon.Normal, state)
    return icon


def icon_box(p, x, y, code, color, size=40):
    """Rounded square tinted in `color` with its icon in the middle."""
    r = QRectF(x, y, size, size)
    p.setPen(Qt.NoPen)
    p.setBrush(qc(color, 30))
    p.drawRoundedRect(r, size * .27, size * .27)
    glyph(p, r, code, color, size * .5)


class Header(QWidget):
    """Bar on top: title and status chips on the left, page tabs and the Design menu on the right."""

    def __init__(self, engine, db):
        super().__init__()
        self.engine, self.db = engine, db
        self.setFixedHeight(104)
        self.tabs = []      # (button, icon code), placed from the right edge

    def add_tab(self, text, code, checkable=True):
        b = QPushButton("  " + text, self, objectName="tab", checkable=checkable)
        b.setIconSize(QSize(18, 18))
        b.setFixedHeight(42)
        b.setFont(font(HUD_FONTS, 15, QFont.Bold, .3))
        b.setCursor(Qt.PointingHandCursor)
        self.tabs.append((b, code))
        self.recolor()
        return b

    def recolor(self):
        """Tab icons in the design's colours (normal and selected)."""
        band = HEAD_MODE in ("band", "navy")
        for b, code in self.tabs:
            b.setIcon(glyph_icon(code, "#ffffff" if band else TEXT, GOLD2 if HEAD_MODE == "band" else "#ffffff"))

    def resizeEvent(self, ev):
        x = self.width() - 24
        for b, _ in reversed(self.tabs):
            b.adjustSize()
            b.setFixedWidth(b.sizeHint().width() + 28)
            x -= b.width()
            b.move(x, 22)
            x -= 10

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W, H = self.width(), self.height()
        band = HEAD_MODE in ("band", "navy")
        if HEAD_MODE == "navy":
            g = QLinearGradient(0, 0, W, H)
            g.setColorAt(0, QColor("#0b1a3a"))
            g.setColorAt(1, QColor("#16306a"))
            p.fillRect(self.rect(), g)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 10))
            p.drawEllipse(QPointF(W * .7, -60), 260, 160)
        elif band:
            g = QLinearGradient(0, 0, W, 0)
            for at, c in zip((0, .55, 1), HEAD_GRAD):
                g.setColorAt(at, QColor(c))
            p.fillRect(self.rect(), g)
        else:
            p.fillRect(self.rect(), QColor(SURFACE))
            p.fillRect(QRectF(0, H - 1, W, 1), QColor(BORDER))
        fg = QColor("#ffffff") if band else QColor(TEXT)

        p.setPen(QColor("#f5c242") if HEAD_MODE == "navy" else qc("#ffffff", 200) if band else QColor(MUTED))
        p.setFont(font(HUD_FONTS, 11, QFont.Bold, 2.5))
        p.drawText(QRectF(28, 12, W, 16), Qt.AlignLeft | Qt.AlignVCenter, "STEEL MELT SHOP  ·  REHEATING FURNACE LINE")
        p.setPen(fg)
        p.setFont(font(HUD_FONTS, min(26, W / 48), QFont.Bold, .3))
        if HEAD_MODE == "navy":                 # "OCR & Furnace Entry Tracking" in gold
            first = "Bloom Heat Number "
            p.drawText(QRectF(28, 28, W, 36), Qt.AlignLeft | Qt.AlignVCenter, first)
            p.setPen(QColor("#ffcc33"))
            p.drawText(QRectF(28 + p.fontMetrics().horizontalAdvance(first), 28, W, 36), Qt.AlignLeft | Qt.AlignVCenter,
                       "OCR & Furnace Entry Tracking")
        else:
            p.drawText(QRectF(28, 28, W, 36), Qt.AlignLeft | Qt.AlignVCenter, "Bloom Heat Number OCR & Furnace Entry Tracking")

        db_txt = "MySQL online" if self.db.online else "Database offline · demo"
        pills = [("PLC connected", GREEN, 0xE930), (f"{len(self.engine.cameras)} cameras", BLUE, 0xE722),
                 (db_txt, GREEN if self.db.online else WARN, 0xEE94),
                 (datetime.now().strftime("%d-%m-%Y   %H:%M:%S"), VIOLET, 0xE823)]
        solid = HEAD_MODE == "navy"             # white chips on the dark bar
        x = 28
        for t, c, code in pills:
            p.setFont(font(HUD_FONTS, 13, QFont.Bold, .5))
            w = p.fontMetrics().horizontalAdvance(t) + 42
            rr = QRectF(x, 68, w, 28)
            p.setPen(QPen(QColor(255, 255, 255, 90) if band and not solid else QColor(BORDER), 1))
            p.setBrush(QColor("#ffffff") if solid else QColor(255, 255, 255, 40) if band else QColor(SURFACE2))
            p.drawRoundedRect(rr, 14, 14)
            glyph(p, QRectF(x + 6, rr.y(), 24, 28), code, "#ffffff" if band and not solid else c, 15)
            p.setPen(QColor(TEXT) if solid else fg)
            p.setFont(font(HUD_FONTS, 13, QFont.Bold, .5))
            p.drawText(rr.adjusted(32, 0, -8, 0), Qt.AlignLeft | Qt.AlignVCenter, t)
            x += w + 10


class FlowStrip(QWidget):
    """The steps a bloom goes through: passed steps green with a tick, the step working now in blue."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.setFixedHeight(88)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(5, 3, -5, -8)
        card(p, r)
        n, active = len(FLOW), self.engine.active
        step = r.width() / n
        cy = r.y() + 28
        for i in range(n - 1):                  # connecting lines, green once passed
            x = r.x() + step * (i + .5)
            p.fillRect(QRectF(x + 16, cy - 1.5, step - 32, 3), QColor(GREEN) if i < active else QColor(BORDER))
        for i, name in enumerate(FLOW):
            cx = r.x() + step * (i + .5)
            done, now = i < active, i == active
            col = GREEN if done else GOLD
            if now:
                p.setPen(Qt.NoPen)
                p.setBrush(qc(GOLD, 40))
                p.drawEllipse(QPointF(cx, cy), 21, 21)
            p.setPen(QPen(QColor(col) if (done or now) else QColor(BORDER), 2))
            p.setBrush(QColor(col) if (done or now) else QColor(SURFACE))
            p.drawEllipse(QPointF(cx, cy), 14, 14)
            p.setPen(Qt.white if (done or now) else QColor(MUTED))
            p.setFont(font(HUD_FONTS, 13, QFont.Bold))
            p.drawText(QRectF(cx - 14, cy - 14, 28, 28), Qt.AlignCenter, "✓" if done else str(i + 1))
            p.setPen(QColor(GOLD2) if now else QColor(TEXT if done else MUTED))
            p.setFont(font(HUD_FONTS, 13 if now else 12, QFont.Bold))
            p.drawText(QRectF(cx - step / 2, cy + 20, step, 18), Qt.AlignCenter, name)


class KpiTile(QWidget):
    """A number card, in the design's look: icon box, colour-filled, or colour edge."""

    def __init__(self, label, icon, color):
        super().__init__()
        self.label, self.icon, self.own_color, self.value = label, icon, color, "0"
        self.setMinimumHeight(96)

    def share(self):
        """How much of the bar to fill: a percentage its share, other numbers a part."""
        try:
            v = float(self.value.rstrip("%"))
        except ValueError:
            return 0
        return v / 100 if self.value.endswith("%") else min(1.0, v / 20)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(4, 3, -4, -7)
        col = self.own_color if MULTI else GOLD
        if VIVID:
            col = VIVID_COLS.get(col, col)
        if TILE_MODE == "filled":
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            g.setColorAt(0, QColor(col).lighter(118))
            g.setColorAt(1, QColor(col))
            card(p, r, None, g)
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(r, RADIUS, RADIUS)
            p.setClipPath(clip)
            wave = QPainterPath(QPointF(r.x() + r.width() * .35, r.bottom()))
            wave.cubicTo(r.x() + r.width() * .6, r.bottom() - 10, r.x() + r.width() * .7, r.bottom() - 44,
                         r.right(), r.bottom() - 40)
            wave.lineTo(r.right(), r.bottom())
            wave.closeSubpath()
            p.setBrush(QColor(255, 255, 255, 40))
            p.drawPath(wave)
            p.restore()
            box = QRectF(r.x() + 14, r.y() + 14, 40, 40)
            p.setBrush(QColor(255, 255, 255, 50))
            p.drawRoundedRect(box, 11, 11)
            glyph(p, box, self.icon, "#ffffff", 20)
            p.setPen(qc("#ffffff", 230))
            p.setFont(font(HUD_FONTS, 13, QFont.Bold, .5))
            p.drawText(QRectF(r.x() + 64, r.y() + 14, r.width() - 70, 18), Qt.AlignLeft | Qt.AlignVCenter, self.label)
            p.setPen(Qt.white)
            p.setFont(font(HUD_FONTS, 30, QFont.Bold))
            p.drawText(QRectF(r.x() + 64, r.y() + 32, r.width() - 70, 38), Qt.AlignLeft | Qt.AlignVCenter, self.value)
            return
        if TILE_MODE == "outline":
            card(p, r)
            p.save()
            clip = QPainterPath()
            clip.addRoundedRect(r, RADIUS, RADIUS)
            p.setClipPath(clip)
            p.fillRect(QRectF(r.x(), r.y(), 5, r.height()), QColor(col))
            p.restore()
            p.setPen(QColor(MUTED))
            p.setFont(font(HUD_FONTS, 12, QFont.Bold, 1.2))
            p.drawText(QRectF(r.x() + 20, r.y() + 12, r.width() - 60, 18), Qt.AlignLeft | Qt.AlignVCenter,
                       self.label.upper())
            glyph(p, QRectF(r.right() - 40, r.y() + 8, 28, 28), self.icon, col, 18)
            p.setPen(QColor(col).darker(115))
            p.setFont(font(HUD_FONTS, 34, QFont.Bold))
            p.drawText(QRectF(r.x() + 20, r.y() + 32, r.width() - 30, 44), Qt.AlignLeft | Qt.AlignVCenter, self.value)
            return
        card(p, r)
        icon_box(p, r.x() + 14, r.y() + 14, self.icon, col, 40)
        p.setPen(QColor(MUTED))
        p.setFont(font(HUD_FONTS, 16, QFont.Bold))
        p.drawText(QRectF(r.right() - 34, r.y() + 8, 24, 20), Qt.AlignCenter, "···")
        p.setPen(QColor(TEXT))
        p.setFont(font(HUD_FONTS, 13, QFont.Bold, .5))
        p.drawText(QRectF(r.x() + 64, r.y() + 14, r.width() - 100, 18), Qt.AlignLeft | Qt.AlignVCenter, self.label)
        p.setFont(font(HUD_FONTS, 28, QFont.Bold))
        p.drawText(QRectF(r.x() + 64, r.y() + 30, r.width() - 80, 34), Qt.AlignLeft | Qt.AlignVCenter, self.value)
        bar = QRectF(r.x() + 14, r.bottom() - 14, r.width() - 28, 5)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BORDER))
        p.drawRoundedRect(bar, 2.5, 2.5)
        p.setBrush(QColor(col))
        p.drawRoundedRect(QRectF(bar.x(), bar.y(), max(5, bar.width() * self.share()), 5), 2.5, 2.5)


class FurnaceCard(QWidget):
    def __init__(self, engine, num):
        super().__init__()
        self.engine, self.num = engine, num
        self.setMinimumHeight(140)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(4, 3, -4, -7)
        card(p, r)
        icon_box(p, r.x() + 12, r.y() + 12, 0xECAD, FIRE, 34)
        p.setPen(QColor(TEXT))
        p.setFont(font(HUD_FONTS, 16, QFont.Bold, .5))
        p.drawText(QRectF(r.x() + 54, r.y() + 12, 120, 34), Qt.AlignLeft | Qt.AlignVCenter, f"Furnace {self.num}")
        p.setFont(font(HUD_FONTS, 10, QFont.Bold, 1))
        badge = QRectF(r.right() - 62, r.y() + 20, 52, 19)
        p.setPen(Qt.NoPen)
        p.setBrush(qc(GREEN, 32))
        p.drawRoundedRect(badge, 9.5, 9.5)
        p.setPen(QColor(GREEN))
        p.drawText(badge, Qt.AlignCenter, "READY")
        gw = (r.width() - 34) / 2
        for i, gn in enumerate("AB"):
            gr = QRectF(r.x() + 12 + i * (gw + 10), r.y() + 54, gw, r.height() - 66)
            p.setPen(QPen(QColor(BORDER), 1))
            p.setBrush(QColor(SURFACE2))
            p.drawRoundedRect(gr, 10, 10)
            p.setPen(QColor(MUTED))
            p.setFont(font(HUD_FONTS, 11, QFont.Bold, 1))
            p.drawText(gr.adjusted(10, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, f"GATE {gn}")
            p.setPen(QColor(TEXT))
            p.setFont(font(HUD_FONTS, 26, QFont.Bold))
            p.drawText(gr.adjusted(0, 0, -12, 0), Qt.AlignRight | Qt.AlignVCenter, str(self.engine.gates[f"{self.num}{gn}"]))


class Backdrop(QWidget):
    def paintEvent(self, ev):
        QPainter(self).fillRect(self.rect(), QColor(BG))


def set_title(lab, title, icon, on_colour):
    """Panel title: icon in the accent colour (white on a colour card), then the words."""
    col = "#ffffff" if on_colour else GOLD
    lab.setText(f"<span style=\"font-family:'Segoe Fluent Icons'; font-size:19px; font-weight:400; color:{col};\">"
                f"{chr(icon)}</span>&nbsp;&nbsp;{title.upper()}")


def panel(title, name="panel", shadow=True, icon=0xE81E):
    """Card with a small title; a soft shadow under it (not for a panel with video: too slow)."""
    frame = QFrame(objectName=name)
    if shadow:
        sh = QGraphicsDropShadowEffect(frame, blurRadius=18, xOffset=0, yOffset=3)
        sh.setColor(QColor(30, 45, 80, 28))
        frame.setGraphicsEffect(sh)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(8)
    lab = QLabel(objectName="ptitle")
    lab.setTextFormat(Qt.RichText)
    set_title(lab, title, icon, name == "hero")
    PANEL_TITLES.append((lab, title, icon, name == "hero"))
    lay.addWidget(lab)
    return frame, lay


# ---------------------------------------------------- conveyor counting ----
class BilletCounter:
    """Counts blooms passing through an area drawn on the conveyor of a fixed camera. The area is
    compared with how it looks empty: when a changed patch reaches far enough across it for a few
    frames a bloom has come in (+1), and it must clear again before the next one counts. While empty, the picture of the empty
    zone follows slow light changes. Billets touching end to end look like one."""
    ON, OFF = 0.30, 0.12  # share of the zone that differs from the empty conveyor
    HOLD_IN, HOLD_OUT = 3, 2  # frames a change must last (sparks, flicker; short gaps between billets)
    DIFF = 28             # colour levels (any of B, G, R) that count as "different"

    def __init__(self):
        self.count = 0
        self.reset_background()

    def reset_background(self):
        """Next frame is taken as the empty zone."""
        self.bg, self.occupied, self.run, self.share = None, False, 0, 0.0

    def feed(self, crop):
        """crop = the zone of one BGR frame. True when a new billet has come in."""
        # colour, not grey: a rusty billet can be as bright as the conveyor but a different colour
        k = 160 / max(crop.shape[:2])
        g = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        if self.bg is None or self.bg.shape != g.shape:
            self.bg = g
            return False
        # how far the biggest changed patch reaches across the area, so a thin bloom in a big area counts too
        changed = cv2.morphologyEx((np.abs(g - self.bg).max(axis=2) > self.DIFF).astype(np.uint8),
                                   cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(changed)
        self.share = 0.0
        if n > 1:
            x, y, bw, bh, area = stats[1 + int(np.argmax(stats[1:, 4]))]
            if area >= max(20, 0.003 * changed.size):
                self.share = max(bw / changed.shape[1], bh / changed.shape[0])
        change = self.share < self.OFF if self.occupied else self.share > self.ON
        self.run = self.run + 1 if change else 0
        new = False
        if self.run >= (self.HOLD_OUT if self.occupied else self.HOLD_IN):
            self.occupied, self.run = not self.occupied, 0
            if self.occupied:
                self.count += 1
                new = True
        if not self.occupied and self.share < self.OFF:
            cv2.accumulateWeighted(g, self.bg, 0.02)
        return new


class ConveyorWorker(QObject):
    """Plays a video file (at its own speed, or as fast as possible) or a live camera off the screen
    thread and feeds the count zone to the counter."""
    counted = Signal(int)
    ended = Signal(str)

    def __init__(self):
        super().__init__()
        self.counter = BilletCounter()
        self.zone = None  # (x1, y1, x2, y2) as parts of the frame size, 0..1
        self.paused = self.fast = False
        self.frame = None
        self.run_id = 0

    def open(self, source):
        self.run_id += 1
        threading.Thread(target=self._run, args=(source, self.run_id), daemon=True).start()

    def _run(self, source, rid):
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            self.ended.emit(f"Could not open {source}")
            return
        live = str(source).isdigit() or "://" in str(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 120 else 25
        self.counter.reset_background()
        due = time.time()
        while rid == self.run_id:
            if self.paused:
                time.sleep(.05)
                due = time.time()
                continue
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            if self.zone:
                x1, y1, x2, y2 = self.zone
                crop = f[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
                if crop.size and self.counter.feed(crop):
                    self.counted.emit(self.counter.count)
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            self.frame = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            if not live and not self.fast:
                due += 1 / fps
                time.sleep(max(0.0, due - time.time()))
        cap.release()
        if rid == self.run_id:
            self.ended.emit("Camera stopped" if live else "Video finished")


class ConveyorView(QWidget):
    """The video with the count area. Drag on the video to draw the area; a video file can be dropped here."""
    zone_drawn = Signal(object)
    dropped = Signal(str)

    def __init__(self, worker):
        super().__init__()
        self.worker = worker
        self.setAcceptDrops(True)
        self.setMinimumSize(400, 300)
        self.setCursor(Qt.CrossCursor)
        self.drag = None  # (start, now) in frame parts while drawing
        self.flash = 0.0  # time of the last count, for the green flash

    def dragEnterEvent(self, e):
        if any(u.toLocalFile().lower().endswith(VIDEO_TYPES) for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile().lower().endswith(VIDEO_TYPES)]
        if files:
            self.dropped.emit(files[0])

    def _fit(self, img):
        k = min((self.width() - 20) / img.width(), (self.height() - 20) / img.height())
        return k, (self.width() - img.width() * k) / 2, (self.height() - img.height() * k) / 2

    def _part(self, e):
        img = self.worker.frame
        k, ox, oy = self._fit(img)
        return (min(1, max(0, (e.position().x() - ox) / (img.width() * k))),
                min(1, max(0, (e.position().y() - oy) / (img.height() * k))))

    def mousePressEvent(self, e):
        if self.worker.frame is not None and e.button() == Qt.LeftButton:
            p = self._part(e)
            self.drag = (p, p)

    def mouseMoveEvent(self, e):
        if self.drag:
            self.drag = (self.drag[0], self._part(e))
            self.update()

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        (ax, ay), (bx, by) = self.drag
        self.drag = None
        if abs(bx - ax) > .01 and abs(by - ay) > .01:
            self.zone_drawn.emit((min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)))
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        img = self.worker.frame
        if img is None:
            p.setPen(QPen(qc(GOLD, 120), 1.5, Qt.DashLine))
            p.setBrush(qc(GOLD, 12))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(8, 8, -8, -8), 14, 14)
            c = QPointF(self.width() / 2, self.height() / 2 - 92)     # round badge with an up arrow
            g = QLinearGradient(c.x() - 36, c.y() - 36, c.x() + 36, c.y() + 36)
            g.setColorAt(0, QColor(HEAD_GRAD[0]))
            g.setColorAt(.5, QColor(HEAD_GRAD[1]))
            g.setColorAt(1, QColor(HEAD_GRAD[2]))
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawEllipse(c, 36, 36)
            p.setPen(QPen(Qt.white, 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawLine(QPointF(c.x(), c.y() + 15), QPointF(c.x(), c.y() - 13))
            p.drawPolyline([QPointF(c.x() - 12, c.y() - 1), QPointF(c.x(), c.y() - 13), QPointF(c.x() + 12, c.y() - 1)])
            p.setPen(QColor(TEXT))
            p.setFont(font(TITLE_FONTS, 22, QFont.DemiBold, .5))
            p.drawText(self.rect().adjusted(0, -24, 0, -24), Qt.AlignCenter, "Upload a conveyor video")
            p.setPen(QColor(MUTED))
            p.setFont(font(HUD_FONTS, 14, QFont.Normal, .5))
            p.drawText(self.rect().adjusted(0, 20, 0, 20), Qt.AlignCenter,
                       "Press  Upload video  or drop a video file here")
            return
        k, ox, oy = self._fit(img)
        iw, ih = img.width() * k, img.height() * k
        p.drawImage(QRectF(ox, oy, iw, ih), img)
        zone = self.worker.zone
        if self.drag:
            (ax, ay), (bx, by) = self.drag
            zone = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        if not zone:
            p.fillRect(QRectF(ox, oy + ih / 2 - 22, iw, 44), qc(SURFACE, 220))
            p.setPen(QColor(GOLD2))
            p.setFont(font(HUD_FONTS, 16, QFont.DemiBold, .5))
            p.drawText(QRectF(ox, oy + ih / 2 - 22, iw, 44), Qt.AlignCenter,
                       "Drag on the video to draw the COUNT AREA where every bloom passes")
            return
        x1, y1, x2, y2 = zone
        r = QRectF(ox + x1 * iw, oy + y1 * ih, (x2 - x1) * iw, (y2 - y1) * ih)
        c = self.worker.counter
        busy = c.occupied and not self.drag
        col = QColor(GREEN if busy else GOLD)
        if time.time() - self.flash < .6:
            p.fillRect(r, qc(GREEN, 70))
        p.setPen(QPen(col, 2, Qt.SolidLine if busy else Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        label = "BLOOM IN AREA" if busy else "COUNT AREA"
        p.setFont(font(HUD_FONTS, 13, QFont.DemiBold, 1))
        lw = p.fontMetrics().horizontalAdvance(label) + 18
        tag = QRectF(r.x(), r.y() - 26, lw, 22)
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawRoundedRect(tag, 5, 5)
        p.setPen(QColor(ON_ACCENT))
        p.drawText(tag, Qt.AlignCenter, label)


class ConveyorPage(QWidget):
    """Separate page: count blooms passing on the conveyor in an uploaded video (or its live camera).
    The person draws a count area on the video; every new bloom coming into it adds one."""

    def __init__(self):
        super().__init__()
        self.worker = ConveyorWorker()
        self.worker.counted.connect(self.counted)
        self.worker.ended.connect(self.ended)
        self.source = None
        self.worker.zone = self._load_zone()

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(14)
        view_panel, vl = panel("Conveyor video", shadow=False, icon=0xE714)
        self.view = ConveyorView(self.worker)
        self.view.zone_drawn.connect(self.set_zone)
        self.view.dropped.connect(self.start)
        vl.addWidget(self.view, 1)
        lay.addWidget(view_panel, 1)

        side = QWidget()
        side.setFixedWidth(430)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(12)
        lay.addWidget(side)

        open_btn = QPushButton("Upload video", objectName="gold")
        open_btn.setFont(font(HUD_FONTS, 16, QFont.DemiBold, 1))
        open_btn.setMinimumHeight(48)
        open_btn.clicked.connect(self.pick)
        sl.addWidget(open_btn)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.cam_edit = QLineEdit(placeholderText="Live camera: 0, 1 … or rtsp://…")
        self.cam_edit.setMinimumHeight(38)
        cam_btn = QPushButton("Connect", objectName="nav")
        cam_btn.setMinimumHeight(38)
        cam_btn.clicked.connect(lambda: self.cam_edit.text().strip() and self.start(self.cam_edit.text().strip()))
        row.addWidget(self.cam_edit, 1)
        row.addWidget(cam_btn)
        sl.addLayout(row)

        count_panel, cl = panel("Blooms counted", "hero", icon=0xE9D9)
        self.count_lab = QLabel("0", objectName="bigcount")
        self.count_lab.setAlignment(Qt.AlignCenter)
        self.count_lab.setFont(font(HUD_FONTS, 88, QFont.DemiBold))
        self.count_lab.setMinimumHeight(112)
        cl.addWidget(self.count_lab)
        self.detail_lab = QLabel("No video yet", objectName="detail")
        self.detail_lab.setAlignment(Qt.AlignCenter)
        self.detail_lab.setWordWrap(True)
        self.detail_lab.setFont(font(HUD_FONTS, 14, QFont.Normal))
        cl.addWidget(self.detail_lab)
        cl.addSpacing(6)
        fix = QHBoxLayout()
        fix.setSpacing(8)
        for text, step in (("−1", -1), ("+1", 1)):
            b = QPushButton(text, objectName="nav")
            b.setFont(font(HUD_FONTS, 17, QFont.DemiBold))
            b.setMinimumHeight(40)
            b.clicked.connect(lambda _=False, s=step: self.correct(s))
            fix.addWidget(b)
        cl.addLayout(fix)
        reset_btn = QPushButton("Reset count", objectName="no")
        reset_btn.setFont(font(HUD_FONTS, 15, QFont.DemiBold, 1))
        reset_btn.setMinimumHeight(42)
        reset_btn.clicked.connect(self.reset)
        cl.addWidget(reset_btn)
        sl.addWidget(count_panel)

        help_panel, hl = panel("How to use", icon=0xE897)
        tip = QLabel("1. Press <b>UPLOAD VIDEO</b> (or drop a video on the screen).<br>"
                     "2. <b>Drag on the video to draw the COUNT AREA</b> on the conveyor, where every bloom "
                     "passes, at a moment when <b>no bloom</b> is inside it.<br>"
                     f"3. Each new bloom coming into the area adds <span style='color:{GREEN}'>+1</span>.<br>"
                     "4. To draw a new area, just drag again.<br><br>"
                     f"<span style='color:{MUTED}'>Camera must not move. Draw the area where the conveyor "
                     "is empty between two blooms - blooms touching end to end count as one. Wrong count? "
                     "Fix it with −1 / +1. If the area is empty but stays green, press AREA EMPTY.</span>")
        tip.setWordWrap(True)
        tip.setStyleSheet("line-height: 140%;")
        hl.addWidget(tip)
        sl.addWidget(help_panel)
        sl.addStretch(1)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.pause_btn = QPushButton("Pause", objectName="nav")
        self.pause_btn.clicked.connect(self.pause)
        self.fast_btn = QPushButton("Fast", objectName="nav", checkable=True)
        self.fast_btn.toggled.connect(lambda on: setattr(self.worker, "fast", on))
        empty_btn = QPushButton("Area empty", objectName="nav")
        empty_btn.clicked.connect(self.worker.counter.reset_background)
        replay_btn = QPushButton("Play again", objectName="nav")
        replay_btn.clicked.connect(lambda: self.source and self.start(self.source))
        for i, b in enumerate((self.pause_btn, self.fast_btn, empty_btn, replay_btn)):
            b.setMinimumHeight(40)
            b.setFont(font(HUD_FONTS, 13, QFont.DemiBold, .5))
            grid.addWidget(b, 0, i)
        sl.addLayout(grid)

        self.timer = QTimer(self, interval=40, timeout=self.view.update)
        self.timer.start()

    @staticmethod
    def _load_zone():
        try:
            return tuple(json.loads(ZONE_FILE.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return None

    def pick(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a conveyor video", str(ROOT / "bloomscount"),
                                              "Videos (*" + " *".join(VIDEO_TYPES) + ")")
        if path:
            self.start(path)

    def start(self, source):
        """Play a video (or camera) from the start; the count starts again at 0."""
        self.source = source
        self.worker.counter.count = 0
        self.count_lab.setText("0")
        self.worker.paused = False
        self.pause_btn.setText("Pause")
        self.worker.open(source)
        name = Path(source).name if Path(source).exists() else source
        self.detail_lab.setText(f"{name}<br>Playing…" if self.worker.zone else
                                f"{name}<br>Drag on the video to draw the count area")

    def set_zone(self, zone):
        self.worker.zone = zone
        self.worker.counter.reset_background()
        try:
            ZONE_FILE.write_text(json.dumps([round(v, 4) for v in zone]), encoding="utf-8")
        except OSError:
            pass

    def pause(self):
        self.worker.paused = not self.worker.paused
        self.pause_btn.setText("Play" if self.worker.paused else "Pause")

    def correct(self, step):
        c = self.worker.counter
        c.count = max(0, c.count + step)
        self.count_lab.setText(str(c.count))
        self.log(c.count, "corrected by hand")

    def reset(self):
        self.worker.counter.count = 0
        self.count_lab.setText("0")
        self.log(0, "reset")

    def counted(self, n):
        self.count_lab.setText(str(n))
        self.view.flash = time.time()
        self.log(n, "automatic")

    def log(self, n, how):
        new = not CONVEYOR_CSV.exists()
        try:
            with CONVEYOR_CSV.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "source", "count", "how"])
                w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.source, n, how])
        except OSError:  # e.g. the CSV is open in Excel: the count on screen is still right
            self.detail_lab.setText("⚠ conveyor_counts.csv is open elsewhere: not written")

    def ended(self, why):
        self.detail_lab.setText(f"{why} · {self.worker.counter.count} blooms")


def qc_hex(hex_color, alpha):
    """rgba() text for a style sheet."""
    c = QColor(hex_color)
    return f"rgba({c.red()},{c.green()},{c.blue()},{alpha})"


def pill(text, color):
    """Small rounded coloured label, for a table cell."""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(8, 0, 0, 0)
    lab = QLabel(text)
    lab.setStyleSheet(f"background:{qc_hex(color, 30)}; color:{color}; border:1px solid {qc_hex(color, 90)};"
                      "border-radius:11px; padding:0 12px; font-family:Bahnschrift; font-size:13px; font-weight:700;")
    lab.setFixedHeight(24)
    lay.addWidget(lab, 0, Qt.AlignVCenter)
    lay.addStretch()
    return box


def build_qss():
    """Style sheet in the current design's colours."""
    hover = {c: QColor(c).lighter(112).name() for c in (GREEN, RED, GOLD)}
    if HEAD_MODE == "navy":     # page tabs: (normal, hover, selected) on a dark bar, a colour band or a white bar
        tab = ("background: rgba(255,255,255,26); color: white; border: 1px solid rgba(255,255,255,60);",
               "background: rgba(255,255,255,50);",
               "background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #1e88e5, stop:1 #26c6da); color: white;"
               " border: 1px solid #4fc3f7;")
    elif HEAD_MODE == "band":
        tab = ("background: rgba(255,255,255,40); color: white; border: 1px solid rgba(255,255,255,110);",
               "background: rgba(255,255,255,70);",
               f"background: white; color: {GOLD2}; border: 1px solid white;")
    else:
        tab = (f"background: {SURFACE2}; color: {TEXT}; border: 1px solid {BORDER};",
               f"border: 1px solid {GOLD};",
               f"background: {GOLD}; color: white; border: 1px solid {GOLD};")
    return f"""
QWidget {{ color: {TEXT}; font-family: 'Segoe UI'; font-size: 13px; }}
QFrame#panel {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {RADIUS}px; }}
QFrame#hero {{ border: 0; border-radius: {RADIUS}px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 {HEAD_GRAD[0]}, stop:.55 {HEAD_GRAD[1]}, stop:1 {HEAD_GRAD[2]}); }}
QFrame#hero QLabel#ptitle {{ color: white; }}
QFrame#hero QLabel#bigcount {{ color: white; }}
QFrame#hero QLabel#detail {{ color: rgba(255,255,255,215); }}
QFrame#hero QPushButton#nav {{ background: rgba(255,255,255,40); color: white; border: 1px solid rgba(255,255,255,90); }}
QFrame#hero QPushButton#nav:hover {{ background: rgba(255,255,255,70); }}
QFrame#hero QPushButton#no {{ background: white; color: {RED}; }}
QFrame#hero QPushButton#no:hover {{ background: #fff1f1; }}
QLabel {{ background: transparent; border: none; }}
QLabel#ptitle {{ color: {TEXT}; font-family: Bahnschrift; font-size: 16px; font-weight: 700;
    padding: 1px 0 1px 2px; margin-bottom: 4px; }}
QLabel#bigcount {{ color: {TEXT}; font-family: Bahnschrift; font-size: 88px; font-weight: 600; }}
QLabel#detail {{ color: {MUTED}; font-family: Bahnschrift; font-size: 14px; }}
QTableWidget, QListWidget, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QTableWidget {{ gridline-color: transparent; selection-background-color: {SURFACE2}; }}
QTableWidget {{ alternate-background-color: {SURFACE2}; }}
QTableWidget::item {{ padding: 2px 10px; border: 0; }}
QHeaderView::section {{ background: {THEAD[0] if THEAD else qc_hex(GOLD, 26)}; color: {THEAD[1] if THEAD else TEXT};
    border: none;
    padding: 4px 6px; font-family: Bahnschrift; font-weight: 700; letter-spacing: 1px; }}
QListWidget::item {{ padding: 7px 10px; margin-bottom: 5px; border-radius: 8px; }}
QScrollBar:vertical {{ background: transparent; width: 6px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 3px; min-height: 20px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; background: none; }}
QFrame#review {{ background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid {WARN}; border-radius: 10px; }}
QPushButton {{ border: 0; border-radius: 8px; padding: 6px 14px; font-weight: 600; color: {TEXT}; }}
QPushButton#ok {{ background: {GREEN}; color: {ON_ACCENT}; }}
QPushButton#ok:hover {{ background: {hover[GREEN]}; }}
QPushButton#no {{ background: {RED}; color: {ON_ACCENT}; }}
QPushButton#no:hover {{ background: {hover[RED]}; }}
QPushButton#gold {{ color: {ON_ACCENT}; letter-spacing: 1px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 {HEAD_GRAD[0]}, stop:.55 {HEAD_GRAD[1]}, stop:1 {HEAD_GRAD[2]}); }}
QPushButton#gold:hover {{ background: {hover[GOLD]}; }}
QPushButton#nav {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 6px 16px; letter-spacing: .5px; }}
QPushButton#nav:hover {{ border: 1px solid {GOLD}; }}
QPushButton:disabled {{ background: {SURFACE2}; color: {MUTED}; }}
QPushButton#nav:checked {{ background: {GOLD}; color: {ON_ACCENT}; border: 1px solid {GOLD}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 26px; border-radius: 4px; }}
QMenu::item:selected {{ background: {SURFACE2}; color: {TEXT}; }}
QMenu::indicator {{ width: 12px; left: 8px; }}
QLineEdit {{ background: {SURFACE2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 10px;
    font-size: 14px; }}
QLineEdit:focus {{ border: 1px solid {GOLD}; }}
QPushButton#tab {{ padding: 6px 14px; border-radius: {min(RADIUS, 12)}px; font-family: Bahnschrift; font-size: 15px;
    font-weight: 700; {tab[0]} }}
QPushButton#tab:hover {{ {tab[1]} }}
QPushButton#tab:checked {{ {tab[2]} }}
QPushButton#tab::menu-indicator {{ image: none; width: 0; }}
"""


# --------------------------------------------------------- main window ----
class MainWindow(QMainWindow):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("Bloom Heat Tracking Console")
        self.db = Db(cfg["database"])
        self.engine = Engine(self.db, cfg["cameras"])
        self.engine.changed.connect(self.refresh)

        # header on top (title, status, page tabs, Design menu), pages below it
        root = Backdrop()
        self.setCentralWidget(root)
        column = QVBoxLayout(root)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.header = Header(self.engine, self.db)
        column.addWidget(self.header)
        self.pages = QStackedWidget()
        column.addWidget(self.pages, 1)
        console = QWidget()
        self.pages.addWidget(console)
        self.count_page = ConveyorPage()
        self.pages.addWidget(self.count_page)
        self.navs = []
        for i, (label, code) in enumerate((("Dashboard", 0xF0E2), ("Count blooms", 0xE714))):
            b = self.header.add_tab(label, code)
            b.clicked.connect(lambda _=False, n=i: self.switch_page(n))
            self.navs.append(b)
        self.navs[0].setChecked(True)
        # Design button: pick one of the designs; the choice is saved in tracker_config.json
        self.design_btn = self.header.add_tab("Design: " + cfg.get("theme", "") + "  ▾", 0xE790, checkable=False)
        menu = QMenu(self.design_btn)
        for name in THEMES:
            a = menu.addAction(name, lambda n=name: self.set_theme(n))
            a.setCheckable(True)
            a.setChecked(name == cfg.get("theme"))
        self.design_btn.setMenu(menu)

        body = QHBoxLayout(console)
        body.setContentsMargins(14, 14, 14, 14)
        body.setSpacing(14)

        # left: cameras (main area) + data flow + recent blooms
        left = QVBoxLayout()
        left.setSpacing(10)
        body.addLayout(left, 1)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self.tiles = []
        for i, cam in enumerate(cfg["cameras"]):
            t = CameraTile(cam, self.engine)
            t.doubleClicked.connect(self.toggle_focus)
            # column per location (Lift-1, Lift-2, Furnaces): front / furnace-1 on top, rear / furnace-2 below
            self.grid.addWidget(t, i % 2, i // 2)
            self.tiles.append(t)
        left.addLayout(self.grid, 1)
        self.flow = FlowStrip(self.engine)
        left.addWidget(self.flow)

        tbl_panel, tl = panel("Recent blooms", icon=0xE81E)
        tbl_panel.setFixedHeight(170)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["SERIAL NO.", "HEAT NO.", "OCR CONF.", "HEAT DB", "FURNACE / GATE", "TIME"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        tl.addWidget(self.table)
        left.addWidget(tbl_panel)

        # right: KPIs, furnaces, review, alarms
        right_w = QWidget()
        right_w.setFixedWidth(430)
        right = QVBoxLayout(right_w)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(10)
        body.addWidget(right_w)

        kg = QGridLayout()
        kg.setSpacing(8)
        self.kpis = {
            "scanned": KpiTile("Blooms Scanned", 0xE722, BLUE), "matched": KpiTile("Heat Matched", 0xE930, GREEN),
            "review": KpiTile("Pending Review", 0xE823, WARN), "alarms": KpiTile("Active Alarms", 0xEA8F, RED),
            "acc": KpiTile("OCR Accuracy", 0xF272, VIOLET), "entries": KpiTile("Furnace Entries", 0xECAD, FIRE)}
        for i, k in enumerate(self.kpis.values()):
            kg.addWidget(k, i // 2, i % 2)
        right.addLayout(kg)

        fur = QHBoxLayout()
        fur.setSpacing(8)
        self.furnaces = [FurnaceCard(self.engine, 1), FurnaceCard(self.engine, 2)]
        for f in self.furnaces:
            fur.addWidget(f)
        right.addLayout(fur)

        rev_panel, rl = panel("Manual review", icon=0xF0E3)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.rev_box = QWidget()
        self.rev_lay = QVBoxLayout(self.rev_box)
        self.rev_lay.setContentsMargins(0, 0, 4, 0)
        self.rev_lay.setSpacing(6)
        scroll.setWidget(self.rev_box)
        rl.addWidget(scroll)
        right.addWidget(rev_panel, 1)

        al_panel, al = panel("Alarms", icon=0xEA8F)
        self.alarm_list = QListWidget()
        self.alarm_list.setFocusPolicy(Qt.NoFocus)
        al.addWidget(self.alarm_list)
        right.addWidget(al_panel, 1)

        self.anim = QTimer(self, interval=80, timeout=self.animate)
        self.anim.start()
        self.refresh()

    def animate(self):
        self.engine.tick()
        self.header.update()
        self.flow.update()
        for t in self.tiles:
            t.update()
        for f in self.furnaces:
            f.update()

    def switch_page(self, n):
        """Open page n and mark its tab."""
        self.pages.setCurrentIndex(n)
        for i, b in enumerate(self.navs):
            b.setChecked(i == n)

    def set_theme(self, name):
        """Switch to design `name`, repaint everything and remember it."""
        name = apply_theme(name)
        QApplication.instance().setStyleSheet(build_qss())
        self.design_btn.setText("  Design: " + name + "  ▾")
        self.header.recolor()
        for lab, title, icon, on_colour in PANEL_TITLES:
            set_title(lab, title, icon, on_colour)
        self.header.resizeEvent(None)
        for a in self.design_btn.menu().actions():
            a.setChecked(a.text() == name)
        self.refresh()
        self.update()
        self.cfg["theme"] = name
        try:  # change only the "theme" line, so the file keeps its layout
            text = CONFIG.read_text(encoding="utf-8")
            line = f'"theme": "{name}"'
            if re.search(r'"theme"\s*:\s*"[^"]*"', text):
                text = re.sub(r'"theme"\s*:\s*"[^"]*"', line, text, count=1)
            else:
                text = text.replace("{", "{\n  " + line + ",", 1)
            json.loads(text)
            CONFIG.write_text(text, encoding="utf-8")
        except (OSError, ValueError):
            pass

    def toggle_focus(self, tile):
        focused = any(not t.isVisible() for t in self.tiles)
        for t in self.tiles:
            t.setVisible(focused or t is tile)

    def refresh(self):
        e = self.engine
        matched = sum(b.valid == "MATCH" for b in e.blooms)
        self.kpis["scanned"].value = str(len(e.blooms))
        self.kpis["matched"].value = str(matched)
        self.kpis["review"].value = str(len(e.reviews))
        self.kpis["alarms"].value = str(sum(a[0] != "i" for a in e.alarms))
        self.kpis["acc"].value = f"{round(matched / len(e.blooms) * 100) if e.blooms else 0}%"
        self.kpis["entries"].value = str(sum(e.gates.values()))
        for k in self.kpis.values():
            k.update()

        colors = {"MATCH": GREEN, "MISMATCH": RED, "LOW_CONFIDENCE": WARN, "NOT_FOUND": RED}
        self.table.setRowCount(min(len(e.blooms), 30))
        for row, b in enumerate(e.blooms[:30]):
            conf_col = GREEN if b.conf >= 90 else WARN if b.conf >= 75 else RED
            cells = [(b.sn or "PENDING", VIOLET if not b.sn else TEXT), (b.heat, TEXT), (f"{b.conf}%", conf_col),
                     (b.valid.replace("_", " "), colors.get(b.valid, MUTED)), (b.furnace, TEXT), (b.time, MUTED)]
            for col, (txt, c) in enumerate(cells):
                it = QTableWidgetItem("" if col in (2, 3) else txt)
                it.setForeground(QColor(c))
                if col in (0, 1):
                    it.setFont(font(HUD_FONTS, 14, QFont.Bold))
                self.table.setItem(row, col, it)
                if col in (2, 3):                       # confidence and DB result as coloured pills
                    self.table.setCellWidget(row, col, pill(txt, c))
        for row in range(self.table.rowCount()):
            self.table.setRowHeight(row, 40)

        while self.rev_lay.count():
            w = self.rev_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        if not e.reviews:
            lab = QLabel("No pending reviews")
            lab.setStyleSheet(f"color:{MUTED}")
            self.rev_lay.addWidget(lab)
        for b in e.reviews:
            fr = QFrame(objectName="review")
            h = QHBoxLayout(fr)
            h.setContentsMargins(8, 6, 8, 6)
            chalk = QLabel(b.true_heat)
            chalk.setFont(font(CHALK_FONTS, 17))
            chalk.setStyleSheet("background:#3a3f43; color:#f2efe8; padding:3px 8px; border-radius:5px;")
            info = QLabel(f"<b>OCR read “{b.heat}”</b><br><span style='color:{MUTED}'>"
                          f"{b.valid.replace('_', ' ')} · {b.conf}% · {b.time}</span>")
            ok, no = QPushButton("✔", objectName="ok"), QPushButton("✖", objectName="no")
            ok.clicked.connect(lambda _=False, x=b: self.engine.approve(x))
            no.clicked.connect(lambda _=False, x=b: self.engine.reject(x))
            for w in (chalk, info):
                h.addWidget(w)
            h.addStretch()
            h.addWidget(ok)
            h.addWidget(no)
            self.rev_lay.addWidget(fr)
        self.rev_lay.addStretch()

        self.alarm_list.clear()
        icons = {"c": ("●", RED), "w": ("●", WARN), "i": ("●", CYAN)}
        for sev, msg, t in e.alarms:            # each alarm on a light background in its colour
            icon, c = icons[sev]
            lab = QLabel(f"{icon}  {msg}&nbsp;&nbsp;&nbsp;<span style='color:{MUTED}'>{t}</span>")
            lab.setWordWrap(True)
            lab.setStyleSheet(f"background:{qc_hex(c, 26)}; color:{c}; border:1px solid {qc_hex(c, 70)};"
                              f"border-radius:{min(RADIUS, 10)}px; padding:8px 12px; font-weight:600;")
            it = QListWidgetItem()
            self.alarm_list.addItem(it)
            self.alarm_list.setItemWidget(it, lab)
            it.setSizeHint(QSize(0, lab.heightForWidth(max(200, self.alarm_list.viewport().width() - 10)) + 6))

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif ev.key() == Qt.Key_Escape and self.isFullScreen():
            self.showMaximized()
        else:
            super().keyPressEvent(ev)


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["theme"] = apply_theme(cfg.get("theme", ""))
    app = QApplication(sys.argv)
    app.setStyleSheet(build_qss())
    w = MainWindow(cfg)
    w.resize(1600, 950)
    w.showFullScreen() if cfg.get("fullscreen") else w.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
