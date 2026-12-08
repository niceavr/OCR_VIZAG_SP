"""Desktop window for chalk_ocr: upload a photo or capture one from the camera
and the chalk numbers on it are read and shown straight away.

Usage:
    python chalk_app.py              # offline reader (chalk-trained model), no API key needed
    python chalk_app.py --claude     # Claude reader (needs ANTHROPIC_API_KEY)
"""

import csv
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import anthropic
import cv2
import numpy as np
from PIL import Image, ImageTk

import chalk_ocr

IMAGE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")]
LIST_TYPES = [("Heat number list", "*.txt *.csv"), ("All files", "*.*")]
RESULTS = Path(__file__).resolve().parent / "results.csv"


class ChalkApp:
    def __init__(self, root: tk.Tk, offline: bool):
        self.root = root
        self.reader = None
        self.reader_ready = threading.Event()
        self.cap = None
        self.frame = None
        self.photo = None  # Tk drops images that aren't referenced from Python
        self.heat_list = chalk_ocr.load_heat_list()
        self.markings = []  # last photo's readings, after a person has checked them
        self.title = ""

        root.title("Chalk Number Reader")
        width, height = int(root.winfo_screenwidth() * 0.85), int(root.winfo_screenheight() * 0.85)
        root.geometry(f"{width}x{height}")
        self.view_size = (int(width * 0.55), height - 120)
        root.protocol("WM_DELETE_WINDOW", self.close)

        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.upload_btn = ttk.Button(bar, text="Upload Image", command=self.upload)
        self.upload_btn.pack(side="left")
        self.camera_btn = ttk.Button(bar, text="Camera", command=self.camera_clicked)
        self.camera_btn.pack(side="left", padx=8)
        ttk.Button(bar, text="API Key", command=self.ask_key).pack(side="left")
        ttk.Button(bar, text="Training", command=self.open_trainer).pack(side="left", padx=8)
        ttk.Button(bar, text="Heat List", command=self.pick_heat_list).pack(side="left")
        self.save_btn = ttk.Button(bar, text="Save", command=self.save, state="disabled")
        self.save_btn.pack(side="left", padx=8)
        self.status = ttk.Label(bar, text="")
        self.status.pack(side="left", padx=12)
        self.mode = ttk.Label(bar, text="", foreground="gray")
        self.mode.pack(side="right")

        body = ttk.Frame(root, padding=(8, 0, 8, 8))
        body.pack(fill="both", expand=True)
        self.view = ttk.Label(body, text="Upload an image or open the camera", anchor="center",
                              width=50)
        self.view.pack(side="left", fill="y")
        self.text = tk.Text(body, font=("Consolas", 11), wrap="none")
        self.text.pack(side="right", fill="both", expand=True, padx=(8, 0))

        # No key prompt at start: the offline reader is the default (API Key button switches)
        self.load_reader(offline)

    def ask_key(self, load: bool = True) -> None:
        key = simpledialog.askstring(
            "Claude API key",
            "Paste your Claude API key (sk-ant-...) for accurate reading.\n"
            "It is saved on this computer. Cancel to use the offline reader.",
            parent=self.root, show="*")
        if key and key.strip():
            chalk_ocr.save_api_key(key)
            if load:
                self.load_reader(offline=False)

    def heat_list_text(self) -> str:
        return (f"Heat list: {len(self.heat_list)} numbers" if self.heat_list
                else "No heat list: click Heat List to load today's numbers")

    def pick_heat_list(self) -> None:
        path = filedialog.askopenfilename(title="Today's heat numbers (txt or csv)",
                                          filetypes=LIST_TYPES)
        if not path:
            return
        numbers = chalk_ocr.load_heat_list(Path(path))
        if not numbers:
            messagebox.showerror("No numbers", "No 6 or 7 digit numbers were found in that "
                                 "file.\nSave an Excel sheet as CSV first.")
            return
        # Kept next to the app, so it is still loaded the next time the app opens
        if Path(path).resolve() != chalk_ocr.HEAT_LIST:
            shutil.copyfile(path, chalk_ocr.HEAT_LIST)
        self.heat_list = numbers
        self.status.config(text=self.heat_list_text())

    def open_trainer(self) -> None:
        # Its own process: the trainer loads its own models and has its own window loop
        subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "chalk_trainer.py")])
        self.status.config(text="Opening the training window...")

    def load_reader(self, offline: bool) -> None:
        self.offline = offline or not chalk_ocr.has_credentials()
        if not self.offline:
            self.reader = chalk_ocr.make_claude_reader()
            self.reader_ready.set()
            self.mode.config(text=f"Reader: Claude ({chalk_ocr.MODEL})")
            self.status.config(text=self.heat_list_text())
            return

        self.mode.config(text="Reader: offline (no API key needed)")
        self.status.config(text="Loading offline OCR model...")

        def load():
            try:
                self.reader = chalk_ocr.make_offline_reader()
                self.root.after(0, self.status.config, {"text": self.heat_list_text()})
            except ImportError:
                self.root.after(0, self.status.config,
                                {"text": "EasyOCR not installed: pip install easyocr"})
            self.reader_ready.set()

        threading.Thread(target=load, daemon=True).start()

    def show_image(self, image: np.ndarray) -> None:
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # Fit the view both ways, so small (e.g. WhatsApp) photos are enlarged too
        scale = min(self.view_size[0] / pil.width, self.view_size[1] / pil.height)
        pil = pil.resize((int(pil.width * scale), int(pil.height * scale)), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(pil)
        self.view.config(image=self.photo, text="")

    def set_result(self, text: str) -> None:
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)

    def set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        self.upload_btn.config(state=state)
        self.camera_btn.config(state=state)

    def upload(self) -> None:
        path = filedialog.askopenfilename(title="Choose a photo", filetypes=IMAGE_TYPES)
        if not path:
            return
        # imdecode handles non-ASCII paths on Windows, unlike imread
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self.status.config(text=f"Could not open {Path(path).name}")
            return
        self.stop_camera()
        self.process(image, Path(path).name)

    def process(self, image: np.ndarray, title: str) -> None:
        self.show_image(image)
        wait = " (offline: takes 1-2 minutes)" if self.offline else ""
        self.set_result(f"{title}\n\nReading...{wait}")
        self.status.config(text=f"Reading...{wait}")
        self.set_busy(True)

        def work():
            self.reader_ready.wait()
            try:
                if self.reader is None:
                    raise RuntimeError("no reader available (see status above)")
                result = chalk_ocr.read_photo(self.reader, image, self.heat_list)
            except anthropic.AuthenticationError:
                result = "Authentication failed: click API Key and enter a valid Claude API key."
            except anthropic.APIConnectionError:
                result = "Could not reach the Claude API: check the network connection."
            except Exception as e:  # show any failure in the window instead of losing it
                result = f"Read failed: {e}"
            self.root.after(0, self.finish, title, result)

        threading.Thread(target=work, daemon=True).start()

    def finish(self, title: str, result) -> None:
        """`result` is the readings, or an error message."""
        self.set_busy(False)
        self.title = title
        if isinstance(result, str):
            self.markings = []
            self.save_btn.config(state="disabled")
            self.set_result(f"{title}\n\n{result}")
            self.status.config(text="")
            return
        self.markings = result
        self.show_markings()
        unsure = [i for i, m in enumerate(result) if m.confidence != "high" and not m.cut_off]
        if unsure:
            self.check(unsure)
        else:
            self.status.config(text="All numbers read clearly. Click Save.")

    def show_markings(self) -> None:
        self.set_result(f"{self.title}\n{self.heat_list_text()}\n\n"
                        + chalk_ocr.format_markings(self.markings))
        self.save_btn.config(state="normal" if self.markings else "disabled")

    def check(self, unsure) -> None:
        """Ask a person to confirm every number the reader is not sure of. Nothing unsure is
        saved as read: that is what keeps the saved results right."""
        win = tk.Toplevel(self.root)
        win.title("Please check these numbers")
        win.transient(self.root)
        win.grab_set()  # Save waits until these are checked
        ttk.Label(win, padding=8, text="The reader is not sure of these. Look at the photo, "
                  "correct the number if needed, then click OK.\nLeave a box empty if it is "
                  "not a number.").grid(row=0, column=0, columnspan=3, sticky="w")
        entries = []
        for n, i in enumerate(unsure, 1):
            m = self.markings[i]
            ttk.Label(win, text=f"Row {m.row}, Col {m.column}").grid(row=n, column=0, padx=8,
                                                                      sticky="w")
            var = tk.StringVar(value=m.text.replace("?", ""))
            ttk.Entry(win, textvariable=var, font=("Consolas", 14), width=10).grid(
                row=n, column=1, padx=4, pady=2)
            ttk.Label(win, text=m.note, foreground="gray").grid(row=n, column=2, padx=8,
                                                                sticky="w")
            entries.append((i, var))

        def ok():
            for _, var in entries:
                text = var.get().strip()
                if text and not text.isdigit():
                    messagebox.showerror("Digits only", f'"{text}" has letters or spaces.',
                                         parent=win)
                    return
            drop = set()
            for i, var in entries:
                text = var.get().strip()
                if not text:
                    drop.add(i)
                else:
                    self.markings[i] = self.markings[i].model_copy(update={
                        "text": text, "confidence": "high", "note": "checked by person"})
            self.markings = [m for i, m in enumerate(self.markings) if i not in drop]
            win.destroy()
            self.show_markings()
            self.status.config(text="Checked. Click Save.")

        ttk.Button(win, text="OK", command=ok).grid(row=len(unsure) + 1, column=1, pady=8)
        win.bind("<Return>", lambda e: ok())
        win.protocol("WM_DELETE_WINDOW", ok)  # closing keeps what is typed, like OK
        self.status.config(text=f"{len(unsure)} number(s) need checking")

    def save(self) -> None:
        new = not RESULTS.exists()
        with open(RESULTS, "a", newline="", encoding="utf-8") as f:
            out = csv.writer(f)
            if new:
                out.writerow(["time", "photo", "row", "column", "heat number", "how"])
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for m in self.markings:
                if m.cut_off:
                    continue
                how = "checked by person" if m.note == "checked by person" else "read"
                out.writerow([stamp, self.title, m.row, m.column, m.text, how])
        self.save_btn.config(state="disabled")
        self.status.config(text=f"Saved to {RESULTS.name}")

    def camera_clicked(self) -> None:
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap = None
                self.status.config(text="Could not open the camera")
                return
            self.camera_btn.config(text="Capture")
            self.status.config(text="Point the camera at the numbers, then press Capture")
            self.update_camera()
        elif self.frame is not None:
            frame = self.frame
            self.stop_camera()
            self.process(frame, "Camera capture")

    def update_camera(self) -> None:
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if ok:
            self.frame = frame
            self.show_image(frame)
        self.root.after(30, self.update_camera)

    def stop_camera(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.frame = None
        self.camera_btn.config(text="Camera")

    def close(self) -> None:
        self.stop_camera()
        self.root.destroy()


def run_app(offline: bool = False) -> None:
    if sys.platform == "win32":
        # Without this, Windows display scaling stretches the window and blurs the text
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    ChalkApp(root, offline)
    root.mainloop()


if __name__ == "__main__":
    run_app(offline="--claude" not in sys.argv)
