"""Separate comparison window. Reinhard stays here, not in the demo."""

import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox

os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".torch"))

import torch
from PIL import Image, ImageTk

from moodtransfer.data import fit_for_model, pil_to_tensor, tensor_to_pil
from moodtransfer.model import MoodTransferNet
from moodtransfer.paths import SAMPLE_DIR, WEIGHTS_PATH
from moodtransfer.reinhard import reinhard
from demo import RoundedButton, RoundedPanel, _fit

BG = "#0b0d10"
CARD = "#15191f"
INK = "#f5f7fa"
MUTED = "#e0e5ec"
LINE = "#303640"
CHIP = "#20252d"
ACTIVE_CHIP = "#343b46"
ACCENT = "#ffd84d"
ACCENT_HOVER = "#ffe27a"

SHORT_NAMES = {
    "Cross-image warm sunset": "Sunset",
    "Cross-image cool shade": "Shade",
    "Cross-image vivid color": "Vivid",
    "Cross-image foggy light": "Fog",
    "Same photo, warm sunset grade": "Same photo",
}

PANELS = ("Content", "Reference", "Reinhard", "Mood Transfer")


def _font(size, bold=False):
    family = "Segoe UI Semibold" if bold else "Segoe UI"
    return (family, size)


class Compare(tk.Tk):
    def __init__(self, net, device):
        super().__init__()
        self.net = net
        self.device = device
        self.title("Comparison")
        self.geometry("1280x720")
        self.minsize(1080, 620)
        self.state("zoomed")
        self.configure(bg=BG)
        self.content_path = None
        self.reference_path = None
        self.images = {}
        self._photos = {}
        self.samples = self._load_samples()
        self._build()
        if self.samples:
            self.after(80, lambda: self.use_sample(0))

    def _load_samples(self):
        path = os.path.join(SAMPLE_DIR, "manifest.json")
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 6))
        tk.Label(header, text="Comparison", bg=BG, fg=INK, font=_font(20, True)).pack(side="left")
        tk.Label(
            header,
            text="Mood Transfer beside the global Reinhard baseline.",
            bg=BG,
            fg=INK,
            font=_font(12, True),
        ).pack(side="left", padx=16)
        save = RoundedButton(
            header,
            text="Save sheet",
            command=self.save,
            parent_bg=BG,
            fill=ACCENT,
            text_color=BG,
            font=_font(10, True),
            padx=14,
            pady=8,
            radius=0,
            hover_fill=ACCENT_HOVER,
        )
        save.pack(side="right")

        footer = tk.Frame(self, bg=BG)
        footer.pack(side="bottom", fill="x", padx=24, pady=(4, 18))
        chips = tk.Frame(footer, bg=BG)
        chips.pack(fill="x")
        self.chip_labels = []
        for index, item in enumerate(self.samples):
            label = SHORT_NAMES.get(item["name"], item["name"])
            chip = RoundedButton(
                chips,
                text=label,
                command=lambda i=index: self.use_sample(i),
                parent_bg=BG,
                fill=CHIP,
                text_color=INK,
                font=_font(10, True),
                padx=12,
                pady=6,
                radius=0,
                outline=LINE,
                hover_fill=ACTIVE_CHIP,
            )
            chip.pack(side="left", padx=(0, 8))
            self.chip_labels.append(chip)
        self.note = tk.Label(footer, text="", bg=BG, fg=MUTED, font=_font(10), anchor="w")
        self.note.pack(fill="x", pady=(10, 0))

        row = tk.Frame(self, bg=BG)
        row.pack(fill="both", expand=True, padx=24, pady=8)
        self.canvases = {}
        for index, name in enumerate(PANELS):
            r, c = divmod(index, 2)
            row.columnconfigure(c, weight=1)
            row.rowconfigure(r, weight=1)
            card = RoundedPanel(row, parent_bg=BG, fill=CARD, outline=LINE, radius=0)
            card.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 8, 0), pady=(0 if r == 0 else 8, 0))
            tk.Label(card.content, text=name.upper(), bg=CARD, fg=MUTED, font=_font(9)).pack(anchor="w", padx=12, pady=(10, 0))
            canvas = tk.Canvas(card.content, bg=CARD, highlightthickness=0, bd=0, width=360, height=160)
            canvas.pack(fill="both", expand=True, padx=12, pady=(6, 12))
            canvas.bind("<Configure>", lambda _e, n=name: self._paint(n))
            self.canvases[name] = canvas

    def _mark_chip(self, index):
        for i, chip in enumerate(self.chip_labels):
            chip.set_colors(ACTIVE_CHIP if i == index else CHIP, INK)

    def use_sample(self, index):
        item = self.samples[index]
        self._mark_chip(index)
        self.content_path = os.path.join(SAMPLE_DIR, item["content"].replace("/", os.sep))
        self.reference_path = os.path.join(SAMPLE_DIR, item["reference"].replace("/", os.sep))
        self._run()

    def _paint(self, name):
        canvas = self.canvases[name]
        image = self.images.get(name)
        width = max(canvas.winfo_width(), 10)
        height = max(canvas.winfo_height(), 10)
        canvas.delete("all")
        if image is None:
            return
        preview = _fit(image, width, height, "contain")
        photo = ImageTk.PhotoImage(preview, master=canvas)
        self._photos[name] = photo
        canvas.create_image(0, 0, image=photo, anchor="nw")

    def _run(self):
        self.note.configure(text="Working…")
        self.update_idletasks()
        try:
            content_im = fit_for_model(Image.open(self.content_path), max_side=512)
            reference_im = fit_for_model(Image.open(self.reference_path), max_side=512)
            content = pil_to_tensor(content_im).unsqueeze(0).to(self.device)
            reference = pil_to_tensor(reference_im).unsqueeze(0).to(self.device)
            with torch.no_grad():
                ours, *_ = self.net(content, reference, alpha=1.0)
                baseline = reinhard(content, reference)
            self.images = {
                "Content": tensor_to_pil(content[0]),
                "Reference": tensor_to_pil(reference[0]),
                "Reinhard": tensor_to_pil(baseline[0]),
                "Mood Transfer": tensor_to_pil(ours[0]),
            }
            for name in PANELS:
                self._paint(name)
            self.note.configure(text="")
        except Exception as exc:
            messagebox.showerror("Comparison", str(exc))
            self.note.configure(text="The comparison failed.")

    def save(self):
        if "Mood Transfer" not in self.images:
            messagebox.showinfo("Comparison", "Open a pair before saving.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")], initialfile="comparison.png")
        if not path:
            return
        tiles = []
        for name in PANELS:
            image = self.images[name].copy()
            image.thumbnail((480, 480), Image.Resampling.LANCZOS)
            tiles.append(image)
        width = sum(tile.width for tile in tiles)
        height = max(tile.height for tile in tiles)
        sheet = Image.new("RGB", (width, height), (21, 25, 31))
        x = 0
        for tile in tiles:
            sheet.paste(tile, (x, (height - tile.height) // 2))
            x += tile.width
        sheet.save(path)
        self.note.configure(text=f"Saved {os.path.basename(path)}")


def main():
    if not os.path.exists(WEIGHTS_PATH):
        raise SystemExit(f"Missing weights at {WEIGHTS_PATH}. Run train.py first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MoodTransferNet().to(device)
    net.load_head(WEIGHTS_PATH, map_location=device)
    net.eval()
    Compare(net, device).mainloop()


if __name__ == "__main__":
    main()
