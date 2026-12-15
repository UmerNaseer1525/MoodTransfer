"""Mood Transfer. Content photo, reference photo, strength. No baseline panel."""

import json
import os
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox

os.environ.setdefault("TORCH_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".torch"))

import torch
from PIL import Image, ImageTk

from moodtransfer.data import fit_for_model, pil_to_tensor
from moodtransfer.lab import lab_to_rgb, rgb_to_lab
from moodtransfer.model import MoodTransferNet
from moodtransfer.paths import SAMPLE_DIR, WEIGHTS_PATH

BG = "#0b0d10"
CARD = "#15191f"
INK = "#f5f7fa"
MUTED = "#e0e5ec"
LINE = "#303640"
CHIP = "#20252d"
ACTIVE_CHIP = "#343b46"
ACCENT = "#ffd84d"
ACCENT_HOVER = "#ef4444"
DANGER = "#e53935"
DANGER_HOVER = "#b91c1c"
CARD_RGB = (21, 25, 31)

SHORT_NAMES = {
    "Cross-image warm sunset": "Sunset",
    "Cross-image cool shade": "Shade",
    "Cross-image vivid color": "Vivid",
    "Cross-image foggy light": "Fog",
    "Same photo, warm sunset grade": "Same photo",
}


def _font(size, bold=False):
    family = "Segoe UI Semibold" if bold else "Segoe UI"
    return (family, size)


def _rounded_points(width, height, radius):
    radius = min(radius, width / 2, height / 2)
    return (
        radius, 0,
        width - radius, 0,
        width, radius,
        width, height - radius,
        width - radius, height,
        radius, height,
        0, height - radius,
        0, radius,
    )


class RoundedButton(tk.Canvas):
    def __init__(
        self,
        parent,
        text,
        command,
        parent_bg,
        fill,
        text_color,
        font,
        padx=12,
        pady=6,
        radius=0,
        outline=None,
        hover_fill=None,
    ):
        font_metrics = tkfont.Font(root=parent, font=font)
        self.button_width = max(40, font_metrics.measure(text) + 2 * padx)
        self.button_height = max(28, font_metrics.metrics("linespace") + 2 * pady)
        super().__init__(
            parent,
            width=self.button_width,
            height=self.button_height,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
        )
        self.text = text
        self.command = command
        self.fill = fill
        self.text_color = text_color
        self.font = font
        self.radius = radius
        self.outline = outline or fill
        self.hover_fill = hover_fill or fill
        self.hovered = False
        self.bind("<Configure>", self._draw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", lambda _event: self.command())
        self._draw()

    def _draw(self, _event=None):
        width = max(self.winfo_width(), self.button_width)
        height = max(self.winfo_height(), self.button_height)
        self.delete("all")
        if self.radius:
            self.create_polygon(
                *_rounded_points(width - 1, height - 1, self.radius),
                smooth=True,
                splinesteps=12,
                fill=self.hover_fill if self.hovered else self.fill,
                outline=self.outline,
                width=1,
            )
        else:
            self.create_rectangle(
                0,
                0,
                width - 1,
                height - 1,
                fill=self.hover_fill if self.hovered else self.fill,
                outline=self.outline,
                width=1,
            )
        self.create_text(
            width / 2,
            height / 2,
            text=self.text,
            fill=self.text_color,
            font=self.font,
        )

    def _on_enter(self, _event):
        self.hovered = True
        self._draw()

    def _on_leave(self, _event):
        self.hovered = False
        self._draw()

    def set_colors(self, fill, text_color):
        self.fill = fill
        self.text_color = text_color
        self._draw()


class RoundedPanel(tk.Frame):
    def __init__(self, parent, parent_bg, fill, outline, radius=0):
        super().__init__(parent, bg=parent_bg, highlightthickness=0, bd=0)
        self.fill = fill
        self.outline = outline
        self.radius = radius
        self.canvas = tk.Canvas(self, bg=parent_bg, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.content = tk.Frame(self.canvas, bg=fill, highlightthickness=0, bd=0)
        self.window = self.canvas.create_window(0, 0, anchor="nw", window=self.content)
        self.canvas.bind("<Configure>", self._resize)

    def _resize(self, event):
        width = max(event.width, 1)
        height = max(event.height, 1)
        inset = min(6, width // 4, height // 4)
        self.canvas.delete("panel")
        if self.radius:
            self.canvas.create_polygon(
                *_rounded_points(width - 1, height - 1, self.radius),
                smooth=True,
                splinesteps=12,
                fill=self.fill,
                outline=self.outline,
                width=1,
                tags="panel",
            )
        else:
            self.canvas.create_rectangle(
                0,
                0,
                width - 1,
                height - 1,
                fill=self.fill,
                outline=self.outline,
                width=1,
                tags="panel",
            )
        self.canvas.tag_lower("panel")
        self.canvas.coords(self.window, inset, inset)
        self.canvas.itemconfigure(
            self.window,
            width=max(width - 2 * inset, 1),
            height=max(height - 2 * inset, 1),
        )


class Splash(tk.Tk):
    def __init__(self, on_close):
        super().__init__()
        self.on_close = on_close
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.configure(bg=BG)
        self.attributes("-alpha", 0.0)
        width = self.winfo_screenwidth()
        height = self.winfo_screenheight()
        self.geometry(f"{width}x{height}+0+0")
        self.attributes("-fullscreen", True)

        panel = tk.Frame(self, bg=BG)
        panel.pack(fill="both", expand=True)
        close = RoundedButton(
            panel,
            text="Close",
            command=self.on_close,
            parent_bg=BG,
            fill=DANGER,
            text_color=INK,
            font=_font(10, True),
            radius=0,
            hover_fill=DANGER_HOVER,
        )
        close.place(relx=1.0, x=-28, y=24, anchor="ne")
        content = tk.Frame(panel, bg=BG)
        content.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(
            content,
            text="Mood Transfer - DIP Project",
            bg=BG,
            fg=INK,
            font=_font(32, True),
        ).pack(pady=(0, 20))
        tk.Frame(content, bg=ACCENT, width=240, height=3).pack(pady=(0, 20))
        tk.Label(
            content,
            text="Umer Naseer  -  Malik Zain  -  Abubakar Afzal",
            bg=BG,
            fg=MUTED,
            font=_font(14),
        ).pack()

    def fade_to(self, target, on_complete):
        start = float(self.attributes("-alpha"))
        steps = 16

        def animate(step=1):
            alpha = start + (target - start) * step / steps
            self.attributes("-alpha", alpha)
            if step < steps:
                self.after(25, animate, step + 1)
            else:
                on_complete()

        animate()


def _fit(image, width, height, mode):
    """cover fills the frame. contain shows the whole photograph."""
    width = max(int(width), 1)
    height = max(int(height), 1)
    if mode == "cover":
        scale = max(width / image.width, height / image.height)
        resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
        left = max(0, (resized.width - width) // 2)
        top = max(0, (resized.height - height) // 2)
        return resized.crop((left, top, left + width, top + height))
    scale = min(width / image.width, height / image.height)
    resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (width, height), CARD_RGB)
    sheet.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return sheet


class StrengthSlider(tk.Canvas):
    """Thin slider. The stock Scale control looks like a form field."""

    def __init__(self, parent, variable, command):
        super().__init__(parent, height=28, bg=BG, highlightthickness=0, bd=0)
        self.variable = variable
        self.command = command
        self.bind("<Configure>", lambda _e: self.redraw())
        self.bind("<Button-1>", self._set)
        self.bind("<B1-Motion>", self._set)

    def redraw(self):
        width = max(self.winfo_width(), 20)
        y = 14
        value = self.variable.get() / 100.0
        x = 10 + value * (width - 20)
        self.delete("all")
        self.create_line(10, y, width - 10, y, fill=LINE, width=3, capstyle="round")
        self.create_line(10, y, x, y, fill=INK, width=3, capstyle="round")
        self.create_oval(x - 7, y - 7, x + 7, y + 7, fill=CARD, outline=INK, width=2)

    def _set(self, event):
        width = max(self.winfo_width(), 20)
        portion = (event.x - 10) / max(width - 20, 1)
        portion = min(1.0, max(0.0, portion))
        self.variable.set(int(round(portion * 100)))
        self.redraw()
        self.command(self.variable.get())


class Demo(tk.Tk):
    def __init__(self, net, device):
        super().__init__()
        self.net = net
        self.device = device
        self.title("Mood Transfer")
        self.geometry("1180x760")
        self.minsize(980, 640)
        self.state("zoomed")
        self.attributes("-alpha", 0.0)
        self.configure(bg=BG)
        self.content_path = None
        self.reference_path = None
        self.content_image = None
        self.reference_image = None
        self.result_image = None
        self.pair_name = None
        self._content_lab = None
        self._full_lab = None
        self._slide_job = None
        self._photos = {}
        self.samples = self._load_samples()
        self._build()
        self.after(25, self._fade_in)
        if self.samples:
            self.after(425, lambda: self.use_sample(0))

    def _fade_in(self, step=1):
        steps = 16
        if step == 1:
            self.lift()
        self.attributes("-alpha", min(step / steps, 1.0))
        if step < steps:
            self.after(25, self._fade_in, step + 1)

    def _load_samples(self):
        path = os.path.join(SAMPLE_DIR, "manifest.json")
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _build(self):
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=28, pady=(22, 8))
        titles = tk.Frame(header, bg=BG)
        titles.pack(side="left", fill="x", expand=True)
        tk.Label(titles, text="Mood Transfer", bg=BG, fg=INK, font=_font(22, True)).pack(anchor="w")
        tk.Label(
            titles,
            text="The photograph stays. The reference only lends its light and color.",
            bg=BG,
            fg=INK,
            font=_font(12, True),
        ).pack(anchor="w", pady=(2, 0))
        close_btn = self._button(header, "Close", self.destroy, danger=True)
        close_btn.pack(side="right", anchor="n", padx=(8, 0), pady=6)
        self.save_btn = self._button(header, "Save image", self.save, solid=True)
        self.save_btn.pack(side="right", anchor="n", pady=6)

        footer = tk.Frame(self, bg=BG)
        footer.pack(side="bottom", fill="x", padx=28, pady=(8, 20))
        slider_row = tk.Frame(footer, bg=BG)
        slider_row.pack(fill="x")
        tk.Label(slider_row, text="Strength", bg=BG, fg=INK, font=_font(11, True)).pack(side="left")
        self.alpha = tk.IntVar(value=100)
        self.slider = StrengthSlider(slider_row, self.alpha, self._on_strength)
        self.slider.pack(side="left", padx=16, fill="x", expand=True)
        self.strength_value = tk.Label(slider_row, text="100", bg=BG, fg=INK, font=_font(12, True), width=4, anchor="e")
        self.strength_value.pack(side="right")

        chips = tk.Frame(footer, bg=BG)
        chips.pack(fill="x", pady=(12, 0))
        tk.Label(chips, text="Examples", bg=BG, fg=INK, font=_font(11, True)).pack(side="left", padx=(0, 10))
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

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=28, pady=(8, 4))
        body.columnconfigure(0, minsize=300, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        sources = tk.Frame(body, bg=BG)
        sources.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        sources.rowconfigure(0, weight=1)
        sources.rowconfigure(1, weight=1)
        sources.columnconfigure(0, weight=1)
        self.content_well = self._source(sources, 0, "Content", self.open_content)
        self.reference_well = self._source(sources, 1, "Reference", self.open_reference)

        stage = RoundedPanel(body, parent_bg=BG, fill=CARD, outline=LINE, radius=0)
        stage.grid(row=0, column=1, sticky="nsew")
        top = tk.Frame(stage.content, bg=CARD)
        top.pack(fill="x", padx=16, pady=(14, 0))
        tk.Label(top, text="RESULT", bg=CARD, fg=INK, font=_font(10, True)).pack(side="left")
        self.result_name = tk.Label(top, text="", bg=CARD, fg=INK, font=_font(10, True))
        self.result_name.pack(side="right")
        self.result_canvas = tk.Canvas(stage.content, bg=CARD, highlightthickness=0, bd=0, width=480, height=240)
        self.result_canvas.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.result_canvas.bind("<Configure>", lambda _e: self._paint("result"))

    def _button(self, parent, text, command, solid=False, danger=False):
        bg = DANGER if danger else ACCENT if solid else CARD
        fg = INK if danger else BG if solid else INK
        hover = DANGER_HOVER if danger else ACCENT_HOVER if solid else "#262c35"
        return RoundedButton(
            parent,
            text=text,
            command=command,
            parent_bg=BG,
            fill=bg,
            text_color=fg,
            font=_font(10, True),
            padx=16,
            pady=8,
            radius=0,
            hover_fill=hover,
        )

    def _source(self, parent, row, title, command):
        card = RoundedPanel(parent, parent_bg=BG, fill=CARD, outline=LINE, radius=0)
        card.grid(row=row, column=0, sticky="nsew", pady=(0, 12) if row == 0 else 0)
        head = tk.Frame(card.content, bg=CARD)
        head.pack(fill="x", padx=12, pady=(10, 0))
        tk.Label(head, text=title.upper(), bg=CARD, fg=INK, font=_font(10, True)).pack(side="left")
        choose = RoundedButton(
            head,
            text="Choose",
            command=command,
            parent_bg=CARD,
            fill=CARD,
            text_color=INK,
            font=_font(10, True),
            padx=10,
            pady=4,
            radius=0,
            outline=LINE,
            hover_fill=ACTIVE_CHIP,
        )
        choose.pack(side="right")
        canvas = tk.Canvas(card.content, bg=CARD, highlightthickness=0, bd=0, width=260, height=120)
        canvas.pack(fill="both", expand=True, padx=8, pady=(6, 8))
        name = tk.Label(card.content, text="No photo yet", bg=CARD, fg=INK, font=_font(10, True), anchor="w")
        name.pack(fill="x", padx=12, pady=(0, 10))
        key = title.lower()
        canvas.bind("<Configure>", lambda _e, k=key: self._paint(k))
        return {"canvas": canvas, "name": name, "key": key}

    def _mark_chip(self, index):
        for i, chip in enumerate(self.chip_labels):
            if i == index:
                chip.set_colors(ACTIVE_CHIP, INK)
            else:
                chip.set_colors(CHIP, INK)

    def open_content(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp")])
        if path:
            self._mark_chip(-1)
            self.pair_name = None
            self.content_path = path
            self._transfer()

    def open_reference(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp")])
        if path:
            self._mark_chip(-1)
            self.pair_name = None
            self.reference_path = path
            self._transfer()

    def use_sample(self, index):
        item = self.samples[index]
        self._mark_chip(index)
        self.pair_name = SHORT_NAMES.get(item["name"], item["name"])
        self.content_path = os.path.join(SAMPLE_DIR, item["content"].replace("/", os.sep))
        self.reference_path = os.path.join(SAMPLE_DIR, item["reference"].replace("/", os.sep))
        self._transfer()

    def _on_strength(self, _value):
        self.strength_value.configure(text=str(self.alpha.get()))
        if self._full_lab is None:
            return
        if self._slide_job is not None:
            self.after_cancel(self._slide_job)
        self._slide_job = self.after(30, self._blend)

    def _paint(self, key):
        if key == "result":
            canvas = self.result_canvas
            image = self.result_image
            empty = "Open a content photo and a reference."
        elif key == "content":
            canvas = self.content_well["canvas"]
            image = self.content_image
            empty = "Choose a content photo"
        else:
            canvas = self.reference_well["canvas"]
            image = self.reference_image
            empty = "Choose a reference"
        width = max(canvas.winfo_width(), 10)
        height = max(canvas.winfo_height(), 10)
        canvas.delete("all")
        if image is None:
            canvas.create_text(width / 2, height / 2, text=empty, fill=MUTED, font=_font(11))
            return
        fitted = _fit(image, width, height, "cover" if key != "result" else "contain")
        photo = ImageTk.PhotoImage(fitted, master=canvas)
        self._photos[key] = photo
        canvas.create_image(0, 0, image=photo, anchor="nw")

    def _show_sources(self):
        if self.content_path:
            self.content_image = Image.open(self.content_path).convert("RGB")
            self.content_well["name"].configure(text=self.pair_name or os.path.basename(self.content_path))
        if self.reference_path:
            self.reference_image = Image.open(self.reference_path).convert("RGB")
            self.reference_well["name"].configure(text=self.pair_name or os.path.basename(self.reference_path))
        self._paint("content")
        self._paint("reference")

    def _transfer(self):
        self._show_sources()
        if not self.content_path or not self.reference_path:
            self.note.configure(text="Both photos are needed.")
            return
        self.note.configure(text="Working…")
        self.update_idletasks()
        try:
            content_im = fit_for_model(Image.open(self.content_path), max_side=512)
            reference_im = fit_for_model(Image.open(self.reference_path), max_side=512)
            content = pil_to_tensor(content_im).unsqueeze(0).to(self.device)
            reference = pil_to_tensor(reference_im).unsqueeze(0).to(self.device)
            with torch.no_grad():
                full_lab, *_ = self.net.forward_lab(content, reference, alpha=1.0)
                self._content_lab = rgb_to_lab(content)
                self._full_lab = full_lab
            self._blend()
            self.note.configure(text="")
        except Exception as exc:
            self._content_lab = None
            self._full_lab = None
            messagebox.showerror("Mood Transfer", str(exc))
            self.note.configure(text="The transfer failed.")

    def _blend(self):
        self._slide_job = None
        if self._content_lab is None or self._full_lab is None:
            return
        strength = self.alpha.get() / 100.0
        with torch.no_grad():
            lab = self._content_lab + strength * (self._full_lab - self._content_lab)
            rgb = lab_to_rgb(lab).clamp(0, 1)
        array = (rgb[0].detach().permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
        self.result_image = Image.fromarray(array, "RGB")
        self.result_name.configure(text=f"{self.alpha.get()}%")
        self._paint("result")

    def save(self):
        if self.result_image is None:
            messagebox.showinfo("Mood Transfer", "Make a transfer before saving.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="mood.png",
        )
        if path:
            self.result_image.save(path)
            self.note.configure(text=f"Saved {os.path.basename(path)}")


def main():
    if not os.path.exists(WEIGHTS_PATH):
        raise SystemExit(f"Missing weights at {WEIGHTS_PATH}. Run train.py first.")
    cancelled = threading.Event()
    loaded = {}
    splash_shown_at = {}

    def close_splash():
        cancelled.set()
        splash.quit()
        splash.destroy()

    splash = Splash(close_splash)

    def load_model():
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            net = MoodTransferNet().to(device)
            net.load_head(WEIGHTS_PATH, map_location=device)
            net.eval()
            loaded["net"] = net
            loaded["device"] = device
        except Exception as exc:
            loaded["error"] = exc
        loaded["done"] = True

    def poll_model_load():
        if cancelled.is_set():
            return
        if not loaded.get("done"):
            splash.after(80, poll_model_load)
            return
        if "error" in loaded:
            messagebox.showerror(
                "Mood Transfer",
                f"Could not load the model:\n{loaded['error']}",
                parent=splash,
            )
            close_splash()
            return

        def finish_splash():
            splash.quit()

        visible_for = time.monotonic() - splash_shown_at["time"]
        remaining_ms = max(0, int((3.0 - visible_for) * 1000))
        splash.after(remaining_ms, finish_splash)

    def start_model_load():
        splash_shown_at["time"] = time.monotonic()
        worker = threading.Thread(target=load_model, name="model-loader", daemon=True)
        worker.start()
        poll_model_load()

    splash.after(50, lambda: splash.fade_to(1.0, start_model_load))
    splash.mainloop()
    if not cancelled.is_set() and "net" in loaded:
        app = Demo(loaded["net"], loaded["device"])
        app.after(450, splash.destroy)
        app.mainloop()


if __name__ == "__main__":
    main()
