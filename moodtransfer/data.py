"""Image download, training crops, and the fixed demo mood board."""

import json
import os
import random
import socket
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageDraw

from .ops import PRESETS, apply_mood
from .paths import DATA_DIR, IMAGE_DIR, SAMPLE_DIR

PICSUM_IDS = [
    10, 11, 15, 16, 17, 18, 20, 21, 24, 27, 28, 29, 36, 37, 42, 47, 48, 54,
    57, 60, 66, 70, 76, 82, 88, 91, 96, 100, 103, 110, 119, 129, 133, 137,
    146, 152, 164, 177, 180, 188, 193, 201, 206, 211, 219, 225, 237, 244,
    250, 256, 274, 287, 292, 306, 318, 334, 342, 349, 357, 365,
]
TARGET_COUNT = 24


def _resize_multiple(image, max_side=384, multiple=8):
    width, height = image.size
    scale = max_side / max(width, height)
    new_w = max(multiple, int(round(width * scale / multiple)) * multiple)
    new_h = max(multiple, int(round(height * scale / multiple)) * multiple)
    return image.resize((new_w, new_h), Image.Resampling.BICUBIC)


def _save_synthetic(path, rng):
    height = width = 384
    y = np.linspace(0, 1, height)[:, None, None]
    x = np.linspace(0, 1, width)[None, :, None]
    c1 = np.array([rng.randint(30, 220) for _ in range(3)], dtype=np.float32)
    c2 = np.array([rng.randint(30, 220) for _ in range(3)], dtype=np.float32)
    arr = c1 * (1 - y) + c2 * y + (c2 - c1) * x * 0.35
    image = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(10):
        x0, y0 = rng.randint(0, width - 30), rng.randint(0, height - 30)
        x1 = x0 + rng.randint(24, 170)
        y1 = y0 + rng.randint(24, 170)
        color = tuple(rng.randint(0, 255) for _ in range(3))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=color)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=color)
    image.save(path, quality=90)


def _download_one(pic_id, path):
    socket.setdefaulttimeout(12)
    url = f"https://picsum.photos/id/{pic_id}/384/384"
    request = urllib.request.Request(url, headers={"User-Agent": "MoodTransferCourseProject/1.0"})
    with urllib.request.urlopen(request, timeout=12) as response:
        data = response.read()
    if len(data) < 4000 or not data.startswith(b"\xff\xd8"):
        raise RuntimeError(f"id {pic_id} was not a jpeg")
    with open(path, "wb") as handle:
        handle.write(data)
    with Image.open(path) as image:
        image.convert("RGB").load()


def ensure_images():
    os.makedirs(IMAGE_DIR, exist_ok=True)
    existing = sorted(
        os.path.join(IMAGE_DIR, name)
        for name in os.listdir(IMAGE_DIR)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if len(existing) >= 8:
        return existing
    print("Downloading training photographs into MoodTransfer/data/images on D:.", flush=True)
    saved = list(existing)
    failures = 0
    for pic_id in PICSUM_IDS:
        if len(saved) >= TARGET_COUNT or failures >= 4:
            break
        path = os.path.join(IMAGE_DIR, f"img_{pic_id:03d}.jpg")
        if os.path.exists(path):
            saved.append(path)
            continue
        try:
            _download_one(pic_id, path)
            saved.append(path)
            print(f"  saved {os.path.basename(path)}", flush=True)
            failures = 0
        except Exception as exc:
            failures += 1
            print(f"  skip id {pic_id}: {exc}", flush=True)
            if os.path.exists(path):
                os.remove(path)
    if len(saved) < 8:
        print("Download was short. Drawing extra training images locally.", flush=True)
        rng = random.Random(7)
        while len(saved) < 20:
            path = os.path.join(IMAGE_DIR, f"synth_{len(saved):02d}.jpg")
            _save_synthetic(path, rng)
            saved.append(path)
    return sorted(saved)


def load_tensor(path, size, crop=True, flip=False, rng=None):
    rng = rng or random
    image = Image.open(path).convert("RGB")
    if crop:
        image = _resize_multiple(image, max_side=max(size + 48, int(size * 1.35)))
        width, height = image.size
        left = rng.randint(0, max(0, width - size))
        top = rng.randint(0, max(0, height - size))
        image = image.crop((left, top, left + size, top + size))
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.BICUBIC)
    else:
        image = _resize_multiple(image, max_side=size)
    array = np.asarray(image).astype(np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    if flip and rng.random() < 0.5:
        tensor = torch.flip(tensor, dims=[2])
    return tensor


def fit_for_model(image, max_side=512, multiple=8):
    """Resize a PIL image so the long side is max_side and both sides divide by 8."""
    image = image.convert("RGB")
    return _resize_multiple(image, max_side=max_side, multiple=multiple)


def pil_to_tensor(image):
    array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def tensor_to_pil(tensor):
    if tensor.dim() == 4:
        tensor = tensor[0]
    array = (tensor.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, "RGB")


def split_paths(paths):
    split_path = os.path.join(DATA_DIR, "split.json")
    rels = [os.path.relpath(path, IMAGE_DIR).replace("\\", "/") for path in paths]
    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        train = [os.path.join(IMAGE_DIR, name.replace("/", os.sep)) for name in saved["train"]]
        test = [os.path.join(IMAGE_DIR, name.replace("/", os.sep)) for name in saved["test"]]
        train = [path for path in train if os.path.exists(path)]
        test = [path for path in test if os.path.exists(path)]
        if len(train) >= 2 and len(test) >= 1:
            return train, test
    ordered = sorted(rels)
    n_test = 4 if len(ordered) > 8 else max(1, len(ordered) // 5)
    test_rels = ordered[-n_test:]
    train_rels = ordered[:-n_test]
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as handle:
        json.dump({"train": train_rels, "test": test_rels}, handle, indent=2)
    train = [os.path.join(IMAGE_DIR, name.replace("/", os.sep)) for name in train_rels]
    test = [os.path.join(IMAGE_DIR, name.replace("/", os.sep)) for name in test_rels]
    return train, test


def build_demo_samples(test_paths):
    os.makedirs(os.path.join(SAMPLE_DIR, "content"), exist_ok=True)
    os.makedirs(os.path.join(SAMPLE_DIR, "reference"), exist_ok=True)
    names = ["warm_sunset", "cool_shade", "vivid", "foggy"]
    titles = {
        "warm_sunset": "Cross-image warm sunset",
        "cool_shade": "Cross-image cool shade",
        "vivid": "Cross-image vivid color",
        "foggy": "Cross-image foggy light",
    }
    manifest = []
    count = min(4, len(test_paths))
    for index in range(count):
        preset = names[index]
        content_path = test_paths[index]
        reference_path = test_paths[(index + 1) % len(test_paths)]
        content = load_tensor(content_path, size=384, crop=False, flip=False)
        other = load_tensor(reference_path, size=384, crop=False, flip=False)
        reference = apply_mood(other, PRESETS[preset])
        stem = f"{index + 1:02d}"
        tensor_to_pil(content).save(os.path.join(SAMPLE_DIR, "content", f"{stem}.png"))
        tensor_to_pil(reference).save(os.path.join(SAMPLE_DIR, "reference", f"{stem}.png"))
        manifest.append(
            {
                "name": titles[preset],
                "content": f"content/{stem}.png",
                "reference": f"reference/{stem}.png",
            }
        )
    if test_paths:
        content = load_tensor(test_paths[0], size=384, crop=False, flip=False)
        reference = apply_mood(content, PRESETS["warm_sunset"])
        tensor_to_pil(content).save(os.path.join(SAMPLE_DIR, "content", "05.png"))
        tensor_to_pil(reference).save(os.path.join(SAMPLE_DIR, "reference", "05.png"))
        manifest.append(
            {
                "name": "Same photo, warm sunset grade",
                "content": "content/05.png",
                "reference": "reference/05.png",
            }
        )
    with open(os.path.join(SAMPLE_DIR, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def prepare_dataset():
    paths = ensure_images()
    train, test = split_paths(paths)
    build_demo_samples(test)
    return train, test
