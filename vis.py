"""Contact sheets for the report. Drawn with Pillow so matplotlib is not required."""

import os

from PIL import Image, ImageDraw, ImageFont

from .data import tensor_to_pil


def _font(size=14):
    windir = os.environ.get("WINDIR", r"C:\Windows")
    path = os.path.join(windir, "Fonts", "arial.ttf")
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _header(text, width, font):
    band = Image.new("RGB", (width, 26), (27, 58, 75))
    draw = ImageDraw.Draw(band)
    draw.text((8, 5), text, fill=(255, 255, 255), font=font)
    return band


def montage(rows, headers, path, tile=176):
    """rows is a list of lists of RGB tensors. headers labels the columns."""
    font = _font(13)
    tiles = []
    for row in rows:
        images = []
        for tensor in row:
            image = tensor_to_pil(tensor)
            image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (tile, tile), (255, 255, 255))
            canvas.paste(image, ((tile - image.width) // 2, (tile - image.height) // 2))
            images.append(canvas)
        tiles.append(images)
    width = tile * len(headers)
    header_row = Image.new("RGB", (width, 26), (27, 58, 75))
    x = 0
    for title in headers:
        header_row.paste(_header(title, tile, font), (x, 0))
        x += tile
    sheet = Image.new("RGB", (width, 26 + tile * len(tiles)), (255, 255, 255))
    sheet.paste(header_row, (0, 0))
    for r, images in enumerate(tiles):
        for c, image in enumerate(images):
            sheet.paste(image, (c * tile, 26 + r * tile))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sheet.save(path)
    return path


def plot_loss(values, path):
    width, height = 680, 300
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font(14)
    draw.text((28, 8), "Training loss (low-frequency Lab)", fill=(27, 58, 75), font=font)
    if len(values) < 2:
        image.save(path)
        return
    lo, hi = min(values), max(values)
    if hi - lo < 1e-8:
        hi = lo + 1.0
    pad_x, pad_y = 36, 28
    points = []
    for index, value in enumerate(values):
        x = pad_x + (width - 2 * pad_x) * index / (len(values) - 1)
        y = height - pad_y - (height - 2 * pad_y - 10) * (value - lo) / (hi - lo)
        points.append((x, y))
    draw.line(points, fill=(31, 106, 100), width=2)
    draw.text((pad_x, height - 22), f"steps: {len(values)}    last: {values[-1]:.4f}", fill=(60, 70, 80), font=font)
    image.save(path)
