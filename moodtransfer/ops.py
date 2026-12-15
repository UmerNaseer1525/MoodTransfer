"""Synthetic mood operators used to build training pairs without paired photographs."""

import random

import torch


def _vignette(height, width, strength, device, dtype):
    if strength <= 0:
        return torch.ones(1, height, width, device=device, dtype=dtype)
    yy = torch.linspace(-1, 1, height, device=device, dtype=dtype)
    xx = torch.linspace(-1, 1, width, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    radius = torch.sqrt(gx ** 2 + gy ** 2).clamp(0, 1.35)
    return (1.0 - strength * radius).clamp(0.45, 1.0).unsqueeze(0)


def apply_mood(img, params):
    """Apply one mood to a CxHxW RGB tensor in 0..1."""
    x = img * float(params["exposure"])
    wb = params["wb"].to(device=x.device, dtype=x.dtype).view(3, 1, 1)
    x = x * wb
    x = (x - 0.5) * float(params["contrast"]) + 0.5
    luma = 0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2]
    gray = luma.unsqueeze(0)
    x = gray + (x - gray) * float(params["sat"])
    weight = ((luma.clamp(0, 1) - 0.30) / 0.40).clamp(0, 1)
    weight = weight * weight * (3.0 - 2.0 * weight)
    shadow = params["shadow"].to(device=x.device, dtype=x.dtype).view(3, 1, 1)
    highlight = params["highlight"].to(device=x.device, dtype=x.dtype).view(3, 1, 1)
    tint = shadow * (1.0 - weight) + highlight * weight
    split = float(params["split"])
    x = x * (1.0 - split) + (x * tint) * split
    vig = _vignette(x.shape[1], x.shape[2], float(params["vignette"]), x.device, x.dtype)
    return (x * vig).clamp(0, 1)


def _triplet(rng, lo, hi):
    vals = [rng.uniform(lo, hi) for _ in range(3)]
    mean = sum(vals) / 3.0
    return [v / mean for v in vals]


def sample_params(rng=None):
    rng = rng or random
    return {
        "exposure": rng.uniform(0.82, 1.18),
        "wb": torch.tensor(_triplet(rng, 0.78, 1.22), dtype=torch.float32),
        "contrast": rng.uniform(0.80, 1.28),
        "sat": rng.uniform(0.55, 1.50),
        "shadow": torch.tensor([rng.uniform(0.60, 1.20) for _ in range(3)], dtype=torch.float32),
        "highlight": torch.tensor([rng.uniform(0.75, 1.35) for _ in range(3)], dtype=torch.float32),
        "split": rng.uniform(0.30, 0.85),
        "vignette": rng.uniform(0.0, 0.35),
    }


PRESETS = {
    "warm_sunset": {
        "exposure": 1.05,
        "wb": torch.tensor([1.22, 1.02, 0.76], dtype=torch.float32),
        "contrast": 1.08,
        "sat": 1.28,
        "shadow": torch.tensor([0.72, 0.82, 1.20], dtype=torch.float32),
        "highlight": torch.tensor([1.35, 1.05, 0.62], dtype=torch.float32),
        "split": 0.72,
        "vignette": 0.18,
    },
    "cool_shade": {
        "exposure": 0.96,
        "wb": torch.tensor([0.82, 0.98, 1.20], dtype=torch.float32),
        "contrast": 0.96,
        "sat": 0.88,
        "shadow": torch.tensor([0.75, 0.90, 1.22], dtype=torch.float32),
        "highlight": torch.tensor([0.88, 1.00, 1.18], dtype=torch.float32),
        "split": 0.58,
        "vignette": 0.08,
    },
    "vivid": {
        "exposure": 1.04,
        "wb": torch.tensor([1.06, 1.00, 0.94], dtype=torch.float32),
        "contrast": 1.16,
        "sat": 1.48,
        "shadow": torch.tensor([0.95, 0.98, 1.08], dtype=torch.float32),
        "highlight": torch.tensor([1.12, 1.02, 0.88], dtype=torch.float32),
        "split": 0.28,
        "vignette": 0.06,
    },
    "foggy": {
        "exposure": 1.08,
        "wb": torch.tensor([0.94, 0.98, 1.08], dtype=torch.float32),
        "contrast": 0.72,
        "sat": 0.58,
        "shadow": torch.tensor([0.90, 0.94, 1.08], dtype=torch.float32),
        "highlight": torch.tensor([1.02, 1.02, 1.05], dtype=torch.float32),
        "split": 0.22,
        "vignette": 0.02,
    },
}
