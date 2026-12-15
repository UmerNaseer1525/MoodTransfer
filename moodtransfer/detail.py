"""Two-band lightness split. Fine detail stays with the content photograph."""

import torch
import torch.nn.functional as F


def blur(img, sigma):
    """Separable Gaussian blur. img is B,C,H,W."""
    if sigma < 0.35:
        return img
    k = max(3, int(sigma * 4) * 2 + 1)
    coords = torch.arange(k, device=img.device, dtype=img.dtype) - (k // 2)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = img.shape[1]
    ker_x = kernel.view(1, 1, 1, k).repeat(channels, 1, 1, 1)
    ker_y = kernel.view(1, 1, k, 1).repeat(channels, 1, 1, 1)
    pad = k // 2
    out = F.pad(img, (pad, pad, 0, 0), mode="reflect")
    out = F.conv2d(out, ker_x, groups=channels)
    out = F.pad(out, (0, 0, pad, pad), mode="reflect")
    out = F.conv2d(out, ker_y, groups=channels)
    return out


def detail_lock(lab_content, lab_mood, sigma):
    """Keep content lightness detail. Take smooth lightness and chroma from the mood."""
    lightness_c = lab_content[:, 0:1]
    lightness_m = lab_mood[:, 0:1]
    locked = blur(lightness_m, sigma) + (lightness_c - blur(lightness_c, sigma))
    return torch.cat([locked, lab_mood[:, 1:2], lab_mood[:, 2:3]], dim=1)
