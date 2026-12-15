"""Full-reference numbers used in the report. Lower hp_mae means edges were kept."""

import torch
import torch.nn.functional as F

from .detail import blur
from .lab import rgb_to_lab


def _ssim_map(x, y):
    sigma = 1.5
    mu_x = blur(x, sigma)
    mu_y = blur(y, sigma)
    sigma_x = blur(x * x, sigma) - mu_x ** 2
    sigma_y = blur(y * y, sigma) - mu_y ** 2
    sigma_xy = blur(x * y, sigma) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return num / den.clamp_min(1e-8)


def ssim(x, y):
    return _ssim_map(x, y).mean()


def psnr(x, y):
    mse = (x - y).pow(2).mean().clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def delta_e(rgb_a, rgb_b):
    lab_a = rgb_to_lab(rgb_a)
    lab_b = rgb_to_lab(rgb_b)
    distance = torch.sqrt((lab_a - lab_b).pow(2).sum(dim=1) + 1e-8)
    return distance.mean()


def highpass_mae(rgb_out, rgb_content, sigma):
    lab_out = rgb_to_lab(rgb_out)
    lab_content = rgb_to_lab(rgb_content)
    hp_out = lab_out[:, 0:1] - blur(lab_out[:, 0:1], sigma)
    hp_content = lab_content[:, 0:1] - blur(lab_content[:, 0:1], sigma)
    return (hp_out - hp_content).abs().mean()


def lightness_ssim(rgb_out, rgb_content):
    lab_out = rgb_to_lab(rgb_out)[:, 0:1] / 100.0
    lab_content = rgb_to_lab(rgb_content)[:, 0:1] / 100.0
    return ssim(lab_out, lab_content)


def score_pair(output, target, content, sigma):
    return {
        "psnr": float(psnr(output, target)),
        "ssim": float(ssim(output, target)),
        "delta_e": float(delta_e(output, target)),
        "hp_mae": float(highpass_mae(output, content, sigma)),
        "ssim_L": float(lightness_ssim(output, content)),
    }


def mean_scores(rows):
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def sobel_mag(lightness):
    kx = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=lightness.dtype, device=lightness.device
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=lightness.dtype, device=lightness.device
    ).view(1, 1, 3, 3)
    gx = F.conv2d(lightness, kx, padding=1)
    gy = F.conv2d(lightness, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
