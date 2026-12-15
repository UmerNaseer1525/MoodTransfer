"""sRGB (0..1) to CIE Lab, and back. Images are tensors shaped B,3,H,W."""

import torch

_RGB_TO_XYZ = torch.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=torch.float32,
)
_XYZ_TO_RGB = torch.tensor(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=torch.float32,
)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32)
_DELTA = 6.0 / 29.0
_DELTA3 = _DELTA ** 3
_SCALE = 3.0 * _DELTA * _DELTA


def _srgb_to_linear(c):
    return torch.where(
        c <= 0.04045,
        c / 12.92,
        ((c + 0.055) / 1.055).clamp_min(0) ** 2.4,
    )


def _linear_to_srgb(c):
    c = c.clamp_min(0)
    return torch.where(
        c <= 0.0031308,
        12.92 * c,
        1.055 * c ** (1.0 / 2.4) - 0.055,
    )


def _f(t):
    return torch.where(t > _DELTA3, t.clamp_min(0).pow(1.0 / 3.0), t / _SCALE + 4.0 / 29.0)


def _f_inv(t):
    return torch.where(t > _DELTA, t ** 3, _SCALE * (t - 4.0 / 29.0))


def rgb_to_lab(rgb):
    matrix = _RGB_TO_XYZ.to(device=rgb.device, dtype=rgb.dtype)
    white = _WHITE.to(device=rgb.device, dtype=rgb.dtype)
    linear = _srgb_to_linear(rgb.clamp(0, 1))
    xyz = torch.einsum("oc,bchw->bohw", matrix, linear)
    f = _f(xyz / white.view(1, 3, 1, 1))
    lightness = 116.0 * f[:, 1:2] - 16.0
    a = 500.0 * (f[:, 0:1] - f[:, 1:2])
    b = 200.0 * (f[:, 1:2] - f[:, 2:3])
    return torch.cat([lightness, a, b], dim=1)


def lab_to_rgb(lab):
    matrix = _XYZ_TO_RGB.to(device=lab.device, dtype=lab.dtype)
    white = _WHITE.to(device=lab.device, dtype=lab.dtype)
    lightness, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    fy = (lightness + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    xyz = torch.cat([_f_inv(fx), _f_inv(fy), _f_inv(fz)], dim=1) * white.view(1, 3, 1, 1)
    linear = torch.einsum("oc,bchw->bohw", matrix, xyz)
    return _linear_to_srgb(linear).clamp(0, 1)


def clamp_lab(lab):
    return torch.cat(
        [
            lab[:, 0:1].clamp(0, 100),
            lab[:, 1:2].clamp(-128, 127),
            lab[:, 2:3].clamp(-128, 127),
        ],
        dim=1,
    )
