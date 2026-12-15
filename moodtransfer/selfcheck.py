"""Checks that do not need the trained weights."""

import torch

from .detail import detail_lock
from .lab import lab_to_rgb, rgb_to_lab


def run_checks():
    white = torch.ones(1, 3, 8, 8)
    lab = rgb_to_lab(white)
    if not (99.0 < float(lab[0, 0, 0, 0]) < 100.5):
        raise AssertionError(f"white L was {float(lab[0, 0, 0, 0])}")
    if float(lab[0, 1].abs().max()) > 1.5 or float(lab[0, 2].abs().max()) > 1.5:
        raise AssertionError("white a/b were not near zero")
    black = torch.zeros(1, 3, 8, 8)
    if float(rgb_to_lab(black)[0, 0].max()) > 0.5:
        raise AssertionError("black was not L near 0")

    rng = torch.Generator().manual_seed(0)
    sample = torch.rand(2, 3, 32, 32, generator=rng)
    back = lab_to_rgb(rgb_to_lab(sample))
    err = (back - sample).abs().mean().item()
    if err > 0.01:
        raise AssertionError(f"Lab round trip error {err:.4f}")

    content = torch.zeros(1, 3, 64, 64)
    content[:, 0, :, 32:] = 80
    content[:, 1, :, :] = 10
    content[:, 2, :, :] = -5
    mood = content.clone()
    mood[:, 0, :, :] = 40
    locked = detail_lock(content, mood, sigma=2.5)
    edge = (locked[0, 0, :, 1:] - locked[0, 0, :, :-1]).abs().max().item()
    if edge < 40:
        raise AssertionError(f"detail lock lost the edge, jump={edge:.2f}")
    print(f"self-check ok  roundtrip={err:.5f}  edge_jump={edge:.1f}")
    return True


if __name__ == "__main__":
    run_checks()
