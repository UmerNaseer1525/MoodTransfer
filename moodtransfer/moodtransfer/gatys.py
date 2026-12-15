"""Short Gatys optimization, used only as a painterly baseline in the report."""

import torch
import torch.nn.functional as F

def _gram(features):
    batch, channels, height, width = features.shape
    matrix = features.view(batch, channels, height * width)
    gram = torch.bmm(matrix, matrix.transpose(1, 2))
    return gram / (channels * height * width)


def gatys_transfer(content, reference, encoder, mean, std, steps=30, style_weight=4e3, tv_weight=1e-4):
    """Optimize one image so its VGG texture statistics move toward the reference."""
    device = content.device
    opt = content.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([opt], lr=0.05)
    cuts = (4, 9, 16, 21)
    with torch.no_grad():
        content_feat = encoder.forward((content - mean) / std, end=21)
        style_grams = [
            _gram(feat)
            for feat in encoder.forward_cuts((reference - mean) / std, cuts)
        ]
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        current = opt.clamp(0, 1)
        feats = encoder.forward_cuts((current - mean) / std, cuts)
        content_loss = F.mse_loss(feats[-1], content_feat)
        style_loss = 0.0
        for feat, gram in zip(feats, style_grams):
            style_loss = style_loss + F.mse_loss(_gram(feat), gram)
        tv = (current[:, :, :, 1:] - current[:, :, :, :-1]).abs().mean()
        tv = tv + (current[:, :, 1:, :] - current[:, :, :-1, :]).abs().mean()
        loss = content_loss + style_weight * style_loss + tv_weight * tv
        loss.backward()
        optimizer.step()
    return opt.detach().clamp(0, 1)
