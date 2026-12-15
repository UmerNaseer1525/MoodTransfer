"""Spatially varying mood head. VGG stays frozen; only this head is trained."""

import torch
import torch.nn as nn

from .detail import detail_lock
from .encoder import IMAGENET_MEAN, IMAGENET_STD, Encoder
from .lab import clamp_lab, lab_to_rgb, rgb_to_lab


class MoodTransferNet(nn.Module):
    """Predict a smooth Lab gain and bias from a reference, then lock content detail."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.sigma = 3.0
        self.sigma_base_size = 160.0
        self.vgg_proj = nn.Linear(512 * 2, 32)
        self.param_mlp = nn.Sequential(
            nn.Linear(32 + 12, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 12),
        )
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self._init_head()
        for param in self.encoder.parameters():
            param.requires_grad_(False)

    def _init_head(self):
        for layer in [self.vgg_proj, *self.param_mlp]:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.param_mlp[-1].weight)
        nn.init.zeros_(self.param_mlp[-1].bias)
        nn.init.zeros_(self.vgg_proj.weight)
        nn.init.zeros_(self.vgg_proj.bias)

    def trainable_parameters(self):
        for name, param in self.named_parameters():
            if name.startswith("encoder."):
                continue
            if param.requires_grad:
                yield param

    def sigma_for(self, height):
        return float(self.sigma) * (float(height) / float(self.sigma_base_size))

    def head_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def load_head(self, path, map_location="cpu"):
        blob = torch.load(path, map_location=map_location)
        state = self.state_dict()
        state.update(blob["head"])
        self.load_state_dict(state)
        if "sigma" in blob:
            self.sigma = float(blob["sigma"])
        return blob

    def _alpha(self, alpha, reference):
        if not torch.is_tensor(alpha):
            alpha = torch.tensor(float(alpha), device=reference.device, dtype=reference.dtype)
        else:
            alpha = alpha.to(device=reference.device, dtype=reference.dtype)
        if alpha.ndim == 0:
            return alpha.view(1, 1, 1, 1)
        return alpha.view(-1, 1, 1, 1)

    def _lightness_weight(self, lab):
        level = (lab[:, 0:1] / 100.0).clamp(0, 1)
        return level * level * (3.0 - 2.0 * level)

    def _region_stats(self, lab):
        level = (lab[:, 0:1] / 100.0).clamp(0, 1)
        dark = (1.0 - level).pow(2)
        bright = level.pow(2)

        def mean_std(mask):
            denom = mask.sum(dim=(2, 3)).clamp_min(1e-5)
            mean = (lab * mask).sum(dim=(2, 3)) / denom
            var = ((lab - mean[:, :, None, None]) ** 2 * mask).sum(dim=(2, 3)) / denom
            return mean, var.clamp_min(1.0).sqrt()

        dark_mean, dark_std = mean_std(dark)
        bright_mean, bright_std = mean_std(bright)
        return dark_mean, dark_std, bright_mean, bright_std

    def _blend(self, dark, bright, weight):
        return dark[:, :, None, None] * (1.0 - weight) + bright[:, :, None, None] * weight

    def _closed_form(self, content_lab, reference):
        """Match shadow and highlight Lab statistics. Global Reinhard is the special case with one region."""
        ref_lab = rgb_to_lab(reference)
        content_dark, content_dark_std, content_bright, content_bright_std = self._region_stats(content_lab)
        ref_dark, ref_dark_std, ref_bright, ref_bright_std = self._region_stats(ref_lab)
        weight = self._lightness_weight(content_lab)
        content_mean = self._blend(content_dark, content_bright, weight)
        ref_mean = self._blend(ref_dark, ref_bright, weight)
        content_std = self._blend(content_dark_std, content_bright_std, weight).clamp_min(1.0)
        ref_std = self._blend(ref_dark_std, ref_bright_std, weight)
        scale = (ref_std / content_std).clamp(0.55, 1.70)
        return (content_lab - content_mean) * scale + ref_mean

    def _region_means(self, lab):
        dark, _dark_std, bright, _bright_std = self._region_stats(lab)
        return dark, bright

    def _predict(self, content, reference, content_lab):
        self.encoder.eval()
        with torch.no_grad():
            reference_feat = self.encoder((reference - self.mean) / self.std)
        ref_lab = rgb_to_lab(reference)
        dark, bright = self._region_means(ref_lab)
        global_mu = ref_lab.mean(dim=(2, 3))
        global_sd = ref_lab.std(dim=(2, 3))
        stats = torch.cat(
            [
                dark[:, 0:1] / 100.0, dark[:, 1:2] / 128.0, dark[:, 2:3] / 128.0,
                bright[:, 0:1] / 100.0, bright[:, 1:2] / 128.0, bright[:, 2:3] / 128.0,
                global_mu[:, 0:1] / 100.0, global_mu[:, 1:2] / 128.0, global_mu[:, 2:3] / 128.0,
                global_sd / 25.0,
            ],
            dim=1,
        )
        pooled = torch.cat(
            [reference_feat.mean(dim=(2, 3)), reference_feat.std(dim=(2, 3))], dim=1
        )
        pooled = pooled / pooled.detach().std(dim=1, keepdim=True).clamp_min(1e-3)
        raw = self.param_mlp(torch.cat([self.vgg_proj(pooled), stats], dim=1))
        shadow_gain = 0.55 * torch.tanh(raw[:, 0:3])
        shadow_bias = torch.stack(
            [30.0 * torch.tanh(raw[:, 3]), 35.0 * torch.tanh(raw[:, 4]), 35.0 * torch.tanh(raw[:, 5])],
            dim=1,
        )
        high_gain = 0.55 * torch.tanh(raw[:, 6:9])
        high_bias = torch.stack(
            [30.0 * torch.tanh(raw[:, 9]), 35.0 * torch.tanh(raw[:, 10]), 35.0 * torch.tanh(raw[:, 11])],
            dim=1,
        )
        weight = self._lightness_weight(content_lab)
        delta_gain = shadow_gain[:, :, None, None] * (1.0 - weight) + high_gain[:, :, None, None] * weight
        delta_bias = shadow_bias[:, :, None, None] * (1.0 - weight) + high_bias[:, :, None, None] * weight
        return delta_gain, delta_bias

    def forward_lab(self, content, reference, alpha=1.0):
        content_lab = rgb_to_lab(content)
        base = self._closed_form(content_lab, reference)
        delta_gain, delta_bias = self._predict(content, reference, content_lab)
        lab_mood = clamp_lab(base * (1.0 + delta_gain) + delta_bias)
        sigma = self.sigma_for(content_lab.shape[-2])
        locked = clamp_lab(detail_lock(content_lab, lab_mood, sigma))
        strength = self._alpha(alpha, content)
        lab_out = clamp_lab(content_lab + strength * (locked - content_lab))
        return lab_out, delta_gain, delta_bias, sigma

    def forward(self, content, reference, alpha=1.0):
        lab_out, delta_gain, delta_bias, sigma = self.forward_lab(content, reference, alpha)
        rgb = lab_to_rgb(lab_out).clamp(0, 1)
        return rgb, lab_out, delta_gain, delta_bias, sigma
