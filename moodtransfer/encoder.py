"""Frozen VGG-19 feature extractor. Weights download into the project .torch folder."""

import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Encoder(nn.Module):
    """VGG-19 convolutional stack, stopped at relu4_1 for mood features."""

    def __init__(self):
        super().__init__()
        print("Loading VGG-19 weights into MoodTransfer/.torch (about 550 MB on D:).")
        self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        for param in self.features.parameters():
            param.requires_grad_(False)
        self.eval()

    def forward(self, x, end=21):
        h = x
        for index, layer in enumerate(self.features):
            h = layer(h)
            if index + 1 == end:
                break
        return h

    def forward_cuts(self, x, cuts=(4, 9, 16, 21)):
        outs = []
        wanted = set(cuts)
        h = x
        for index, layer in enumerate(self.features):
            h = layer(h)
            if (index + 1) in wanted:
                outs.append(h)
            if index + 1 == cuts[-1]:
                break
        return outs


def normalize(rgb, mean, std):
    return (rgb - mean) / std
