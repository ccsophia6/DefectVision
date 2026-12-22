"""Classification backbones and post-stage attention modules."""

import torch
from torch import nn
from torchvision import models

NAMES = ("resnet18", "resnet50", "mobile", "se", "cbam", "cbam4")
LABELS = ("Cr", "In", "Pa", "PS", "RS", "Sc")
ZH = ("裂纹", "夹杂物", "斑块", "点蚀", "氧化铁皮压入", "划痕")


class CBAM(nn.Module):
    """Shared channel MLP followed by a spatial gate over channel statistics."""

    def __init__(self, channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // 16, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 16, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        avg = x.mean((2, 3), keepdim=True)
        peak = x.amax((2, 3), keepdim=True)
        x = x * (self.mlp(avg) + self.mlp(peak)).sigmoid()
        maps = torch.cat([x.mean(1, True), x.amax(1, True)], 1)
        return x * self.spatial(maps).sigmoid()


def build(name, pretrained=False):
    weights = "DEFAULT" if pretrained else None
    if name == "mobile":
        net = models.mobilenet_v3_large(weights=weights)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 6)
        return net
    if name not in NAMES:
        raise ValueError(name)
    net = (models.resnet50 if name == "resnet50" else models.resnet18)(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, 6)
    # Keep pretrained residual blocks intact. cbam4 isolates the last stage.
    if name in ("se", "cbam", "cbam4"):
        for i, c in enumerate((64, 128, 256, 512), 1):
            if name == "cbam4" and i != 4:
                continue
            if name == "se":
                from torchvision.ops import SqueezeExcitation

                gate = SqueezeExcitation(c, c // 16)
            else:
                gate = CBAM(c)
            getattr(net, f"layer{i}").add_module("attention", gate)
    return net
