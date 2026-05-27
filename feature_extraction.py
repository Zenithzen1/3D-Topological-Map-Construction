from __future__ import annotations

from typing import Dict, List, Union

import torch
import torch.nn as nn

from config import FeatureExtractionConfig


class ConvBnReLU(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeaturePyramid(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 8) -> None:
        super().__init__()
        b = base_channels
        self.stage3 = nn.Sequential(
            ConvBnReLU(in_channels, b, 3, stride=1),
            ConvBnReLU(b, b, 3, stride=1),
        )
        self.down_3to2 = nn.Sequential(
            ConvBnReLU(b, b * 2, 5, stride=2),
            ConvBnReLU(b * 2, b * 2, 3, stride=1),
            ConvBnReLU(b * 2, b * 4, 5, stride=2),
            ConvBnReLU(b * 4, b * 4, 3, stride=1),
        )
        self.down_2to1 = nn.Sequential(
            ConvBnReLU(b * 4, b * 6, 5, stride=2),
            ConvBnReLU(b * 6, b * 6, 3, stride=1),
            ConvBnReLU(b * 6, b * 8, 5, stride=2),
            ConvBnReLU(b * 8, b * 8, 3, stride=1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        f3 = self.stage3(x)
        f2 = self.down_3to2(f3)
        f1 = self.down_2to1(f2)
        return {"F1": f1, "F2": f2, "F3": f3}


class SiameseFeatureExtractor(nn.Module):
    def __init__(self, cfg: FeatureExtractionConfig | None = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = FeatureExtractionConfig()
        self.feature_pyramid = FeaturePyramid(
            in_channels=cfg.in_channels,
            base_channels=cfg.base_channels,
        )

    def forward(
        self, images: Union[List[torch.Tensor], torch.Tensor]
    ) -> List[Dict[str, torch.Tensor]]:
        if isinstance(images, torch.Tensor) and images.dim() == 5:
            B, N, C, H, W = images.shape
            images = [images[:, i] for i in range(N)]
        return [self.feature_pyramid(img) for img in images]
