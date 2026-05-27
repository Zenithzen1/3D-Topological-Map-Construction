from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def height_regression(
    reg_volume: torch.Tensor,
    heights: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    B, _, D, H, W = reg_volume.shape
    logits = reg_volume.squeeze(1) / temperature
    prob = F.softmax(logits, dim=1)
    if heights.dim() == 1:
        h = heights.to(prob.dtype).to(prob.device)
        h = h.view(1, D, 1, 1)
    else:
        h = heights.to(prob.dtype).to(prob.device)
    height_map = (h * prob).sum(dim=1)
    return height_map


def height_regression_perpixel(
    reg_volume: torch.Tensor,
    base_height_map: torch.Tensor,
    offsets: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    D = offsets.shape[0]
    B, H, W = base_height_map.shape
    offsets = offsets.to(base_height_map.dtype).to(base_height_map.device)
    heights = base_height_map.unsqueeze(1) + offsets.view(1, D, 1, 1)
    return height_regression(reg_volume, heights, temperature)


def estimate_confidence(reg_volume: torch.Tensor) -> torch.Tensor:
    prob = F.softmax(reg_volume.squeeze(1), dim=1)
    confidence, _ = prob.max(dim=1)
    return confidence
