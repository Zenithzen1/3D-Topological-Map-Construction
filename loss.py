from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from config import LossConfig


def stage_loss(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    valid_mask: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    gt, mask = _match_resolution(ground_truth, valid_mask, prediction.shape[-2:])
    mask_bool = mask > 0.5
    n_valid = mask_bool.sum().clamp(min=1)
    diff = prediction - gt
    abs_diff = diff.abs()
    loss_map = torch.where(
        abs_diff < beta,
        0.5 * diff * diff / beta,
        abs_diff - 0.5 * beta,
    )
    return (loss_map * mask_bool.float()).sum() / n_valid


def multi_stage_loss(
    predictions: List[torch.Tensor],
    ground_truth: torch.Tensor,
    valid_mask: torch.Tensor,
    cfg: LossConfig | None = None,
) -> torch.Tensor:
    if cfg is None:
        cfg = LossConfig()
    weights = cfg.stage_weights
    beta = cfg.smooth_l1_beta
    total = torch.tensor(0.0, device=predictions[0].device)
    for i, (pred, w) in enumerate(zip(predictions, weights)):
        l_i = stage_loss(pred, ground_truth, valid_mask, beta)
        total = total + w * l_i
    return total


def _match_resolution(
    gt: torch.Tensor,
    mask: torch.Tensor,
    target_hw: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    H_t, W_t = target_hw
    if gt.shape[-2] == H_t and gt.shape[-1] == W_t:
        return gt, mask
    gt_down = F.interpolate(
        gt.unsqueeze(1), size=(H_t, W_t), mode="bilinear", align_corners=True
    ).squeeze(1)
    # nearest for mask. bilinear smears validity
    mask_down = F.interpolate(
        mask.unsqueeze(1).float(), size=(H_t, W_t), mode="nearest"
    ).squeeze(1)
    return gt_down, mask_down
