from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    CostVolumeConfig,
    FeatureExtractionConfig,
    LossConfig,
    RegularizationConfig,
    SatMVSNetConfig,
    SelfRefinementConfig,
)
from cost_volume import (
    PyramidCostVolumeBuilder,
    generate_height_hypotheses_stage1,
    generate_height_offsets,
)
from feature_extraction import SiameseFeatureExtractor
from io_utils import RPCCoeffs
from loss import multi_stage_loss
from postprocessing import geometric_consistency_check
from regression import height_regression, height_regression_perpixel
from regularization import PyramidRegularization
from rpc_utils import RPCModel

logger = logging.getLogger(__name__)


@dataclass
class BlockData:
    block_id: int
    view_ids: List[str]
    images: Dict[str, np.ndarray]
    rpcs: Dict[str, RPCCoeffs]
    bboxes: Dict[str, Tuple[int, int, int, int]]


class SatMVSNet(nn.Module):
    def __init__(self, cfg: SatMVSNetConfig) -> None:
        super().__init__()
        b = cfg.feature_extraction.base_channels
        self.feature_extractor = SiameseFeatureExtractor(cfg.feature_extraction)
        self.regularization = PyramidRegularization(
            stage_channels=[b * 8, b * 4, b],
            cfg=cfg.regularization,
        )
        self.cfg = cfg

    def forward(
        self,
        images: List[torch.Tensor],
        cv_builder: PyramidCostVolumeBuilder,
        heights_s1: torch.Tensor,
        offsets_s2: torch.Tensor,
        offsets_s3: torch.Tensor,
    ) -> List[torch.Tensor]:
        all_feats = self.feature_extractor(images)
        cv1 = cv_builder.build_stage(1, all_feats)
        rv1 = self.regularization.forward_stage(0, cv1)
        h1 = height_regression(rv1, heights_s1)

        _, _, H2, W2 = all_feats[0]["F2"].shape
        base2 = F.interpolate(
            h1.unsqueeze(1), (H2, W2), mode="bilinear", align_corners=True
        ).squeeze(1)
        # detach + first sample only. grids non-learnable
        cv_builder.precompute_grids_stage(2, base2[0].detach())
        cv2 = cv_builder.build_stage(2, all_feats)
        rv2 = self.regularization.forward_stage(1, cv2)
        h2 = height_regression_perpixel(rv2, base2, offsets_s2)

        _, _, H3, W3 = all_feats[0]["F3"].shape
        base3 = F.interpolate(
            h2.unsqueeze(1), (H3, W3), mode="bilinear", align_corners=True
        ).squeeze(1)
        cv_builder.precompute_grids_stage(3, base3[0].detach())
        cv3 = cv_builder.build_stage(3, all_feats)
        rv3 = self.regularization.forward_stage(2, cv3)
        h3 = height_regression_perpixel(rv3, base3, offsets_s3)
        return [h1, h2, h3]


def _prepare_block(
    block: BlockData,
    ref_id: str,
    cfg_cv: CostVolumeConfig,
    device: torch.device,
) -> Tuple[List[torch.Tensor], PyramidCostVolumeBuilder,
           torch.Tensor, torch.Tensor, torch.Tensor]:
    src_ids = [v for v in block.view_ids if v != ref_id]
    ref_rpc = block.rpcs[ref_id]
    src_rpcs = [block.rpcs[v] for v in src_ids]
    ref_bbox = block.bboxes[ref_id]
    src_bboxes = [block.bboxes[v] for v in src_ids]
    ref_img = block.images[ref_id]
    ref_h, ref_w = ref_img.shape[:2]
    src_sizes = [(block.images[v].shape[0], block.images[v].shape[1]) for v in src_ids]

    def _to_tensor(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr.astype(np.float32))
        if t.dim() == 2:
            t = t.unsqueeze(0)
        elif t.dim() == 3:
            t = t.permute(2, 0, 1)
        return t.unsqueeze(0).to(device)

    # ref first. ordering matters downstream
    images = [_to_tensor(block.images[ref_id])]
    for v in src_ids:
        images.append(_to_tensor(block.images[v]))

    builder = PyramidCostVolumeBuilder(
        cfg_cv,
        ref_rpc, src_rpcs,
        ref_bbox, src_bboxes,
        (ref_h, ref_w), src_sizes,
        device=device,
    )
    builder.precompute_grids_stage1()

    heights_s1 = torch.from_numpy(
        generate_height_hypotheses_stage1(cfg_cv, ref_rpc)
    ).to(device)
    offsets_s2 = generate_height_offsets(2, cfg_cv).to(device)
    offsets_s3 = generate_height_offsets(3, cfg_cv).to(device)
    return images, builder, heights_s1, offsets_s2, offsets_s3


@torch.no_grad()
def predict_block(
    model: SatMVSNet,
    block: BlockData,
    ref_id: str,
    cfg_cv: CostVolumeConfig,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    model.eval()
    imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
        block, ref_id, cfg_cv, device,
    )
    preds = model(imgs, builder, h_s1, o_s2, o_s3)
    return preds[-1][0].cpu().numpy()


def generate_pseudo_labels(
    model: SatMVSNet,
    blocks: List[BlockData],
    cfg_cv: CostVolumeConfig,
    cfg_sr: SelfRefinementConfig,
    device: torch.device = torch.device("cpu"),
) -> List[Dict[str, Any]]:
    model.eval()
    pseudo_labels: List[Dict[str, Any]] = []
    for block in blocks:
        logger.info("Generating pseudo-labels for block %d ...", block.block_id)
        # every view gets a turn as reference
        height_maps: Dict[str, np.ndarray] = {}
        for ref_id in block.view_ids:
            h_map = predict_block(model, block, ref_id, cfg_cv, device)
            height_maps[ref_id] = h_map
        rpc_models = {v: RPCModel(block.rpcs[v]) for v in block.view_ids}
        for ref_id in block.view_ids:
            valid = geometric_consistency_check(
                height_maps, rpc_models, block.bboxes,
                ref_id=ref_id,
                psi=cfg_sr.psi,
                z=cfg_sr.z,
            )
            ratio = valid.sum() / max(valid.size, 1)
            if ratio < cfg_sr.min_valid_ratio:
                logger.debug(
                    "  Block %d, ref %s: %.1f%% valid -- below threshold, skipping.",
                    block.block_id, ref_id, 100.0 * ratio,
                )
                continue
            pseudo_labels.append({
                "block_id": block.block_id,
                "block": block,
                "ref_id": ref_id,
                "pseudo_label": height_maps[ref_id],
                "valid_mask": valid,
            })
            logger.info(
                "  Block %d, ref %s: %.1f%% valid -> pseudo-label accepted.",
                block.block_id, ref_id, 100.0 * ratio,
            )
    logger.info(
        "Pseudo-label generation complete: %d usable samples from %d blocks.",
        len(pseudo_labels), len(blocks),
    )
    return pseudo_labels


def refine(
    model: SatMVSNet,
    pseudo_labels: List[Dict[str, Any]],
    cfg_cv: CostVolumeConfig,
    cfg_sr: SelfRefinementConfig,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, float]:
    """paper runs just 1 epoch for MVS3D."""
    model.train()
    optimizer = torch.optim.RMSprop(
        model.parameters(),
        lr=cfg_sr.learning_rate,
        weight_decay=cfg_sr.weight_decay,
    )
    loss_cfg = LossConfig(
        stage_weights=cfg_sr.stage_weights,
        smooth_l1_beta=1.0,
    )
    stats: Dict[str, float] = {}
    for epoch in range(cfg_sr.num_epochs):
        epoch_loss = 0.0
        n_samples = 0
        for entry in pseudo_labels:
            block: BlockData = entry["block"]
            ref_id: str = entry["ref_id"]
            gt_np: np.ndarray = entry["pseudo_label"]
            mask_np: np.ndarray = entry["valid_mask"]
            imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
                block, ref_id, cfg_cv, device,
            )
            gt = torch.from_numpy(gt_np.astype(np.float32)).unsqueeze(0).to(device)
            mask = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).to(device)
            preds = model(imgs, builder, h_s1, o_s2, o_s3)
            loss = multi_stage_loss(preds, gt, mask, loss_cfg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_samples += 1
        avg_loss = epoch_loss / max(n_samples, 1)
        stats[f"epoch_{epoch}_loss"] = avg_loss
        logger.info(
            "Refinement epoch %d / %d: avg loss = %.4f (%d samples).",
            epoch + 1, cfg_sr.num_epochs, avg_loss, n_samples,
        )
    return stats


def run_self_refinement(
    model: SatMVSNet,
    target_blocks: List[BlockData],
    cfg_cv: CostVolumeConfig,
    cfg_sr: SelfRefinementConfig,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    logger.info("===== Self-refinement: step 2-3 (predict + pseudo-labels) =====")
    pl = generate_pseudo_labels(model, target_blocks, cfg_cv, cfg_sr, device)
    if not pl:
        logger.warning("No pseudo-labels generated; refinement aborted.")
        return {"pseudo_labels": 0, "refined": False}
    logger.info("===== Self-refinement: step 4 (fine-tune) =====")
    train_stats = refine(model, pl, cfg_cv, cfg_sr, device)
    return {
        "pseudo_labels": len(pl),
        "refined": True,
        **train_stats,
    }
