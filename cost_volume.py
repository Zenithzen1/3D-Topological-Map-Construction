from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from config import CostVolumeConfig
from io_utils import RPCCoeffs
from rpc_warping import (
    compute_warping_grid,
    compute_warping_grid_perpixel,
    warp_features,
)

logger = logging.getLogger(__name__)


def generate_height_hypotheses_stage1(
    cfg: CostVolumeConfig,
    ref_rpc: Optional[RPCCoeffs] = None,
) -> np.ndarray:
    h_min = cfg.height_min
    h_max = cfg.height_max
    # fall back to RPC normalisation if user didn't pin a range
    if h_min is None or h_max is None:
        if ref_rpc is None:
            raise ValueError(
                "height_min/height_max not set and no ref_rpc to derive them."
            )
        h_min = h_min if h_min is not None else ref_rpc.height_off - ref_rpc.height_scale
        h_max = h_max if h_max is not None else ref_rpc.height_off + ref_rpc.height_scale
    N = cfg.num_depth_planes[0]
    heights = np.linspace(h_min, h_max, N, dtype=np.float64)
    logger.info(
        "Stage 1 heights: [%.1f, %.1f] m, %d planes, interval %.2f m",
        h_min, h_max, N, (h_max - h_min) / max(N - 1, 1),
    )
    return heights


def generate_height_offsets(
    stage_idx: int,
    cfg: CostVolumeConfig,
) -> torch.Tensor:
    i = stage_idx - 1
    N = cfg.num_depth_planes[i]
    I = cfg.depth_intervals[i]
    if I is None:
        raise ValueError(f"depth_intervals[{i}] must be set for stage {stage_idx}.")
    half_range = I * (N - 1) / 2.0
    offsets = torch.linspace(-half_range, half_range, N, dtype=torch.float64)
    logger.info(
        "Stage %d offsets: [%.2f, %.2f] m, %d planes, interval %.2f m",
        stage_idx, -half_range, half_range, N, I,
    )
    return offsets


def build_cost_volume_variance(
    ref_feature: torch.Tensor,
    warped_src_features: List[torch.Tensor],
) -> torch.Tensor:
    B, C, H, W = ref_feature.shape
    D = warped_src_features[0].shape[2]
    ref_vol = ref_feature.unsqueeze(2).expand(-1, -1, D, -1, -1)
    all_vols = torch.stack([ref_vol] + warped_src_features, dim=0)
    mean_vol = all_vols.mean(dim=0)
    cost_volume = ((all_vols - mean_vol.unsqueeze(0)) ** 2).mean(dim=0)
    return cost_volume


def build_stage_cost_volume(
    ref_feat: torch.Tensor,
    src_feats: List[torch.Tensor],
    grids: List[torch.Tensor],
) -> torch.Tensor:
    warped = []
    for src_f, g in zip(src_feats, grids):
        w = warp_features(src_f, g)
        warped.append(w)
    return build_cost_volume_variance(ref_feat, warped)


class PyramidCostVolumeBuilder:
    _STAGE_KEY = {1: "F1", 2: "F2", 3: "F3"}

    def __init__(
        self,
        cfg: CostVolumeConfig,
        ref_rpc: RPCCoeffs,
        src_rpcs: List[RPCCoeffs],
        ref_bbox: Tuple[int, int, int, int],
        src_bboxes: List[Tuple[int, int, int, int]],
        ref_patch_size: Tuple[int, int],
        src_patch_sizes: List[Tuple[int, int]],
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.cfg = cfg
        self.ref_rpc = ref_rpc
        self.src_rpcs = src_rpcs
        self.ref_bbox = ref_bbox
        self.src_bboxes = src_bboxes
        self.ref_patch_size = ref_patch_size
        self.src_patch_sizes = src_patch_sizes
        self.device = device
        self.num_src = len(src_rpcs)
        self._stage_grids: Dict[int, List[torch.Tensor]] = {}

    def precompute_grids_stage1(self) -> None:
        heights = generate_height_hypotheses_stage1(self.cfg, self.ref_rpc)
        ref_h, ref_w = self._ref_size_at_stage(1)
        ref_bb = self._bbox_at_scale(self.ref_bbox, self.ref_patch_size, ref_h, ref_w)
        grids = []
        for i in range(self.num_src):
            src_h, src_w = self._src_size_at_stage(i, 1)
            src_bb = self._bbox_at_scale(self.src_bboxes[i], self.src_patch_sizes[i], src_h, src_w)
            g = compute_warping_grid(
                self.ref_rpc, self.src_rpcs[i], heights,
                ref_h, ref_w, ref_bb,
                src_h, src_w, src_bb,
                device=self.device,
            )
            grids.append(g)
        self._stage_grids[1] = grids
        logger.info("Stage 1 grids precomputed (%d src views).", self.num_src)

    def precompute_grids_stage(
        self,
        stage: int,
        predicted_height_map: torch.Tensor,
    ) -> None:
        offsets = generate_height_offsets(stage, self.cfg)
        ref_h, ref_w = self._ref_size_at_stage(stage)
        hmap = predicted_height_map.unsqueeze(0).unsqueeze(0).float()
        hmap_up = F.interpolate(hmap, size=(ref_h, ref_w), mode="bilinear", align_corners=True)
        hmap_up = hmap_up.squeeze(0).squeeze(0).to(torch.float64)
        ref_bb = self._bbox_at_scale(self.ref_bbox, self.ref_patch_size, ref_h, ref_w)
        grids = []
        for i in range(self.num_src):
            src_h, src_w = self._src_size_at_stage(i, stage)
            src_bb = self._bbox_at_scale(self.src_bboxes[i], self.src_patch_sizes[i], src_h, src_w)
            g = compute_warping_grid_perpixel(
                self.ref_rpc, self.src_rpcs[i],
                hmap_up, offsets.to(self.device),
                ref_h, ref_w, ref_bb,
                src_h, src_w, src_bb,
                device=self.device,
            )
            grids.append(g)
        self._stage_grids[stage] = grids
        logger.info("Stage %d grids precomputed (%d src views).", stage, self.num_src)

    def build_stage(
        self,
        stage: int,
        all_features: List[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        key = self._STAGE_KEY[stage]
        ref_feat = all_features[0][key]
        src_feats = [all_features[i + 1][key] for i in range(self.num_src)]
        if stage not in self._stage_grids:
            raise RuntimeError(
                f"Grids for stage {stage} not precomputed. "
                f"Call precompute_grids_stage1() or precompute_grids_stage()."
            )
        grids = self._stage_grids[stage]
        cv = build_stage_cost_volume(ref_feat, src_feats, grids)
        logger.debug("Stage %d cost volume: %s (D=%d)", stage, cv.shape, cv.shape[2])
        return cv

    def _ref_size_at_stage(self, stage: int) -> Tuple[int, int]:
        H, W = self.ref_patch_size
        return self._scale_for_stage(H, W, stage)

    def _src_size_at_stage(self, src_idx: int, stage: int) -> Tuple[int, int]:
        H, W = self.src_patch_sizes[src_idx]
        return self._scale_for_stage(H, W, stage)

    @staticmethod
    def _scale_for_stage(H: int, W: int, stage: int) -> Tuple[int, int]:
        factor = {1: 16, 2: 4, 3: 1}[stage]
        return H // factor, W // factor

    @staticmethod
    def _bbox_at_scale(
        bbox: Tuple[int, int, int, int],
        full_size: Tuple[int, int],
        scaled_h: int,
        scaled_w: int,
    ) -> Tuple[int, int, int, int]:
        # geographic extent stays. caller must use the right scaled_h / scaled_w
        h_full, w_full = full_size
        l_min, l_max, s_min, s_max = bbox
        sy = h_full / max(scaled_h, 1)
        sx = w_full / max(scaled_w, 1)
        return (l_min, l_max, s_min, s_max)


def precompute_all_grids_stage1(
    cfg: CostVolumeConfig,
    ref_rpc: RPCCoeffs,
    src_rpcs: List[RPCCoeffs],
    ref_bbox: Tuple[int, int, int, int],
    src_bboxes: List[Tuple[int, int, int, int]],
    ref_patch_size: Tuple[int, int],
    src_patch_sizes: List[Tuple[int, int]],
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    builder = PyramidCostVolumeBuilder(
        cfg, ref_rpc, src_rpcs,
        ref_bbox, src_bboxes,
        ref_patch_size, src_patch_sizes,
        device,
    )
    builder.precompute_grids_stage1()
    heights = generate_height_hypotheses_stage1(cfg, ref_rpc)
    return {"builder": builder, "heights_stage1": heights}
