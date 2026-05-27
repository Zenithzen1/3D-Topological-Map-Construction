from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import PatchCroppingConfig
from io_utils import ImageMeta, read_image, save_image
from rpc_utils import RPCModel

logger = logging.getLogger(__name__)


@dataclass
class DSMBoundary:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    height_min: float
    height_max: float


@dataclass
class BlockInfo:
    block_id: int
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


@dataclass
class PatchResult:
    image_id: str
    block_id: int
    bbox_line_min: int
    bbox_line_max: int
    bbox_samp_min: int
    bbox_samp_max: int
    patch: Optional[np.ndarray] = None


def compute_dsm_boundary_from_rpcs(
    models: Dict[str, RPCModel],
) -> DSMBoundary:
    lat_mins, lat_maxs = [], []
    lon_mins, lon_maxs = [], []
    h_mins, h_maxs = [], []
    for model in models.values():
        r = model.rpc
        lat_mins.append(r.lat_off - r.lat_scale)
        lat_maxs.append(r.lat_off + r.lat_scale)
        lon_mins.append(r.lon_off - r.lon_scale)
        lon_maxs.append(r.lon_off + r.lon_scale)
        h_mins.append(r.height_off - r.height_scale)
        h_maxs.append(r.height_off + r.height_scale)

    boundary = DSMBoundary(
        lat_min=max(lat_mins),
        lat_max=min(lat_maxs),
        lon_min=max(lon_mins),
        lon_max=min(lon_maxs),
        height_min=min(h_mins),
        height_max=max(h_maxs),
    )
    if boundary.lat_min >= boundary.lat_max or boundary.lon_min >= boundary.lon_max:
        raise ValueError(
            "No overlapping footprint among the provided RPC models. "
            "Check that images cover the same area."
        )
    logger.info(
        "DSM boundary: lat [%.6f, %.6f], lon [%.6f, %.6f], h [%.1f, %.1f]",
        boundary.lat_min, boundary.lat_max,
        boundary.lon_min, boundary.lon_max,
        boundary.height_min, boundary.height_max,
    )
    return boundary


def compute_dsm_boundary_manual(
    lat_min: float, lat_max: float,
    lon_min: float, lon_max: float,
    height_min: float, height_max: float,
) -> DSMBoundary:
    return DSMBoundary(lat_min, lat_max, lon_min, lon_max, height_min, height_max)


def _metres_to_degrees_lat(m: float) -> float:
    return m / 111_320.0


def _metres_to_degrees_lon(m: float, lat: float) -> float:
    return m / (111_320.0 * np.cos(np.radians(lat)))


def divide_into_blocks(
    boundary: DSMBoundary,
    block_size_x: float,
    block_size_y: float,
    overlap: float = 0.0,
) -> List[BlockInfo]:
    mid_lat = (boundary.lat_min + boundary.lat_max) / 2.0
    d_lat = _metres_to_degrees_lat(block_size_y)
    d_lon = _metres_to_degrees_lon(block_size_x, mid_lat)
    step_lat = d_lat * (1.0 - overlap)
    step_lon = d_lon * (1.0 - overlap)

    blocks: List[BlockInfo] = []
    bid = 0
    lat = boundary.lat_min
    while lat < boundary.lat_max:
        lon = boundary.lon_min
        while lon < boundary.lon_max:
            blocks.append(
                BlockInfo(
                    block_id=bid,
                    lat_min=lat,
                    lat_max=min(lat + d_lat, boundary.lat_max),
                    lon_min=lon,
                    lon_max=min(lon + d_lon, boundary.lon_max),
                )
            )
            bid += 1
            lon += step_lon
        lat += step_lat

    logger.info("Divided DSM into %d blocks.", len(blocks))
    return blocks


def project_block_to_image(
    block: BlockInfo,
    model: RPCModel,
    heights: Optional[List[float]] = None,
    default_height: float = 0.0,
) -> Tuple[int, int, int, int]:
    if heights is None:
        heights = [default_height]

    corner_lats = [block.lat_min, block.lat_min, block.lat_max, block.lat_max]
    corner_lons = [block.lon_min, block.lon_max, block.lon_min, block.lon_max]

    all_lines = []
    all_samps = []
    for h in heights:
        lines, samps = model.forward(
            np.array(corner_lats),
            np.array(corner_lons),
            np.full(4, h),
            apply_affine=True,
        )
        all_lines.append(lines)
        all_samps.append(samps)
    all_lines = np.concatenate(all_lines)
    all_samps = np.concatenate(all_samps)

    line_min = int(np.floor(all_lines.min()))
    line_max = int(np.ceil(all_lines.max()))
    samp_min = int(np.floor(all_samps.min()))
    samp_max = int(np.ceil(all_samps.max()))
    return line_min, line_max, samp_min, samp_max


def crop_multiview_patches(
    block: BlockInfo,
    models: Dict[str, RPCModel],
    images: Dict[str, np.ndarray],
    image_sizes: Dict[str, Tuple[int, int]],
    cfg: PatchCroppingConfig,
    boundary: DSMBoundary,
) -> List[PatchResult]:
    projection_heights = cfg.projection_heights
    if projection_heights is None:
        projection_heights = [
            (boundary.height_min + boundary.height_max) / 2.0
        ]

    bboxes: Dict[str, Tuple[int, int, int, int]] = {}
    for img_id, model in models.items():
        bbox = project_block_to_image(
            block, model, heights=projection_heights
        )
        bboxes[img_id] = bbox

    # largest bbox across views so every patch ends up the same size
    if cfg.target_patch_size is not None:
        common_h, common_w = cfg.target_patch_size
    else:
        max_h = max(bb[1] - bb[0] for bb in bboxes.values()) + 2 * cfg.padding
        max_w = max(bb[3] - bb[2] for bb in bboxes.values()) + 2 * cfg.padding
        common_h = max_h
        common_w = max_w

    results: List[PatchResult] = []
    for img_id, (l_min, l_max, s_min, s_max) in bboxes.items():
        img_h, img_w = image_sizes[img_id]
        centre_l = (l_min + l_max) // 2
        centre_s = (s_min + s_max) // 2
        crop_l_min = centre_l - common_h // 2
        crop_l_max = crop_l_min + common_h
        crop_s_min = centre_s - common_w // 2
        crop_s_max = crop_s_min + common_w

        # clamp then pad below if we lost pixels at the edge
        crop_l_min = max(0, crop_l_min)
        crop_l_max = min(img_h, crop_l_max)
        crop_s_min = max(0, crop_s_min)
        crop_s_max = min(img_w, crop_s_max)

        patch = None
        if img_id in images:
            img = images[img_id]
            patch = img[crop_l_min:crop_l_max, crop_s_min:crop_s_max].copy()
            pad_top = max(0, (centre_l - common_h // 2) * -1) if (centre_l - common_h // 2) < 0 else 0
            pad_left = max(0, (centre_s - common_w // 2) * -1) if (centre_s - common_w // 2) < 0 else 0
            actual_h, actual_w = patch.shape[:2]
            if actual_h < common_h or actual_w < common_w:
                if patch.ndim == 2:
                    padded = np.zeros((common_h, common_w), dtype=patch.dtype)
                else:
                    padded = np.zeros(
                        (common_h, common_w, patch.shape[2]), dtype=patch.dtype
                    )
                padded[pad_top: pad_top + actual_h,
                       pad_left: pad_left + actual_w] = patch
                patch = padded

        results.append(
            PatchResult(
                image_id=img_id,
                block_id=block.block_id,
                bbox_line_min=crop_l_min,
                bbox_line_max=crop_l_max,
                bbox_samp_min=crop_s_min,
                bbox_samp_max=crop_s_max,
                patch=patch,
            )
        )
    return results


def crop_all_blocks(
    blocks: List[BlockInfo],
    models: Dict[str, RPCModel],
    images: Dict[str, np.ndarray],
    image_sizes: Dict[str, Tuple[int, int]],
    cfg: PatchCroppingConfig,
    boundary: DSMBoundary,
) -> Dict[int, List[PatchResult]]:
    all_results: Dict[int, List[PatchResult]] = {}
    for block in blocks:
        patches = crop_multiview_patches(
            block, models, images, image_sizes, cfg, boundary
        )
        all_results[block.block_id] = patches
        logger.debug(
            "Block %d: cropped %d patches, size %s",
            block.block_id,
            len(patches),
            patches[0].patch.shape if patches and patches[0].patch is not None else "N/A",
        )
    logger.info("Cropping complete: %d blocks processed.", len(blocks))
    return all_results
