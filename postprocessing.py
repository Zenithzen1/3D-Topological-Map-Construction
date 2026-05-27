from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import PostProcessingConfig
from io_utils import RPCCoeffs
from rpc_utils import RPCModel

logger = logging.getLogger(__name__)

# WGS-84 mean
_M_PER_DEG_LAT = 111_320.0


def _bilinear_sample(
    array: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = array.shape
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    r1 = r0 + 1
    c1 = c0 + 1
    valid = (r0 >= 0) & (r1 < H) & (c0 >= 0) & (c1 < W)
    # clamp first. results outside are masked anyway
    r0c = np.clip(r0, 0, H - 1)
    r1c = np.clip(r1, 0, H - 1)
    c0c = np.clip(c0, 0, W - 1)
    c1c = np.clip(c1, 0, W - 1)
    wr = row - np.floor(row)
    wc = col - np.floor(col)
    values = (
        array[r0c, c0c] * (1 - wr) * (1 - wc)
        + array[r0c, c1c] * wc * (1 - wr)
        + array[r1c, c0c] * (1 - wc) * wr
        + array[r1c, c1c] * wr * wc
    )
    return values, valid


def geometric_consistency_check(
    height_maps: Dict[str, np.ndarray],
    rpc_models: Dict[str, RPCModel],
    bboxes: Dict[str, Tuple[int, int, int, int]],
    ref_id: str,
    psi: float = 1.0,
    z: int = 1,
) -> np.ndarray:
    """Section 3.7.1. ref pixel -> source -> back, keep if round-trip < psi."""
    h_ref = height_maps[ref_id]
    H, W = h_ref.shape
    model_ref = rpc_models[ref_id]
    bb_ref = bboxes[ref_id]
    rows = np.arange(H, dtype=np.float64)
    cols = np.arange(W, dtype=np.float64)
    col_grid, row_grid = np.meshgrid(cols, rows)
    line_ref = row_grid + bb_ref[0]
    samp_ref = col_grid + bb_ref[2]
    line_flat = line_ref.ravel()
    samp_flat = samp_ref.ravel()
    h_flat = h_ref.ravel()
    lat, lon = model_ref.inverse(line_flat, samp_flat, h_flat)
    consistent_count = np.zeros(H * W, dtype=np.int32)
    src_ids = [vid for vid in height_maps if vid != ref_id]
    for src_id in src_ids:
        model_src = rpc_models[src_id]
        bb_src = bboxes[src_id]
        h_src_map = height_maps[src_id]
        H_s, W_s = h_src_map.shape
        line_p2, samp_p2 = model_src.forward(lat, lon, h_flat, apply_affine=True)
        row_p2 = line_p2 - bb_src[0]
        col_p2 = samp_p2 - bb_src[2]
        h_src_vals, inside = _bilinear_sample(
            h_src_map,
            row_p2.reshape(H, W),
            col_p2.reshape(H, W),
        )
        h_src_flat = h_src_vals.ravel()
        inside_flat = inside.ravel()
        lat2, lon2 = model_src.inverse(line_p2, samp_p2, h_src_flat)
        line_p3, samp_p3 = model_ref.forward(lat2, lon2, h_src_flat, apply_affine=True)
        dist = np.sqrt((line_p3 - line_flat) ** 2 + (samp_p3 - samp_flat) ** 2)
        is_consistent = inside_flat & (dist < psi)
        consistent_count += is_consistent.astype(np.int32)
    valid_mask = (consistent_count >= z).reshape(H, W)
    n_valid = valid_mask.sum()
    logger.info(
        "Geometric consistency [ref=%s]: %d / %d pixels valid (%.1f%%), "
        "psi=%.1f, z=%d, %d source views.",
        ref_id, n_valid, H * W, 100.0 * n_valid / max(H * W, 1),
        psi, z, len(src_ids),
    )
    return valid_mask


@dataclass
class DSMGrid:
    # NaN = invalid
    data: np.ndarray
    valid: np.ndarray
    # SW corner
    lat_origin: float
    lon_origin: float
    # degrees per cell. resolution_lat is negative for north-up
    resolution_lat: float
    resolution_lon: float

    @property
    def n_rows(self) -> int:
        return self.data.shape[0]

    @property
    def n_cols(self) -> int:
        return self.data.shape[1]

    def lat_for_row(self, row: int) -> float:
        return self.lat_origin + row * self.resolution_lat

    def lon_for_col(self, col: int) -> float:
        return self.lon_origin + col * self.resolution_lon


def height_map_to_point_cloud(
    height_map: np.ndarray,
    valid_mask: np.ndarray,
    rpc_model: RPCModel,
    bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    H, W = height_map.shape
    rows = np.arange(H, dtype=np.float64)
    cols = np.arange(W, dtype=np.float64)
    col_grid, row_grid = np.meshgrid(cols, rows)
    line_full = row_grid + bbox[0]
    samp_full = col_grid + bbox[2]
    mask = valid_mask.astype(bool)
    lines = line_full[mask]
    samps = samp_full[mask]
    heights = height_map[mask].astype(np.float64)
    lat, lon = rpc_model.inverse(lines, samps, heights)
    points = np.column_stack([lat, lon, heights])
    logger.debug("Point cloud: %d points from %d valid pixels.", len(points), mask.sum())
    return points


def point_cloud_to_dsm(
    points: np.ndarray,
    resolution_m: float = 5.0,
    boundary: Optional[Tuple[float, float, float, float]] = None,
) -> DSMGrid:
    """Section 3.7.2. orthographic raster, keep max per cell."""
    if len(points) == 0:
        raise ValueError("Empty point cloud.")
    lat = points[:, 0]
    lon = points[:, 1]
    hei = points[:, 2]
    if boundary is None:
        margin = resolution_m / _M_PER_DEG_LAT * 2
        lat_min, lat_max = lat.min() - margin, lat.max() + margin
        lon_min, lon_max = lon.min() - margin, lon.max() + margin
    else:
        lat_min, lat_max, lon_min, lon_max = boundary
    # degree steps that match the requested metric resolution
    mid_lat = (lat_min + lat_max) / 2.0
    d_lat = resolution_m / _M_PER_DEG_LAT
    d_lon = resolution_m / (_M_PER_DEG_LAT * np.cos(np.radians(mid_lat)))
    n_rows = max(1, int(np.ceil((lat_max - lat_min) / d_lat)))
    n_cols = max(1, int(np.ceil((lon_max - lon_min) / d_lon)))
    row_idx = ((lat - lat_min) / d_lat).astype(np.int64)
    col_idx = ((lon - lon_min) / d_lon).astype(np.int64)
    in_bounds = (
        (row_idx >= 0) & (row_idx < n_rows)
        & (col_idx >= 0) & (col_idx < n_cols)
    )
    row_idx = row_idx[in_bounds]
    col_idx = col_idx[in_bounds]
    hei = hei[in_bounds]
    # MAX per cell so rooftops survive
    dsm = np.full((n_rows, n_cols), -np.inf, dtype=np.float64)
    np.maximum.at(dsm, (row_idx, col_idx), hei)
    valid = dsm > -np.inf
    dsm[~valid] = np.nan
    logger.info(
        "DSM: %d x %d grid (%.2f m), %d / %d valid cells (%.1f%%).",
        n_rows, n_cols, resolution_m,
        valid.sum(), n_rows * n_cols,
        100.0 * valid.sum() / max(n_rows * n_cols, 1),
    )
    return DSMGrid(
        data=dsm,
        valid=valid,
        lat_origin=lat_min,
        lon_origin=lon_min,
        resolution_lat=d_lat,
        resolution_lon=d_lon,
    )


def fuse_dsms(
    dsms: List[DSMGrid],
    mad_factor: float = 3.0,
    min_observations: int = 3,
) -> DSMGrid:
    """Section 3.7.3 (Leys et al. 2013). MAD reject then average."""
    if not dsms:
        raise ValueError("No DSMs to fuse.")
    if len(dsms) == 1:
        logger.info("Only 1 DSM provided; returning it directly.")
        return dsms[0]
    n_rows, n_cols = dsms[0].n_rows, dsms[0].n_cols
    K = len(dsms)
    stack = np.full((K, n_rows, n_cols), np.nan, dtype=np.float64)
    for k, d in enumerate(dsms):
        vals = d.data.copy()
        vals[~d.valid] = np.nan
        stack[k] = vals
    valid_count = np.sum(~np.isnan(stack), axis=0)
    median_vals = np.nanmedian(stack, axis=0)
    abs_dev = np.abs(stack - median_vals[np.newaxis, :, :])
    mad = np.nanmedian(abs_dev, axis=0)
    # 1.4826 turns MAD into sigma under normal assumption
    threshold = mad_factor * 1.4826 * mad
    enough_obs = valid_count >= min_observations
    is_outlier = (abs_dev > threshold[np.newaxis, :, :]) & enough_obs[np.newaxis, :, :]
    stack_filtered = stack.copy()
    stack_filtered[is_outlier] = np.nan
    with np.errstate(all="ignore"):
        fused_data = np.nanmean(stack_filtered, axis=0)
    fused_valid = ~np.isnan(fused_data)
    n_outliers = is_outlier.sum()
    logger.info(
        "DSM fusion: %d inputs, %d outliers removed (%.2f%%), "
        "%d / %d valid cells.",
        K, n_outliers,
        100.0 * n_outliers / max(np.sum(~np.isnan(stack)), 1),
        fused_valid.sum(), n_rows * n_cols,
    )
    return DSMGrid(
        data=fused_data,
        valid=fused_valid,
        lat_origin=dsms[0].lat_origin,
        lon_origin=dsms[0].lon_origin,
        resolution_lat=dsms[0].resolution_lat,
        resolution_lon=dsms[0].resolution_lon,
    )


def run_postprocessing(
    height_maps: Dict[str, np.ndarray],
    rpc_models: Dict[str, RPCModel],
    bboxes: Dict[str, Tuple[int, int, int, int]],
    cfg: PostProcessingConfig,
    dsm_boundary: Optional[Tuple[float, float, float, float]] = None,
) -> DSMGrid:
    logger.info("=== Post-processing: %d views ===", len(height_maps))
    per_view_dsms: List[DSMGrid] = []
    for ref_id in height_maps:
        logger.info("--- Reference view: %s ---", ref_id)
        valid = geometric_consistency_check(
            height_maps, rpc_models, bboxes,
            ref_id=ref_id,
            psi=cfg.reprojection_threshold,
            z=cfg.min_consistent_views,
        )
        if valid.sum() == 0:
            logger.warning("No valid pixels for ref=%s; skipping.", ref_id)
            continue
        pts = height_map_to_point_cloud(
            height_maps[ref_id], valid, rpc_models[ref_id], bboxes[ref_id],
        )
        dsm = point_cloud_to_dsm(pts, cfg.dsm_resolution, dsm_boundary)
        per_view_dsms.append(dsm)
    if not per_view_dsms:
        raise RuntimeError("No valid DSMs produced by any reference view.")
    # if no boundary was given, regrid to a shared common box
    if dsm_boundary is None and len(per_view_dsms) > 1:
        per_view_dsms = _align_dsms_to_common_grid(per_view_dsms, cfg.dsm_resolution)
    if len(per_view_dsms) == 1:
        fused = per_view_dsms[0]
    else:
        fused = fuse_dsms(
            per_view_dsms,
            mad_factor=cfg.mad_factor,
            min_observations=cfg.min_observations_for_mad,
        )
    logger.info("Post-processing complete: %d x %d DSM, %.1f%% valid.",
                fused.n_rows, fused.n_cols,
                100.0 * fused.valid.sum() / max(fused.n_rows * fused.n_cols, 1))
    return fused


def save_dsm(dsm: DSMGrid, path: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(p),
        data=dsm.data,
        valid=dsm.valid,
        lat_origin=dsm.lat_origin,
        lon_origin=dsm.lon_origin,
        resolution_lat=dsm.resolution_lat,
        resolution_lon=dsm.resolution_lon,
    )
    logger.info("DSM saved to %s", path)


def load_dsm(path: str) -> DSMGrid:
    d = np.load(path)
    return DSMGrid(
        data=d["data"],
        valid=d["valid"].astype(bool),
        lat_origin=float(d["lat_origin"]),
        lon_origin=float(d["lon_origin"]),
        resolution_lat=float(d["resolution_lat"]),
        resolution_lon=float(d["resolution_lon"]),
    )


def _align_dsms_to_common_grid(
    dsms: List[DSMGrid],
    resolution_m: float,
) -> List[DSMGrid]:
    lat_min = min(d.lat_origin for d in dsms)
    lon_min = min(d.lon_origin for d in dsms)
    lat_max = max(d.lat_origin + d.n_rows * d.resolution_lat for d in dsms)
    lon_max = max(d.lon_origin + d.n_cols * d.resolution_lon for d in dsms)
    mid_lat = (lat_min + lat_max) / 2.0
    d_lat = resolution_m / _M_PER_DEG_LAT
    d_lon = resolution_m / (_M_PER_DEG_LAT * np.cos(np.radians(mid_lat)))
    n_rows = max(1, int(np.ceil((lat_max - lat_min) / d_lat)))
    n_cols = max(1, int(np.ceil((lon_max - lon_min) / d_lon)))
    aligned: List[DSMGrid] = []
    for src in dsms:
        out_data = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        out_valid = np.zeros((n_rows, n_cols), dtype=bool)
        row_off = int(round((src.lat_origin - lat_min) / d_lat))
        col_off = int(round((src.lon_origin - lon_min) / d_lon))
        src_r = min(src.n_rows, n_rows - row_off)
        src_c = min(src.n_cols, n_cols - col_off)
        if src_r <= 0 or src_c <= 0:
            continue
        out_data[row_off: row_off + src_r, col_off: col_off + src_c] = \
            src.data[:src_r, :src_c]
        out_valid[row_off: row_off + src_r, col_off: col_off + src_c] = \
            src.valid[:src_r, :src_c]
        aligned.append(DSMGrid(
            data=out_data,
            valid=out_valid,
            lat_origin=lat_min,
            lon_origin=lon_min,
            resolution_lat=d_lat,
            resolution_lon=d_lon,
        ))
    return aligned
