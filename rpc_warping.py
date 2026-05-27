from __future__ import annotations

import logging
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from io_utils import RPCCoeffs
from rpc_utils import RPCModel

logger = logging.getLogger(__name__)


def coeffs_to_qcf_tensor(coeffs: np.ndarray) -> np.ndarray:
    """20 RPC coeffs -> symmetric 4x4x4 QCF tensor (Eq. 3)."""
    # X = (P, L, H, 1). divide by permutation count so the triple sum reproduces the polynomial
    _MAP: list[tuple[int, tuple[int, int, int]]] = [
        (0,  (3, 3, 3)),
        (1,  (1, 3, 3)),
        (2,  (0, 3, 3)),
        (3,  (2, 3, 3)),
        (4,  (0, 1, 3)),
        (5,  (1, 2, 3)),
        (6,  (0, 2, 3)),
        (7,  (1, 1, 3)),
        (8,  (0, 0, 3)),
        (9,  (2, 2, 3)),
        (10, (0, 1, 2)),
        (11, (1, 1, 1)),
        (12, (0, 0, 1)),
        (13, (1, 2, 2)),
        (14, (0, 1, 1)),
        (15, (0, 0, 0)),
        (16, (0, 2, 2)),
        (17, (1, 1, 2)),
        (18, (0, 0, 2)),
        (19, (2, 2, 2)),
    ]

    T = np.zeros((4, 4, 4), dtype=np.float64)
    for cidx, (i, j, k) in _MAP:
        unique_perms = set(permutations((i, j, k)))
        factor = len(unique_perms)
        val = coeffs[cidx] / factor
        for pi, pj, pk in unique_perms:
            T[pi, pj, pk] = val
    return T


def eval_qcf(T: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    # promote so einsum doesn't complain about mixed dtypes
    dtype = torch.promote_types(T.dtype, X.dtype)
    T = T.to(dtype)
    X = X.to(dtype)
    M = torch.einsum("...ijk, ...i -> ...jk", T, X)
    v = torch.einsum("...jk, ...j -> ...k", M, X)
    return torch.einsum("...k, ...k -> ...", v, X)


def _poly20_torch(
    c: torch.Tensor, P: torch.Tensor, L: torch.Tensor, H: torch.Tensor
) -> torch.Tensor:
    # same term order as rpc_utils._poly20
    return (
        c[0]
        + c[1]  * L
        + c[2]  * P
        + c[3]  * H
        + c[4]  * L * P
        + c[5]  * L * H
        + c[6]  * P * H
        + c[7]  * L * L
        + c[8]  * P * P
        + c[9]  * H * H
        + c[10] * P * L * H
        + c[11] * L * L * L
        + c[12] * L * P * P
        + c[13] * L * H * H
        + c[14] * L * L * P
        + c[15] * P * P * P
        + c[16] * P * H * H
        + c[17] * L * L * H
        + c[18] * P * P * H
        + c[19] * H * H * H
    )


def _rpc_to_torch(rpc: RPCCoeffs, device: torch.device = torch.device("cpu")):
    return {
        "line_num": torch.tensor(rpc.line_num_coeff, dtype=torch.float64, device=device),
        "line_den": torch.tensor(rpc.line_den_coeff, dtype=torch.float64, device=device),
        "samp_num": torch.tensor(rpc.samp_num_coeff, dtype=torch.float64, device=device),
        "samp_den": torch.tensor(rpc.samp_den_coeff, dtype=torch.float64, device=device),
        "lat_off":    rpc.lat_off,    "lat_scale":    rpc.lat_scale,
        "lon_off":    rpc.lon_off,    "lon_scale":    rpc.lon_scale,
        "height_off": rpc.height_off, "height_scale": rpc.height_scale,
        "line_off":   rpc.line_off,   "line_scale":   rpc.line_scale,
        "samp_off":   rpc.samp_off,   "samp_scale":   rpc.samp_scale,
    }


def rpc_forward_torch(
    rpc_t: dict,
    lat: torch.Tensor,
    lon: torch.Tensor,
    h: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # fp64 always. RPC sub-pixel accuracy dies in fp32
    lat = lat.to(torch.float64)
    lon = lon.to(torch.float64)
    h   = h.to(torch.float64)
    P = (lat - rpc_t["lat_off"])    / rpc_t["lat_scale"]
    L = (lon - rpc_t["lon_off"])    / rpc_t["lon_scale"]
    H = (h   - rpc_t["height_off"]) / rpc_t["height_scale"]
    line_n = _poly20_torch(rpc_t["line_num"], P, L, H) / _poly20_torch(rpc_t["line_den"], P, L, H)
    samp_n = _poly20_torch(rpc_t["samp_num"], P, L, H) / _poly20_torch(rpc_t["samp_den"], P, L, H)
    line = line_n * rpc_t["line_scale"] + rpc_t["line_off"]
    samp = samp_n * rpc_t["samp_scale"] + rpc_t["samp_off"]
    return line, samp


def rpc_inverse_torch(
    rpc_t: dict,
    line: torch.Tensor,
    samp: torch.Tensor,
    h: torch.Tensor,
    max_iter: int = 20,
    tol: float = 1e-10,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lat = torch.full_like(line, rpc_t["lat_off"])
    lon = torch.full_like(line, rpc_t["lon_off"])
    eps_lat = rpc_t["lat_scale"] * 1e-6
    eps_lon = rpc_t["lon_scale"] * 1e-6

    for _ in range(max_iter):
        pred_line, pred_samp = rpc_forward_torch(rpc_t, lat, lon, h)
        dl = line - pred_line
        ds = samp - pred_samp
        if dl.abs().max() < tol and ds.abs().max() < tol:
            break
        l1, s1 = rpc_forward_torch(rpc_t, lat + eps_lat, lon, h)
        l2, s2 = rpc_forward_torch(rpc_t, lat, lon + eps_lon, h)
        dl_dlat = (l1 - pred_line) / eps_lat
        ds_dlat = (s1 - pred_samp) / eps_lat
        dl_dlon = (l2 - pred_line) / eps_lon
        ds_dlon = (s2 - pred_samp) / eps_lon
        det = dl_dlat * ds_dlon - dl_dlon * ds_dlat
        det = torch.where(det.abs() < 1e-30, torch.tensor(1e-30, dtype=det.dtype), det)
        lat = lat + (dl * ds_dlon - ds * dl_dlon) / det
        lon = lon + (ds * dl_dlat - dl * ds_dlat) / det

    return lat, lon


def _build_fullimage_coords(
    n_h: int,
    n_w: int,
    bbox: Tuple[int, int, int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    l_min, l_max, s_min, s_max = bbox
    lines = torch.linspace(l_min, l_max, n_h, dtype=torch.float64, device=device)
    samps = torch.linspace(s_min, s_max, n_w, dtype=torch.float64, device=device)
    grid_samp, grid_line = torch.meshgrid(samps, lines, indexing="xy")
    return grid_line.reshape(-1), grid_samp.reshape(-1)


@torch.no_grad()
def compute_warping_grid(
    ref_rpc: RPCCoeffs,
    src_rpc: RPCCoeffs,
    heights: np.ndarray,
    ref_h: int,
    ref_w: int,
    ref_bbox: Tuple[int, int, int, int],
    src_h: int,
    src_w: int,
    src_bbox: Tuple[int, int, int, int],
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    D = len(heights)
    line_flat, samp_flat = _build_fullimage_coords(ref_h, ref_w, ref_bbox, device)
    ref_t = _rpc_to_torch(ref_rpc, device)
    src_t = _rpc_to_torch(src_rpc, device)
    grids = torch.zeros(D, ref_h, ref_w, 2, dtype=torch.float32, device=device)

    for d in range(D):
        h_val = float(heights[d])
        h_tensor = torch.full_like(line_flat, h_val)
        lat, lon = rpc_inverse_torch(ref_t, line_flat, samp_flat, h_tensor)
        line_src, samp_src = rpc_forward_torch(src_t, lat, lon, h_tensor)
        s_l_min, s_l_max, s_s_min, s_s_max = src_bbox
        # normalise to [-1, 1] for grid_sample
        grid_x = (2.0 * (samp_src - s_s_min) / max(s_s_max - s_s_min, 1) - 1.0)
        grid_y = (2.0 * (line_src - s_l_min) / max(s_l_max - s_l_min, 1) - 1.0)
        grids[d, :, :, 0] = grid_x.float().reshape(ref_h, ref_w)
        grids[d, :, :, 1] = grid_y.float().reshape(ref_h, ref_w)

    return grids


@torch.no_grad()
def compute_warping_grid_perpixel(
    ref_rpc: RPCCoeffs,
    src_rpc: RPCCoeffs,
    height_map: torch.Tensor,
    offsets: torch.Tensor,
    ref_h: int,
    ref_w: int,
    ref_bbox: Tuple[int, int, int, int],
    src_h: int,
    src_w: int,
    src_bbox: Tuple[int, int, int, int],
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    D = offsets.shape[0]
    height_map = height_map.to(dtype=torch.float64, device=device)
    offsets = offsets.to(dtype=torch.float64, device=device)
    line_flat, samp_flat = _build_fullimage_coords(ref_h, ref_w, ref_bbox, device)
    hmap_flat = height_map.reshape(-1)
    ref_t = _rpc_to_torch(ref_rpc, device)
    src_t = _rpc_to_torch(src_rpc, device)
    s_l_min, s_l_max, s_s_min, s_s_max = src_bbox
    grids = torch.zeros(D, ref_h, ref_w, 2, dtype=torch.float32, device=device)

    for d in range(D):
        h_tensor = hmap_flat + offsets[d]
        lat, lon = rpc_inverse_torch(ref_t, line_flat, samp_flat, h_tensor)
        line_src, samp_src = rpc_forward_torch(src_t, lat, lon, h_tensor)
        grid_x = (2.0 * (samp_src - s_s_min) / max(s_s_max - s_s_min, 1) - 1.0)
        grid_y = (2.0 * (line_src - s_l_min) / max(s_l_max - s_l_min, 1) - 1.0)
        grids[d, :, :, 0] = grid_x.float().reshape(ref_h, ref_w)
        grids[d, :, :, 1] = grid_y.float().reshape(ref_h, ref_w)

    return grids


def warp_features(
    src_features: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str = "zeros",
    align_corners: bool = True,
) -> torch.Tensor:
    B, C, H_src, W_src = src_features.shape
    D, H_ref, W_ref, _ = grid.shape
    # merge batch and depth so grid_sample sees (N, H, W, 2)
    grid_expanded = grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
    grid_flat = grid_expanded.reshape(B * D, H_ref, W_ref, 2)
    src_repeated = src_features.unsqueeze(2).expand(-1, -1, D, -1, -1)
    src_flat = src_repeated.reshape(B * D, C, H_src, W_src)
    warped_flat = F.grid_sample(
        src_flat, grid_flat,
        mode="bilinear",
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    warped = warped_flat.reshape(B, D, C, H_ref, W_ref)
    warped = warped.permute(0, 2, 1, 3, 4)
    return warped
