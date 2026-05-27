from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np

from config import PairSelectionConfig
from io_utils import ImageMeta
from rpc_utils import RPCModel, intersection_angle, mean_intersection_angle

logger = logging.getLogger(__name__)


@dataclass
class StereoPair:
    ref_id: str
    src_id: str
    intersection_angle_deg: float
    ref_incidence_deg: float
    src_incidence_deg: float
    time_diff_seconds: Optional[float]


def compute_incidence_for_image(
    meta: ImageMeta,
    h: float = 0.0,
    delta_h: float = 50.0,
    n_samples: int = 9,
) -> float:
    if meta.rpc is None:
        raise ValueError(f"No RPC for image {meta.image_id}")

    model = RPCModel(meta.rpc)
    rpc = meta.rpc
    n = int(np.sqrt(max(n_samples, 4)))
    # stay inside 80% of the RPC domain to avoid edge weirdness
    lats = np.linspace(rpc.lat_off - rpc.lat_scale * 0.8,
                       rpc.lat_off + rpc.lat_scale * 0.8, n)
    lons = np.linspace(rpc.lon_off - rpc.lon_scale * 0.8,
                       rpc.lon_off + rpc.lon_scale * 0.8, n)
    angles = []
    for la in lats:
        for lo in lons:
            angles.append(model.incidence_angle(la, lo, h, delta_h))
    return float(np.mean(angles))


def select_stereo_pairs(
    images: List[ImageMeta],
    cfg: PairSelectionConfig,
) -> List[StereoPair]:
    h = cfg.reference_height
    dh = cfg.delta_height

    valid_images: List[ImageMeta] = []
    incidence_map: dict[str, float] = {}
    for meta in images:
        if meta.rpc is None:
            logger.warning("Skipping %s: no RPC data.", meta.image_id)
            continue
        inc = compute_incidence_for_image(meta, h, dh, cfg.num_sample_points)
        incidence_map[meta.image_id] = inc
        if inc > cfg.gamma:
            logger.info(
                "Rejecting %s: incidence %.2f deg > gamma %.2f deg",
                meta.image_id, inc, cfg.gamma,
            )
            continue
        valid_images.append(meta)

    logger.info(
        "%d / %d images pass incidence-angle filter (gamma=%.1f deg).",
        len(valid_images), len(images), cfg.gamma,
    )

    pairs: List[StereoPair] = []
    for meta_a, meta_b in itertools.combinations(valid_images, 2):
        model_a = RPCModel(meta_a.rpc)
        model_b = RPCModel(meta_b.rpc)
        angle = mean_intersection_angle(
            model_a, model_b,
            h=h, delta_h=dh, n_samples=cfg.num_sample_points,
        )
        if angle < cfg.alpha or angle > cfg.beta:
            logger.debug(
                "Pair (%s, %s) rejected: intersection %.2f deg outside [%.1f, %.1f].",
                meta_a.image_id, meta_b.image_id, angle, cfg.alpha, cfg.beta,
            )
            continue
        time_diff = _time_diff_seconds(
            meta_a.acquisition_time, meta_b.acquisition_time
        )
        pair = StereoPair(
            ref_id=meta_a.image_id,
            src_id=meta_b.image_id,
            intersection_angle_deg=angle,
            ref_incidence_deg=incidence_map[meta_a.image_id],
            src_incidence_deg=incidence_map[meta_b.image_id],
            time_diff_seconds=time_diff,
        )
        pairs.append(pair)

    # pairs with no timestamp sink to the bottom
    pairs.sort(key=lambda p: p.time_diff_seconds if p.time_diff_seconds is not None else float("inf"))

    logger.info(
        "%d valid stereo pairs selected (alpha=%.1f, beta=%.1f).",
        len(pairs), cfg.alpha, cfg.beta,
    )
    return pairs


def select_top_pairs(
    pairs: List[StereoPair], n: int
) -> List[StereoPair]:
    return pairs[:n]


def build_rpc_models(images: List[ImageMeta]) -> dict[str, RPCModel]:
    models = {}
    for meta in images:
        if meta.rpc is not None:
            models[meta.image_id] = RPCModel(meta.rpc)
    return models


def _time_diff_seconds(
    t1: Optional[datetime], t2: Optional[datetime]
) -> Optional[float]:
    if t1 is None or t2 is None:
        return None
    return abs((t1 - t2).total_seconds())
