from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from config import RadiometricConfig

logger = logging.getLogger(__name__)


def tau_percent_linear_stretch(
    image: np.ndarray,
    tau: float = 2.0,
    out_min: int = 0,
    out_max: int = 255,
) -> np.ndarray:
    flat = image.ravel().astype(np.float64)
    lo = np.percentile(flat, tau)
    hi = np.percentile(flat, 100.0 - tau)
    if hi <= lo:
        logger.warning(
            "Percentile range collapsed (lo=%.2f, hi=%.2f); "
            "returning uniform image.",
            lo, hi,
        )
        return np.full(image.shape, (out_min + out_max) // 2, dtype=np.uint8)
    stretched = (image.astype(np.float64) - lo) / (hi - lo) * (out_max - out_min) + out_min
    stretched = np.clip(stretched, out_min, out_max)
    return stretched.astype(np.uint8)


def process_image_radiometric(
    image: np.ndarray,
    cfg: RadiometricConfig,
) -> np.ndarray:
    if not cfg.enabled:
        logger.info("Radiometric processing disabled; passing through.")
        return np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        return tau_percent_linear_stretch(
            image, cfg.tau, cfg.output_min, cfg.output_max
        )

    bands = []
    for c in range(image.shape[2]):
        band = tau_percent_linear_stretch(
            image[:, :, c], cfg.tau, cfg.output_min, cfg.output_max
        )
        bands.append(band)
    result = np.stack(bands, axis=-1)
    logger.info(
        "Radiometric stretch applied (tau=%.1f%%, range=[%d, %d]).",
        cfg.tau, cfg.output_min, cfg.output_max,
    )
    return result


def compute_histogram_stats(
    image: np.ndarray, tau: float = 2.0
) -> dict:
    flat = image.ravel().astype(np.float64)
    return {
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "percentile_low": float(np.percentile(flat, tau)),
        "percentile_high": float(np.percentile(flat, 100.0 - tau)),
    }
