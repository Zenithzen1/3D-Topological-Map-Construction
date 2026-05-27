from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import BundleAdjustmentConfig
from io_utils import ImageMeta, RPCCoeffs, read_image
from rpc_utils import RPCModel

logger = logging.getLogger(__name__)


def extract_sift_features(
    image: np.ndarray,
    nfeatures: int = 10000,
    contrastThreshold: float = 0.04,
    edgeThreshold: int = 10,
) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    if image.dtype != np.uint8:
        img_u8 = np.clip(image, 0, 255).astype(np.uint8)
    else:
        img_u8 = image
    if img_u8.ndim == 3:
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrastThreshold,
        edgeThreshold=edgeThreshold,
    )
    keypoints, descriptors = sift.detectAndCompute(img_u8, None)
    return keypoints, descriptors


def match_features(
    desc_a: np.ndarray,
    desc_b: np.ndarray,
    ratio: float = 0.75,
) -> List[Tuple[int, int]]:
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(desc_a, desc_b, k=2)
    good = []
    for m_pair in raw_matches:
        if len(m_pair) < 2:
            continue
        m, n = m_pair
        if m.distance < ratio * n.distance:
            good.append((m.queryIdx, m.trainIdx))
    return good


def estimate_affine_correction(
    pts_ref: np.ndarray,
    pts_src: np.ndarray,
    model_ref: RPCModel,
    model_src: RPCModel,
    h: float = 0.0,
    ransac_threshold: float = 3.0,
) -> np.ndarray:
    N = pts_ref.shape[0]
    if N < 3:
        logger.warning("Too few matches (%d) for affine estimation.", N)
        return np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    ref_lines = pts_ref[:, 0]
    ref_samps = pts_ref[:, 1]
    lat, lon = model_ref.inverse(ref_lines, ref_samps, np.full(N, h))
    pred_lines, pred_samps = model_src.forward(
        lat, lon, np.full(N, h), apply_affine=False
    )

    # OpenCV wants (x, y) = (samp, line). order matters
    predicted = np.column_stack([pred_samps, pred_lines]).astype(np.float64)
    observed = np.column_stack([pts_src[:, 1], pts_src[:, 0]]).astype(np.float64)

    transform, inliers = cv2.estimateAffine2D(
        predicted, observed,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        maxIters=5000,
        confidence=0.999,
    )
    n_inliers = int(inliers.sum()) if inliers is not None else 0
    logger.info("Affine estimation: %d / %d inliers.", n_inliers, N)

    if transform is None:
        logger.warning("Affine estimation failed; returning identity.")
        return np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    # flip OpenCV's (samp, line) back to (line, samp)
    m = transform
    a0 = m[1, 2]
    a1 = m[1, 1]
    a2 = m[1, 0]
    b0 = m[0, 2]
    b1 = m[0, 1]
    b2 = m[0, 0]
    affine = np.array([a0, a1, a2, b0, b1, b2])
    logger.info("Estimated affine correction: %s", affine)
    return affine


def run_bundle_adjustment(
    images: List[ImageMeta],
    reference_id: str,
    cfg: BundleAdjustmentConfig,
    h: float = 0.0,
) -> Dict[str, RPCModel]:
    if not cfg.enabled:
        logger.info("Bundle adjustment disabled; returning raw RPC models.")
        return {
            m.image_id: RPCModel(m.rpc) for m in images if m.rpc is not None
        }

    meta_map = {m.image_id: m for m in images if m.rpc is not None}
    if reference_id not in meta_map:
        raise ValueError(f"Reference image '{reference_id}' not found.")

    ref_meta = meta_map[reference_id]
    model_ref = RPCModel(ref_meta.rpc)

    logger.info("Extracting SIFT features for reference: %s", reference_id)
    ref_img = read_image(ref_meta.filepath)
    kp_ref, desc_ref = extract_sift_features(
        ref_img,
        nfeatures=cfg.sift_nfeatures,
        contrastThreshold=cfg.sift_contrastThreshold,
        edgeThreshold=cfg.sift_edgeThreshold,
    )

    results: Dict[str, RPCModel] = {reference_id: model_ref}

    for img_id, meta in meta_map.items():
        if img_id == reference_id:
            continue
        logger.info("Processing source image: %s", img_id)
        src_img = read_image(meta.filepath)
        kp_src, desc_src = extract_sift_features(
            src_img,
            nfeatures=cfg.sift_nfeatures,
            contrastThreshold=cfg.sift_contrastThreshold,
            edgeThreshold=cfg.sift_edgeThreshold,
        )
        matches = match_features(desc_ref, desc_src, ratio=cfg.match_ratio)
        logger.info("%d matches found between %s and %s.",
                     len(matches), reference_id, img_id)

        if len(matches) < 6:
            logger.warning(
                "Insufficient matches for %s; skipping affine correction.", img_id
            )
            results[img_id] = RPCModel(meta.rpc)
            continue

        # (line, samp) not (x, y)
        pts_ref = np.array(
            [[kp_ref[i].pt[1], kp_ref[i].pt[0]] for i, _ in matches]
        )
        pts_src = np.array(
            [[kp_src[j].pt[1], kp_src[j].pt[0]] for _, j in matches]
        )

        model_src = RPCModel(meta.rpc)
        affine = estimate_affine_correction(
            pts_ref, pts_src, model_ref, model_src,
            h=h, ransac_threshold=cfg.ransac_threshold,
        )
        model_src.set_affine(affine)

        new_rpc = model_src.refit_forward_rpc(
            n_lat=cfg.vcp_grid_lat,
            n_lon=cfg.vcp_grid_lon,
            n_h=cfg.vcp_grid_height,
        )
        refined_model = RPCModel(new_rpc)
        results[img_id] = refined_model
        logger.info("Affine-corrected RPC generated for %s.", img_id)

    return results
