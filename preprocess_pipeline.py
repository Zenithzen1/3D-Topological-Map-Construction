"""
Sat-MVSF preprocessing (Section 3.1).

    python preprocess_pipeline.py --config preprocess_config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import PreprocessConfig
from io_utils import (
    ImageMeta,
    discover_images,
    parse_acquisition_time,
    read_image,
    save_image,
    save_rpc_to_json,
)
from rpc_utils import RPCModel
from pair_selection import select_stereo_pairs, select_top_pairs
from bundle_adjustment import run_bundle_adjustment
from radiometric import process_image_radiometric
from patch_cropping import (
    DSMBoundary,
    compute_dsm_boundary_from_rpcs,
    divide_into_blocks,
    crop_all_blocks,
)

logger = logging.getLogger(__name__)


def run_preprocessing(cfg: PreprocessConfig) -> Dict:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = discover_images(
        cfg.image_dir,
        rpc_dir=cfg.rpc_dir,
        rpc_format=cfg.rpc_format,
    )
    if not images:
        raise RuntimeError(f"No images found in {cfg.image_dir}")

    for meta in images:
        if meta.acquisition_time is None:
            meta.acquisition_time = parse_acquisition_time(meta.filepath)
    logger.info("Loaded %d images.", len(images))

    pairs = select_stereo_pairs(images, cfg.pair_selection)
    if not pairs:
        logger.warning(
            "No valid stereo pairs found. Consider relaxing alpha/beta/gamma. "
            "Proceeding with all images."
        )
        # fallback for TLC datasets with known good geometry
        selected_ids = {m.image_id for m in images}
    else:
        top_pairs = select_top_pairs(pairs, n=max(1, cfg.num_views - 1))
        selected_ids = set()
        for p in top_pairs:
            selected_ids.add(p.ref_id)
            selected_ids.add(p.src_id)
        logger.info("Selected image IDs: %s", selected_ids)

    selected_images = [m for m in images if m.image_id in selected_ids]
    pair_info_path = out_dir / "pair_selection.json"
    _save_pair_info(pairs, pair_info_path)

    reference_id = _pick_reference(selected_images, pairs)
    logger.info("Reference image: %s", reference_id)

    rpc_models: Dict[str, RPCModel] = run_bundle_adjustment(
        selected_images,
        reference_id=reference_id,
        cfg=cfg.bundle_adjustment,
        h=cfg.pair_selection.reference_height,
    )

    rpc_out_dir = out_dir / "refined_rpc"
    rpc_out_dir.mkdir(exist_ok=True)
    for img_id, model in rpc_models.items():
        save_rpc_to_json(model.rpc, str(rpc_out_dir / f"{img_id}_rpc.json"))
    logger.info("Refined RPC files saved to %s", rpc_out_dir)

    processed_images: Dict[str, np.ndarray] = {}
    image_sizes: Dict[str, Tuple[int, int]] = {}
    for meta in selected_images:
        raw = read_image(meta.filepath)
        proc = process_image_radiometric(raw, cfg.radiometric)
        processed_images[meta.image_id] = proc
        image_sizes[meta.image_id] = (proc.shape[0], proc.shape[1])
        rad_path = out_dir / "radiometric" / f"{meta.image_id}.tif"
        save_image(proc, str(rad_path))
    logger.info("Radiometric processing complete for %d images.",
                len(processed_images))

    boundary = compute_dsm_boundary_from_rpcs(rpc_models)
    blocks = divide_into_blocks(
        boundary,
        block_size_x=cfg.patch_cropping.block_size_x,
        block_size_y=cfg.patch_cropping.block_size_y,
        overlap=cfg.patch_cropping.block_overlap,
    )
    all_patches = crop_all_blocks(
        blocks, rpc_models, processed_images, image_sizes,
        cfg.patch_cropping, boundary,
    )

    patch_dir = out_dir / "patches"
    patch_dir.mkdir(exist_ok=True)
    manifest = []
    for block_id, patch_list in all_patches.items():
        for pr in patch_list:
            if pr.patch is None:
                continue
            fname = f"block{block_id:04d}_{pr.image_id}.tif"
            save_image(pr.patch, str(patch_dir / fname))
            manifest.append({
                "block_id": block_id,
                "image_id": pr.image_id,
                "file": fname,
                "bbox": [
                    pr.bbox_line_min, pr.bbox_line_max,
                    pr.bbox_samp_min, pr.bbox_samp_max,
                ],
                "patch_shape": list(pr.patch.shape),
            })

    manifest_path = out_dir / "patch_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Pipeline complete. %d blocks, %d patches saved to %s",
        len(blocks), len(manifest), patch_dir,
    )

    return {
        "num_images": len(selected_images),
        "num_pairs": len(pairs),
        "reference_id": reference_id,
        "num_blocks": len(blocks),
        "num_patches": len(manifest),
        "output_dir": str(out_dir),
    }


def _pick_reference(images: List[ImageMeta], pairs) -> str:
    # most frequent ref_id wins. else first image
    if not pairs:
        return images[0].image_id
    from collections import Counter
    counts = Counter()
    for p in pairs:
        counts[p.ref_id] += 1
        counts[p.src_id] += 1
    valid_ids = {m.image_id for m in images}
    for img_id, _ in counts.most_common():
        if img_id in valid_ids:
            return img_id
    return images[0].image_id


def _save_pair_info(pairs, path: Path) -> None:
    data = []
    for p in pairs:
        data.append({
            "ref_id": p.ref_id,
            "src_id": p.src_id,
            "intersection_angle_deg": round(p.intersection_angle_deg, 3),
            "ref_incidence_deg": round(p.ref_incidence_deg, 3),
            "src_incidence_deg": round(p.src_incidence_deg, 3),
            "time_diff_seconds": p.time_diff_seconds,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sat-MVSF Preprocessing Pipeline"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML or JSON configuration file."
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = args.config
    if cfg_path.endswith(".json"):
        cfg = PreprocessConfig.from_json(cfg_path)
    else:
        cfg = PreprocessConfig.from_yaml(cfg_path)

    summary = run_preprocessing(cfg)

    print("\n===== Preprocessing Summary =====")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
