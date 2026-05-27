"""
Sat-MVSF end-to-end.

    python sat_mvsf_pipeline.py --config pipeline_config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from config import (
    CostVolumeConfig,
    FeatureExtractionConfig,
    LossConfig,
    PostProcessingConfig,
    PreprocessConfig,
    RegularizationConfig,
    SatMVSNetConfig,
    SelfRefinementConfig,
)
from io_utils import RPCCoeffs, read_image, read_rpc
from postprocessing import (
    DSMGrid,
    fuse_dsms,
    run_postprocessing,
    save_dsm,
    _align_dsms_to_common_grid,
)
from rpc_utils import RPCModel
from self_refinement import BlockData, SatMVSNet, predict_block

logger = logging.getLogger(__name__)


def run_preprocessing_stage(cfg: PreprocessConfig) -> Dict[str, Any]:
    from preprocess_pipeline import run_preprocessing
    summary = run_preprocessing(cfg)
    logger.info("Preprocessing complete.  Output: %s", summary["output_dir"])
    return summary


def load_blocks_from_manifest(
    preprocess_dir: str,
) -> List[BlockData]:
    base = Path(preprocess_dir)
    manifest_path = base / "patch_manifest.json"
    rpc_dir = base / "refined_rpc"
    patch_dir = base / "patches"

    with open(manifest_path) as f:
        manifest = json.load(f)

    block_entries: Dict[int, list] = defaultdict(list)
    for entry in manifest:
        block_entries[entry["block_id"]].append(entry)

    # RPCs are shared across blocks for the same image_id
    rpc_cache: Dict[str, RPCCoeffs] = {}
    for rpc_file in rpc_dir.glob("*_rpc.json"):
        img_id = rpc_file.stem.replace("_rpc", "")
        rpc_cache[img_id] = read_rpc(str(rpc_file), fmt="json")

    blocks: List[BlockData] = []
    for block_id in sorted(block_entries.keys()):
        entries = block_entries[block_id]
        view_ids = [e["image_id"] for e in entries]
        images: Dict[str, np.ndarray] = {}
        rpcs: Dict[str, RPCCoeffs] = {}
        bboxes: Dict[str, Tuple[int, int, int, int]] = {}

        for e in entries:
            img_id = e["image_id"]
            img_path = patch_dir / e["file"]
            images[img_id] = read_image(str(img_path))
            if img_id in rpc_cache:
                rpcs[img_id] = rpc_cache[img_id]
            bb = e["bbox"]
            bboxes[img_id] = (bb[0], bb[1], bb[2], bb[3])

        blocks.append(BlockData(
            block_id=block_id,
            view_ids=view_ids,
            images=images,
            rpcs=rpcs,
            bboxes=bboxes,
        ))

    logger.info("Loaded %d blocks from %s", len(blocks), preprocess_dir)
    return blocks


def run_inference_stage(
    model: SatMVSNet,
    blocks: List[BlockData],
    cfg_cv: CostVolumeConfig,
    device: torch.device,
    output_dir: str,
) -> Dict[int, Dict[str, np.ndarray]]:
    # Sec 3.5. every view takes a turn as reference
    out_path = Path(output_dir) / "height_maps"
    out_path.mkdir(parents=True, exist_ok=True)
    all_height_maps: Dict[int, Dict[str, np.ndarray]] = {}

    for i, block in enumerate(blocks):
        logger.info(
            "Block %d / %d  (id=%d, views=%s)",
            i + 1, len(blocks), block.block_id, block.view_ids,
        )
        block_maps: Dict[str, np.ndarray] = {}
        for ref_id in block.view_ids:
            h_map = predict_block(model, block, ref_id, cfg_cv, device)
            block_maps[ref_id] = h_map
            fname = f"block{block.block_id:04d}_{ref_id}_height.npy"
            np.save(str(out_path / fname), h_map)
        all_height_maps[block.block_id] = block_maps

    logger.info("Inference complete. Height maps saved to %s", out_path)
    return all_height_maps


def run_postprocess_stage(
    blocks: List[BlockData],
    all_height_maps: Dict[int, Dict[str, np.ndarray]],
    cfg_pp: PostProcessingConfig,
    output_dir: str,
) -> DSMGrid:
    # Sec 3.7.1 consistency, 3.7.2 point cloud, 3.7.3 MAD fusion
    per_block_dsms: List[DSMGrid] = []

    for block in blocks:
        bid = block.block_id
        if bid not in all_height_maps:
            logger.warning("No height maps for block %d; skipping.", bid)
            continue
        height_maps = all_height_maps[bid]
        rpc_models = {v: RPCModel(block.rpcs[v]) for v in block.view_ids
                      if v in block.rpcs}
        bboxes = block.bboxes
        try:
            dsm = run_postprocessing(
                height_maps, rpc_models, bboxes, cfg_pp,
            )
            per_block_dsms.append(dsm)
        except Exception as exc:
            logger.warning("Post-processing failed for block %d: %s", bid, exc)

    if not per_block_dsms:
        raise RuntimeError("No DSMs produced from any block.")

    if len(per_block_dsms) == 1:
        final_dsm = per_block_dsms[0]
    else:
        logger.info("Fusing %d block DSMs ...", len(per_block_dsms))
        aligned = _align_dsms_to_common_grid(per_block_dsms, cfg_pp.dsm_resolution)
        final_dsm = fuse_dsms(
            aligned,
            mad_factor=cfg_pp.mad_factor,
            min_observations=cfg_pp.min_observations_for_mad,
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dsm_path = str(out / "final_dsm.npz")
    save_dsm(final_dsm, dsm_path)

    logger.info(
        "Final DSM: %d x %d, %.1f%% valid, saved to %s",
        final_dsm.n_rows, final_dsm.n_cols,
        100.0 * final_dsm.valid.sum() / max(final_dsm.data.size, 1),
        dsm_path,
    )
    return final_dsm


def build_model(cfg: SatMVSNetConfig, device: torch.device) -> SatMVSNet:
    model = SatMVSNet(cfg)
    model.to(device)
    n = sum(p.numel() for p in model.parameters())
    logger.info("Model created: %d parameters", n)
    return model


def load_checkpoint(
    model: SatMVSNet, path: str, device: torch.device
) -> None:
    state = torch.load(path, map_location=device, weights_only=True)
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    logger.info("Loaded checkpoint from %s", path)


def save_checkpoint(model: SatMVSNet, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)
    logger.info("Saved checkpoint to %s", path)


def run_full_pipeline(
    cfg_pre: PreprocessConfig,
    cfg_net: SatMVSNetConfig,
    cfg_pp: PostProcessingConfig,
    checkpoint_path: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
    skip_preprocess: bool = False,
) -> DSMGrid:
    output_dir = cfg_pre.output_dir
    if not skip_preprocess:
        run_preprocessing_stage(cfg_pre)
    else:
        logger.info("Skipping preprocessing (--skip-preprocess).")

    blocks = load_blocks_from_manifest(output_dir)
    if not blocks:
        raise RuntimeError(f"No blocks found in {output_dir}")

    model = build_model(cfg_net, device)
    if checkpoint_path:
        load_checkpoint(model, checkpoint_path, device)

    all_height_maps = run_inference_stage(
        model, blocks, cfg_net.cost_volume, device, output_dir,
    )
    final_dsm = run_postprocess_stage(
        blocks, all_height_maps, cfg_pp, output_dir,
    )
    return final_dsm


def _load_config(path: str):
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f)

    cfg_pre = PreprocessConfig._from_dict(d.get("preprocessing", {}))
    net_d = d.get("network", {})
    cfg_net = SatMVSNetConfig(
        feature_extraction=FeatureExtractionConfig(
            **net_d.get("feature_extraction", {})),
        cost_volume=CostVolumeConfig(**net_d.get("cost_volume", {})),
        regularization=RegularizationConfig(
            **net_d.get("regularization", {})),
        loss=LossConfig(**net_d.get("loss", {})),
        num_views=net_d.get("num_views", 3),
    )
    cfg_pp = PostProcessingConfig(**d.get("postprocessing", {}))
    return cfg_pre, cfg_net, cfg_pp, d


def main():
    parser = argparse.ArgumentParser(
        description="Sat-MVSF: end-to-end 3D reconstruction from "
                    "multi-view stereo satellite images",
    )
    parser.add_argument("--config", required=True, help="YAML config file.")
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to pretrained model weights (.pt).",
    )
    parser.add_argument(
        "--skip-preprocess", action="store_true",
        help="Skip preprocessing (patches already exist).",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_pre, cfg_net, cfg_pp, _ = _load_config(args.config)
    device = torch.device(args.device)

    dsm = run_full_pipeline(
        cfg_pre, cfg_net, cfg_pp,
        checkpoint_path=args.checkpoint,
        device=device,
        skip_preprocess=args.skip_preprocess,
    )

    print(f"\nDone.  Final DSM: {dsm.n_rows} x {dsm.n_cols}, "
          f"{dsm.valid.sum()} valid cells.")


if __name__ == "__main__":
    main()
