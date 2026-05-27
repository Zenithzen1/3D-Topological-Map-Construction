"""
Sat-MVSNet inference on a WHU-TLC scene. Outputs a georeferenced DSM.

    python predict_dsm.py --checkpoint ./checkpoints/epoch002.pt --scene index3_idx11 --crop-size 192
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import numpy as np
import tifffile
import torch

from config import SatMVSNetConfig
from postprocessing import (
    height_map_to_point_cloud,
    point_cloud_to_dsm,
    save_dsm,
)
from rpc_utils import RPCModel
from self_refinement import SatMVSNet, _prepare_block
from whu_tlc import WHUTLCDataset

logger = logging.getLogger(__name__)


def _load_checkpoint(model: SatMVSNet, path: str,
                     device: torch.device) -> int:
    state = torch.load(path, map_location=device, weights_only=False)
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    elif "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)
    return int(state.get("epoch", -1))


def _save_dsm_tiff(dsm, path: Path) -> None:
    tif_path = path.with_suffix(".tif")
    tfw_path = path.with_suffix(".tfw")
    arr = dsm.data.astype(np.float32)
    tifffile.imwrite(tif_path, arr)
    px = float(dsm.resolution_lon)
    py = float(dsm.resolution_lat)
    # DSMGrid lat_origin is SW corner. raster row 0 is NORTHERN edge. flip
    top_y = float(dsm.lat_origin + dsm.resolution_lat * dsm.n_rows)
    top_x = float(dsm.lon_origin)
    tfw_path.write_text(f"{px}\n0\n0\n{-abs(py)}\n{top_x}\n{top_y}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default="./Open")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--scene", default="index3_idx11",
                    help="Scene folder name (e.g. 'index3_idx11').")
    ap.add_argument("--crop-size", type=int, default=192)
    ap.add_argument("--dsm-resolution", type=float, default=5.0,
                    help="DSM cell size in metres (paper: 5 m for WHU-TLC).")
    ap.add_argument("--out-dir", default="./predictions")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SatMVSNetConfig()
    model = SatMVSNet(cfg).to(device)
    epoch = _load_checkpoint(model, args.checkpoint, device)
    logger.info("Loaded %s (epoch %d)", args.checkpoint, epoch)
    model.eval()

    ds = WHUTLCDataset(args.root, split=args.split,
                       crop_size=args.crop_size,
                       rotate_reference=False, ensure_cache=False)

    indices = [i for i, s in enumerate(ds.scenes)
               if s.scene_dir.name == args.scene]
    if not indices:
        raise SystemExit(f"Scene {args.scene} not found in {args.split}")
    sample = ds[indices[0]]

    cv_cfg = copy.copy(cfg.cost_volume)
    cv_cfg.height_min = sample.height_min
    cv_cfg.height_max = sample.height_max
    with torch.no_grad():
        imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
            sample.block, sample.ref_id, cv_cfg, device,
        )
        preds = model(imgs, builder, h_s1, o_s2, o_s3)
    pred_h = preds[-1][0].cpu().numpy()
    logger.info("Network output: %d x %d height map (image coords)",
                *pred_h.shape)

    rpc_model = RPCModel(sample.block.rpcs[sample.ref_id])
    bbox = sample.block.bboxes[sample.ref_id]
    # use all predicted pixels. GT mask is for eval only
    valid = sample.valid_mask | np.ones_like(sample.valid_mask)
    points = height_map_to_point_cloud(pred_h, valid, rpc_model, bbox)
    logger.info("Point cloud: %d points", len(points))

    dsm = point_cloud_to_dsm(points, resolution_m=args.dsm_resolution)
    logger.info("DSM grid: %d x %d  (cell %.2f m)",
                dsm.n_rows, dsm.n_cols, args.dsm_resolution)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{args.scene}_pred_dsm"
    save_dsm(dsm, str(base.with_suffix(".npz")))
    _save_dsm_tiff(dsm, base)
    logger.info("Wrote %s.tif (+ .tfw, .npz)", base.name)


if __name__ == "__main__":
    main()
