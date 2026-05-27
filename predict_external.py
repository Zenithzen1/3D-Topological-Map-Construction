"""
Sat-MVSNet on three external images sharing an overlap (WHU-TLC RPC format).

    python predict_external.py --checkpoint ./checkpoints/epoch002.pt \\
        --image1 A.tif --rpc1 A_rpc.txt --image2 B.tif --rpc2 B_rpc.txt \\
        --image3 C.tif --rpc3 C_rpc.txt --crop 192 --lat 32.18 --lon -84.86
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
from io_utils import RPCCoeffs
from postprocessing import height_map_to_point_cloud, point_cloud_to_dsm
from rpc_utils import RPCModel
from self_refinement import BlockData, SatMVSNet, _prepare_block
from whu_tlc import read_whu_tlc_rpc

logger = logging.getLogger(__name__)


def _save_dsm_tiff(dsm, path: Path) -> None:
    arr = dsm.data.astype(np.float32)
    tifffile.imwrite(path.with_suffix(".tif"), arr)
    px = float(dsm.resolution_lon)
    py = float(dsm.resolution_lat)
    # raster row 0 is NORTHERN edge for north-up. flip
    top_y = float(dsm.lat_origin + dsm.resolution_lat * dsm.n_rows)
    top_x = float(dsm.lon_origin)
    path.with_suffix(".tfw").write_text(
        f"{px}\n0\n0\n{-abs(py)}\n{top_x}\n{top_y}\n"
    )


def _load_checkpoint(model: SatMVSNet, path: str,
                     device: torch.device) -> int:
    state = torch.load(path, map_location=device, weights_only=False)
    weights = state.get("model_state_dict", state.get("model"))
    model.load_state_dict(weights)
    return int(state.get("epoch", -1))


def _radiometric_stretch(arr: np.ndarray, tau: float = 2.0) -> np.ndarray:
    lo, hi = np.percentile(arr, [tau, 100.0 - tau])
    return np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)


def _crop_around(rpc: RPCCoeffs, lat: float, lon: float, h_anchor: float,
                 image_path: Path, crop: int) -> tuple:
    model = RPCModel(rpc)
    line_c, samp_c = model.forward(np.array([lat]), np.array([lon]),
                                   np.array([h_anchor]), apply_affine=False)
    line_c = float(line_c[0]); samp_c = float(samp_c[0])

    mm = tifffile.memmap(image_path)
    H, W = mm.shape

    half = crop // 2
    y0 = int(np.clip(round(line_c) - half, 0, H - crop))
    x0 = int(np.clip(round(samp_c) - half, 0, W - crop))
    y1 = y0 + crop
    x1 = x0 + crop

    patch = np.array(mm[y0:y1, x0:x1])
    patch = _radiometric_stretch(patch)

    inside = (y0 <= line_c <= y1) and (x0 <= samp_c <= x1)
    if not inside:
        # image probably doesn't see this ground point
        logger.warning(
            "Center (%.1f, %.1f) outside crop bbox (%d-%d, %d-%d). "
            "image likely doesn't see the ground point.",
            line_c, samp_c, y0, y1, x0, x1,
        )

    bbox = (y0, y1, x0, x1)
    return patch, bbox


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image1", required=True)
    ap.add_argument("--rpc1", required=True)
    ap.add_argument("--image2", required=True)
    ap.add_argument("--rpc2", required=True)
    ap.add_argument("--image3", required=True)
    ap.add_argument("--rpc3", required=True)
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--ref-idx", type=int, default=0,
                    help="Which of the three views (0,1,2) to use as ref.")
    ap.add_argument("--height-min", type=float, default=None)
    ap.add_argument("--height-max", type=float, default=None)
    ap.add_argument("--dsm-resolution", type=float, default=5.0)
    ap.add_argument("--out-dir", default="./predictions_ext")
    ap.add_argument("--name", default="external")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    rpcs = [
        read_whu_tlc_rpc(args.rpc1),
        read_whu_tlc_rpc(args.rpc2),
        read_whu_tlc_rpc(args.rpc3),
    ]
    images = [Path(args.image1), Path(args.image2), Path(args.image3)]

    if args.lat is None or args.lon is None:
        lat_target = float(np.mean([r.lat_off for r in rpcs]))
        lon_target = float(np.mean([r.lon_off for r in rpcs]))
    else:
        lat_target = args.lat
        lon_target = args.lon

    h_anchor = float(np.mean([r.height_off for r in rpcs]))
    if args.height_min is not None and args.height_max is not None:
        h_min, h_max = args.height_min, args.height_max
    else:
        h_min = min(r.height_off - r.height_scale for r in rpcs)
        h_max = max(r.height_off + r.height_scale for r in rpcs)

    logger.info("Target ground point: lat=%.5f, lon=%.5f, h_anchor=%.1f m",
                lat_target, lon_target, h_anchor)
    logger.info("Height search: [%.0f, %.0f] m", h_min, h_max)

    patches = []
    bboxes = []
    for i, (rpc, img_path) in enumerate(zip(rpcs, images)):
        patch, bbox = _crop_around(rpc, lat_target, lon_target,
                                   h_anchor, img_path, args.crop)
        patches.append(patch)
        bboxes.append(bbox)
        logger.info("View %d (%s): crop bbox=%s, dynamic range=[%.3f, %.3f]",
                    i, img_path.name, bbox, patch.min(), patch.max())

    view_ids = ["0", "1", "2"]
    block = BlockData(
        block_id=0,
        view_ids=view_ids,
        images={vid: patches[i] for i, vid in enumerate(view_ids)},
        rpcs={vid: rpcs[i] for i, vid in enumerate(view_ids)},
        bboxes={vid: bboxes[i] for i, vid in enumerate(view_ids)},
    )
    ref_id = view_ids[args.ref_idx]

    cfg = SatMVSNetConfig()
    model = SatMVSNet(cfg).to(device)
    epoch = _load_checkpoint(model, args.checkpoint, device)
    logger.info("Loaded %s (epoch %d)", args.checkpoint, epoch)
    model.eval()

    cv_cfg = copy.copy(cfg.cost_volume)
    cv_cfg.height_min = h_min
    cv_cfg.height_max = h_max

    with torch.no_grad():
        imgs, builder, h_s1, o_s2, o_s3 = _prepare_block(
            block, ref_id, cv_cfg, device,
        )
        preds = model(imgs, builder, h_s1, o_s2, o_s3)
    pred_h = preds[-1][0].cpu().numpy()
    logger.info("Network output: %d x %d "
                "(z range [%.1f, %.1f] m)",
                *pred_h.shape, float(pred_h.min()), float(pred_h.max()))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tifffile.imwrite(out_dir / f"{args.name}_pred.tif",
                     pred_h.astype(np.float32))
    for i, p in enumerate(patches):
        tifffile.imwrite(out_dir / f"{args.name}_view{i}.tif",
                         (p * 255).astype(np.uint8))

    rpc_model = RPCModel(rpcs[args.ref_idx])
    valid = np.ones_like(pred_h, dtype=bool)
    points = height_map_to_point_cloud(pred_h, valid, rpc_model,
                                       bboxes[args.ref_idx])
    dsm = point_cloud_to_dsm(points, resolution_m=args.dsm_resolution)
    _save_dsm_tiff(dsm, out_dir / f"{args.name}_pred_dsm")
    logger.info("Wrote: %s_pred.tif, %s_pred_dsm.tif (+ .tfw), %s_view{0,1,2}.tif",
                args.name, args.name, args.name)


if __name__ == "__main__":
    main()
