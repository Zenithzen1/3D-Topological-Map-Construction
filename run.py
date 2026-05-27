"""
End-to-end Sat-MVSF on a folder of 3 satellite scenes.

    python run.py
    python run.py --root ./3ima --crop 192 --out-dir ./output
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tifffile
import torch

from config import SatMVSNetConfig
from dsm_to_mesh import dsm_to_mesh, write_obj, write_ply
from io_utils import RPCCoeffs
from postprocessing import height_map_to_point_cloud, point_cloud_to_dsm
from rpc_utils import RPCModel
from self_refinement import BlockData, SatMVSNet, _prepare_block
from whu_tlc import read_whu_tlc_rpc

logger = logging.getLogger(__name__)


def _find_scene_files(scene_dir: Path) -> Tuple[Path, Path]:
    # skip aoi/src auxiliary files
    tifs = [p for p in scene_dir.glob("*.tif")
            if "aoi" not in p.name.lower() and "src" not in p.name.lower()]
    if not tifs:
        raise FileNotFoundError(f"No .tif found in {scene_dir}")
    if len(tifs) > 1:
        # biggest file is the real image. thumbnails are tiny
        tifs.sort(key=lambda p: p.stat().st_size, reverse=True)
    image = tifs[0]

    candidates = [
        *scene_dir.glob("*_rpc.txt"),
        *scene_dir.glob("*.rpc"),
        *scene_dir.glob("*.RPC"),
        *scene_dir.glob("*.rpb"),
    ]
    if not candidates:
        raise FileNotFoundError(f"No RPC file found in {scene_dir}")
    return image, candidates[0]


def discover(root: Path) -> List[Tuple[Path, Path]]:
    scenes = sorted([d for d in root.iterdir() if d.is_dir()])
    if len(scenes) < 2:
        raise RuntimeError(
            f"Expected >=2 scene folders under {root}, found {len(scenes)}.")
    if len(scenes) > 3:
        logger.warning("Found %d scene folders; using the first 3.",
                       len(scenes))
        scenes = scenes[:3]

    pairs: List[Tuple[Path, Path]] = []
    for s in scenes:
        img, rpc = _find_scene_files(s)
        pairs.append((img, rpc))
        logger.info("Scene %s: %s  +  %s", s.name, img.name, rpc.name)
    return pairs


def _image_dims(path: Path) -> Tuple[int, int]:
    with tifffile.TiffFile(path) as tf:
        return tf.pages[0].shape[0], tf.pages[0].shape[1]


def _coverage(rpcs: List[RPCCoeffs], dims: List[Tuple[int, int]],
              lat: float, lon: float) -> int:
    n = 0
    for rpc, (H, W) in zip(rpcs, dims):
        m = RPCModel(rpc)
        line, samp = m.forward(np.array([lat]), np.array([lon]),
                               np.array([rpc.height_off]),
                               apply_affine=False)
        if 0 <= line[0] < H and 0 <= samp[0] < W:
            n += 1
    return n


def best_target(rpcs: List[RPCCoeffs], dims: List[Tuple[int, int]],
                ) -> Tuple[float, float, int]:
    lat0 = float(np.mean([r.lat_off for r in rpcs]))
    lon0 = float(np.mean([r.lon_off for r in rpcs]))
    lat_span = float(np.mean([r.lat_scale for r in rpcs]))
    lon_span = float(np.mean([r.lon_scale for r in rpcs]))

    # 21x21 over +/- RPC scale
    grid_lat = np.linspace(lat0 - lat_span, lat0 + lat_span, 21)
    grid_lon = np.linspace(lon0 - lon_span, lon0 + lon_span, 21)

    best = (lat0, lon0, _coverage(rpcs, dims, lat0, lon0))
    for la in grid_lat:
        for lo in grid_lon:
            n = _coverage(rpcs, dims, float(la), float(lo))
            if n > best[2]:
                best = (float(la), float(lo), n)
                if n == len(rpcs):
                    return best
    return best


def _radiometric_stretch(arr: np.ndarray, tau: float = 2.0) -> np.ndarray:
    lo, hi = np.percentile(arr, [tau, 100.0 - tau])
    return np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)


def crop_around(rpc: RPCCoeffs, image_path: Path,
                lat: float, lon: float, h_anchor: float,
                crop: int) -> Tuple[np.ndarray, Tuple[int, int, int, int], bool]:
    m = RPCModel(rpc)
    line_c, samp_c = m.forward(np.array([lat]), np.array([lon]),
                               np.array([h_anchor]), apply_affine=False)
    line_c = float(line_c[0]); samp_c = float(samp_c[0])

    mm = tifffile.memmap(image_path)
    H, W = mm.shape

    half = crop // 2
    y0 = int(np.clip(round(line_c) - half, 0, H - crop))
    x0 = int(np.clip(round(samp_c) - half, 0, W - crop))
    y1, x1 = y0 + crop, x0 + crop

    patch = _radiometric_stretch(np.array(mm[y0:y1, x0:x1]))
    inside = (y0 <= line_c <= y1) and (x0 <= samp_c <= x1)
    return patch, (y0, y1, x0, x1), inside


def _latest_checkpoint(ckpt_dir: Path) -> Path:
    candidates = sorted(ckpt_dir.glob("epoch*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No epoch*.pt under {ckpt_dir}")
    return candidates[-1]


def _load_weights(model: SatMVSNet, path: Path,
                  device: torch.device) -> int:
    state = torch.load(path, map_location=device, weights_only=False)
    weights = state.get("model_state_dict", state.get("model"))
    if weights is None:
        raise SystemExit(f"No model weights in {path}")
    model.load_state_dict(weights)
    return int(state.get("epoch", -1))


def save_dsm_tiff(dsm, path: Path) -> None:
    arr = dsm.data.astype(np.float32)
    tifffile.imwrite(path.with_suffix(".tif"), arr)
    px = float(dsm.resolution_lon)
    py = float(dsm.resolution_lat)
    # DSMGrid lat_origin is SW corner. raster row 0 is the NORTHERN edge. flip
    top_y = float(dsm.lat_origin + dsm.resolution_lat * dsm.n_rows)
    top_x = float(dsm.lon_origin)
    path.with_suffix(".tfw").write_text(
        f"{px}\n0\n0\n{-abs(py)}\n{top_x}\n{top_y}\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="./3ima",
                    help="Folder with 3 scene subfolders (default ./3ima).")
    ap.add_argument("--checkpoint", default=None,
                    help="Override checkpoint path (default: latest in "
                         "./checkpoints).")
    ap.add_argument("--lat", type=float, default=None,
                    help="Override target latitude.")
    ap.add_argument("--lon", type=float, default=None,
                    help="Override target longitude.")
    ap.add_argument("--ref-idx", type=int, default=0,
                    help="Index of the reference view (0, 1, or 2).")
    ap.add_argument("--crop", type=int, default=192,
                    help="Crop size for each view (paper-trained: 192).")
    ap.add_argument("--dsm-resolution", type=float, default=5.0,
                    help="DSM cell size in metres.")
    ap.add_argument("--mesh-z-scale", type=float, default=1.0,
                    help="Vertical exaggeration for the OBJ/PLY mesh.")
    ap.add_argument("--out-dir", default="./output",
                    help="Output folder (default ./output).")
    ap.add_argument("--name", default="run",
                    help="Prefix for output filenames.")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(
            f"--root {root} not found. Put 3 scene folders under {root}.")

    pairs = discover(root)
    images = [p[0] for p in pairs]
    rpc_paths = [p[1] for p in pairs]
    rpcs = [read_whu_tlc_rpc(p) for p in rpc_paths]
    dims = [_image_dims(p) for p in images]

    if args.lat is not None and args.lon is not None:
        lat, lon = args.lat, args.lon
        n_seen = _coverage(rpcs, dims, lat, lon)
    else:
        lat, lon, n_seen = best_target(rpcs, dims)
    logger.info("Target: lat=%.5f lon=%.5f  visible to %d/%d views",
                lat, lon, n_seen, len(rpcs))

    h_anchor = float(np.mean([r.height_off for r in rpcs]))
    h_min = min(r.height_off - r.height_scale for r in rpcs)
    h_max = max(r.height_off + r.height_scale for r in rpcs)
    logger.info("Height search range: [%.0f, %.0f] m (anchor %.0f m)",
                h_min, h_max, h_anchor)

    patches: List[np.ndarray] = []
    bboxes: List[Tuple[int, int, int, int]] = []
    for i, (img_p, rpc) in enumerate(zip(images, rpcs)):
        patch, bbox, ok = crop_around(rpc, img_p, lat, lon, h_anchor,
                                      args.crop)
        patches.append(patch)
        bboxes.append(bbox)
        logger.info("View %d %s: bbox=%s  center_in_view=%s",
                    i, img_p.parent.name, bbox, ok)

    view_ids = [str(i) for i in range(len(rpcs))]
    block = BlockData(
        block_id=0,
        view_ids=view_ids,
        images={vid: patches[i] for i, vid in enumerate(view_ids)},
        rpcs={vid: rpcs[i] for i, vid in enumerate(view_ids)},
        bboxes={vid: bboxes[i] for i, vid in enumerate(view_ids)},
    )
    ref_id = view_ids[args.ref_idx]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SatMVSNetConfig()
    model = SatMVSNet(cfg).to(device)

    ckpt = (Path(args.checkpoint) if args.checkpoint
            else _latest_checkpoint(Path("./checkpoints")))
    epoch = _load_weights(model, ckpt, device)
    logger.info("Loaded checkpoint %s (epoch %d) on %s",
                ckpt.name, epoch, device)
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
    logger.info("Network output: %d x %d  (z range [%.1f, %.1f] m)",
                pred_h.shape[0], pred_h.shape[1],
                float(pred_h.min()), float(pred_h.max()))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name

    tifffile.imwrite(out_dir / f"{name}_pred.tif",
                     pred_h.astype(np.float32))
    for i, p in enumerate(patches):
        tifffile.imwrite(out_dir / f"{name}_view{i}.tif",
                         (p * 255).astype(np.uint8))

    rpc_model = RPCModel(rpcs[args.ref_idx])
    valid = np.ones_like(pred_h, dtype=bool)
    points = height_map_to_point_cloud(pred_h, valid, rpc_model,
                                       bboxes[args.ref_idx])
    dsm = point_cloud_to_dsm(points, resolution_m=args.dsm_resolution)
    save_dsm_tiff(dsm, out_dir / f"{name}_pred_dsm")

    vertices, faces = dsm_to_mesh(dsm.data.astype(np.float32),
                                  cell_m=args.dsm_resolution,
                                  z_scale=args.mesh_z_scale)
    write_obj(out_dir / f"{name}_pred_dsm.obj", vertices, faces)
    write_ply(out_dir / f"{name}_pred_dsm.ply", vertices, faces)
    logger.info("Mesh: %d vertices, %d faces", len(vertices), len(faces))

    print()
    print("=" * 62)
    print(f"  Wrote outputs to {out_dir}/")
    print(f"    {name}_pred.tif         raw network heights "
          f"({pred_h.shape[0]}x{pred_h.shape[1]})")
    print(f"    {name}_view{{0,1,2}}.tif    the input crops")
    print(f"    {name}_pred_dsm.tif    DSM at {args.dsm_resolution} m "
          f"({dsm.n_rows}x{dsm.n_cols})")
    print(f"    {name}_pred_dsm.tfw    world file (georeferencing)")
    print(f"    {name}_pred_dsm.obj    3-D mesh, {len(faces)} triangles")
    print(f"    {name}_pred_dsm.ply    same in PLY")
    print("=" * 62)


if __name__ == "__main__":
    main()
