from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from io_utils import RPCCoeffs
from rpc_utils import RPCModel
from self_refinement import BlockData

logger = logging.getLogger(__name__)


_RPC_SCALAR_KEYS = [
    "LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF",
    "LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE",
]
_RPC_COEFF_GROUPS = ["LINE_NUM_COEFF", "LINE_DEN_COEFF",
                     "SAMP_NUM_COEFF", "SAMP_DEN_COEFF"]


def read_whu_tlc_rpc(path: str | Path) -> RPCCoeffs:
    # WHU-TLC uses "KEY: value units" lines
    text = Path(path).read_text()

    def _scalar(key: str) -> float:
        m = re.search(rf"^{key}\s*:\s*([-+\d.eE]+)", text, re.MULTILINE)
        if m is None:
            raise ValueError(f"Missing '{key}' in {path}")
        return float(m.group(1))

    def _coeff_group(key: str) -> np.ndarray:
        out = np.zeros(20, dtype=np.float64)
        for i in range(20):
            m = re.search(rf"^{key}_{i+1}\s*:\s*([-+\d.eE]+)",
                          text, re.MULTILINE)
            if m is None:
                raise ValueError(f"Missing '{key}_{i+1}' in {path}")
            out[i] = float(m.group(1))
        return out

    return RPCCoeffs(
        line_off=_scalar("LINE_OFF"),
        samp_off=_scalar("SAMP_OFF"),
        lat_off=_scalar("LAT_OFF"),
        lon_off=_scalar("LONG_OFF"),
        height_off=_scalar("HEIGHT_OFF"),
        line_scale=_scalar("LINE_SCALE"),
        samp_scale=_scalar("SAMP_SCALE"),
        lat_scale=_scalar("LAT_SCALE"),
        lon_scale=_scalar("LONG_SCALE"),
        height_scale=_scalar("HEIGHT_SCALE"),
        line_num_coeff=_coeff_group("LINE_NUM_COEFF"),
        line_den_coeff=_coeff_group("LINE_DEN_COEFF"),
        samp_num_coeff=_coeff_group("SAMP_NUM_COEFF"),
        samp_den_coeff=_coeff_group("SAMP_DEN_COEFF"),
    )


@dataclass
class WorldFile:
    px: float
    rot_y: float
    rot_x: float
    py: float       # negative for north-up
    top_x: float    # CENTER of top-left pixel, not corner
    top_y: float


def read_tfw(path: str | Path) -> WorldFile:
    nums = [float(line.strip())
            for line in Path(path).read_text().strip().splitlines()
            if line.strip()]
    if len(nums) != 6:
        raise ValueError(f"{path}: expected 6 lines, got {len(nums)}")
    return WorldFile(*nums)


def _utm_zone(lon_deg: float) -> int:
    return int((lon_deg + 180.0) / 6.0) + 1


def utm_to_lonlat(utm_x: np.ndarray, utm_y: np.ndarray,
                  zone: int, south: bool) -> Tuple[np.ndarray, np.ndarray]:
    import pyproj
    crs_utm = pyproj.CRS.from_dict({
        "proj": "utm", "zone": zone, "south": south, "ellps": "WGS84",
    })
    transformer = pyproj.Transformer.from_crs(
        crs_utm, "EPSG:4326", always_xy=True,
    )
    lon, lat = transformer.transform(utm_x, utm_y)
    return lon, lat


def align_dsm_to_image(
    dsm: np.ndarray,
    tfw: WorldFile,
    rpc: RPCCoeffs,
    image_shape: Tuple[int, int],
    nodata_thresh: float = -900.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project DSM cells onto reference image pixel grid via forward RPC."""
    H_img, W_img = image_shape
    valid = dsm > nodata_thresh
    rows, cols = np.where(valid)
    if rows.size == 0:
        return (np.zeros(image_shape, dtype=np.float32),
                np.zeros(image_shape, dtype=bool))
    # tfw refers to the CENTER of the top-left pixel
    utm_x = tfw.top_x + cols.astype(np.float64) * tfw.px
    utm_y = tfw.top_y + rows.astype(np.float64) * tfw.py
    zone = _utm_zone(rpc.lon_off)
    south = rpc.lat_off < 0.0
    lon, lat = utm_to_lonlat(utm_x, utm_y, zone, south)
    h_vals = dsm[rows, cols].astype(np.float64)
    model = RPCModel(rpc)
    line, samp = model.forward(lat, lon, h_vals, apply_affine=False)
    li = np.rint(line).astype(np.int64)
    si = np.rint(samp).astype(np.int64)
    ok = (li >= 0) & (li < H_img) & (si >= 0) & (si < W_img)
    li = li[ok]
    si = si[ok]
    h_ok = h_vals[ok]
    # multiple DSM cells can land on one pixel. average them
    h_sum = np.zeros((H_img, W_img), dtype=np.float64)
    h_cnt = np.zeros((H_img, W_img), dtype=np.int32)
    np.add.at(h_sum, (li, si), h_ok)
    np.add.at(h_cnt, (li, si), 1)
    aligned = np.where(h_cnt > 0,
                       h_sum / np.maximum(h_cnt, 1),
                       0.0).astype(np.float32)
    mask = h_cnt > 0
    return aligned, mask


@dataclass
class SceneFiles:
    scene_dir: Path
    image_paths: List[Path]
    rpc_paths: List[Path]
    dsm_path: Path
    tfw_path: Path
    cache_dir: Path


def discover_scenes(root: str | Path, split: str) -> List[SceneFiles]:
    root = Path(root)
    base = root / split
    scenes: List[SceneFiles] = []
    for scene_dir in sorted(base.iterdir()):
        if not scene_dir.is_dir():
            continue
        img_dir = scene_dir / "Image"
        dsm_dir = scene_dir / "DSM"
        if not img_dir.is_dir() or not dsm_dir.is_dir():
            continue
        image_paths = sorted(img_dir.glob("*.tif"))
        rpc_paths = [p.with_suffix(".rpc") for p in image_paths]
        dsm_path = dsm_dir / "ground_truth.tif"
        tfw_path = dsm_dir / "ground_truth.tfw"
        if (len(image_paths) != 3
                or not all(p.exists() for p in rpc_paths)
                or not dsm_path.exists()
                or not tfw_path.exists()):
            logger.warning("Skipping incomplete scene: %s", scene_dir)
            continue
        cache_dir = scene_dir / "_aligned"
        scenes.append(SceneFiles(
            scene_dir=scene_dir,
            image_paths=image_paths,
            rpc_paths=rpc_paths,
            dsm_path=dsm_path,
            tfw_path=tfw_path,
            cache_dir=cache_dir,
        ))
    return scenes


def precompute_aligned_dsm(scene: SceneFiles, ref_idx: int = 0,
                           overwrite: bool = False) -> Tuple[Path, Path]:
    scene.cache_dir.mkdir(exist_ok=True)
    height_out = scene.cache_dir / f"aligned_height_ref{ref_idx}.tif"
    mask_out = scene.cache_dir / f"valid_mask_ref{ref_idx}.tif"
    if not overwrite and height_out.exists() and mask_out.exists():
        return height_out, mask_out
    rpc = read_whu_tlc_rpc(scene.rpc_paths[ref_idx])
    dsm = tifffile.imread(scene.dsm_path).astype(np.float32)
    tfw = read_tfw(scene.tfw_path)
    # header only. avoid loading the whole image
    with tifffile.TiffFile(scene.image_paths[ref_idx]) as tf:
        page = tf.pages[0]
        H_img, W_img = page.shape[0], page.shape[1]
    aligned, mask = align_dsm_to_image(dsm, tfw, rpc, (H_img, W_img))
    tifffile.imwrite(height_out, aligned)
    tifffile.imwrite(mask_out, mask.astype(np.uint8) * 255)
    return height_out, mask_out


@dataclass
class TrainSample:
    block: BlockData
    ref_id: str
    gt_height: np.ndarray
    valid_mask: np.ndarray
    height_min: float
    height_max: float


class WHUTLCDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_size: int = 256,
        rotate_reference: bool = True,
        ensure_cache: bool = True,
        radiometric_stretch: bool = True,
    ) -> None:
        super().__init__()
        self.scenes = discover_scenes(root, split)
        if len(self.scenes) == 0:
            raise RuntimeError(f"No scenes found under {root}/{split}")
        self.crop_size = crop_size
        self.rotate_reference = rotate_reference
        self.radiometric_stretch = radiometric_stretch
        if ensure_cache:
            for s in self.scenes:
                # training rotates the ref view. test fixes ref=0
                ref_indices = (0, 1, 2) if rotate_reference else (0,)
                for r in ref_indices:
                    precompute_aligned_dsm(s, ref_idx=r)

    def __len__(self) -> int:
        return len(self.scenes)

    def _load_image_crop(self, path: Path,
                         x0: int, y0: int, x1: int, y1: int,
                         stretch_lohi: Optional[Tuple[float, float]] = None,
                         ) -> np.ndarray:
        # memory map. only materialise the crop window
        m = tifffile.memmap(path)
        crop = np.array(m[y0:y1, x0:x1])
        if self.radiometric_stretch:
            if stretch_lohi is None:
                lo, hi = np.percentile(crop, [2.0, 98.0])
            else:
                lo, hi = stretch_lohi
            return np.clip((crop.astype(np.float32) - lo) /
                           max(hi - lo, 1.0), 0.0, 1.0)
        return crop.astype(np.float32) / 65535.0

    def __getitem__(self, idx: int) -> TrainSample:
        scene = self.scenes[idx]
        ref_idx = int(np.random.randint(0, 3)) if self.rotate_reference else 0
        height_path = scene.cache_dir / f"aligned_height_ref{ref_idx}.tif"
        mask_path = scene.cache_dir / f"valid_mask_ref{ref_idx}.tif"
        if not height_path.exists():
            precompute_aligned_dsm(scene, ref_idx=ref_idx)
        # mmap so the crop sampler doesn't load the whole thing. don't close until done with crops
        mask_mm = tifffile.memmap(mask_path)
        gt_mm = tifffile.memmap(height_path)
        cs = self.crop_size
        x0, y0 = self._sample_crop(mask_mm, cs)
        x1, y1 = x0 + cs, y0 + cs
        rpcs = {str(i): read_whu_tlc_rpc(scene.rpc_paths[i])
                for i in range(3)}
        view_ids = [str(i) for i in range(3)]
        # WHU-TLC triplets are roughly co-registered so all 3 share the crop
        bbox = (x0, y0, x1, y1)
        cropped = {
            str(i): self._load_image_crop(scene.image_paths[i],
                                          x0, y0, x1, y1)
            for i in range(3)
        }
        bboxes = {str(i): bbox for i in range(3)}
        block = BlockData(
            block_id=idx,
            view_ids=view_ids,
            images=cropped,
            rpcs=rpcs,
            bboxes=bboxes,
        )
        gt_crop = np.array(gt_mm[y0:y1, x0:x1], dtype=np.float32)
        mask_crop = np.array(mask_mm[y0:y1, x0:x1]) > 0
        if mask_crop.any():
            valid_heights = gt_crop[mask_crop]
            h_lo = float(valid_heights.min())
            h_hi = float(valid_heights.max())
            margin = max(50.0, 0.2 * (h_hi - h_lo))
            h_min = h_lo - margin
            h_max = h_hi + margin
        else:
            h_min, h_max = -200.0, 1800.0
        return TrainSample(
            block=block,
            ref_id=str(ref_idx),
            gt_height=gt_crop,
            valid_mask=mask_crop,
            height_min=h_min,
            height_max=h_max,
        )

    def _sample_crop(self, mask_mm: np.ndarray, cs: int,
                     min_valid_frac: float = 0.05,
                     max_attempts: int = 20) -> Tuple[int, int]:
        H, W = mask_mm.shape
        thresh = min_valid_frac * cs * cs
        for _ in range(max_attempts):
            x0 = int(np.random.randint(0, W - cs + 1))
            y0 = int(np.random.randint(0, H - cs + 1))
            # mask on disk is 0/255 uint8
            if (mask_mm[y0:y0+cs, x0:x0+cs] > 0).sum() >= thresh:
                return x0, y0
        return (W - cs) // 2, (H - cs) // 2


def _main_precompute() -> None:
    import argparse, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./Open")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--ref-indices", default="0,1,2",
                    help="Comma-separated ref-view indices to align for.")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ref_indices = [int(x) for x in args.ref_indices.split(",")]
    scenes = discover_scenes(args.root, args.split)
    logger.info("Aligning DSMs for %d scenes (refs=%s)",
                len(scenes), ref_indices)
    t0 = time.time()
    for i, s in enumerate(scenes):
        scene_t0 = time.time()
        for r in ref_indices:
            precompute_aligned_dsm(s, ref_idx=r, overwrite=args.overwrite)
        logger.info("[%d/%d] %s  (%.1fs)",
                    i + 1, len(scenes), s.scene_dir.name,
                    time.time() - scene_t0)
    logger.info("Done in %.1f minutes.", (time.time() - t0) / 60)


if __name__ == "__main__":
    _main_precompute()
