from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# RPC00B 20-term order:
# 1, L, P, H, LP, LH, PH, L^2, P^2, H^2,
# PLH, L^3, LP^2, LH^2, L^2P, P^3, PH^2, L^2H, P^2H, H^3
# P=lat, L=lon, H=height (all normalised)

RPC_COEFF_NAMES = [
    "LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF",
    "LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE",
    "LINE_NUM_COEFF", "LINE_DEN_COEFF", "SAMP_NUM_COEFF", "SAMP_DEN_COEFF",
]


@dataclass
class RPCCoeffs:
    line_off: float = 0.0
    samp_off: float = 0.0
    lat_off: float = 0.0
    lon_off: float = 0.0
    height_off: float = 0.0
    line_scale: float = 1.0
    samp_scale: float = 1.0
    lat_scale: float = 1.0
    lon_scale: float = 1.0
    height_scale: float = 1.0
    line_num_coeff: np.ndarray = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    line_den_coeff: np.ndarray = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    samp_num_coeff: np.ndarray = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )
    samp_den_coeff: np.ndarray = field(
        default_factory=lambda: np.zeros(20, dtype=np.float64)
    )


@dataclass
class ImageMeta:
    image_id: str = ""
    filepath: str = ""
    rpc: Optional[RPCCoeffs] = None
    acquisition_time: Optional[datetime] = None
    height: int = 0
    width: int = 0
    gsd: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def read_rpc_from_geotiff(path: str) -> RPCCoeffs:
    try:
        from osgeo import gdal
    except ImportError:
        raise ImportError(
            "GDAL (osgeo) is required to read RPC from GeoTIFF. "
            "Install with: pip install GDAL"
        )
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(f"GDAL could not open: {path}")
    md = ds.GetMetadata("RPC")
    if not md:
        raise ValueError(f"No RPC metadata found in {path}")
    rpc = RPCCoeffs(
        line_off=float(md["LINE_OFF"]),
        samp_off=float(md["SAMP_OFF"]),
        lat_off=float(md["LAT_OFF"]),
        lon_off=float(md["LONG_OFF"]),
        height_off=float(md["HEIGHT_OFF"]),
        line_scale=float(md["LINE_SCALE"]),
        samp_scale=float(md["SAMP_SCALE"]),
        lat_scale=float(md["LAT_SCALE"]),
        lon_scale=float(md["LONG_SCALE"]),
        height_scale=float(md["HEIGHT_SCALE"]),
        line_num_coeff=np.array(
            [float(x) for x in md["LINE_NUM_COEFF"].split()], dtype=np.float64
        ),
        line_den_coeff=np.array(
            [float(x) for x in md["LINE_DEN_COEFF"].split()], dtype=np.float64
        ),
        samp_num_coeff=np.array(
            [float(x) for x in md["SAMP_NUM_COEFF"].split()], dtype=np.float64
        ),
        samp_den_coeff=np.array(
            [float(x) for x in md["SAMP_DEN_COEFF"].split()], dtype=np.float64
        ),
    )
    ds = None
    return rpc


def read_rpc_from_rpb(path: str) -> RPCCoeffs:
    # DigitalGlobe / WorldView / IKONOS style:
    #   lineOffset = <value>;
    #   lineNumCoef = ( <20 csv> );
    text = Path(path).read_text()

    def _extract_scalar(name: str) -> float:
        m = re.search(rf"{name}\s*=\s*([-+\d.eE]+)", text, re.IGNORECASE)
        if m is None:
            raise ValueError(f"Could not find '{name}' in {path}")
        return float(m.group(1))

    def _extract_array(name: str) -> np.ndarray:
        m = re.search(
            rf"{name}\s*=\s*\(([\s\S]*?)\)\s*;", text, re.IGNORECASE
        )
        if m is None:
            raise ValueError(f"Could not find '{name}' array in {path}")
        values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
        arr = np.array([float(v) for v in values], dtype=np.float64)
        if arr.size != 20:
            raise ValueError(
                f"Expected 20 coefficients for '{name}', got {arr.size}"
            )
        return arr

    rpc = RPCCoeffs(
        line_off=_extract_scalar("lineOffset"),
        samp_off=_extract_scalar("sampOffset"),
        lat_off=_extract_scalar("latOffset"),
        lon_off=_extract_scalar("longOffset"),
        height_off=_extract_scalar("heightOffset"),
        line_scale=_extract_scalar("lineScale"),
        samp_scale=_extract_scalar("sampScale"),
        lat_scale=_extract_scalar("latScale"),
        lon_scale=_extract_scalar("longScale"),
        height_scale=_extract_scalar("heightScale"),
        line_num_coeff=_extract_array("lineNumCoef"),
        line_den_coeff=_extract_array("lineDenCoef"),
        samp_num_coeff=_extract_array("sampNumCoef"),
        samp_den_coeff=_extract_array("sampDenCoef"),
    )
    return rpc


def read_rpc_from_json(path: str) -> RPCCoeffs:
    with open(path, "r") as f:
        d = json.load(f)
    return RPCCoeffs(
        line_off=float(d["line_off"]),
        samp_off=float(d["samp_off"]),
        lat_off=float(d["lat_off"]),
        lon_off=float(d["lon_off"]),
        height_off=float(d["height_off"]),
        line_scale=float(d["line_scale"]),
        samp_scale=float(d["samp_scale"]),
        lat_scale=float(d["lat_scale"]),
        lon_scale=float(d["lon_scale"]),
        height_scale=float(d["height_scale"]),
        line_num_coeff=np.array(d["line_num_coeff"], dtype=np.float64),
        line_den_coeff=np.array(d["line_den_coeff"], dtype=np.float64),
        samp_num_coeff=np.array(d["samp_num_coeff"], dtype=np.float64),
        samp_den_coeff=np.array(d["samp_den_coeff"], dtype=np.float64),
    )


def read_rpc(path: str, fmt: str = "auto") -> RPCCoeffs:
    p = Path(path)
    if fmt == "auto":
        ext = p.suffix.lower()
        if ext in (".tif", ".tiff"):
            fmt = "geotiff"
        elif ext == ".rpb":
            fmt = "rpb"
        elif ext == ".json":
            fmt = "json"
        else:
            raise ValueError(f"Cannot infer RPC format from extension '{ext}'")
    if fmt == "geotiff":
        return read_rpc_from_geotiff(str(p))
    elif fmt == "rpb":
        return read_rpc_from_rpb(str(p))
    elif fmt == "json":
        return read_rpc_from_json(str(p))
    else:
        raise ValueError(f"Unknown RPC format: {fmt}")


def save_rpc_to_json(rpc: RPCCoeffs, path: str) -> None:
    d = {
        "line_off": rpc.line_off,
        "samp_off": rpc.samp_off,
        "lat_off": rpc.lat_off,
        "lon_off": rpc.lon_off,
        "height_off": rpc.height_off,
        "line_scale": rpc.line_scale,
        "samp_scale": rpc.samp_scale,
        "lat_scale": rpc.lat_scale,
        "lon_scale": rpc.lon_scale,
        "height_scale": rpc.height_scale,
        "line_num_coeff": rpc.line_num_coeff.tolist(),
        "line_den_coeff": rpc.line_den_coeff.tolist(),
        "samp_num_coeff": rpc.samp_num_coeff.tolist(),
        "samp_den_coeff": rpc.samp_den_coeff.tolist(),
    }
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def read_image(path: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        from osgeo import gdal
        ds = gdal.Open(str(p), gdal.GA_ReadOnly)
        if ds is not None:
            bands = ds.RasterCount
            if bands == 1:
                arr = ds.GetRasterBand(1).ReadAsArray().astype(np.float32)
            else:
                arr = np.stack(
                    [
                        ds.GetRasterBand(b + 1).ReadAsArray().astype(np.float32)
                        for b in range(bands)
                    ],
                    axis=-1,
                )
            ds = None
            return arr
    except ImportError:
        pass
    try:
        import tifffile
        arr = tifffile.imread(str(p)).astype(np.float32)
        return arr
    except ImportError:
        pass
    from PIL import Image
    img = Image.open(str(p))
    return np.array(img, dtype=np.float32)


def save_image(arr: np.ndarray, path: str, dtype: str = "uint8") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = arr.astype(dtype)
    try:
        import tifffile
        tifffile.imwrite(str(p), out)
        return
    except ImportError:
        pass
    from PIL import Image
    if out.ndim == 2:
        Image.fromarray(out).save(str(p))
    else:
        Image.fromarray(out).save(str(p))


def get_image_dimensions(path: str) -> Tuple[int, int]:
    # header only. don't read pixels
    try:
        from osgeo import gdal
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
        if ds is not None:
            h, w = ds.RasterYSize, ds.RasterXSize
            ds = None
            return h, w
    except ImportError:
        pass
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            return page.shape[0], page.shape[1]
    except ImportError:
        pass
    from PIL import Image
    with Image.open(path) as img:
        w, h = img.size
    return h, w


def discover_images(
    image_dir: str,
    rpc_dir: Optional[str] = None,
    rpc_format: str = "auto",
    extensions: Tuple[str, ...] = (".tif", ".tiff", ".png", ".jpg"),
) -> List[ImageMeta]:
    img_dir = Path(image_dir)
    rpc_d = Path(rpc_dir) if rpc_dir else img_dir
    entries: List[ImageMeta] = []
    for fp in sorted(img_dir.iterdir()):
        if fp.suffix.lower() not in extensions:
            continue
        meta = ImageMeta(
            image_id=fp.stem,
            filepath=str(fp),
        )
        try:
            if rpc_format == "geotiff" or (
                rpc_format == "auto" and fp.suffix.lower() in (".tif", ".tiff")
            ):
                meta.rpc = read_rpc(str(fp), fmt="geotiff")
            else:
                for ext in (".rpb", ".json", ".rpc"):
                    sidecar = rpc_d / (fp.stem + ext)
                    if sidecar.exists():
                        meta.rpc = read_rpc(str(sidecar), fmt="auto")
                        break
        except Exception as exc:
            logger.warning("Could not load RPC for %s: %s", fp.name, exc)
        try:
            meta.height, meta.width = get_image_dimensions(str(fp))
        except Exception:
            pass
        entries.append(meta)
    logger.info("Discovered %d images in %s", len(entries), image_dir)
    return entries


def parse_acquisition_time(
    filename: str, pattern: str = r"(\d{8}T\d{6})"
) -> Optional[datetime]:
    # default catches 20191025T142301 style
    m = re.search(pattern, filename)
    if m is None:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
    except ValueError:
        return None
