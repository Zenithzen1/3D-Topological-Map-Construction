from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tifffile


def dsm_to_mesh(dsm: np.ndarray, cell_m: float, z_scale: float = 1.0):
    # metric frame. X=col*cell, Y=-row*cell (north-up), Z=elevation
    H, W = dsm.shape
    valid = np.isfinite(dsm)
    # (row, col) -> vertex idx. -1 means hole
    idx = np.full((H, W), -1, dtype=np.int64)
    rows, cols = np.where(valid)
    idx[rows, cols] = np.arange(rows.size)
    z = dsm[rows, cols].astype(np.float32) * np.float32(z_scale)
    x = cols.astype(np.float32) * np.float32(cell_m)
    y = -rows.astype(np.float32) * np.float32(cell_m)
    vertices = np.column_stack([x, y, z])
    # 2x2 quads with all four corners valid -> 2 triangles
    a = idx[:-1, :-1]
    b = idx[:-1, 1:]
    c = idx[1:, :-1]
    d = idx[1:, 1:]
    quad_valid = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    a = a[quad_valid]; b = b[quad_valid]
    c = c[quad_valid]; d = d[quad_valid]
    # winding chosen so outward normal is +Z
    tri1 = np.column_stack([a, c, b])
    tri2 = np.column_stack([b, c, d])
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int64)
    return vertices, faces


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    # OBJ is 1-indexed
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(f"# {len(vertices)} verts, {len(faces)} faces\n")
        np.savetxt(f, vertices, fmt="v %.4f %.4f %.4f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


def write_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices.astype("<f4").tobytes())
        # each face: uchar count=3, then 3 int32 indices
        face_records = np.empty(
            len(faces),
            dtype=[("n", "u1"), ("v", "<i4", 3)],
        )
        face_records["n"] = 3
        face_records["v"] = faces.astype("<i4")
        f.write(face_records.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tif", help="Path to DSM .tif")
    ap.add_argument("--cell-m", type=float, default=5.0,
                    help="DSM cell size in metres (default 5).")
    ap.add_argument("--z-scale", type=float, default=1.0,
                    help="Vertical exaggeration; >1 amplifies relief.")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory; defaults to the .tif's directory.")
    args = ap.parse_args()
    in_path = Path(args.tif)
    dsm = tifffile.imread(in_path).astype(np.float32)
    if dsm.ndim != 2:
        raise SystemExit(f"Expected 2-D DSM, got shape {dsm.shape}")
    out_dir = Path(args.out_dir) if args.out_dir else in_path.parent
    stem = in_path.stem
    vertices, faces = dsm_to_mesh(dsm, args.cell_m, args.z_scale)
    print(f"{stem}: {len(vertices)} vertices, {len(faces)} faces "
          f"(z range: {vertices[:,2].min():.1f}..{vertices[:,2].max():.1f} m)")
    write_obj(out_dir / f"{stem}.obj", vertices, faces)
    write_ply(out_dir / f"{stem}.ply", vertices, faces)
    print(f"Wrote {out_dir/(stem+'.obj')}")
    print(f"Wrote {out_dir/(stem+'.ply')}")


if __name__ == "__main__":
    main()
