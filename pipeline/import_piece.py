#!/usr/bin/env python3
"""Add a piece that is not in the room: turn any mesh file into a library piece the editor can place.

A mesh from an image-to-3D model, a retailer or a scanner has no agreed units, no agreed pivot and
no agreed heading. This script gives it all three, so it behaves like a piece RoomFit rebuilt itself:

  scale    from one real dimension you type (the height on a product page, say), or the file's own
           units when it is already in metres
  upright  the file's up axis is turned to +Y
  heading  the piece is turned about the vertical so its footprint's smallest enclosing rectangle is
           axis-aligned, long side along X: width and depth then mean something, and the editor's
           box around it is tight
  pivot    the centre of its base, so it stands on the floor at height 0

It is thinned to the same triangle budget as every other piece and written to library/<id>.bin
(same layout as one mesh in a scene's meshes.bin) with library/<id>.json beside it. The editor lists
library pieces under Add piece > Imported files, in every room.

    python pipeline/import_piece.py sofa.glb --height 0.84 --label "Store sofa" --kind sofa
    python pipeline/import_piece.py shelf.obj --up z --width 1.20
    python pipeline/import_piece.py desk.glb --metres            # the file is already in metres
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
LIBRARY = ROOT / "library"
MESH_SUFFIXES = {".glb", ".gltf", ".obj", ".ply", ".stl"}
UP_TO_Y = {  # rotation that takes the file's up axis to +Y
    "y": np.eye(3),
    "-y": np.diag([1.0, -1.0, -1.0]),
    "z": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
    "-z": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "x": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    "-x": np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
}
DIMENSIONS = ("height", "width", "depth")   # width: the longer side on the floor; depth: the shorter


def footprint_heading(xz: np.ndarray) -> float:
    """Angle (radians, about +Y) that turns the footprint so its smallest enclosing rectangle is axis-aligned."""
    from scipy.spatial import ConvexHull

    if len(xz) < 3:
        return 0.0
    try:
        hull = xz[ConvexHull(xz).vertices]
    except Exception:  # flat or degenerate footprint
        return 0.0
    edges = np.roll(hull, -1, axis=0) - hull
    best_angle, best_area = 0.0, np.inf
    for angle in np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2), 6)):
        c, s = np.cos(-angle), np.sin(-angle)
        turned = hull @ np.array([[c, -s], [s, c]]).T
        area = np.ptp(turned[:, 0]) * np.ptp(turned[:, 1])
        if area < best_area - 1e-12:
            best_angle, best_area = float(angle), float(area)
    return best_angle


def prepare(vertices: np.ndarray, *, up: str = "y", dimension: str | None = None, value_m: float | None = None, scale: float | None = None, align_heading: bool = True, rebase: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
    """Upright, heading, scale and pivot for one mesh's vertices. Returns the new vertices and what was done.

    align_heading and rebase exist so the evaluation can switch each step off; the editor always uses both.
    """
    points = np.asarray(vertices, dtype=np.float64) @ UP_TO_Y[up].T
    heading = 0.0
    if align_heading:
        heading = footprint_heading(points[:, [0, 2]])
        c, s = np.cos(heading), np.sin(heading)
        # Turn by -heading in the XZ plane (x' = c x + s z, z' = -s x + c z).
        points = points @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T
        if np.ptp(points[:, 2]) > np.ptp(points[:, 0]):   # long side along X
            points = points @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]).T
            heading += np.pi / 2
    extent = np.ptp(points, axis=0)
    if scale is None:
        if dimension is None:
            scale = 1.0
        else:
            horizontal = sorted((extent[0], extent[2]), reverse=True)
            have = {"height": extent[1], "width": horizontal[0], "depth": horizontal[1]}[dimension]
            if have <= 0:
                raise ValueError(f"the mesh has no {dimension}")
            scale = float(value_m) / float(have)
    points = points * scale
    low, high = points.min(axis=0), points.max(axis=0)
    pivot = np.array([(low[0] + high[0]) / 2.0, low[1], (low[2] + high[2]) / 2.0]) if rebase else np.zeros(3)
    points = points - pivot
    return points, {
        "scale": float(scale),
        "heading_deg": round(float(np.degrees(heading)), 2),
        "size": [round(float(v), 4) for v in (high - low)],          # width (x), height (y), depth (z), metres
        "base_height": round(float(points[:, 1].min()), 4),           # 0 when rebased
        "pivot_offset": [round(float(v), 4) for v in pivot],
    }


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "piece"


def import_mesh(path: Path, *, label: str | None = None, kind: str | None = None, up: str = "y", dimension: str | None = None, value_m: float | None = None, max_triangles: int = 30_000, library: Path = LIBRARY, source_name: str | None = None) -> dict[str, Any]:
    """Read a mesh file, prepare it, and write it to the library. Returns its record."""
    sys.path.insert(0, str(SCRIPT_DIR))
    from export_editor_scene import load_object_mesh, simplify

    if up not in UP_TO_Y:
        raise ValueError(f"up must be one of {sorted(UP_TO_Y)}")
    if dimension is not None and dimension not in DIMENSIONS:
        raise ValueError(f"dimension must be one of {DIMENSIONS}")
    if dimension is not None and not (value_m and 0.01 <= value_m <= 20.0):
        raise ValueError("the real dimension must be between 0.01 and 20 metres")
    vertices, faces, colors = load_object_mesh(path)
    if len(vertices) < 3 or len(faces) < 1:
        raise ValueError("the file holds no triangles")
    if not np.isfinite(vertices).all():
        raise ValueError("the mesh has non-finite coordinates")
    source_triangles = len(faces)
    vertices, faces, colors = simplify(vertices, faces, colors, max_triangles)
    local, done = prepare(vertices, up=up, dimension=dimension, value_m=value_m)
    width, height, depth = done["size"]
    if max(width, height, depth) > 20.0 or max(width, height, depth) < 0.01:
        raise ValueError(f"after scaling the piece is {width:.2f} x {depth:.2f} x {height:.2f} m; give a real dimension")

    source_name = source_name or path.name
    label = (label or Path(source_name).stem.replace("_", " ").strip().capitalize() or "Piece")[:60]
    kind = slugify(kind or "added")[:40]
    digest = hashlib.sha1(path.read_bytes() + f"{up}|{dimension}|{value_m}".encode()).hexdigest()[:8]
    piece_id = f"{slugify(label)[:32]}_{digest}"
    library.mkdir(parents=True, exist_ok=True)
    color_bytes = np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
    color_bytes += b"\0" * (-len(color_bytes) % 4)
    (library / f"{piece_id}.bin").write_bytes(np.ascontiguousarray(local, dtype="<f4").tobytes() + color_bytes + np.ascontiguousarray(faces, dtype="<u4").tobytes())
    record = {
        "id": piece_id,
        "label": label,
        "kind": kind,
        "size": done["size"],
        "vertices": int(len(local)),
        "triangles": int(len(faces)),
        "source_triangles": int(source_triangles),
        "source_file": source_name,
        "up": up,
        "scale": done["scale"],
        "scaled_by": {"dimension": dimension, "value_m": value_m} if dimension else None,
        "heading_deg": done["heading_deg"],
        "added_at": datetime.now().isoformat(timespec="seconds"),
    }
    (library / f"{piece_id}.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", help="Mesh file: .glb, .gltf, .obj, .ply or .stl")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--height", type=float, help="Real height, metres")
    size.add_argument("--width", type=float, help="Real length of the longer side on the floor, metres")
    size.add_argument("--depth", type=float, help="Real length of the shorter side on the floor, metres")
    size.add_argument("--metres", action="store_true", help="The file is already in metres")
    parser.add_argument("--up", default="y", choices=sorted(UP_TO_Y), help="The file's up axis (glTF is y; many OBJ and PLY files are z)")
    parser.add_argument("--label", default=None, help="Name shown in the editor (default: the file name)")
    parser.add_argument("--kind", default=None, help="Kind it is listed under, e.g. sofa")
    parser.add_argument("--max-triangles", type=int, default=30_000)
    parser.add_argument("--library", default=str(LIBRARY))
    cli = parser.parse_args()
    dimension = next((name for name in DIMENSIONS if getattr(cli, name) is not None), None)
    record = import_mesh(Path(cli.mesh).expanduser(), label=cli.label, kind=cli.kind, up=cli.up, dimension=dimension, value_m=getattr(cli, dimension) if dimension else None, max_triangles=cli.max_triangles, library=Path(cli.library).expanduser())
    width, height, depth = record["size"]
    print(f"[Import] {record['label']}: {width:.3f} x {depth:.3f} x {height:.3f} m (W x D x H), scale {record['scale']:.4g}, turned {record['heading_deg']:.1f} deg, {record['triangles']:,} of {record['source_triangles']:,} triangles")
    print(f"[Import] wrote {Path(cli.library) / (record['id'] + '.bin')}; in the editor: Add piece > Imported files")


if __name__ == "__main__":
    main()
