#!/usr/bin/env python3
"""Interactive Open3D viewer for a dataset's reconstruction.

Assembles the DA3 background cloud, every object's point clouds and its
metric-aligned TRELLIS mesh, plus diagnostics (support planes, bounding boxes,
placement anchors, DA3 camera frustums) into named, toggleable layers and opens
them in Open3D's O3DVisualizer. The same assembly can be rendered headlessly to
a PNG with --snapshot.

    python view_scene.py --dataset office_chairs_v3b
    python view_scene.py --dataset office_chairs_v3b --frame da3-world --show cameras,raw
    python view_scene.py --dataset office_chairs_v3b --snapshot out.png
    python view_scene.py --dataset office_chairs_v3b --list
    python view_scene.py --dataset outside_chairs_half --tour out.mp4 --tour-groups around:table

Meshes are placed with the same functions export_hybrid_scene_glb.py uses, so
passing that script's placement flags here reproduces its GLB exactly. Paths
recorded in the JSON files on another machine are remapped onto this checkout's
data folder, so synced outputs view fine locally.

Frames (--frame):
    leveled     support plane rotated to +Y and moved to height 0 (default; the
                frame of hybrid_scene/scene_leveled_on_floor.glb)
    scene-glb   DA3's viewer-oriented scene.glb frame (+Y up)
    da3-world   raw DA3 world coordinates (physical up is -Y)

Layer groups (--show / --hide, comma separated):
    background  DA3 scene cloud with the selected objects' points removed
    removed     the scene points that were removed for the objects
    mesh        metric-aligned TRELLIS mesh per object
    wire        wireframe of that mesh (Actions > toggle wireframe swaps mesh and wire)
    cloud       clean per-object point cloud
    raw         raw per-object point cloud
    scale       the cloud the scale search used (point_cloud_scale.npz)
    planes      support planes from the alignment manifest
    boxes       axis-aligned bounds of each mesh (white) and clean cloud (colour)
    anchors     placement translation (sphere) and support anchor (small sphere)
    cameras     DA3 camera frustums
Default visible: background, mesh, cloud, planes.
"""
from __future__ import annotations

import argparse
import os
import math
import sys
import time as time_module
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from export_hybrid_scene_glb import (
    DA3_CACHE_NAME,
    axis_to_vector,
    estimate_da3_world_to_scene_glb_transform,
    extrinsic_to_4x4,
    level_scene_transform,
    load_da3_scene_glb_points,
    load_json,
    load_npz_points,
    write_json,
    load_support_planes_for_placements,
    mesh_export_transform,
    placement_objects,
    parse_object_filter,
    remove_object_points,
    resolve_removal_cloud_path,
    transform_points,
)
from measure_object_dimensions import resolve_local_path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points

ALL_GROUPS = ("background", "removed", "mesh", "wire", "cloud", "raw", "scale", "planes", "boxes", "anchors", "cameras")
DEFAULT_VISIBLE = {"background", "mesh", "cloud", "planes"}
GROUP_TOUR_HOLD_SECONDS = 6.0  # one full turn at the default 60 degrees per second

# Distinct, print-safe colours; objects cycle through them in placement order.
OBJECT_PALETTE = np.array(
    [
        [0.894, 0.102, 0.110],
        [0.216, 0.494, 0.722],
        [0.302, 0.686, 0.290],
        [0.596, 0.306, 0.639],
        [1.000, 0.498, 0.000],
        [0.651, 0.337, 0.157],
        [0.969, 0.506, 0.749],
        [0.400, 0.761, 0.647],
        [0.906, 0.161, 0.541],
        [0.400, 0.400, 0.400],
    ],
    dtype=np.float64,
)


def import_open3d() -> Any:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError("open3d is required for the viewer; install it with: pip install open3d==0.18.0") from exc
    return o3d


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
@dataclass
class Layer:
    name: str
    group: str
    geometry: Any  # open3d geometry or TriangleMeshModel
    material: Any = None
    visible: bool = True
    kind: str = "geometry"  # "geometry" or "model"
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneAssembly:
    layers: list[Layer]
    labels: list[tuple[np.ndarray, str]]
    up: np.ndarray
    frame: str
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    camera_centers: np.ndarray  # (N, 3) DA3 camera positions in the display frame
    info: dict[str, Any]
    object_center: np.ndarray | None = None  # centre of the objects' meshes in the display frame
    background: dict[str, Any] = field(default_factory=dict)  # inputs for rebuilding the background layers
    objects: list[dict[str, Any]] = field(default_factory=list)  # per-object records for re-anchoring meshes
    frame_transform: np.ndarray = field(default_factory=lambda: np.eye(4))  # DA3 world -> display
    support_planes: dict[str, dict[str, Any]] = field(default_factory=dict)  # DA3-world plane equations
    labels_visible: bool = True

    @property
    def center(self) -> np.ndarray:
        return (self.bounds_min + self.bounds_max) / 2.0

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.bounds_max - self.bounds_min) / 2.0)


def point_material(o3d: Any, point_size: float) -> Any:
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = float(point_size)
    return material


def line_material(o3d: Any, line_width: float) -> Any:
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "unlitLine"
    material.line_width = float(line_width)
    return material


def lit_material(o3d: Any, color: np.ndarray | None = None) -> Any:
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLit"
    if color is not None:
        material.base_color = [float(color[0]), float(color[1]), float(color[2]), 1.0]
    return material


def make_point_cloud(o3d: Any, points: np.ndarray, colors: np.ndarray) -> Any:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    colors = np.asarray(colors, dtype=np.float64)
    if colors.ndim == 1:
        colors = np.tile(colors[None, :], (len(points), 1))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def bounds_line_set(o3d: Any, bounds_min: np.ndarray, bounds_max: np.ndarray, color: np.ndarray) -> Any:
    box = o3d.geometry.AxisAlignedBoundingBox(bounds_min.astype(np.float64), bounds_max.astype(np.float64))
    lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
    lines.paint_uniform_color(color.astype(np.float64))
    return lines


def sphere(o3d: Any, center: np.ndarray, radius: float, color: np.ndarray) -> Any:
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=float(radius), resolution=12)
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color(color.astype(np.float64))
    mesh.translate(center.astype(np.float64))
    return mesh


def plane_grid(
    o3d: Any,
    normal: np.ndarray,
    d: float,
    center_hint: np.ndarray,
    half_size: float,
    color: np.ndarray,
    divisions: int = 12,
) -> Any:
    """Square grid of lines lying on the plane n.x + d = 0, centred under center_hint."""
    normal = normal / np.linalg.norm(normal)
    center = center_hint - (float(normal @ center_hint) + d) * normal
    ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = ref - float(ref @ normal) * normal
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    ticks = np.linspace(-half_size, half_size, divisions + 1)
    points = []
    lines = []
    for t in ticks:
        start = len(points)
        points.append(center + t * u - half_size * v)
        points.append(center + t * u + half_size * v)
        points.append(center - half_size * u + t * v)
        points.append(center + half_size * u + t * v)
        lines.append([start, start + 1])
        lines.append([start + 2, start + 3])
    line_set = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)),
        o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32)),
    )
    line_set.paint_uniform_color(color.astype(np.float64))
    return line_set


def extent_along(points: np.ndarray, axis: np.ndarray) -> float:
    heights = points @ axis
    return float(np.max(heights) - np.min(heights))


# --------------------------------------------------------------------------- #
# Loading pipeline outputs
# --------------------------------------------------------------------------- #
def remap_placement_paths(placement: dict[str, Any], dataset_dir: Path) -> None:
    for key in ("aligned_mesh", "source_mesh", "point_cloud"):
        raw = placement.get(key)
        if raw:
            placement[key] = str(resolve_local_path(raw, dataset_dir))


def load_measured_heights(segments_dir: Path) -> dict[str, float]:
    path = segments_dir / "metric_alignment" / "measured_dimensions.json"
    if not path.exists():
        return {}
    objects = load_json(path).get("objects", {})
    return {name: float(item["height_m"]) for name, item in objects.items() if item.get("height_m") is not None}


def load_da3_cameras(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    cache_path = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=True)
    if "intrinsics" not in data.files or "extrinsics" not in data.files or "depth" not in data.files:
        return None
    height, width = data["depth"].shape[1:3]
    return data["intrinsics"].astype(np.float64), data["extrinsics"].astype(np.float64), int(width), int(height)


def resolve_da3_dir(dataset_dir: Path, args: argparse.Namespace) -> Path:
    """Folder holding da3_outputs/scene.glb for this dataset.

    Filter-ablation variants are named <base>__<variant> and carry only the DA3
    cache, not scene.glb, so by default they borrow the base dataset's DA3
    outputs after checking the two caches describe the same cameras.
    """
    if args.da3_dataset:
        return DATA_ROOT / args.da3_dataset
    if (dataset_dir / "da3_outputs" / "scene.glb").exists() or "__" not in dataset_dir.name:
        return dataset_dir
    # The base run can sit in a different group folder (best/, experiments/) from the variant.
    base_name = dataset_dir.name.split("__", 1)[0]
    candidates = [dataset_dir.parent / base_name, DATA_ROOT / base_name, *sorted(DATA_ROOT.glob(f"*/{base_name}"))]
    base_dir = next((path for path in candidates if path.exists()), candidates[0])
    base_cache = base_dir / "da3_outputs" / DA3_CACHE_NAME
    own_cache = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if not (base_dir / "da3_outputs" / "scene.glb").exists():
        raise FileNotFoundError(f"{dataset_dir.name} has no da3_outputs/scene.glb and neither does {base_dir.name}; pass --da3-dataset")
    if own_cache.exists() and base_cache.exists():
        own, base = np.load(own_cache, allow_pickle=True), np.load(base_cache, allow_pickle=True)
        for key in ("extrinsics", "intrinsics"):
            # Re-running DA3 reproduces the cameras to float noise (about 1e-5), so compare with a tolerance.
            if key in own.files and key in base.files and not np.allclose(own[key], base[key], atol=1e-3):
                raise ValueError(f"{dataset_dir.name}: DA3 {key} differ from {base_dir.name}; the scenes are not in one frame. Pass --da3-dataset explicitly")
    print(f"[Info] {dataset_dir.name}: using DA3 scene outputs from {base_dir.name}")
    return base_dir


def frame_up_axis(frame: str, viewer_up_axis: str, world_up_axis: str) -> str:
    if frame == "leveled":
        return viewer_up_axis
    if frame == "scene-glb":
        return "y"
    return world_up_axis


def optional_cloud(placement: dict[str, Any], filename: str) -> Path | None:
    aligned_mesh = placement.get("aligned_mesh")
    if not aligned_mesh:
        return None
    path = Path(aligned_mesh).parents[1] / filename
    return path if path.exists() else None


def model_vertices(model: Any) -> np.ndarray:
    return np.concatenate([np.asarray(item.mesh.vertices, dtype=np.float64) for item in model.meshes], axis=0)


def transform_model(model: Any, transform: np.ndarray) -> None:
    for item in model.meshes:
        item.mesh.transform(transform)


def flat_model_mesh(o3d: Any, model: Any) -> Any:
    merged = o3d.geometry.TriangleMesh()
    for item in model.meshes:
        merged += item.mesh
    merged.compute_vertex_normals()
    return merged


def object_keep_mask(
    o3d: Any,
    scene_points: np.ndarray,
    objects: list[dict[str, Any]],
    object_transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Mask of scene points to keep after carving out each object's cloud (same rule as the hybrid export)."""
    keep_mask = np.ones(len(scene_points), dtype=bool)
    if args.keep_object_points:
        return keep_mask, []
    stats = []
    for item in objects:
        cloud_path = resolve_removal_cloud_path(item, args.object_removal_cloud, prefer_unregistered=True)
        object_points = transform_points(load_npz_points(cloud_path), object_transform)
        keep_mask, item_stats = remove_object_points(scene_points, keep_mask, object_points, args, o3d)
        stats.append({"name": item["name"], "removal_cloud": str(cloud_path), **item_stats})
    return keep_mask, stats


def object_min_distances(
    o3d: Any,
    scene_points: np.ndarray,
    objects: list[dict[str, Any]],
    object_transform: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    """Distance from each scene point to the nearest object cloud (inf outside every object's padded box).

    `distance <= radius` is the same set of points that remove_object_points carves out."""
    from export_hybrid_scene_glb import point_cloud_from_numpy

    min_dist = np.full(len(scene_points), np.inf, dtype=np.float64)
    for item in objects:
        cloud_path = resolve_removal_cloud_path(item, args.object_removal_cloud, prefer_unregistered=True)
        object_points = transform_points(load_npz_points(cloud_path), object_transform)
        bbox_min = object_points.min(axis=0) - args.object_removal_bbox_padding
        bbox_max = object_points.max(axis=0) + args.object_removal_bbox_padding
        candidates = np.flatnonzero(np.all((scene_points >= bbox_min) & (scene_points <= bbox_max), axis=1))
        if len(candidates) == 0:
            continue
        distances = np.asarray(
            point_cloud_from_numpy(o3d, scene_points[candidates]).compute_point_cloud_distance(point_cloud_from_numpy(o3d, object_points)),
            dtype=np.float64,
        )
        min_dist[candidates] = np.minimum(min_dist[candidates], distances)
    return min_dist


def local_ground_heights(height: np.ndarray, u: np.ndarray, v: np.ndarray, cell: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Ground height under every point, from a horizontal grid, and whether that cell saw any ground.

    Each cell takes the middle of its lowest layer of points; a 3 x 3 median over the
    neighbours then covers cells where furniture hid the ground. A single plane is not
    enough: DA3 floors drift by a few centimetres across a large scene."""
    iu = np.floor((u - u.min()) / cell).astype(np.int64)
    iv = np.floor((v - v.min()) / cell).astype(np.int64)
    nu, nv = int(iu.max()) + 1, int(iv.max()) + 1
    key = iu * nv + iv

    def per_cell(keys: np.ndarray, values: np.ndarray, quantile: float, min_count: int) -> np.ndarray:
        out = np.full(nu * nv, np.nan)
        order = np.lexsort((values, keys))
        sorted_keys, sorted_values = keys[order], values[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        counts = np.diff(np.r_[starts, len(sorted_keys)])
        enough = counts >= min_count
        picks = starts + np.minimum(counts - 1, (counts * quantile).astype(np.int64))
        out[sorted_keys[starts[enough]]] = sorted_values[picks[enough]]
        return out

    low = per_cell(key, height, 0.02, 40)
    in_layer = np.isfinite(low[key]) & (height >= low[key] - 0.02) & (height <= low[key] + 0.06)
    grid = per_cell(key[in_layer], height[in_layer], 0.5, 20).reshape(nu, nv)
    # A cell whose lowest layer sits well above the ground around it saw furniture (a table top), not ground.
    coarse = 5
    coarse_key = (iu // coarse) * (nv // coarse + 1) + iv // coarse
    coarse_low = np.full((nu // coarse + 1) * (nv // coarse + 1), np.nan)
    order = np.lexsort((height, coarse_key))
    starts = np.flatnonzero(np.r_[True, coarse_key[order][1:] != coarse_key[order][:-1]])
    counts = np.diff(np.r_[starts, len(order)])
    coarse_low[coarse_key[order][starts]] = height[order][starts + (counts * 0.02).astype(np.int64)]
    cell_u, cell_v = np.divmod(np.arange(nu * nv), nv)
    regional = coarse_low[(cell_u // coarse) * (nv // coarse + 1) + cell_v // coarse].reshape(nu, nv)
    with np.errstate(invalid="ignore"):
        grid[grid > regional + 0.15] = np.nan
    padded = np.pad(grid, 1, constant_values=np.nan)
    stack = np.stack([padded[1 + du : 1 + du + nu, 1 + dv : 1 + dv + nv] for du in (-1, 0, 1) for dv in (-1, 0, 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells with no ground around them stay NaN
        smooth = np.nanmedian(stack, axis=0)
    seen = np.isfinite(smooth)
    smooth = np.where(seen, smooth, np.nanmedian(grid) if np.isfinite(grid).any() else 0.0)
    return smooth.reshape(-1)[key], seen.reshape(-1)[key]


def vertical_planes(o3d: Any, points: np.ndarray, up: np.ndarray, band: float) -> list[dict[str, Any]]:
    """Large vertical flat surfaces (walls) of the scene: plane, in-plane axis and the cells its points occupy."""
    voxel, cell = 0.05, 0.25
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30))
    work = np.asarray(cloud.points)[np.abs(np.asarray(cloud.normals) @ up) < 0.25]
    o3d.utility.random.seed(0)
    planes: list[dict[str, Any]] = []
    misses = 0
    while len(work) >= 300 and len(planes) < 24 and misses < 6:
        model, inliers = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(work)).segment_plane(band, 3, 1000)
        inliers = np.asarray(inliers, dtype=np.int64)
        normal = np.asarray(model[:3], dtype=np.float64)
        scale = np.linalg.norm(normal)
        normal, offset = normal / scale, float(model[3]) / scale
        along = np.cross(up, normal)
        on_plane = work[inliers]
        work = np.delete(work, inliers, axis=0)
        if abs(float(normal @ up)) > 0.2 or len(inliers) < 300 or np.linalg.norm(along) < 1e-6:
            misses += 1
            continue
        along /= np.linalg.norm(along)
        s, h = on_plane @ along, on_plane @ up
        if np.ptp(np.percentile(s, [5, 95])) < 1.5 or np.ptp(np.percentile(h, [5, 95])) < 1.0:
            misses += 1
            continue
        cells, counts = np.unique(np.stack([np.floor(s / cell), np.floor(h / cell)], axis=1).astype(np.int64), axis=0, return_counts=True)
        occupied = {(int(a) + da, int(b) + db) for (a, b) in cells[counts >= 3] for da in (-1, 0, 1) for db in (-1, 0, 1)}
        planes.append({"normal": normal, "offset": offset, "along": along, "cells": occupied, "cell": cell, "points": int(len(inliers))})
    return planes


def surface_point_mask(o3d: Any, points: np.ndarray, up: np.ndarray, query: np.ndarray, band: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Which of points[query] lie on the ground or on a large vertical plane, within `band` metres."""
    up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
    axis_u = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 0.0, 1.0])
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(up, axis_u)
    height = points @ up
    ground, ground_seen = local_ground_heights(height, points @ axis_u, points @ axis_v)
    on_ground = ground_seen[query] & (np.abs(height[query] - ground[query]) <= band)

    on_wall = np.zeros(len(query), dtype=bool)
    planes = vertical_planes(o3d, points, up, band)
    targets = points[query]
    for plane in planes:
        near = np.flatnonzero(np.abs(targets @ plane["normal"] + plane["offset"]) <= band)
        cells = np.stack([np.floor(targets[near] @ plane["along"] / plane["cell"]), np.floor(targets[near] @ up / plane["cell"])], axis=1).astype(np.int64)
        on_wall[near[[(int(a), int(b)) in plane["cells"] for a, b in cells]]] = True
    stats = {"ground_points": int(on_ground.sum()), "wall_points": int((on_wall & ~on_ground).sum()), "vertical_planes": len(planes)}
    return on_ground | on_wall, stats


def reconstruct_da3_cache_points(
    dataset_dir: Path,
    args: argparse.Namespace,
    scene_points_world: np.ndarray,
    scene_colors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Every valid DA3 depth pixel as a world point; denser than DA3's own scene.glb export.

    Colours come from the source photos when they are in this checkout, otherwise
    from the nearest scene.glb point.
    """
    cache_path = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if not cache_path.exists():
        raise FileNotFoundError(f"DA3 cache not found: {cache_path}")
    data = np.load(cache_path, allow_pickle=True)
    depth, intrinsics, extrinsics = data["depth"], data["intrinsics"], data["extrinsics"]
    conf = data["conf"] if "conf" in data.files else None
    image_files = data["image_files"] if "image_files" in data.files else None

    points, colors, views = [], [], []
    for view_index in range(depth.shape[0]):
        z = depth[view_index].astype(np.float64)
        valid = np.isfinite(z) & (z > 0)
        if conf is not None and args.scene_conf_percentile > 0:
            finite = conf[view_index][np.isfinite(conf[view_index])]
            if len(finite):
                valid &= conf[view_index] >= np.percentile(finite, args.scene_conf_percentile)
        ys, xs = np.nonzero(valid)
        fx, fy = float(intrinsics[view_index, 0, 0]), float(intrinsics[view_index, 1, 1])
        cx, cy = float(intrinsics[view_index, 0, 2]), float(intrinsics[view_index, 1, 2])
        zz = z[ys, xs]
        cam = np.stack([(xs - cx) * zz / fx, (ys - cy) * zz / fy, zz, np.ones_like(zz)], axis=1)
        world = (np.linalg.inv(extrinsic_to_4x4(extrinsics[view_index])) @ cam.T).T[:, :3]
        points.append(world)
        view_colors = None
        if image_files is not None:
            image_path = resolve_local_path(str(image_files[view_index]), dataset_dir)
            if image_path.exists():
                from PIL import Image

                image = np.asarray(Image.open(image_path).convert("RGB"))
                depth_h, depth_w = z.shape
                image_h, image_w = image.shape[:2]
                color_xs = np.clip(np.rint(xs * max(image_w - 1, 1) / max(depth_w - 1, 1)).astype(np.int64), 0, image_w - 1)
                color_ys = np.clip(np.rint(ys * max(image_h - 1, 1) / max(depth_h - 1, 1)).astype(np.int64), 0, image_h - 1)
                view_colors = image[color_ys, color_xs].astype(np.uint8)
        colors.append(view_colors)
        views.append({"view_index": view_index, "points": int(len(world)), "colored_from_photo": view_colors is not None})

    all_points = np.concatenate(points, axis=0)
    if all(item is not None for item in colors):
        all_colors = np.concatenate(colors, axis=0)
    else:
        from scipy.spatial import cKDTree

        _, nearest = cKDTree(scene_points_world).query(all_points, workers=-1)
        all_colors = scene_colors[nearest]
        for view_index, item in enumerate(colors):
            if item is not None:
                start = sum(len(points[i]) for i in range(view_index))
                all_colors[start : start + len(item)] = item
    if args.max_scene_points > 0 and len(all_points) > args.max_scene_points:
        chosen = np.linspace(0, len(all_points) - 1, args.max_scene_points).astype(np.int64)
        all_points, all_colors = all_points[chosen], all_colors[chosen]
    return all_points, all_colors.astype(np.uint8), {"da3_cache": str(cache_path), "views": views, "points": int(len(all_points))}


def build_background_layers(o3d: Any, background: dict[str, Any], args: argparse.Namespace) -> tuple[list[Layer], np.ndarray, list[dict[str, Any]]]:
    """The background cloud with object points carved out, plus the carved-out points as their own layer."""
    scene_points_glb = background["points_glb"]
    scene_colors = background["colors"]
    glb_to_display = background["glb_to_display"]
    keep_band = float(getattr(args, "object_removal_keep_surfaces", 0.0))
    if args.object_removal_radius <= 0.0:
        keep_mask = np.ones(len(scene_points_glb), dtype=bool)
        removal_stats: list[dict[str, Any]] = []
    elif keep_band > 0.0 and not args.keep_object_points:
        # Large radius away from surfaces, small radius on them: the ground and walls around an object stay.
        min_dist = object_min_distances(o3d, scene_points_glb, background["objects"], background["base_transform"], args)
        keep_mask = min_dist > args.object_removal_radius
        shell = np.flatnonzero(~keep_mask & (min_dist > float(args.object_removal_surface_radius)))
        on_surface, surface_stats = surface_point_mask(o3d, transform_points(scene_points_glb, glb_to_display), background["up"], shell, keep_band)
        keep_mask[shell[on_surface]] = True
        removal_stats = [{"name": "keep-surfaces", "band": keep_band, "shell_points": int(len(shell)), "kept_points": int(on_surface.sum()), **surface_stats}]
        print(f"[Info] object removal kept {int(on_surface.sum())} of {len(shell)} shell points on surfaces "
              f"({surface_stats['ground_points']} ground, {surface_stats['wall_points']} wall, {surface_stats['vertical_planes']} vertical planes)", flush=True)
    else:
        keep_mask, removal_stats = object_keep_mask(o3d, scene_points_glb, background["objects"], background["base_transform"], args)
    kept_display = transform_points(scene_points_glb[keep_mask], glb_to_display)
    layers = [
        Layer(
            "background/da3 scene",
            "background",
            make_point_cloud(o3d, kept_display, scene_colors[keep_mask] / 255.0),
            point_material(o3d, args.point_size),
            stats={"points": int(len(kept_display))},
        )
    ]
    removed_mask = ~keep_mask
    if np.any(removed_mask):
        removed_display = transform_points(scene_points_glb[removed_mask], glb_to_display)
        layers.append(
            Layer(
                "background/removed object points",
                "removed",
                make_point_cloud(o3d, removed_display, scene_colors[removed_mask] / 255.0),
                point_material(o3d, args.point_size),
                visible=False,
                stats={"points": int(len(removed_display))},
            )
        )
    return layers, keep_mask, removal_stats


ANCHORING_MODES = ("placement", "object-display-base", "snap-to-floor")
FLOOR_CONTACT_PERCENTILE = 1.0  # vertex-height percentile treated as the mesh's contact height


def support_plane_in_display(plane: dict[str, Any], frame_transform: np.ndarray) -> tuple[np.ndarray, float]:
    """Plane n.x + d = 0 from DA3 world into the display frame."""
    normal = np.asarray(plane["normal"], dtype=np.float64)
    normal /= np.linalg.norm(normal)
    rotation, translation = frame_transform[:3, :3], frame_transform[:3, 3]
    display_normal = rotation @ normal
    display_d = float(plane["d"]) - float(display_normal @ translation)
    return display_normal, display_d


def anchoring_transform(record: dict[str, Any], assembly: SceneAssembly, args: argparse.Namespace, mode: str) -> np.ndarray:
    """Display-frame transform for a metric_aligned mesh under one anchoring mode."""
    if mode not in ANCHORING_MODES:
        raise ValueError(f"Unknown anchoring mode {mode!r}; choose from {', '.join(ANCHORING_MODES)}")
    export_args = argparse.Namespace(**vars(args))
    export_args.mesh_anchor_source = "placement" if mode == "snap-to-floor" else mode
    transform, _, _, _ = mesh_export_transform(record["item"], assembly.frame_transform, export_args)
    if mode != "snap-to-floor":
        return transform

    up = assembly.up
    vertices = transform_points(record["local_vertices"], transform)
    contact_height = float(np.percentile(vertices @ up, FLOOR_CONTACT_PERCENTILE))
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
    plane = assembly.support_planes.get(record["item"].get("support_plane"))
    if plane is not None:
        normal, d = support_plane_in_display(plane, assembly.frame_transform)
        slope = float(normal @ up)
        if abs(slope) < 1e-6:
            raise ValueError(f"{record['name']}: support plane is vertical in the display frame")
        floor_height = float(center @ up) - (float(normal @ center) + d) / slope
    elif assembly.frame == "leveled" and args.zero_support_height:
        floor_height = 0.0
    else:
        raise ValueError(f"{record['name']}: no support plane recorded, cannot snap to floor")
    transform = transform.copy()
    transform[:3, 3] += (floor_height - contact_height) * up
    return transform


def simplify_model(model: Any, max_triangles: int) -> None:
    """Cut each mesh of the model down to at most `max_triangles` triangles (0 keeps them all).

    SAM 3D meshes carry 0.4-1 M triangles each; a room of 45 of them (plus their wireframes)
    leaves the macOS OpenGL window black, with not even the ground drawn. Quadric
    decimation keeps vertex colours, which is how those meshes are coloured."""
    if max_triangles <= 0:
        return
    for mesh_info in model.meshes:
        if len(mesh_info.mesh.triangles) > max_triangles:
            mesh_info.mesh = mesh_info.mesh.simplify_quadric_decimation(max_triangles)
            mesh_info.mesh.compute_vertex_normals()


def object_mesh_layers(o3d: Any, record: dict[str, Any], assembly: SceneAssembly, args: argparse.Namespace, measured_height: float | None) -> tuple[list[Layer], tuple[np.ndarray, str], dict[str, Any]]:
    """Mesh, wireframe and mesh-bounds layers for one object at its current transform, plus its label and summary."""
    name, color, up = record["name"], record["color"], assembly.up
    vertices = transform_points(record["local_vertices"], record["transform"])
    record["vertices"] = vertices
    if record["flat"]:
        mesh = o3d.geometry.TriangleMesh(record["local_mesh"])
        mesh.transform(record["transform"])
        mesh_layer = Layer(f"{name}/mesh", "mesh", mesh, lit_material(o3d, color), stats={"vertices": int(len(vertices))})
        merged = mesh
    else:
        model = record["model"]
        transform_model(model, record["transform"] @ np.linalg.inv(record["model_transform"]))
        record["model_transform"] = record["transform"].copy()
        mesh_layer = Layer(f"{name}/mesh", "mesh", model, None, kind="model", stats={"vertices": int(len(vertices))})
        merged = o3d.geometry.TriangleMesh(record["local_mesh"])
        merged.transform(record["transform"])
    wire = o3d.geometry.LineSet.create_from_triangle_mesh(merged)
    wire.paint_uniform_color(0.6 * color + 0.4)
    mesh_min, mesh_max = vertices.min(axis=0), vertices.max(axis=0)
    layers = [
        mesh_layer,
        Layer(f"{name}/wireframe", "wire", wire, line_material(o3d, 1.0), visible=False, stats={"lines": int(len(wire.lines))}),
        Layer(f"{name}/mesh bounds", "boxes", bounds_line_set(o3d, mesh_min, mesh_max, np.array([0.95, 0.95, 0.95])), line_material(o3d, args.line_width), visible=False),
    ]

    clean_points = record["clean_points"]
    mesh_height = extent_along(vertices, up)
    cloud_height = extent_along(clean_points, up)
    mesh_bottom = float(np.min(vertices @ up))
    cloud_bottom = float(np.min(clean_points @ up))
    text = f"{name}  mesh {mesh_height:.2f} m  cloud {cloud_height:.2f} m"
    if measured_height is not None:
        text += f"  tape {measured_height:.2f} m"
    label_pos = (mesh_min + mesh_max) / 2.0
    label_pos = label_pos + (float(np.max(vertices @ up)) - float(label_pos @ up) + 0.08) * up
    summary = {
        "name": name,
        "mesh_height": mesh_height,
        "cloud_height": cloud_height,
        "measured_height": measured_height,
        "mesh_bottom_height": mesh_bottom,
        "cloud_bottom_height": cloud_bottom,
        "mesh_bottom_minus_cloud_bottom": mesh_bottom - cloud_bottom,
        "anchoring": record["anchoring"],
    }
    return layers, (label_pos, text), summary


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def assemble_scene(args: argparse.Namespace) -> SceneAssembly:
    o3d = import_open3d()
    dataset_dir = DATA_ROOT / args.dataset
    da3_dir = resolve_da3_dir(dataset_dir, args)
    segments_dir = dataset_dir / args.segments_dir
    placements_path = Path(args.placements_json) if args.placements_json else segments_dir / "metric_alignment" / "placements.json"
    placements_payload = load_json(placements_path) if placements_path.exists() else {}
    world_up_axis = placements_payload.get("world_up_axis", "-y")

    objects = placement_objects(placements_path, parse_object_filter(args.objects))
    for item in objects:
        remap_placement_paths(item, dataset_dir)

    # Frames. base: DA3 world -> scene.glb viewer frame. frame_transform: DA3 world -> display.
    scene_points_glb, scene_colors, scene_stats = load_da3_scene_glb_points(da3_dir)
    base_transform, base_info = estimate_da3_world_to_scene_glb_transform(da3_dir, args)
    if args.scene_source == "da3-cache":
        scene_points_world = transform_points(scene_points_glb, np.linalg.inv(base_transform))
        cache_points, scene_colors, scene_stats = reconstruct_da3_cache_points(da3_dir, args, scene_points_world, scene_colors)
        scene_points_glb = transform_points(cache_points, base_transform)
    up_axis = frame_up_axis(args.frame, args.viewer_up_axis, world_up_axis)
    args.viewer_up_axis = up_axis  # the exporter helpers read the display up from here
    args.level_scene = args.frame == "leveled"
    level_transform, level_info = level_scene_transform(objects, placements_path, base_transform, args)
    if args.frame == "da3-world":
        frame_transform = np.eye(4, dtype=np.float64)
    elif args.frame == "scene-glb":
        frame_transform = base_transform
    else:
        frame_transform = level_transform @ base_transform
    glb_to_display = frame_transform @ np.linalg.inv(base_transform)
    up = axis_to_vector(up_axis)

    layers: list[Layer] = []
    labels: list[tuple[np.ndarray, str]] = []
    all_points: list[np.ndarray] = []

    # Background cloud, with the objects' own points carved out like the hybrid export.
    background = {
        "points_glb": scene_points_glb,
        "colors": scene_colors,
        "objects": objects,
        "base_transform": base_transform,
        "glb_to_display": glb_to_display,
        "up": up,
    }
    background_layers, keep_mask, removal_stats = build_background_layers(o3d, background, args)
    layers.extend(background_layers)
    all_points.append(np.asarray(background_layers[0].geometry.points))

    # Per-object layers.
    measured_heights = load_measured_heights(segments_dir)
    object_summaries = []
    object_centers: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    assembly = SceneAssembly([], [], up, args.frame, np.zeros(3), np.zeros(3), np.zeros((0, 3)), {}, None, background)
    assembly.frame_transform = frame_transform
    assembly.support_planes = load_support_planes_for_placements(placements_path)
    hidden_objects = parse_object_filter(getattr(args, "hide_objects", None)) or set()
    unknown_hidden = hidden_objects - {item["name"] for item in objects}
    if unknown_hidden:
        raise SystemExit(f"--hide-objects: not in the placements: {', '.join(sorted(unknown_hidden))}")
    for index, item in enumerate(objects):
        name = item["name"]
        color = OBJECT_PALETTE[index % len(OBJECT_PALETTE)]
        if name in hidden_objects:
            # Still carved out of the background above; just no layers, label or record.
            print(f"[Info] {name}: hidden by --hide-objects", flush=True)
            continue

        clean_path = resolve_removal_cloud_path(item, "clean")
        clean_points = transform_points(load_npz_points(clean_path), frame_transform)
        layers.append(
            Layer(f"{name}/clean cloud", "cloud", make_point_cloud(o3d, clean_points, color), point_material(o3d, args.point_size), stats={"points": int(len(clean_points))})
        )
        all_points.append(clean_points)

        raw_path = optional_cloud(item, "point_cloud_raw.npz")
        if raw_path is not None:
            raw_points = transform_points(load_npz_points(raw_path), frame_transform)
            layers.append(
                Layer(f"{name}/raw cloud", "raw", make_point_cloud(o3d, raw_points, color * 0.6), point_material(o3d, args.point_size), visible=False, stats={"points": int(len(raw_points))})
            )
        scale_path = optional_cloud(item, "point_cloud_scale.npz")
        if scale_path is not None:
            scale_points = transform_points(load_npz_points(scale_path), frame_transform)
            layers.append(
                Layer(f"{name}/scale cloud", "scale", make_point_cloud(o3d, scale_points, 0.5 * color + 0.5), point_material(o3d, args.point_size), visible=False, stats={"points": int(len(scale_points))})
            )

        mesh_path = Path(item["aligned_mesh"])
        if not mesh_path.exists():
            raise FileNotFoundError(f"{name}: metric-aligned mesh not found at {mesh_path}")
        model = o3d.io.read_triangle_model(str(mesh_path))
        simplify_model(model, args.mesh_max_triangles)
        local_mesh = flat_model_mesh(o3d, model)
        record = {
            "name": name,
            "item": item,
            "color": color,
            "model": model,
            "model_transform": np.eye(4, dtype=np.float64),  # what has been applied to the model's meshes so far
            "local_mesh": local_mesh,
            "local_vertices": np.asarray(local_mesh.vertices, dtype=np.float64).copy(),
            "flat": bool(args.flat_meshes),
            "clean_points": clean_points,
            "anchoring": args.mesh_anchor_source,
        }
        record["transform"] = anchoring_transform(record, assembly, args, args.mesh_anchor_source)
        mesh_layers, label, summary = object_mesh_layers(o3d, record, assembly, args, measured_heights.get(name))
        layers.extend(mesh_layers)
        labels.append(label)
        object_summaries.append(summary)
        records.append(record)
        vertices = record["vertices"]
        all_points.append(vertices)

        mesh_min, mesh_max = vertices.min(axis=0), vertices.max(axis=0)
        cloud_min, cloud_max = clean_points.min(axis=0), clean_points.max(axis=0)
        object_centers.append((mesh_min + mesh_max) / 2.0)
        layers.append(Layer(f"{name}/cloud bounds", "boxes", bounds_line_set(o3d, cloud_min, cloud_max, color), line_material(o3d, args.line_width), visible=False))

        anchor_radius = 0.02
        placement_point = transform_points(np.asarray(item["translation"], dtype=np.float64)[None, :], frame_transform)[0]
        layers.append(Layer(f"{name}/placement translation", "anchors", sphere(o3d, placement_point, anchor_radius, color), lit_material(o3d), visible=False))
        support_anchor = item.get("diagnostics", {}).get("support", {}).get("anchor")
        if support_anchor is not None:
            anchor_point = transform_points(np.asarray(support_anchor, dtype=np.float64)[None, :], frame_transform)[0]
            layers.append(Layer(f"{name}/support anchor", "anchors", sphere(o3d, anchor_point, anchor_radius * 0.6, np.array([1.0, 1.0, 1.0])), lit_material(o3d), visible=False))

    stacked = np.concatenate(all_points, axis=0)
    bounds_min, bounds_max = stacked.min(axis=0), stacked.max(axis=0)
    scene_center = (bounds_min + bounds_max) / 2.0
    half_size = float(np.linalg.norm(bounds_max - bounds_min)) * 0.6

    # Support planes live in DA3 world: n.x + d = 0.
    support_planes = assembly.support_planes
    center_world = transform_points(scene_center[None, :], np.linalg.inv(frame_transform))[0]
    for plane_index, plane in enumerate(support_planes.values()):
        normal = np.asarray(plane["normal"], dtype=np.float64)
        grid = plane_grid(o3d, normal, float(plane["d"]), center_world, half_size, np.array([0.25, 0.65, 0.95]), divisions=14)
        grid.transform(frame_transform)
        layers.append(Layer(f"support planes/{plane['name']}", "planes", grid, line_material(o3d, args.line_width), stats={"inliers": plane.get("num_inliers")}))

    # DA3 camera frustums.
    camera_centers = np.zeros((0, 3), dtype=np.float64)
    cameras = load_da3_cameras(da3_dir)
    if cameras is not None:
        intrinsics, extrinsics, width, height = cameras
        centers = []
        for view_index in range(len(intrinsics)):
            world_to_cam = extrinsic_to_4x4(extrinsics[view_index])
            cam_to_world = np.linalg.inv(world_to_cam)
            frustum = o3d.geometry.LineSet.create_camera_visualization(width, height, intrinsics[view_index], world_to_cam, scale=args.camera_scale)
            frustum.paint_uniform_color(np.array([0.9, 0.75, 0.1]))
            frustum.transform(frame_transform)
            layers.append(Layer(f"cameras/view {view_index}", "cameras", frustum, line_material(o3d, args.line_width), visible=False))
            centers.append(transform_points(cam_to_world[:3, 3][None, :], frame_transform)[0])
        camera_centers = np.asarray(centers, dtype=np.float64)

    for layer in layers:
        layer.visible = layer.group in args.visible_groups

    info = {
        "dataset": args.dataset,
        "frame": args.frame,
        "up_axis": up_axis,
        "mesh_anchoring": args.mesh_anchor_source,
        "placements_json": str(placements_path),
        "da3_dir": str(da3_dir),
        "da3_world_to_scene_glb": base_info.get("method"),
        "level_scene": level_info,
        "scene_points": int(len(scene_points_glb)),
        "scene_points_kept": int(np.count_nonzero(keep_mask)),
        "object_removal": removal_stats,
        "objects": object_summaries,
        "scene_source": args.scene_source,
        "scene_stats": scene_stats,
    }
    object_center = np.mean(np.asarray(object_centers, dtype=np.float64), axis=0) if object_centers else None
    assembly.layers, assembly.labels = layers, labels
    assembly.bounds_min, assembly.bounds_max = bounds_min, bounds_max
    assembly.camera_centers, assembly.info, assembly.object_center = camera_centers, info, object_center
    assembly.objects = records
    assembly.labels_visible = not args.no_labels
    return assembly


# --------------------------------------------------------------------------- #
# Camera placement
# --------------------------------------------------------------------------- #
def default_camera(assembly: SceneAssembly, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eye, target, up: stand where a DA3 photo was taken and look at the objects."""
    target = assembly.object_center if assembly.object_center is not None else assembly.center
    up = assembly.up
    if len(assembly.camera_centers):
        view_index = int(np.clip(args.view_camera, 0, len(assembly.camera_centers) - 1))
        offset = assembly.camera_centers[view_index] - target
    else:
        offset = np.array([0.0, 0.0, 1.0]) - float(up[2]) * up
        offset *= max(assembly.radius, 1.0)
    distance = max(float(np.linalg.norm(offset)), 0.5)
    direction = offset / distance
    # Lift the eye a little above the photo position so the floor plane reads clearly.
    direction = direction + 0.25 * up
    direction /= np.linalg.norm(direction)
    eye = target + direction * distance * args.camera_distance
    return eye, target, up


# --------------------------------------------------------------------------- #
# Front ends
# --------------------------------------------------------------------------- #
def apply_point_size(vis: Any, assembly: SceneAssembly, size: float) -> None:
    """Set the on-screen point size in logical pixels, including sizes below 1.

    O3DVisualizer's own point-size setting is an integer with a minimum of 1 and it
    overrides materials, so the setting is used for whole sizes and the materials
    are written directly for fractional ones. Moving the slider afterwards hands
    control back to the slider.
    """
    vis.point_size = max(1, int(round(size)))
    if abs(size - round(size)) < 1e-6 and size >= 1:
        return
    physical = max(float(size), 0.1) * float(vis.scaling)
    for layer in assembly.layers:
        if layer.kind != "model" and layer.material is not None and layer.material.shader == "defaultUnlit":
            material = vis.get_geometry_material(layer.name)
            material.point_size = physical
            vis.modify_geometry_material(layer.name, material)


def populate_visualizer(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    for layer in assembly.layers:
        if layer.kind == "model":
            vis.add_geometry(layer.name, layer.geometry, None, layer.group, 0.0, layer.visible)
        else:
            vis.add_geometry(layer.name, layer.geometry, layer.material, layer.group, 0.0, layer.visible)
    if not args.no_labels:
        for position, text in assembly.labels:
            vis.add_3d_label(position.astype(np.float32), text)
    vis.show_axes = not args.no_axes
    vis.show_settings = True
    vis.show_skybox(False)
    apply_point_size(vis, assembly, args.point_size)
    apply_lighting(vis, assembly, lighting_from_args(args))
    vis.set_background(np.array(args.background, dtype=np.float32), None)
    o3d = import_open3d()
    vis.ground_plane = o3d.visualization.rendering.Scene.GroundPlane.XZ
    vis.show_ground = assembly.frame == "leveled" and not args.no_ground
    eye, target, up = default_camera(assembly, args)
    vis.reset_camera_to_default()
    vis.setup_camera(float(args.fov), target.astype(np.float32), eye.astype(np.float32), up.astype(np.float32))


def swap_layers(vis: Any, assembly: SceneAssembly, old_names: list[str], new_layers: list[Layer], args: argparse.Namespace) -> None:
    """Replace geometries in the window, keeping each layer's visibility and the current point size."""
    # Removing geometries resets the visualizer's point size to 1, so record what is in
    # effect now (slider value, and the physical size if a fractional size was applied).
    point_size = int(vis.point_size)
    physical_size = None
    for layer in assembly.layers:
        if layer.group == "cloud":
            physical_size = float(vis.get_geometry_material(layer.name).point_size)
            break
    visible: dict[str, bool] = {}
    for name in old_names:
        try:
            visible[name] = bool(vis.get_geometry(name).is_visible)
            vis.remove_geometry(name)
        except Exception:  # noqa: BLE001 - absent after an earlier swap
            pass
    assembly.layers = [layer for layer in assembly.layers if layer.name not in set(old_names)]
    for layer in new_layers:
        layer.visible = visible.get(layer.name, layer.group in args.visible_groups)
        vis.add_geometry(layer.name, layer.geometry, layer.material, layer.group, 0.0, layer.visible)
    assembly.layers = new_layers + assembly.layers
    if physical_size is not None and abs(physical_size - point_size * float(vis.scaling)) > 1e-6:
        apply_point_size(vis, assembly, physical_size / float(vis.scaling))  # fractional size was in effect
    else:
        vis.point_size = point_size
    lighting = assembly.info.get("lighting")
    if lighting:
        apply_mesh_brightness(vis, assembly, lighting["mesh_brightness"])
    vis.post_redraw()


def apply_object_removal(vis: Any, assembly: SceneAssembly, args: argparse.Namespace, cloud: str, radius: float) -> dict[str, int]:
    """Recompute the background layers with new removal settings and swap them into the window."""
    o3d = import_open3d()
    args.object_removal_cloud = cloud
    args.object_removal_radius = float(radius)
    old_names = [layer.name for layer in assembly.layers if layer.group in ("background", "removed")]
    new_layers, _, _ = build_background_layers(o3d, assembly.background, args)
    swap_layers(vis, assembly, old_names, new_layers, args)
    vis.title = f"Real2Sim: {args.dataset} [{assembly.frame}]  removal: {cloud} cloud, {radius * 100:.0f} cm"
    return {layer.group: int(layer.stats.get("points", 0)) for layer in new_layers}


def apply_mesh_anchoring(vis: Any, assembly: SceneAssembly, args: argparse.Namespace, mode: str) -> list[dict[str, Any]]:
    """Move every mesh to the anchor the chosen mode gives and refresh its dependent layers and label."""
    o3d = import_open3d()
    args.mesh_anchor_source = mode
    measured = {item["name"]: item.get("measured_height") for item in assembly.info.get("objects", [])}
    old_names, new_layers, labels, summaries = [], [], [], []
    for record in assembly.objects:
        record["transform"] = anchoring_transform(record, assembly, args, mode)
        record["anchoring"] = mode
        mesh_layers, label, summary = object_mesh_layers(o3d, record, assembly, args, measured.get(record["name"]))
        old_names.extend(layer.name for layer in mesh_layers)
        new_layers.extend(mesh_layers)
        labels.append(label)
        summaries.append(summary)
    swap_layers(vis, assembly, old_names, new_layers, args)
    assembly.labels = labels
    assembly.info["objects"] = summaries
    assembly.info["mesh_anchoring"] = mode
    if assembly.labels_visible:
        vis.clear_3d_labels()
        for position, text in labels:
            vis.add_3d_label(position.astype(np.float32), text)
    vis.title = f"Real2Sim: {args.dataset} [{assembly.frame}]  anchoring: {mode}"
    vis.post_redraw()
    return summaries


def show_anchoring_dialog(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    em = 14
    dialog = gui.Dialog("Mesh anchoring")
    layout = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    layout.add_child(gui.Label("Where each mesh base is placed. Point clouds never move."))
    row = gui.Horiz(0.5 * em)
    row.add_child(gui.Label("Mode"))
    combo = gui.Combobox()
    for mode in ANCHORING_MODES:
        combo.add_item(mode)
    combo.selected_text = args.mesh_anchor_source
    row.add_child(combo)
    layout.add_child(row)
    layout.add_child(gui.Label("object-display-base: base of the displayed cloud (exporter default)"))
    layout.add_child(gui.Label("placement: the alignment stage's support anchor (leveled GLB)"))
    layout.add_child(gui.Label(f"snap-to-floor: {FLOOR_CONTACT_PERCENTILE:.0f}th-percentile vertex height onto the support plane"))
    status = gui.Label("")
    layout.add_child(status)

    def on_apply() -> None:
        try:
            summaries = apply_mesh_anchoring(vis, assembly, args, combo.selected_text)
        except ValueError as exc:
            status.text = str(exc)
            return
        status.text = "mesh bottoms: " + ", ".join(f"{item['name']} {item['mesh_bottom_height'] * 100:+.1f} cm" for item in summaries)

    buttons = gui.Horiz(0.5 * em)
    apply_button = gui.Button("Apply")
    apply_button.set_on_clicked(on_apply)
    close_button = gui.Button("Close")
    close_button.set_on_clicked(vis.close_dialog)
    buttons.add_stretch()
    buttons.add_child(apply_button)
    buttons.add_child(close_button)
    layout.add_child(buttons)
    dialog.add_child(layout)
    vis.show_dialog(dialog)


def show_removal_dialog(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    em = 14  # O3DVisualizer does not expose the window theme; this matches its default font size
    dialog = gui.Dialog("Object removal")
    layout = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    layout.add_child(gui.Label("Remove DA3 scene points near each object's point cloud"))

    cloud_row = gui.Horiz(0.5 * em)
    cloud_row.add_child(gui.Label("Object cloud"))
    combo = gui.Combobox()
    combo.add_item("clean")
    combo.add_item("raw")
    combo.selected_text = args.object_removal_cloud
    cloud_row.add_child(combo)
    layout.add_child(cloud_row)

    radius_row = gui.Horiz(0.5 * em)
    radius_row.add_child(gui.Label("Radius"))
    slider = gui.Slider(gui.Slider.DOUBLE)
    slider.set_limits(0.0, 0.25)
    slider.double_value = float(args.object_removal_radius)
    radius_label = gui.Label(f"{args.object_removal_radius * 100:4.1f} cm")
    slider.set_on_value_changed(lambda value: setattr(radius_label, "text", f"{value * 100:4.1f} cm"))
    radius_row.add_child(slider)
    radius_row.add_child(radius_label)
    layout.add_child(radius_row)
    layout.add_child(gui.Label("0 cm keeps every scene point. The hybrid export used raw, 8 cm."))

    status = gui.Label("")
    layout.add_child(status)

    def on_apply() -> None:
        counts = apply_object_removal(vis, assembly, args, combo.selected_text, slider.double_value)
        status.text = f"background {counts.get('background', 0)} points, removed {counts.get('removed', 0)}"

    buttons = gui.Horiz(0.5 * em)
    apply_button = gui.Button("Apply")
    apply_button.set_on_clicked(on_apply)
    close_button = gui.Button("Close")
    close_button.set_on_clicked(vis.close_dialog)
    buttons.add_stretch()
    buttons.add_child(apply_button)
    buttons.add_child(close_button)
    layout.add_child(buttons)

    dialog.add_child(layout)
    vis.show_dialog(dialog)


def toggle_labels(vis: Any, assembly: SceneAssembly) -> None:
    """Hide or show the per-object text labels (O3DVisualizer can only clear and re-add them)."""
    if assembly.labels_visible:
        vis.clear_3d_labels()
        assembly.labels_visible = False
    else:
        for position, text in assembly.labels:
            vis.add_3d_label(position.astype(np.float32), text)
        assembly.labels_visible = True
    vis.post_redraw()


BUILTIN_WIREFRAME_NAMES = ("__wireframe_model__",)


def toggle_wireframe(vis: Any, assembly: SceneAssembly) -> None:
    """Swap each mesh for its wireframe and back.

    Also removes the geometry that O3DVisualizer's own "Wireframe" checkbox creates,
    which in Open3D 0.18 is not removed again when the box is unchecked.
    """
    for name in BUILTIN_WIREFRAME_NAMES + tuple(f"{layer.name}_wireframe" for layer in assembly.layers if layer.group == "mesh"):
        try:
            vis.remove_geometry(name)
        except Exception:  # noqa: BLE001 - not present unless the checkbox was used
            pass
    wires = [layer.name for layer in assembly.layers if layer.group == "wire"]
    meshes = [layer.name for layer in assembly.layers if layer.group == "mesh"]
    if not wires:
        return
    show_wire = not vis.get_geometry(wires[0]).is_visible
    for name in wires:
        vis.show_geometry(name, show_wire)
    for name in meshes:
        vis.show_geometry(name, not show_wire)
    vis.post_redraw()


# --------------------------------------------------------------------------- #
# Lighting
# --------------------------------------------------------------------------- #
LIGHTING_PROFILES = {
    # Open3D's own defaults are about 45000 for both lights with no material tint.
    "default": {"sun_intensity": 45000.0, "ibl_intensity": 45000.0, "mesh_brightness": 1.0},
    "bright": {"sun_intensity": 90000.0, "ibl_intensity": 90000.0, "mesh_brightness": 1.3},
    "brighter": {"sun_intensity": 150000.0, "ibl_intensity": 150000.0, "mesh_brightness": 1.6},
}
SUN_DIRECTION = [0.3, -1.0, 0.3]


def lighting_from_args(args: argparse.Namespace) -> dict[str, float]:
    settings = dict(LIGHTING_PROFILES[args.lighting])
    for key in ("sun_intensity", "ibl_intensity", "mesh_brightness"):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = float(value)
    return settings


def apply_mesh_brightness(vis: Any, assembly: SceneAssembly, brightness: float) -> None:
    """Scale every mesh's base colour; lit materials multiply their texture by it."""
    tint = [float(brightness)] * 3 + [1.0]
    for layer in assembly.layers:
        if layer.group != "mesh":
            continue
        try:
            material = vis.get_geometry_material(layer.name)
        except Exception:  # noqa: BLE001 - absent layer
            continue
        material.base_color = tint
        vis.modify_geometry_material(layer.name, material)


def apply_lighting(vis: Any, assembly: SceneAssembly, settings: dict[str, float]) -> None:
    vis.set_ibl_intensity(float(settings["ibl_intensity"]))
    vis.scene.scene.set_sun_light(SUN_DIRECTION, [1.0, 1.0, 1.0], float(settings["sun_intensity"]))
    vis.scene.scene.enable_sun_light(True)
    apply_mesh_brightness(vis, assembly, settings["mesh_brightness"])
    assembly.info["lighting"] = dict(settings)
    vis.post_redraw()


def show_lighting_dialog(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    em = 14
    current = dict(assembly.info.get("lighting") or lighting_from_args(args))
    dialog = gui.Dialog("Lighting")
    layout = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    layout.add_child(gui.Label("Sun and environment light affect meshes only; point clouds draw unlit."))

    sliders: dict[str, Any] = {}

    def slider_row(label: str, key: str, low: float, high: float, fmt: str) -> None:
        row = gui.Horiz(0.5 * em)
        row.add_child(gui.Label(label))
        slider = gui.Slider(gui.Slider.DOUBLE)
        slider.set_limits(low, high)
        slider.double_value = float(current[key])
        value_label = gui.Label(fmt.format(current[key]))
        slider.set_on_value_changed(lambda value, value_label=value_label, fmt=fmt: setattr(value_label, "text", fmt.format(value)))
        row.add_child(slider)
        row.add_child(value_label)
        layout.add_child(row)
        sliders[key] = slider

    slider_row("Sun intensity", "sun_intensity", 0.0, 250000.0, "{:.0f}")
    slider_row("Environment intensity", "ibl_intensity", 0.0, 250000.0, "{:.0f}")
    slider_row("Mesh brightness", "mesh_brightness", 0.5, 2.5, "x{:.2f}")

    profile_row = gui.Horiz(0.5 * em)
    profile_row.add_child(gui.Label("Profile"))
    combo = gui.Combobox()
    for name in LIGHTING_PROFILES:
        combo.add_item(name)

    def on_profile(name: str, _index: int) -> None:
        for key, value in LIGHTING_PROFILES[name].items():
            sliders[key].double_value = float(value)

    combo.set_on_selection_changed(on_profile)
    profile_row.add_child(combo)
    layout.add_child(profile_row)

    def on_apply() -> None:
        apply_lighting(vis, assembly, {key: slider.double_value for key, slider in sliders.items()})

    buttons = gui.Horiz(0.5 * em)
    apply_button = gui.Button("Apply")
    apply_button.set_on_clicked(on_apply)
    close_button = gui.Button("Close")
    close_button.set_on_clicked(vis.close_dialog)
    buttons.add_stretch()
    buttons.add_child(apply_button)
    buttons.add_child(close_button)
    layout.add_child(buttons)
    dialog.add_child(layout)
    vis.show_dialog(dialog)


# --------------------------------------------------------------------------- #
# Object tour video
# --------------------------------------------------------------------------- #
def ease_in_out(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * float(np.clip(t, 0.0, 1.0)))


def rotate_about_axis(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return vector * math.cos(angle) + np.cross(axis, vector) * math.sin(angle) + axis * float(axis @ vector) * (1.0 - math.cos(angle))


def object_category(name: str) -> str:
    """chair_012 -> chair."""
    return name.rsplit("_", 1)[0]


def group_around_category(assembly: SceneAssembly, category: str) -> list[list[str]]:
    """One group per object of `category` (e.g. each table); every other object joins the nearest one on the floor."""
    positions = {}
    for record in assembly.objects:
        center = (record["vertices"].min(axis=0) + record["vertices"].max(axis=0)) / 2.0
        positions[record["name"]] = center - float(center @ assembly.up) * assembly.up
    anchors = [name for name in positions if object_category(name) == category]
    groups: dict[str, list[str]] = {anchor: [anchor] for anchor in anchors}
    for name, position in positions.items():
        if name not in groups:
            groups[min(anchors, key=lambda anchor: float(np.linalg.norm(positions[anchor] - position)))].append(name)
    return [sorted(members) for members in groups.values()]


def add_tour_group(groups: list[list[str]], members: list[str]) -> list[list[str]]:
    """`groups` plus one made of `members`; an object that was already grouped moves to the new group."""
    kept = [[name for name in group if name not in members] for group in groups]
    return [group for group in kept if group] + [list(members)]


def format_tour_groups(groups: list[list[str]]) -> str:
    return ";".join(",".join(group) for group in groups)


def resolve_tour_groups(spec: str | None, assembly: SceneAssembly) -> list[list[str]]:
    """Parse --tour-groups: "a,b;c,d" lists each group, "around:table" builds one group per table."""
    if not spec:
        return []
    names = [record["name"] for record in assembly.objects]
    if spec.startswith("around:"):
        category = spec[len("around:"):]
        categories = sorted({object_category(name) for name in names})
        if category not in categories:
            raise SystemExit(f"No objects of category {category!r}. Choose from: {', '.join(categories)}")
        return group_around_category(assembly, category)
    groups = [[name.strip() for name in part.split(",") if name.strip()] for part in spec.split(";")]
    groups = [group for group in groups if group]
    listed = [name for group in groups for name in group]
    unknown = sorted(set(listed) - set(names))
    if unknown:
        raise SystemExit(f"Unknown object(s) in --tour-groups: {', '.join(unknown)}")
    repeated = sorted({name for name in listed if listed.count(name) > 1})
    if repeated:
        raise SystemExit(f"Object(s) listed in more than one group: {', '.join(repeated)}")
    return groups


def tour_stops(assembly: SceneAssembly, is_visible: Any, groups: list[list[str]] | None = None) -> list[dict[str, Any]]:
    """Centre and radius to frame for each object, from its mesh if shown, else its clean cloud.

    `is_visible(layer_name)` answers whether a layer is currently shown. Raises
    ValueError naming the first object that has neither shown. With `groups`
    (lists of object names) each group is one stop framing all its members, and
    objects in no group are skipped.
    """
    records = {record["name"]: record for record in assembly.objects}
    stops = []
    for index, members in enumerate(groups or [[name] for name in records]):
        clouds, sources = [], []
        for name in members:
            if is_visible(f"{name}/mesh"):
                clouds.append(records[name]["vertices"])
                sources.append("mesh")
            elif is_visible(f"{name}/clean cloud"):
                clouds.append(records[name]["clean_points"])
                sources.append("clean cloud")
            else:
                raise ValueError(f"{name}: neither its mesh nor its clean cloud is visible, so there is nothing to film. Show one of them and try again.")
        points = np.vstack(clouds)
        low, high = points.min(axis=0), points.max(axis=0)
        stop = {"name": f"group_{index + 1}" if groups else members[0], "source": ", ".join(sorted(set(sources))), "center": (low + high) / 2.0, "radius": float(np.linalg.norm(high - low) / 2.0)}
        if groups:
            stop["members"] = list(members)
        stops.append(stop)
    return stops


def order_stops_by_distance(stops: list[dict[str, Any]], start_eye: np.ndarray) -> list[dict[str, Any]]:
    """Visit the object nearest the starting viewpoint first, the farthest last.

    Groups run end to end instead, so a row of sets is filmed in one pass: from
    the group farthest from their common centre, always on to the nearest unvisited.
    """
    if not any("members" in stop for stop in stops):
        return sorted(stops, key=lambda stop: float(np.linalg.norm(np.asarray(stop["center"]) - start_eye)))
    remaining = list(stops)
    centroid = np.mean([stop["center"] for stop in remaining], axis=0)
    ordered = [max(remaining, key=lambda stop: float(np.linalg.norm(stop["center"] - centroid)))]
    remaining = [stop for stop in remaining if stop is not ordered[0]]
    while remaining:
        following = min(remaining, key=lambda stop: float(np.linalg.norm(stop["center"] - ordered[-1]["center"])))
        ordered.append(following)
        remaining = [stop for stop in remaining if stop is not following]
    return ordered


def overview_stop(stops: list[dict[str, Any]]) -> dict[str, Any]:
    """One framing that contains every object."""
    low = np.min([np.asarray(stop["center"]) - stop["radius"] for stop in stops], axis=0)
    high = np.max([np.asarray(stop["center"]) + stop["radius"] for stop in stops], axis=0)
    return {"name": "overview", "source": "all objects", "center": (low + high) / 2.0, "radius": float(np.linalg.norm(high - low) / 2.0)}


def plan_tour(
    stops: list[dict[str, Any]],
    start_eye: np.ndarray,
    start_target: np.ndarray,
    up: np.ndarray,
    fov_degrees: float,
    hold_seconds: float,
    transition_seconds: float,
    fps: float,
    orbit_degrees_per_second: float = 0.0,
    fill: float = 0.75,
    overview: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Camera (eye, target) per frame.

    Opens on a wide shot of every object, then visits each object from the one
    nearest the starting viewpoint to the farthest, holding on each (orbiting if
    asked), and ends back on the wide shot.
    """
    frames: list[tuple[np.ndarray, np.ndarray]] = []
    transition_frames = max(int(round(transition_seconds * fps)), 1)
    hold_frames = max(int(round(hold_seconds * fps)), 1)
    half_fov = math.radians(fov_degrees) / 2.0
    start_eye = np.asarray(start_eye, dtype=np.float64)
    start_target = np.asarray(start_target, dtype=np.float64)

    def glide(eye_from: np.ndarray, target_from: np.ndarray, eye_to: np.ndarray, target_to: np.ndarray) -> None:
        for index in range(transition_frames):
            s = ease_in_out((index + 1) / transition_frames)
            frames.append((eye_from + (eye_to - eye_from) * s, target_from + (target_to - target_from) * s))

    def framing_eye(center: np.ndarray, radius: float, from_eye: np.ndarray, lift: float, fill_fraction: float) -> np.ndarray:
        distance = max(radius, 0.2) / (math.tan(half_fov) * fill_fraction)
        direction = from_eye - center
        horizontal = direction - float(direction @ up) * up
        if np.linalg.norm(horizontal) < 1e-6:
            horizontal = np.array([0.0, 0.0, 1.0]) - float(up[2]) * up
        horizontal /= np.linalg.norm(horizontal)
        direction = horizontal + lift * up
        direction /= np.linalg.norm(direction)
        return center + direction * distance

    def hold(center: np.ndarray, close_eye: np.ndarray, orbit: bool) -> None:
        for index in range(hold_frames):
            angle = math.radians(orbit_degrees_per_second) * index / fps if orbit else 0.0
            offset = rotate_about_axis(close_eye - center, up, angle) if angle else close_eye - center
            frames.append((center + offset, center))

    eye, target = start_eye, start_target
    wide: tuple[np.ndarray, np.ndarray] | None = None
    if overview and stops:
        wide_stop = overview_stop(stops)
        wide_center = np.asarray(wide_stop["center"], dtype=np.float64)
        wide_eye = framing_eye(wide_center, wide_stop["radius"], start_eye, 0.5, 0.85)
        glide(eye, target, wide_eye, wide_center)
        hold(wide_center, wide_eye, orbit=False)
        wide = (wide_eye, wide_center)
        eye, target = frames[-1]

    for stop in order_stops_by_distance(stops, start_eye):
        center = np.asarray(stop["center"], dtype=np.float64)
        close_eye = framing_eye(center, stop["radius"], eye, 0.35, fill)
        glide(eye, target, close_eye, center)
        hold(center, close_eye, orbit=bool(orbit_degrees_per_second))
        eye, target = frames[-1]

    final_eye, final_target = wide if wide is not None else (start_eye, start_target)
    glide(eye, target, final_eye, final_target)
    return frames


def write_video(frames: list[np.ndarray], output: Path, fps: float) -> Path:
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise ImportError("imageio and imageio-ffmpeg are needed to write videos: pip install imageio imageio-ffmpeg") from exc
    output.parent.mkdir(parents=True, exist_ok=True)
    # The window's 3D area can change size while recording (a dialog closing, the panel
    # toggling), so crop every frame to the smallest common size; yuv420p also needs even dimensions.
    height = min(frame.shape[0] for frame in frames)
    width = min(frame.shape[1] for frame in frames)
    height, width = height - height % 2, width - width % 2
    with imageio.get_writer(str(output), fps=fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(np.ascontiguousarray(frame[:height, :width, :3]))
    return output


def current_camera(vis: Any, assembly: SceneAssembly) -> tuple[np.ndarray, np.ndarray]:
    """Eye and a target on the view ray at the scene centre's depth."""
    model = np.asarray(vis.scene.camera.get_model_matrix(), dtype=np.float64)
    eye = model[:3, 3]
    forward = -model[:3, 2]
    forward /= np.linalg.norm(forward)
    depth = max(float((assembly.center - eye) @ forward), 0.5)
    return eye, eye + forward * depth


class TourRecorder:
    """Drives the camera along a planned path inside the window and captures every frame.

    With no `output` the path only plays back on screen and nothing is kept.

    Frames are chained through the GUI's main-thread queue rather than O3DVisualizer's
    animation mode, because animation mode hides every geometry not stamped with the
    current animation time.
    """

    def __init__(self, vis: Any, assembly: SceneAssembly, frames: list[tuple[np.ndarray, np.ndarray]], fps: float, output: Path | None, settings: dict[str, Any] | None = None):
        self.vis, self.assembly, self.frames, self.fps, self.output = vis, assembly, frames, fps, output
        self.settings = dict(settings or {})
        self.captured: list[np.ndarray] = []
        self.index = 0
        self.done = False
        self.error: str | None = None
        self.start_eye, self.start_target = current_camera(vis, assembly)
        self.started_at = time_module.monotonic()

    def start(self) -> None:
        self.step()

    def step(self) -> None:
        if self.done:
            return
        if self.index >= len(self.frames):
            self.finish()
            return
        eye, target = self.frames[self.index]
        self.vis.scene.camera.look_at(target.astype(np.float32), eye.astype(np.float32), self.assembly.up.astype(np.float32))
        self.vis.post_redraw()
        self.vis.scene.scene.render_to_image(self.capture)

    def capture(self, image: Any) -> None:
        if self.done:
            return
        if self.output is not None:
            self.captured.append(np.asarray(image).copy())
        self.index += 1
        o3d = import_open3d()
        o3d.visualization.gui.Application.instance.post_to_main_thread(self.vis, self.step)

    def finish(self) -> None:
        self.done = True
        vis = self.vis
        vis.scene.camera.look_at(self.start_target.astype(np.float32), self.start_eye.astype(np.float32), self.assembly.up.astype(np.float32))
        vis.post_redraw()
        if self.output is None:
            return
        if not self.captured:
            self.error = "No frames were captured"
            vis.show_message_box("Record object tour", self.error)
            return
        try:
            write_video(self.captured, self.output, self.fps)
        except Exception as exc:  # noqa: BLE001 - report encoder problems in the window
            self.error = str(exc)
            vis.show_message_box("Record object tour", f"Could not write the video: {exc}")
            return
        seconds = time_module.monotonic() - self.started_at
        self.settings.update({"frames": len(self.captured), "frame_size": list(self.captured[0].shape[:2][::-1]), "recording_seconds": round(seconds, 1)})
        write_json(tour_settings_path(self.output), self.settings)
        print(f"[Done] Object tour video: {self.output} ({len(self.captured)} frames, {seconds:.0f} s)")
        vis.show_message_box("Record object tour", f"Wrote {len(self.captured)} frames to\n{self.output}\nSettings saved next to it as {tour_settings_path(self.output).name}")


def tour_settings_path(output: Path) -> Path:
    return output.with_suffix(".settings.json")


def tour_settings(assembly: SceneAssembly, args: argparse.Namespace, stops: list[dict[str, Any]], start_eye: np.ndarray, hold: float, transition: float, fps: float, orbit: float, output: Path, visible_layers: list[str]) -> dict[str, Any]:
    """Everything needed to understand or reproduce a tour video."""
    return {
        "output": str(output),
        "dataset": args.dataset,
        "frame": assembly.frame,
        "hold_seconds": hold,
        "transition_seconds": transition,
        "fps": fps,
        "orbit_degrees_per_second": orbit,
        "visit_order": [stop["name"] for stop in order_stops_by_distance(stops, start_eye)],
        "framed_by": {stop["name"]: stop["source"] for stop in stops},
        "groups": {stop["name"]: stop["members"] for stop in stops if "members" in stop},
        "visible_layers": visible_layers,
        "point_size": args.point_size,
        "mesh_anchoring": assembly.info.get("mesh_anchoring"),
        "object_removal_cloud": args.object_removal_cloud,
        "object_removal_radius": args.object_removal_radius,
        "scene_source": args.scene_source,
        "background": list(args.background),
        "lighting": dict(assembly.info.get("lighting") or lighting_from_args(args)),
        "start_eye": [float(v) for v in start_eye],
    }


def default_tour_output(args: argparse.Namespace) -> Path:
    return DATA_ROOT / args.dataset / args.segments_dir / "hybrid_scene" / "viewer_tour.mp4"


def layer_is_visible(vis: Any, name: str) -> bool:
    try:
        return bool(vis.get_geometry(name).is_visible)
    except Exception:  # noqa: BLE001 - layer absent
        return False


def start_tour_recording(vis: Any, assembly: SceneAssembly, args: argparse.Namespace, hold: float, transition: float, fps: float, orbit: float, output: Path) -> TourRecorder:
    """Validate, plan, and begin recording; raises ValueError when an object has nothing visible to film."""
    def is_visible(name: str) -> bool:
        return layer_is_visible(vis, name)

    stops = tour_stops(assembly, is_visible, assembly.info.get("tour_groups"))
    eye, target = current_camera(vis, assembly)
    fov = float(vis.scene.camera.get_field_of_view())
    frames = plan_tour(stops, eye, target, assembly.up, fov, hold, transition, fps, orbit_degrees_per_second=orbit)
    visible_layers = [layer.name for layer in assembly.layers if is_visible(layer.name)]
    settings = tour_settings(assembly, args, stops, eye, hold, transition, fps, orbit, output, visible_layers)
    settings["point_size"] = float(vis.point_size)
    recorder = TourRecorder(vis, assembly, frames, fps, output, settings)
    recorder.start()
    return recorder


def start_group_spin(vis: Any, assembly: SceneAssembly, members: list[str]) -> TourRecorder:
    """Fly to one group, orbit it once on screen, and fly back; nothing is recorded."""
    stops = tour_stops(assembly, lambda name: layer_is_visible(vis, name), [members])
    eye, target = current_camera(vis, assembly)
    fov = float(vis.scene.camera.get_field_of_view())
    frames = plan_tour(stops, eye, target, assembly.up, fov, GROUP_TOUR_HOLD_SECONDS, 1.0, 30.0, orbit_degrees_per_second=60.0, overview=False)
    recorder = TourRecorder(vis, assembly, frames, 30.0, None)
    recorder.start()
    return recorder


def show_groups_dialog(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    em = 14
    dialog = gui.Dialog("Group objects")
    layout = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    layout.add_child(gui.Label("Tick objects and press Add group, or build the groups automatically."))
    layout.add_child(gui.Label("Once groups exist, Record object tour orbits each group and skips objects in no group."))

    names = [record["name"] for record in assembly.objects]
    checks = {name: gui.Checkbox(name) for name in names}
    grid = gui.VGrid(4, 0.25 * em)
    for check in checks.values():
        grid.add_child(check)
    layout.add_child(grid)

    list_view = gui.ListView()
    list_view.set_max_visible_items(8)
    layout.add_child(list_view)
    status = gui.Label("")
    layout.add_child(status)

    def refresh(groups: list[list[str]]) -> None:
        assembly.info["tour_groups"] = groups
        list_view.set_items([f"group_{index + 1}: {', '.join(group)}" for index, group in enumerate(groups)])
        for check in checks.values():
            check.checked = False
        status.text = f"{len(groups)} groups, {len(names) - sum(len(group) for group in groups)} objects in no group"
        print(f'[Groups] --tour-groups "{format_tour_groups(groups)}"')
        vis.post_redraw()

    def groups_now() -> list[list[str]]:
        return assembly.info.get("tour_groups") or []

    def on_add() -> None:
        members = [name for name, check in checks.items() if check.checked]
        if not members:
            status.text = "Tick at least one object first."
            return
        refresh(add_tour_group(groups_now(), members))

    def selected_group() -> int | None:
        index = list_view.selected_index
        if not 0 <= index < len(groups_now()):
            status.text = "Select a group in the list first."
            return None
        return index

    def on_remove() -> None:
        index = selected_group()
        if index is not None:
            refresh([group for position, group in enumerate(groups_now()) if position != index])

    def on_spin() -> None:
        index = selected_group()
        if index is None:
            return
        try:
            recorder = start_group_spin(vis, assembly, groups_now()[index])
        except ValueError as exc:
            status.text = str(exc)
            return
        assembly.info["tour_recorder"] = recorder
        vis.close_dialog()

    categories = sorted({object_category(name) for name in names})
    auto_row = gui.Horiz(0.5 * em)
    auto_row.add_child(gui.Label("One group per"))
    category_combo = gui.Combobox()
    for category in categories:
        category_combo.add_item(category)
    category_combo.selected_text = min(categories, key=lambda category: sum(object_category(name) == category for name in names))
    auto_row.add_child(category_combo)
    auto_row.add_child(gui.Label("with every other object joining the nearest"))
    auto_button = gui.Button("Auto-group")
    auto_button.set_on_clicked(lambda: refresh(group_around_category(assembly, category_combo.selected_text)))
    auto_row.add_child(auto_button)
    layout.add_child(auto_row)

    buttons = gui.Horiz(0.5 * em)
    for label, callback in (("Add group", on_add), ("Remove selected", on_remove), ("Clear all", lambda: refresh([])), ("Spin around selected", on_spin), ("Close", vis.close_dialog)):
        button = gui.Button(label)
        button.set_on_clicked(callback)
        buttons.add_child(button)
    layout.add_child(buttons)
    dialog.add_child(layout)
    list_view.set_items([f"group_{index + 1}: {', '.join(group)}" for index, group in enumerate(groups_now())])
    vis.show_dialog(dialog)


def show_tour_dialog(vis: Any, assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    em = 14
    groups = assembly.info.get("tour_groups")
    dialog = gui.Dialog("Record object tour")
    layout = gui.Vert(0.5 * em, gui.Margins(em, em, em, em))
    if groups:
        layout.add_child(gui.Label(f"Films whatever is visible now: a wide shot of all objects, then an orbit of each of the {len(groups)} groups"))
        layout.add_child(gui.Label("from one end of the scene to the other, then back to the wide shot. Objects in no group are skipped."))
    else:
        layout.add_child(gui.Label("Films whatever is visible now: a wide shot of all objects, then each object"))
        layout.add_child(gui.Label("from nearest to farthest from this viewpoint, then back to the wide shot."))
    layout.add_child(gui.Label("Each object needs its mesh or its clean cloud shown. Leave the mouse alone while recording."))

    def number_row(label: str, value: float, decimals: int = 1) -> Any:
        row = gui.Horiz(0.5 * em)
        row.add_child(gui.Label(label))
        edit = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        edit.decimal_precision = decimals
        edit.double_value = value
        row.add_child(edit)
        layout.add_child(row)
        return edit

    hold = number_row("Hold per group (s)" if groups else "Hold per object (s)", GROUP_TOUR_HOLD_SECONDS if groups else 1.0)
    transition = number_row("Transition (s)", 1.0)
    fps = number_row("Frames per second", 30.0, 0)
    orbit = number_row("Orbit speed during hold (degrees per second, 0 = still)", 60.0, 0)
    path_row = gui.Horiz(0.5 * em)
    path_row.add_child(gui.Label("Output"))
    path_edit = gui.TextEdit()
    path_edit.text_value = str(default_tour_output(args).with_name("viewer_group_tour.mp4") if groups else default_tour_output(args))
    path_row.add_child(path_edit)
    layout.add_child(path_row)
    status = gui.Label("")
    layout.add_child(status)

    def on_start() -> None:
        try:
            recorder = start_tour_recording(vis, assembly, args, hold.double_value, transition.double_value, max(fps.double_value, 1.0), orbit.double_value, Path(path_edit.text_value))
        except ValueError as exc:
            status.text = str(exc)
            vis.show_message_box("Record object tour", str(exc))
            return
        assembly.info["tour_recorder"] = recorder
        vis.close_dialog()

    buttons = gui.Horiz(0.5 * em)
    start_button = gui.Button("Start")
    start_button.set_on_clicked(on_start)
    close_button = gui.Button("Close")
    close_button.set_on_clicked(vis.close_dialog)
    buttons.add_stretch()
    buttons.add_child(start_button)
    buttons.add_child(close_button)
    layout.add_child(buttons)
    dialog.add_child(layout)
    vis.show_dialog(dialog)


def render_tour_windowed(assembly: SceneAssembly, args: argparse.Namespace) -> Path:
    """Tour video recorded through a real window (macOS has no offscreen renderer)."""
    o3d = import_open3d()
    gui = o3d.visualization.gui
    app = gui.Application.instance
    app.initialize()
    vis = o3d.visualization.O3DVisualizer(f"Real2Sim tour: {args.dataset}", args.width, args.height)
    populate_visualizer(vis, assembly, args)
    vis.show_settings = False
    app.add_window(vis)
    for _ in range(30):
        app.run_one_tick()
    output = Path(args.tour)
    recorder = start_tour_recording(vis, assembly, args, args.tour_hold, args.tour_transition, args.tour_fps, args.tour_orbit, output)
    ticks = 0
    limit = int(len(recorder.frames) * 50 + 2000)
    while not recorder.done and ticks < limit:
        app.run_one_tick()
        ticks += 1
    for _ in range(5):
        app.run_one_tick()
    vis.close()
    app.run_one_tick()
    if recorder.error:
        raise RuntimeError(recorder.error)
    if not recorder.done:
        raise RuntimeError(f"Tour recording did not finish ({len(recorder.captured)} of {len(recorder.frames)} frames)")
    return output


def render_tour_offscreen(assembly: SceneAssembly, args: argparse.Namespace) -> Path:
    """Headless tour video (Linux only; macOS builds have no offscreen renderer)."""
    o3d = import_open3d()
    rendering = o3d.visualization.rendering
    if sys.platform == "darwin":
        return render_tour_windowed(assembly, args)
    visible = {layer.name for layer in assembly.layers if layer.visible}
    stops = tour_stops(assembly, lambda name: name in visible, assembly.info.get("tour_groups"))
    eye, target, up = default_camera(assembly, args)
    frames = plan_tour(stops, eye, target, up, float(args.fov), args.tour_hold, args.tour_transition, args.tour_fps, orbit_degrees_per_second=args.tour_orbit)
    renderer = rendering.OffscreenRenderer(args.width, args.height)
    scene = renderer.scene
    scene.set_background(np.array(args.background, dtype=np.float32))
    lighting = lighting_from_args(args)
    scene.scene.set_sun_light(SUN_DIRECTION, [1.0, 1.0, 1.0], float(lighting["sun_intensity"]))
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(float(lighting["ibl_intensity"]))
    tint = [float(lighting["mesh_brightness"])] * 3 + [1.0]
    for layer in assembly.layers:
        if not layer.visible:
            continue
        if layer.kind == "model":
            for material in layer.geometry.materials:
                material.base_color = tint
            scene.add_model(layer.name, layer.geometry)
        else:
            if layer.material is not None and layer.material.shader == "defaultUnlit":
                layer.material.point_size = float(args.point_size)
            elif layer.group == "mesh" and layer.material is not None:
                layer.material.base_color = tint
            scene.add_geometry(layer.name, layer.geometry, layer.material)
    if assembly.frame == "leveled" and not args.no_ground:
        scene.show_ground_plane(True, rendering.Scene.GroundPlane.XZ)
    scene.show_axes(not args.no_axes)
    images = []
    for frame_eye, frame_target in frames:
        renderer.setup_camera(float(args.fov), frame_target, frame_eye, up)
        images.append(np.asarray(renderer.render_to_image()).copy())
    output = write_video(images, Path(args.tour), args.tour_fps)
    settings = tour_settings(assembly, args, stops, eye, args.tour_hold, args.tour_transition, args.tour_fps, args.tour_orbit, output, sorted(visible))
    settings.update({"frames": len(images), "frame_size": [args.width, args.height]})
    write_json(tour_settings_path(output), settings)
    return output


def run_viewer(assembly: SceneAssembly, args: argparse.Namespace) -> None:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    app = gui.Application.instance
    app.initialize()
    vis = o3d.visualization.O3DVisualizer(f"Real2Sim: {args.dataset} [{args.frame}]", args.width, args.height)
    populate_visualizer(vis, assembly, args)

    def toggle_group(group: str):
        def action(visualizer: Any) -> None:
            names = [layer.name for layer in assembly.layers if layer.group == group]
            if not names:
                return
            # The geometry list is the source of truth; flip the group to the opposite of its first member.
            show = not visualizer.get_geometry(names[0]).is_visible
            for name in names:
                visualizer.show_geometry(name, show)
            visualizer.post_redraw()

        return action

    vis.add_action("toggle labels", lambda visualizer: toggle_labels(visualizer, assembly))
    vis.add_action("toggle wireframe", lambda visualizer: toggle_wireframe(visualizer, assembly))
    for group in ALL_GROUPS:
        if group != "wire" and any(layer.group == group for layer in assembly.layers):
            vis.add_action(f"toggle {group}", toggle_group(group))
    vis.add_action("Object removal...", lambda visualizer: show_removal_dialog(visualizer, assembly, args))
    vis.add_action("Mesh anchoring...", lambda visualizer: show_anchoring_dialog(visualizer, assembly, args))
    vis.add_action("Lighting...", lambda visualizer: show_lighting_dialog(visualizer, assembly, args))
    vis.add_action("Group objects...", lambda visualizer: show_groups_dialog(visualizer, assembly, args))
    vis.add_action("Record object tour...", lambda visualizer: show_tour_dialog(visualizer, assembly, args))
    app.add_window(vis)
    app.run()


def render_snapshot(assembly: SceneAssembly, args: argparse.Namespace) -> Path:
    o3d = import_open3d()
    rendering = o3d.visualization.rendering
    output = Path(args.snapshot)
    output.parent.mkdir(parents=True, exist_ok=True)
    eye, target, up = default_camera(assembly, args)
    if sys.platform == "darwin":
        # Open3D's macOS builds have no EGL headless backend, and a failed OffscreenRenderer
        # attempt leaves the engine unusable for windows too, so decide up front.
        print("[Info] Offscreen rendering is not available on macOS; capturing from a window")
        return render_snapshot_windowed(assembly, args, output)
    renderer = rendering.OffscreenRenderer(args.width, args.height)

    scene = renderer.scene
    scene.set_background(np.array(args.background, dtype=np.float32))
    lighting = lighting_from_args(args)
    scene.scene.set_sun_light(SUN_DIRECTION, [1.0, 1.0, 1.0], float(lighting["sun_intensity"]))
    scene.scene.enable_sun_light(True)
    scene.scene.set_indirect_light_intensity(float(lighting["ibl_intensity"]))
    tint = [float(lighting["mesh_brightness"])] * 3 + [1.0]
    for layer in assembly.layers:
        if not layer.visible:
            continue
        if layer.kind == "model":
            for material in layer.geometry.materials:
                material.base_color = tint
            scene.add_model(layer.name, layer.geometry)
        else:
            if layer.material is not None and layer.material.shader == "defaultUnlit":
                layer.material.point_size = float(args.point_size)
            elif layer.group == "mesh" and layer.material is not None:
                layer.material.base_color = tint
            scene.add_geometry(layer.name, layer.geometry, layer.material)
    if assembly.frame == "leveled" and not args.no_ground:
        scene.show_ground_plane(True, rendering.Scene.GroundPlane.XZ)
    scene.show_axes(not args.no_axes)
    renderer.setup_camera(float(args.fov), target, eye, up)
    image = renderer.render_to_image()
    o3d.io.write_image(str(output), image)
    return output


def render_snapshot_windowed(assembly: SceneAssembly, args: argparse.Namespace, output: Path) -> Path:
    o3d = import_open3d()
    gui = o3d.visualization.gui
    app = gui.Application.instance
    app.initialize()
    vis = o3d.visualization.O3DVisualizer(f"Real2Sim snapshot: {args.dataset}", args.width, args.height)
    populate_visualizer(vis, assembly, args)
    vis.show_settings = False
    app.add_window(vis)
    # The export is deferred to a later frame, so keep ticking the event loop until the
    # file lands (or give up after a bound) before closing the window.
    for _ in range(30):
        app.run_one_tick()
    vis.post_redraw()
    vis.export_current_image(str(output))
    for _ in range(600):
        vis.post_redraw()
        app.run_one_tick()
        if output.exists() and output.stat().st_size > 0:
            break
    vis.close()
    app.run_one_tick()
    if not output.exists():
        raise RuntimeError(f"Open3D did not write {output}; try a larger --width/--height or run on Linux for offscreen rendering")
    return output


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_groups(raw: str | None) -> set[str]:
    if not raw:
        return set()
    groups = {item.strip() for item in raw.split(",") if item.strip()}
    unknown = groups - set(ALL_GROUPS)
    if unknown:
        raise SystemExit(f"Unknown layer group(s): {', '.join(sorted(unknown))}. Choose from: {', '.join(ALL_GROUPS)}")
    return groups


def print_layers(assembly: SceneAssembly) -> None:
    print(f"[Scene] {assembly.info['dataset']} frame={assembly.frame} up={assembly.info['up_axis']}")
    print(f"[Scene] bounds min={np.round(assembly.bounds_min, 3).tolist()} max={np.round(assembly.bounds_max, 3).tolist()}")
    print(f"[Scene] DA3 points {assembly.info['scene_points']} -> kept {assembly.info['scene_points_kept']} after object removal")
    for layer in assembly.layers:
        flag = "on " if layer.visible else "off"
        extra = " ".join(f"{key}={value}" for key, value in layer.stats.items() if value is not None)
        print(f"  [{flag}] {layer.group:<10} {layer.name:<40} {extra}")
    for item in assembly.info["objects"]:
        tape = f" tape={item['measured_height']:.3f}" if item.get("measured_height") is not None else ""
        print(
            f"[Object] {item['name']}: mesh h={item['mesh_height']:.3f} cloud h={item['cloud_height']:.3f}{tape} "
            f"mesh bottom={item['mesh_bottom_height']:+.4f} cloud bottom={item['cloud_bottom_height']:+.4f} m"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Open3D viewer for a dataset's DA3 scene, object clouds, and metric-aligned meshes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--da3-dataset", default=None, help="Dataset whose da3_outputs (scene.glb, cache) to use; defaults to this dataset, or its <base> for a <base>__<variant> ablation folder")
    parser.add_argument("--placements-json", default=None, help="Placement JSON; defaults to <segments-dir>/metric_alignment/placements.json")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to show")
    parser.add_argument("--hide-objects", default=None, help="Comma-separated object names to leave out of the view (no mesh, cloud or label); unlike dropping them from --objects, their points are still carved out of the background cloud")
    parser.add_argument("--frame",choices=("leveled", "scene-glb", "da3-world"), default="leveled", help="Display coordinate frame")
    parser.add_argument("--show", default=None, help="Comma-separated layer groups to make visible on top of the defaults")
    parser.add_argument("--hide", default=None, help="Comma-separated layer groups to hide")
    parser.add_argument("--only", default=None, help="Comma-separated layer groups; show exactly these")
    parser.add_argument("--list", action="store_true", help="Print the assembled layers and object summaries, then exit without opening a window")
    parser.add_argument("--snapshot", default=None, help="Render one PNG to this path instead of opening the viewer")
    parser.add_argument("--tour", default=None, help="Render an object tour MP4 to this path instead of opening the viewer (headless on Linux; through a brief window on macOS)")
    parser.add_argument("--tour-groups", default=None, help='Film groups of objects instead of single objects: "a,b;c,d" lists each group, "around:table" makes one group per table with every other object joining the nearest. Objects in no group are skipped. Also the starting groups under Actions > Group objects')
    parser.add_argument("--tour-hold", type=float, default=None, help="Seconds to hold on each stop in the tour; defaults to 1, or 6 with --tour-groups (one full turn at the default orbit speed)")
    parser.add_argument("--tour-transition", type=float, default=1.0, help="Seconds to glide between objects in the tour")
    parser.add_argument("--tour-fps", type=float, default=30.0, help="Tour video frame rate")
    parser.add_argument("--tour-orbit", type=float, default=60.0, help="Orbit speed around each object during its hold, in degrees per second (0 = still)")
    parser.add_argument(
        "--scene-source",
        choices=("scene-glb", "da3-cache"),
        default="scene-glb",
        help="Background cloud: DA3's scene.glb export, or every depth pixel in the DA3 cache (denser; coloured from the photos when present, else from scene.glb)",
    )
    parser.add_argument("--scene-conf-percentile", type=float, default=0.0, help="da3-cache only: drop pixels below this DA3 confidence percentile")
    parser.add_argument("--max-scene-points", type=int, default=0, help="da3-cache only: cap on background points (0 = keep all)")
    parser.add_argument("--flat-meshes", action="store_true", help="Draw meshes in their object colour instead of their texture")
    parser.add_argument("--mesh-max-triangles", type=int, default=60_000, help="Simplify each mesh to at most this many triangles before drawing (0 = full meshes; full SAM 3D rooms draw black on macOS)")
    parser.add_argument("--lighting", choices=tuple(LIGHTING_PROFILES), default="default", help="Mesh lighting profile; adjustable in the viewer under Actions > Lighting")
    parser.add_argument("--sun-intensity", type=float, default=None, help="Override the profile's sun intensity")
    parser.add_argument("--ibl-intensity", type=float, default=None, help="Override the profile's environment light intensity")
    parser.add_argument("--mesh-brightness", type=float, default=None, help="Override the profile's mesh colour multiplier")
    parser.add_argument("--no-labels", action="store_true", help="Do not draw per-object text labels")
    parser.add_argument("--no-axes", action="store_true", help="Hide the world axes")
    parser.add_argument("--no-ground", action="store_true", help="Hide Open3D's ground grid (the support-plane grid is the 'planes' layer group)")
    parser.add_argument("--point-size", type=float, default=1.0, help="Point size in pixels for all point clouds; values below 1 are allowed (the viewer's slider only goes down to 1)")
    parser.add_argument("--line-width", type=float, default=1.5, help="Line width for boxes, planes and frustums")
    parser.add_argument("--camera-scale", type=float, default=0.15, help="Depth of the drawn DA3 camera frustums, in meters")
    parser.add_argument("--view-camera", type=int, default=0, help="Index of the DA3 photo whose position the initial viewpoint starts from")
    parser.add_argument("--camera-distance", type=float, default=1.3, help="Initial eye distance from the objects as a multiple of that photo's distance")
    parser.add_argument("--fov", type=float, default=55.0, help="Vertical field of view in degrees")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--background", type=float, nargs=4, default=(0.22, 0.22, 0.24, 1.0), metavar=("R", "G", "B", "A"), help="Background colour (dark grey)")

    placement = parser.add_argument_group("mesh placement (same meaning and defaults as export_hybrid_scene_glb.py)")
    placement.add_argument("--placement-source", choices=("support-anchor", "final"), default="support-anchor")
    placement.add_argument("--mesh-orientation-mode", choices=("viewer-upright", "placement"), default="viewer-upright")
    placement.add_argument(
        "--mesh-anchor-source",
        choices=ANCHORING_MODES,
        default="object-display-base",
        help="Where each mesh base goes: the displayed cloud's base, the alignment placement, or snapped onto the support plane (viewer only). Adjustable under Actions > Mesh anchoring",
    )
    placement.add_argument("--mesh-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Semantic up axis of metric_aligned meshes")
    placement.add_argument("--viewer-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Up axis of the leveled frame")
    placement.add_argument("--no-zero-support-height", dest="zero_support_height", action="store_false", help="Leveled frame: keep the support plane at its original height")
    placement.set_defaults(zero_support_height=True)
    placement.add_argument("--object-removal-cloud", choices=("clean", "raw"), default="clean")
    placement.add_argument("--object-removal-radius", type=float, default=0.04, help="Metres; 0 disables removal. Adjustable in the viewer under Actions > Object removal")
    placement.add_argument("--object-removal-bbox-padding", type=float, default=0.08)
    placement.add_argument("--object-removal-keep-surfaces", type=float, default=0.0, metavar="BAND",
                           help="Metres; 0 = off. Inside the removal radius, keep points within BAND of the local ground or of a large vertical plane (walls), so a large radius does not eat the floor")
    placement.add_argument("--object-removal-surface-radius", type=float, default=0.04,
                           help="With --object-removal-keep-surfaces: ground and wall points closer than this to an object are still removed")
    placement.add_argument("--keep-object-points", action="store_true", help="Do not carve object points out of the background cloud")
    placement.add_argument("--object-base-percentile", type=float, default=1.0)
    placement.add_argument("--object-base-band", type=float, default=0.06)
    placement.add_argument("--min-object-base-points", type=int, default=32)
    # Only used if scene.glb lacks the hf_alignment metadata and the exporter falls back to the DA3 cache.
    placement.add_argument("--max-scene-points-per-view", type=int, default=120_000, help=argparse.SUPPRESS)
    return parser


def resolve_visible_groups(args: argparse.Namespace) -> set[str]:
    if args.only:
        return parse_groups(args.only)
    visible = set(DEFAULT_VISIBLE)
    visible |= parse_groups(args.show)
    visible -= parse_groups(args.hide)
    return visible


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.visible_groups = resolve_visible_groups(args)
    assembly = assemble_scene(args)
    assembly.info["tour_groups"] = resolve_tour_groups(args.tour_groups, assembly)
    if args.tour_hold is None:
        args.tour_hold = GROUP_TOUR_HOLD_SECONDS if assembly.info["tour_groups"] else 1.0
    print_layers(assembly)
    for index, group in enumerate(assembly.info["tour_groups"]):
        print(f"[Group] group_{index + 1}: {', '.join(group)}")
    if args.list:
        return
    if args.snapshot:
        output = render_snapshot(assembly, args)
        print(f"[Done] Snapshot: {output}")
        return
    if args.tour:
        output = render_tour_offscreen(assembly, args)
        print(f"[Done] Object tour video: {output}")
        return
    run_viewer(assembly, args)


if __name__ == "__main__":
    main()
