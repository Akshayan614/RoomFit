#!/usr/bin/env python3
"""
Export a hybrid DA3 scene GLB with selected DA3 object points replaced by
metric-aligned TRELLIS meshes.

Examples:
    python export_hybrid_scene_glb.py \
        --dataset perch_plant \
        --objects plant_001,plant_002,plant_003
"""

from __future__ import annotations

import argparse
import os
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points
DA3_CACHE_NAME = "da3_output.npz"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def parse_object_filter(raw_objects: str | None) -> set[str] | None:
    if raw_objects is None:
        return None
    names = {item.strip() for item in raw_objects.split(",") if item.strip()}
    return names or None


def sample_indices(length: int, max_count: int) -> np.ndarray:
    if max_count <= 0 or length <= max_count:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, max_count).astype(np.int64)


def axis_to_vector(axis: str) -> np.ndarray:
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[1:] if axis.startswith("-") else axis
    vectors = {
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    if name not in vectors:
        raise ValueError(f"Unknown axis: {axis}")
    return sign * vectors[name]


def mesh_frame_for_up_axis(up_axis: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    up = axis_to_vector(up_axis)
    for candidate in ("x", "z", "y"):
        ref = axis_to_vector(candidate)
        if abs(float(np.dot(ref, up))) < 0.5:
            break
    ref = ref - float(np.dot(ref, up)) * up
    ref /= np.linalg.norm(ref)
    third = np.cross(ref, up)
    third /= np.linalg.norm(third)
    return ref, up, third


def set_axis_coordinate(point: np.ndarray, axis: np.ndarray, value: float) -> np.ndarray:
    return point + (value - float(point @ axis)) * axis


def rotation_matrix_between_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if np.isclose(dot, 1.0):
        return np.eye(3, dtype=np.float64)
    if np.isclose(dot, -1.0):
        # Opposite vectors have infinitely many rotations between them; choose a
        # stable perpendicular axis so repeated exports are deterministic.
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(source, helper))) > 0.9:
            helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        return trimesh.transformations.rotation_matrix(np.pi, axis)[:3, :3]
    axis = np.cross(source, target)
    axis /= np.linalg.norm(axis)
    angle = float(np.arccos(dot))
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def extrinsic_to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    if extrinsic.shape == (4, 4):
        return extrinsic.astype(np.float64)
    if extrinsic.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3, :] = extrinsic
        return full
    raise ValueError(f"Unsupported extrinsic shape: {extrinsic.shape}")


def import_open3d() -> Any:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "open3d is required for hybrid scene object-point removal. Install it with:\n"
            "  python scripts/install.py --stage runtime"
        ) from exc
    return o3d


def resolve_default_placements(dataset_dir: Path, segments_dir: Path, raw_path: str | None) -> Path:
    if raw_path:
        return Path(raw_path)
    return segments_dir / "metric_alignment" / "placements.json"


def resolve_default_output(segments_dir: Path, raw_path: str | None) -> Path:
    if raw_path:
        return Path(raw_path)
    return segments_dir / "hybrid_scene" / "scene_with_metric_meshes.glb"


def resolve_manifest_output(output_path: Path, default_output_path: Path) -> Path:
    if output_path == default_output_path:
        return output_path.parent / "manifest.json"
    return output_path.with_name(f"{output_path.stem}_manifest.json")


def load_image_rgb(path: str | Path) -> np.ndarray:
    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(f"DA3 source image not found: {image_path}")
    return np.asarray(Image.open(image_path).convert("RGB"))


def load_da3_scene_glb(dataset_dir: Path) -> trimesh.Scene:
    scene_path = dataset_dir / "da3_outputs" / "scene.glb"
    if not scene_path.exists():
        raise FileNotFoundError(f"DA3 scene GLB not found: {scene_path}")
    return trimesh.load(scene_path, force="scene")


def jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def load_da3_scene_glb_points(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    scene_path = dataset_dir / "da3_outputs" / "scene.glb"
    scene = load_da3_scene_glb(dataset_dir)
    for node_name in scene.graph.nodes_geometry:
        node_transform, name = scene.graph[node_name]
        geometry = scene.geometry[name]
        if isinstance(geometry, trimesh.points.PointCloud):
            cloud = geometry.copy()
            cloud.apply_transform(node_transform)
            points = np.asarray(cloud.vertices, dtype=np.float64)
            colors = np.asarray(cloud.colors if cloud.colors is not None else [], dtype=np.uint8)
            if colors.ndim != 2 or len(colors) != len(points):
                colors = np.full((len(points), 4), 255, dtype=np.uint8)
            if colors.shape[1] == 3:
                colors = np.concatenate([colors, np.full((len(colors), 1), 255, dtype=np.uint8)], axis=1)
            return points, colors[:, :3], {
                "scene_glb": str(scene_path),
                "source_geometry": name,
                "source_node": node_name,
                "points_after_global_sample": int(len(points)),
                "metadata": jsonable(scene.metadata),
                "camera_transform": jsonable(scene.camera_transform),
            }
    raise ValueError(f"No PointCloud geometry found in {scene_path}")


def reconstruct_colored_da3_scene(dataset_dir: Path, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cache_path = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if not cache_path.exists():
        raise FileNotFoundError(f"DA3 cache not found: {cache_path}")

    data = np.load(cache_path, allow_pickle=True)
    depth = data["depth"]
    intrinsics = data["intrinsics"]
    extrinsics = data["extrinsics"]
    conf = data["conf"] if "conf" in data.files else None
    image_files = data["image_files"] if "image_files" in data.files else None
    if image_files is None:
        raise ValueError(f"{cache_path} does not contain image_files; cannot color scene points")

    scene_points = []
    scene_colors = []
    view_stats = []
    for view_index in range(depth.shape[0]):
        current_depth = depth[view_index]
        image = load_image_rgb(str(image_files[view_index]))
        valid = np.isfinite(current_depth) & (current_depth > 0)
        conf_threshold = None
        if conf is not None and np.size(conf) and conf[view_index].shape == current_depth.shape:
            finite_conf = conf[view_index][np.isfinite(conf[view_index])]
            if len(finite_conf):
                conf_threshold = float(np.percentile(finite_conf, args.scene_conf_percentile))
                valid &= conf[view_index] >= conf_threshold

        ys, xs = np.where(valid)
        num_valid = int(len(xs))
        chosen = sample_indices(num_valid, args.max_scene_points_per_view)
        ys, xs = ys[chosen], xs[chosen]
        z = current_depth[ys, xs].astype(np.float64)
        fx, fy = float(intrinsics[view_index, 0, 0]), float(intrinsics[view_index, 1, 1])
        cx, cy = float(intrinsics[view_index, 0, 2]), float(intrinsics[view_index, 1, 2])
        x = (xs.astype(np.float64) - cx) * z / fx
        y = (ys.astype(np.float64) - cy) * z / fy
        points_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
        cam_to_world = np.linalg.inv(extrinsic_to_4x4(extrinsics[view_index]))
        points_world = (cam_to_world @ points_cam.T).T[:, :3]
        # DA3 depth can be cached at processing resolution while image_files
        # point to the original full-resolution inputs. Scale depth pixel
        # coordinates into the source image only for RGB lookup; geometry still
        # uses the DA3 intrinsics that match the depth grid.
        depth_h, depth_w = current_depth.shape
        image_h, image_w = image.shape[:2]
        color_xs = np.rint(xs.astype(np.float64) * max(image_w - 1, 1) / max(depth_w - 1, 1)).astype(np.int64)
        color_ys = np.rint(ys.astype(np.float64) * max(image_h - 1, 1) / max(depth_h - 1, 1)).astype(np.int64)
        color_xs = np.clip(color_xs, 0, image_w - 1)
        color_ys = np.clip(color_ys, 0, image_h - 1)
        colors = image[color_ys, color_xs].astype(np.uint8)

        scene_points.append(points_world)
        scene_colors.append(colors)
        view_stats.append(
            {
                "view_index": view_index,
                "image_file": str(image_files[view_index]),
                "conf_threshold": conf_threshold,
                "valid_points": num_valid,
                "sampled_points": int(len(points_world)),
            }
        )

    if not scene_points:
        raise RuntimeError("No DA3 scene points were reconstructed")

    points = np.concatenate(scene_points, axis=0).astype(np.float64)
    colors = np.concatenate(scene_colors, axis=0).astype(np.uint8)
    before_global_sample = int(len(points))
    chosen = sample_indices(before_global_sample, args.max_scene_points)
    points = points[chosen]
    colors = colors[chosen]
    return points, colors, {
        "da3_cache": str(cache_path),
        "views": view_stats,
        "points_before_global_sample": before_global_sample,
        "points_after_global_sample": int(len(points)),
        "scene_conf_percentile": float(args.scene_conf_percentile),
        "max_scene_points_per_view": int(args.max_scene_points_per_view),
        "max_scene_points": int(args.max_scene_points),
    }


def quaternion_xyzw_to_matrix(quaternion: list[float] | tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in quaternion]
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if norm <= 0.0:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def placement_translation(placement: dict[str, Any], source: str) -> tuple[np.ndarray, str]:
    if source == "support-anchor":
        support_anchor = placement.get("diagnostics", {}).get("support", {}).get("anchor")
        if support_anchor is not None:
            return np.asarray(support_anchor, dtype=np.float64), "support-anchor"
    return np.asarray(placement.get("translation"), dtype=np.float64), "final"


def transform_from_placement(placement: dict[str, Any], placement_source: str) -> tuple[np.ndarray, str, list[float]]:
    translation, resolved_source = placement_translation(placement, placement_source)
    if translation.shape != (3,):
        raise ValueError(f"{placement.get('name')}: placement translation must have 3 values")
    quaternion = placement.get("quaternion_xyzw") or placement.get("orientation_xyzw") or [0.0, 0.0, 0.0, 1.0]
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_xyzw_to_matrix(quaternion)
    transform[:3, 3] = translation
    return transform, resolved_source, translation.tolist()


def estimate_da3_world_to_scene_glb_transform(dataset_dir: Path, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    scene = load_da3_scene_glb(dataset_dir)
    scene_path = dataset_dir / "da3_outputs" / "scene.glb"
    metadata_transform = scene.metadata.get("hf_alignment") if isinstance(scene.metadata, dict) else None
    if metadata_transform is not None:
        transform = np.asarray(metadata_transform, dtype=np.float64)
        if transform.shape == (4, 4):
            return transform, {
                "method": "scene_glb_metadata_hf_alignment",
                "scene_glb": str(scene_path),
                "transform": transform.tolist(),
                "note": "DA3 scene.glb stores the DA3-world to viewer-scene transform in metadata.hf_alignment.",
            }

    scene_points, _, scene_stats = load_da3_scene_glb_points(dataset_dir)
    cache_points, _, cache_stats = reconstruct_colored_da3_scene(dataset_dir, args)
    if len(scene_points) < 2 or len(cache_points) < 2:
        raise ValueError("Need at least two DA3 cache and scene.glb points to estimate viewer transform")

    rotation = np.diag([1.0, -1.0, -1.0])
    first_translation = scene_points[0] - rotation @ cache_points[0]
    last_translation = scene_points[-1] - rotation @ cache_points[-1]
    translation = (first_translation + last_translation) / 2.0

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform, {
        "method": "axis_flip_from_da3_scene_glb_endpoints",
        "note": "Fallback used because scene.glb did not expose metadata.hf_alignment.",
        "scene_glb": scene_stats["scene_glb"],
        "cache_points": int(len(cache_points)),
        "scene_glb_points": int(len(scene_points)),
        "rotation": rotation.tolist(),
        "first_point_translation": first_translation.tolist(),
        "last_point_translation": last_translation.tolist(),
        "translation": translation.tolist(),
        "cache_reconstruction": cache_stats,
    }


def placement_objects(placements_path: Path, object_filter: set[str] | None) -> list[dict[str, Any]]:
    if not placements_path.exists():
        raise FileNotFoundError(f"Placements JSON not found: {placements_path}")
    payload = load_json(placements_path)
    objects = payload.get("objects")
    if not isinstance(objects, list):
        raise ValueError(f"{placements_path} must contain an objects list")
    selected = []
    for item in objects:
        name = item.get("name")
        if not name or object_filter is not None and name not in object_filter:
            continue
        selected.append(item)
    if not selected:
        raise ValueError(f"No matching objects found in {placements_path}")
    return selected


def load_support_planes_for_placements(placements_path: Path) -> dict[str, dict[str, Any]]:
    manifest_path = placements_path.parent / "manifest.json"
    if not manifest_path.exists():
        return {}
    payload = load_json(manifest_path)
    return {item["name"]: item for item in payload.get("support_planes", []) if "name" in item}


def choose_level_support_plane(objects: list[dict[str, Any]], support_planes: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    counts: dict[str, int] = {}
    for item in objects:
        support_name = item.get("support_plane")
        if support_name in support_planes:
            counts[support_name] = counts.get(support_name, 0) + 1
    if not counts:
        return None
    support_name = max(counts, key=counts.get)
    return support_planes[support_name]


def level_scene_transform(
    objects: list[dict[str, Any]],
    placements_path: Path,
    base_transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    if not args.level_scene:
        return np.eye(4, dtype=np.float64), None

    support_planes = load_support_planes_for_placements(placements_path)
    support = choose_level_support_plane(objects, support_planes)
    if support is None:
        raise ValueError(
            "--level-scene requires support_planes in the metric alignment manifest "
            "and selected objects with support_plane names"
        )

    da3_normal = np.asarray(support["normal"], dtype=np.float64)
    da3_normal /= np.linalg.norm(da3_normal)
    base_rotation = base_transform[:3, :3]
    base_translation = base_transform[:3, 3]
    source_normal = base_rotation @ da3_normal
    source_normal /= np.linalg.norm(source_normal)
    source_d = float(support["d"]) - float(source_normal @ base_translation)
    target_up = axis_to_vector(args.viewer_up_axis)
    normal_flipped_for_viewer = False
    if float(np.dot(source_normal, target_up)) < 0.0:
        # Plane equations are sign-ambiguous: n.x + d = 0 and -n.x - d = 0
        # describe the same support surface. For a viewer-leveling export, use
        # the sign closest to the requested viewer-up axis so a DA3 scene-glb
        # camera/display convention does not cause an avoidable 180-degree flip.
        source_normal *= -1.0
        source_d *= -1.0
        normal_flipped_for_viewer = True
    rotation = rotation_matrix_between_vectors(source_normal, target_up)

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    support_shift = 0.0
    if args.zero_support_height:
        # A point on plane n.x + d = 0 is -d*n. Rotate that point, then shift
        # along viewer-up so the selected support plane becomes height zero.
        point_on_plane = -source_d * source_normal
        rotated_point = rotation @ point_on_plane
        support_shift = -float(rotated_point @ target_up)
        transform[:3, 3] = support_shift * target_up

    return transform, {
        "support_plane": support["name"],
        "source_frame_plane_d": source_d,
        "source_normal": source_normal.tolist(),
        "da3_normal": da3_normal.tolist(),
        "normal_flipped_for_viewer": normal_flipped_for_viewer,
        "target_up_axis": args.viewer_up_axis,
        "rotation": rotation.tolist(),
        "zero_support_height": bool(args.zero_support_height),
        "support_height_shift": support_shift,
        "transform": transform.tolist(),
    }


def resolve_removal_cloud_path(placement: dict[str, Any], mode: str, prefer_unregistered: bool = False) -> Path:
    aligned_mesh = placement.get("aligned_mesh")
    object_dir = Path(aligned_mesh).parents[1] if aligned_mesh else None
    clean_path = object_dir / "point_cloud.npz" if object_dir is not None else None
    raw_path = object_dir / "point_cloud_raw.npz" if object_dir is not None else None
    point_cloud = placement.get("point_cloud")

    if mode == "clean":
        candidates = [clean_path, Path(point_cloud) if point_cloud else None, raw_path]
    else:
        candidates = [raw_path, clean_path, Path(point_cloud) if point_cloud else None]
    for candidate in candidates:
        if candidate is None:
            continue
        # register_object_views.py moves each view's copy of the object onto the dominant
        # view and keeps the original as *_unregistered. The DA3 background still holds every
        # copy at its original position, so background removal (prefer_unregistered=True)
        # must use the original or the other copies are left behind as ghosts. Display,
        # anchoring and diagnostics keep using the registered cloud.
        if prefer_unregistered:
            unregistered = candidate.with_name(f"{candidate.stem}_unregistered{candidate.suffix}")
            if unregistered.exists():
                return unregistered
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{placement.get('name')}: no point_cloud_raw.npz or point_cloud.npz found")


def load_npz_points(path: Path) -> np.ndarray:
    data = np.load(path)
    if "points" not in data:
        raise ValueError(f"{path} does not contain a points array")
    points = np.asarray(data["points"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{path} must contain a non-empty Nx3 points array")
    return points


def point_cloud_from_numpy(o3d: Any, points: np.ndarray) -> Any:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return pcd


def remove_object_points(
    scene_points: np.ndarray,
    keep_mask: np.ndarray,
    object_points: np.ndarray,
    args: argparse.Namespace,
    o3d: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    bbox_min = object_points.min(axis=0) - args.object_removal_bbox_padding
    bbox_max = object_points.max(axis=0) + args.object_removal_bbox_padding
    candidate_mask = keep_mask & np.all((scene_points >= bbox_min) & (scene_points <= bbox_max), axis=1)
    candidate_indices = np.flatnonzero(candidate_mask)
    if len(candidate_indices) == 0:
        return keep_mask, {
            "bbox_min": bbox_min.tolist(),
            "bbox_max": bbox_max.tolist(),
            "candidate_points": 0,
            "removed_points": 0,
        }

    object_pcd = point_cloud_from_numpy(o3d, object_points)
    candidate_pcd = point_cloud_from_numpy(o3d, scene_points[candidate_indices])
    distances = np.asarray(candidate_pcd.compute_point_cloud_distance(object_pcd), dtype=np.float64)
    remove_local = distances <= args.object_removal_radius
    remove_indices = candidate_indices[remove_local]

    updated_keep = keep_mask.copy()
    updated_keep[remove_indices] = False
    return updated_keep, {
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "candidate_points": int(len(candidate_indices)),
        "removed_points": int(len(remove_indices)),
        "nearest_distance_min": None if len(distances) == 0 else float(np.min(distances)),
        "nearest_distance_median": None if len(distances) == 0 else float(np.median(distances)),
        "nearest_distance_radius": float(args.object_removal_radius),
    }


def filter_scene_points(
    scene_points: np.ndarray,
    scene_colors: np.ndarray,
    objects: list[dict[str, Any]],
    object_transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if args.keep_object_points:
        return scene_points, scene_colors, [
            {
                "name": item["name"],
                "skipped": True,
                "reason": "--keep-object-points",
                "removed_points": 0,
            }
            for item in objects
        ]

    o3d = import_open3d()
    keep_mask = np.ones(len(scene_points), dtype=bool)
    diagnostics = []
    for item in objects:
        cloud_path = resolve_removal_cloud_path(item, args.object_removal_cloud, prefer_unregistered=True)
        object_points = load_npz_points(cloud_path)
        object_points = transform_points(object_points, object_transform)
        keep_before = int(np.count_nonzero(keep_mask))
        keep_mask, stats = remove_object_points(scene_points, keep_mask, object_points, args, o3d)
        keep_after = int(np.count_nonzero(keep_mask))
        diagnostics.append(
            {
                "name": item["name"],
                "removal_cloud": str(cloud_path),
                "removal_cloud_points": int(len(object_points)),
                "kept_points_before": keep_before,
                "kept_points_after": keep_after,
                **stats,
            }
        )

    return scene_points[keep_mask], scene_colors[keep_mask], diagnostics


def load_mesh_scene(path: Path) -> list[trimesh.Trimesh]:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geom = loaded.geometry[geometry_name].copy()
            geom.apply_transform(transform)
            meshes.append(geom)
        if not meshes:
            raise ValueError(f"No mesh geometry found in {path}")
        return meshes
    if isinstance(loaded, trimesh.Trimesh):
        return [loaded]
    raise TypeError(f"Unsupported mesh type for {path}: {type(loaded)!r}")


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    return (transform @ homogeneous.T).T[:, :3]


def viewer_upright_rotation(current_rotation: np.ndarray, mesh_up_axis: str, target_up: np.ndarray) -> np.ndarray:
    local_ref, local_up, local_third = mesh_frame_for_up_axis(mesh_up_axis)
    current_ref = current_rotation @ local_ref
    target_ref = current_ref - float(current_ref @ target_up) * target_up
    if np.linalg.norm(target_ref) < 1e-8:
        current_third = current_rotation @ local_third
        target_ref = np.cross(target_up, current_third)
    if np.linalg.norm(target_ref) < 1e-8:
        target_ref, _, _ = mesh_frame_for_up_axis("y")
        target_ref = target_ref - float(target_ref @ target_up) * target_up
    target_ref /= np.linalg.norm(target_ref)
    target_third = np.cross(target_ref, target_up)
    target_third /= np.linalg.norm(target_third)

    # Build an orthonormal frame in the same local axis order as the mesh frame.
    # This preserves the current projected yaw/reference direction while making
    # the mesh's semantic up axis point toward the viewer's up direction.
    local_basis = np.column_stack([local_ref, local_up, local_third])
    target_basis = np.column_stack([target_ref, target_up, target_third])
    return target_basis @ local_basis.T


def object_display_base_anchor(
    placement: dict[str, Any],
    export_transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    cloud_path = resolve_removal_cloud_path(placement, args.object_removal_cloud)
    object_points = transform_points(load_npz_points(cloud_path), export_transform)
    target_up = axis_to_vector(args.viewer_up_axis)
    heights = object_points @ target_up
    base_percentile = float(np.clip(args.object_base_percentile, 0.0, 100.0))
    base_height = float(np.percentile(heights, base_percentile))
    band_mask = heights <= base_height + args.object_base_band
    if int(np.count_nonzero(band_mask)) < args.min_object_base_points:
        fallback_percentile = min(25.0, max(args.object_base_percentile + 5.0, 10.0))
        band_mask = heights <= float(np.percentile(heights, fallback_percentile))

    contact_points = object_points[band_mask]
    anchor = np.median(contact_points, axis=0)
    anchor = set_axis_coordinate(anchor, target_up, base_height)
    return anchor, {
        "cloud": str(cloud_path),
        "points": int(len(object_points)),
        "base_percentile": base_percentile,
        "base_band": float(args.object_base_band),
        "contact_points": int(len(contact_points)),
        "height_min": float(np.min(heights)),
        "height_p01": float(np.percentile(heights, 1.0)),
        "height_p05": float(np.percentile(heights, 5.0)),
        "base_height": base_height,
        "base_gap_to_min": float(base_height - np.min(heights)),
        "anchor": anchor.tolist(),
    }


def mesh_cloud_fit_diagnostics(
    mesh: trimesh.Trimesh,
    placement: dict[str, Any],
    export_transform: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cloud_path = resolve_removal_cloud_path(placement, args.object_removal_cloud)
    object_points = transform_points(load_npz_points(cloud_path), export_transform)
    target_up = axis_to_vector(args.viewer_up_axis)
    mesh_bounds = mesh.bounds.astype(np.float64)
    mesh_heights = mesh_bounds @ target_up
    cloud_heights = object_points @ target_up

    # These diagnostics make placement problems measurable in the GLB frame:
    # a positive bottom_gap_to_cloud_min means the mesh is still floating above
    # the lowest displayed object points; a negative value means it intersects.
    mesh_bottom = float(np.min(mesh_heights))
    cloud_min = float(np.min(cloud_heights))
    return {
        "cloud": str(cloud_path),
        "mesh_bounds": mesh_bounds.tolist(),
        "mesh_bottom_height": mesh_bottom,
        "cloud_height_min": cloud_min,
        "cloud_height_p01": float(np.percentile(cloud_heights, 1.0)),
        "cloud_height_p05": float(np.percentile(cloud_heights, 5.0)),
        "bottom_gap_to_cloud_min": float(mesh_bottom - cloud_min),
        "bottom_gap_to_cloud_p01": float(mesh_bottom - np.percentile(cloud_heights, 1.0)),
        "bottom_gap_to_cloud_p05": float(mesh_bottom - np.percentile(cloud_heights, 5.0)),
    }


def mesh_export_transform(
    placement: dict[str, Any],
    export_transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, str, list[float], dict[str, Any]]:
    placement_transform, resolved_source, resolved_translation = transform_from_placement(placement, args.placement_source)
    placement_rotation = placement_transform[:3, :3]
    current_rotation = export_transform[:3, :3] @ placement_rotation
    transformed_translation = transform_points(np.asarray(resolved_translation, dtype=np.float64)[None, :], export_transform)[0]

    anchor_diagnostics: dict[str, Any] | None = None
    if args.mesh_anchor_source == "object-display-base":
        translation, anchor_diagnostics = object_display_base_anchor(placement, export_transform, args)
    else:
        translation = transformed_translation

    if args.mesh_orientation_mode == "viewer-upright":
        target_up = axis_to_vector(args.viewer_up_axis)
        rotation = viewer_upright_rotation(current_rotation, args.mesh_up_axis, target_up)
    else:
        rotation = current_rotation

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    diagnostics = {
        "mesh_orientation_mode": args.mesh_orientation_mode,
        "mesh_anchor_source": args.mesh_anchor_source,
        "mesh_up_axis": args.mesh_up_axis,
        "viewer_up_axis": args.viewer_up_axis,
        "placement_frame_translation": resolved_translation,
        "transformed_placement_translation": transformed_translation.tolist(),
        "object_display_base": anchor_diagnostics,
    }
    return transform, resolved_source, resolved_translation, diagnostics


def make_output_scene(dataset_dir: Path, args: argparse.Namespace, level_transform: np.ndarray) -> trimesh.Scene:
    if args.scene_source != "scene-glb":
        return trimesh.Scene()

    source_scene = load_da3_scene_glb(dataset_dir)
    camera_transform = level_transform @ np.asarray(source_scene.camera_transform, dtype=np.float64)
    metadata = jsonable(dict(source_scene.metadata))
    metadata["real2sim_hybrid_source"] = str(dataset_dir / "da3_outputs" / "scene.glb")
    return trimesh.Scene(
        camera=source_scene.camera,
        camera_transform=camera_transform,
        metadata=metadata,
    )


def add_placed_meshes(
    scene: trimesh.Scene,
    objects: list[dict[str, Any]],
    export_transform: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    mesh_stats = []
    for item in objects:
        mesh_path = Path(item.get("aligned_mesh") or "")
        if not mesh_path.exists():
            raise FileNotFoundError(f"{item.get('name')}: aligned mesh not found: {mesh_path}")
        transform, resolved_source, resolved_translation, pose_diagnostics = mesh_export_transform(item, export_transform, args)
        meshes = load_mesh_scene(mesh_path)
        fit_diagnostics = []
        for mesh_index, mesh in enumerate(meshes):
            mesh.apply_transform(transform)
            fit_diagnostics.append(mesh_cloud_fit_diagnostics(mesh, item, export_transform, args))
            scene.add_geometry(mesh, geom_name=f"{item['name']}_mesh_{mesh_index:03d}")
        mesh_stats.append(
            {
                "name": item["name"],
                "aligned_mesh": str(mesh_path),
                "num_mesh_geometries": int(len(meshes)),
                "placement_source": resolved_source,
                "translation": resolved_translation,
                "final_translation": item.get("translation"),
                "support_anchor": item.get("diagnostics", {}).get("support", {}).get("anchor"),
                "quaternion_xyzw": item.get("quaternion_xyzw", [0.0, 0.0, 0.0, 1.0]),
                "placement_method": item.get("placement_method"),
                "export_transform": transform.tolist(),
                "export_pose": pose_diagnostics,
                "display_fit": fit_diagnostics,
            }
        )
    return mesh_stats


def export_hybrid_scene(args: argparse.Namespace) -> tuple[Path, Path]:
    dataset_dir = DATA_ROOT / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    placements_path = resolve_default_placements(dataset_dir, segments_dir, args.placements_json)
    output_path = resolve_default_output(segments_dir, args.output)
    default_output_path = resolve_default_output(segments_dir, None)
    manifest_path = resolve_manifest_output(output_path, default_output_path)

    object_filter = parse_object_filter(args.objects)
    objects = placement_objects(placements_path, object_filter)
    if args.scene_source == "scene-glb":
        scene_points, scene_colors, scene_stats = load_da3_scene_glb_points(dataset_dir)
        base_transform, base_transform_info = estimate_da3_world_to_scene_glb_transform(dataset_dir, args)
        source_frame = "da3_scene_glb"
    else:
        scene_points, scene_colors, scene_stats = reconstruct_colored_da3_scene(dataset_dir, args)
        base_transform = np.eye(4, dtype=np.float64)
        base_transform_info = None
        source_frame = "da3_world"

    filtered_points, filtered_colors, removal_stats = filter_scene_points(scene_points, scene_colors, objects, base_transform, args)
    level_transform, level_info = level_scene_transform(objects, placements_path, base_transform, args)
    export_transform = level_transform @ base_transform
    exported_points = transform_points(filtered_points, level_transform)

    rgba = np.concatenate(
        [filtered_colors.astype(np.uint8), np.full((len(filtered_colors), 1), 255, dtype=np.uint8)],
        axis=1,
    )
    scene = make_output_scene(dataset_dir, args, level_transform)
    scene.add_geometry(trimesh.points.PointCloud(exported_points, colors=rgba), geom_name="da3_background_points")
    mesh_stats = add_placed_meshes(scene, objects, export_transform, args)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scene.export(output_path)
    manifest = {
        "dataset": args.dataset,
        "segments_dir": args.segments_dir,
        "placements_json": str(placements_path),
        "output_glb": str(output_path),
        "coordinate_frame": "da3_world",
        "scene_source": args.scene_source,
        "source_frame": source_frame,
        "placement_source": args.placement_source,
        "mesh_orientation_mode": args.mesh_orientation_mode,
        "mesh_anchor_source": args.mesh_anchor_source,
        "mesh_up_axis": args.mesh_up_axis,
        "export_frame": "leveled_viewer" if args.level_scene else source_frame,
        "da3_world_to_source_frame": base_transform_info,
        "level_scene": level_info,
        "keep_object_points": bool(args.keep_object_points),
        "scene_points_before_removal": int(len(scene_points)),
        "scene_points_after_removal": int(len(filtered_points)),
        "scene_points_removed": int(len(scene_points) - len(filtered_points)),
        "scene_reconstruction": scene_stats,
        "object_removal": removal_stats,
        "meshes": mesh_stats,
    }
    write_json(manifest_path, manifest)
    return output_path, manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a DA3-world hybrid scene GLB with metric TRELLIS meshes replacing selected object points.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to replace")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--placements-json", default=None, help="Placement JSON; defaults to <segments-dir>/metric_alignment/placements.json")
    parser.add_argument("--output", default=None, help="Output GLB path; defaults to <segments-dir>/hybrid_scene/scene_with_metric_meshes.glb")
    parser.add_argument(
        "--scene-source",
        choices=("scene-glb", "da3-cache"),
        default="scene-glb",
        help="Use DA3's viewer-oriented scene.glb point cloud or reconstruct raw DA3-world points from the cache",
    )
    parser.add_argument(
        "--placement-source",
        choices=("support-anchor", "final"),
        default="support-anchor",
        help="Use raw DA3 support anchors for scene-overlay exports or final postprocessed placements for simulator-layout exports",
    )
    parser.add_argument(
        "--mesh-orientation-mode",
        choices=("viewer-upright", "placement"),
        default="viewer-upright",
        help="Orient inserted meshes upright in the GLB viewer frame or use the raw placement rotation",
    )
    parser.add_argument(
        "--mesh-anchor-source",
        choices=("object-display-base", "placement"),
        default="object-display-base",
        help="Anchor meshes to the displayed object point-cloud base or directly to the placement translation",
    )
    parser.add_argument(
        "--mesh-up-axis",
        choices=("x", "y", "z", "-x", "-y", "-z"),
        default="y",
        help="Semantic up axis of metric_aligned meshes before insertion",
    )

    parser.add_argument("--scene-conf-percentile", type=float, default=40.0, help="Drop DA3 scene points below this confidence percentile")
    parser.add_argument("--max-scene-points-per-view", type=int, default=120_000, help="Maximum scene depth samples per view")
    parser.add_argument("--max-scene-points", type=int, default=250_000, help="Maximum fused scene points in the hybrid GLB")
    parser.add_argument(
        "--level-scene",
        action="store_true",
        help="Rotate the selected objects' support plane to --viewer-up-axis for easier GLB viewer inspection",
    )
    parser.add_argument(
        "--viewer-up-axis",
        choices=("x", "y", "z", "-x", "-y", "-z"),
        default="y",
        help="Up axis used when --level-scene is enabled",
    )
    parser.add_argument(
        "--no-zero-support-height",
        dest="zero_support_height",
        action="store_false",
        help="Do not translate the leveled support plane to viewer height zero",
    )
    parser.set_defaults(zero_support_height=True)
    parser.add_argument(
        "--object-removal-cloud",
        choices=("clean", "raw"),
        default="clean",
        help="Object cloud used to remove DA3 scene points; clean matches metric scaling, raw removes more noisy trails",
    )
    parser.add_argument("--object-removal-radius", type=float, default=0.04, help="Remove scene points within this distance of selected object clouds")
    parser.add_argument("--object-removal-bbox-padding", type=float, default=0.08, help="Padding around each object cloud bbox before nearest-neighbor removal")
    parser.add_argument("--keep-object-points", action="store_true", help="Skip object-point removal and overlay meshes on the DA3 scene")
    parser.add_argument("--object-base-percentile", type=float, default=1.0, help="Lower object-height percentile used for object-display-base mesh anchoring")
    parser.add_argument("--object-base-band", type=float, default=0.06, help="Height band above the base percentile used to estimate the displayed mesh base anchor")
    parser.add_argument("--min-object-base-points", type=int, default=32, help="Minimum contact-band points before widening the object-display-base anchor band")
    args = parser.parse_args()

    output_path, manifest_path = export_hybrid_scene(args)
    print(f"[Done] Hybrid scene GLB: {output_path}")
    print(f"[Done] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
