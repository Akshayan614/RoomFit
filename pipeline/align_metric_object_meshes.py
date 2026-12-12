#!/usr/bin/env python3
"""
Scale TRELLIS object meshes to metric object point clouds and estimate
support-aware world placements.

Examples:
    python align_metric_object_meshes.py \
        --dataset perch_plant \
        --objects plant_001,plant_002,plant_003
"""

from __future__ import annotations

import argparse
import os
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points
DA3_CACHE_NAME = "da3_output.npz"


@dataclass
class SupportPlane:
    name: str
    normal: np.ndarray
    d: float
    num_inliers: int
    up_alignment: float


@dataclass
class ObjectAlignment:
    name: str
    prompt: str | None
    source_mesh: Path
    aligned_mesh: Path
    point_cloud: Path
    scale: float
    translation: np.ndarray
    rotation: np.ndarray
    support_plane: str | None
    placement_method: str
    diagnostics: dict[str, Any]


def natural_sort_key(path: Path) -> tuple[int, int, str]:
    try:
        return (0, int(path.stem), path.stem)
    except ValueError:
        return (1, 0, path.stem)


def parse_object_filter(raw_objects: str | None) -> set[str] | None:
    if raw_objects is None:
        return None
    names = {item.strip() for item in raw_objects.split(",") if item.strip()}
    return names or None


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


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


def rotation_matrix_between_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if np.isclose(dot, 1.0):
        return np.eye(3, dtype=np.float64)
    if np.isclose(dot, -1.0):
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(source, helper))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        return trimesh.transformations.rotation_matrix(math.pi, axis)[:3, :3]
    axis = np.cross(source, target)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    return trimesh.transformations.rotation_matrix(angle, axis)[:3, :3]


def rotation_matrix_to_quaternion_xyzw(rotation: np.ndarray) -> list[float]:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            w = (rotation[2, 1] - rotation[1, 2]) / s
            x = 0.25 * s
            y = (rotation[0, 1] + rotation[1, 0]) / s
            z = (rotation[0, 2] + rotation[2, 0]) / s
        elif axis == 1:
            s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            w = (rotation[0, 2] - rotation[2, 0]) / s
            x = (rotation[0, 1] + rotation[1, 0]) / s
            y = 0.25 * s
            z = (rotation[1, 2] + rotation[2, 1]) / s
        else:
            s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            w = (rotation[1, 0] - rotation[0, 1]) / s
            x = (rotation[0, 2] + rotation[2, 0]) / s
            y = (rotation[1, 2] + rotation[2, 1]) / s
            z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return [float(v) for v in quat]


def load_mesh_as_single_geometry(path: Path) -> trimesh.Trimesh:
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
        return trimesh.util.concatenate(meshes)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    raise TypeError(f"Unsupported mesh type for {path}: {type(loaded)!r}")


def orient_mesh_up_axis(mesh: trimesh.Trimesh, mesh_up_axis: str, target_up_axis: str) -> np.ndarray:
    rotation = np.eye(4, dtype=np.float64)
    rotation[:3, :3] = rotation_matrix_between_vectors(
        axis_to_vector(mesh_up_axis),
        axis_to_vector(target_up_axis),
    )
    mesh.apply_transform(rotation)
    return rotation


def robust_extents(points: np.ndarray, low: float, high: float) -> np.ndarray:
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    return np.maximum(hi - lo, 1e-8)


def cloud_extents(points: np.ndarray, low: float, high: float, args: argparse.Namespace) -> np.ndarray:
    """Robust extents of a cloud for scale guesses.

    With --scale-extent-frame object the two horizontal extents are measured along
    the cloud's own principal directions (largest first) instead of the frame's
    axes, so a long object turned against the frame is not boxed too deep.
    """
    extents = robust_extents(points, low, high)
    if args.scale_extent_frame != "object" or len(points) < 3:
        return extents
    up_index = int(np.argmax(np.abs(axis_to_vector(args.world_up_axis))))
    horizontal = [index for index in range(3) if index != up_index]
    flat = points[:, horizontal] - points[:, horizontal].mean(axis=0)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    extents[horizontal] = robust_extents(flat @ vt.T, low, high)
    return extents


def extent_scale_ratios(point_extents: np.ndarray, mesh_extents: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Height, short-side and long-side cloud/mesh ratios.

    The height ratio is left out when the cloud is flatter than
    --scale-flat-height-ratio times its shorter side: a keyboard's or tablet's
    measured thickness is mostly depth noise.
    """
    point_horizontal = np.sort(point_extents[[0, 2]])
    mesh_horizontal = np.sort(np.maximum(mesh_extents[[0, 2]], 1e-8))
    ratios = [point_horizontal[0] / mesh_horizontal[0], point_horizontal[1] / mesh_horizontal[1]]
    if not (args.scale_flat_height_ratio > 0 and point_extents[1] < args.scale_flat_height_ratio * point_horizontal[0]):
        ratios.insert(0, point_extents[1] / max(mesh_extents[1], 1e-8))
    ratios = np.array(ratios, dtype=np.float64)
    return ratios[np.isfinite(ratios) & (ratios > 0)]


def import_open3d() -> Any:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "open3d is required for support-plane detection and ICP refinement. Install it with:\n"
            "  python scripts/install.py --stage runtime"
        ) from exc
    return o3d


def estimate_uniform_scale(
    object_points: np.ndarray,
    mesh: trimesh.Trimesh,
    args: argparse.Namespace,
) -> tuple[float, dict[str, Any]]:
    point_extents = cloud_extents(object_points, args.extent_low_percentile, args.extent_high_percentile, args)
    mesh_extents = np.maximum(mesh.extents.astype(np.float64), 1e-8)

    # The DA3 and TRELLIS frames both use Y-up in this pipeline, but yaw may not
    # match. Estimate scale from vertical extent plus sorted horizontal extents
    # instead of assuming local X maps to world X exactly.
    ratios = extent_scale_ratios(point_extents, mesh_extents, args)
    if len(ratios) == 0:
        raise ValueError("Could not estimate a positive mesh scale")

    unclamped = float(np.median(ratios))
    scale = float(np.clip(unclamped, args.min_scale, args.max_scale))
    return scale, {
        "point_extents": point_extents.tolist(),
        "mesh_extents": mesh_extents.tolist(),
        "axis_scale_ratios": ratios.tolist(),
        "unclamped_scale": unclamped,
        "scale": scale,
    }


def resolve_raw_point_cloud_path(record: dict[str, Any]) -> Path | None:
    raw_path = record.get("point_cloud_raw_npz")
    if raw_path and Path(raw_path).exists():
        return Path(raw_path)
    fallback = Path(record["object_dir"]) / "point_cloud_raw.npz"
    return fallback if fallback.exists() else None


def load_npz_points(path: Path) -> np.ndarray:
    data = np.load(path)
    if "points" not in data:
        raise ValueError(f"{path} does not contain a 'points' array")
    points = np.asarray(data["points"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"{path} must contain a non-empty Nx3 points array")
    return points


def downsample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or len(points) <= max_points:
        return points
    return points[sample_indices(len(points), max_points)]


def point_cloud_to_numpy(pcd: Any) -> np.ndarray:
    return np.asarray(pcd.points, dtype=np.float64)


def filter_scale_cloud(raw_points: np.ndarray, args: argparse.Namespace, o3d: Any) -> tuple[np.ndarray, dict[str, Any]]:
    pcd = point_cloud_from_numpy(o3d, raw_points, args.scale_cloud_voxel_size)
    after_voxel = len(pcd.points)
    removed_outliers = 0
    if (
        args.scale_cloud_outlier_neighbors > 0
        and len(pcd.points) > args.scale_cloud_outlier_neighbors
    ):
        filtered, inliers = pcd.remove_statistical_outlier(
            nb_neighbors=args.scale_cloud_outlier_neighbors,
            std_ratio=args.scale_cloud_outlier_std_ratio,
        )
        removed_outliers = len(pcd.points) - len(inliers)
        pcd = filtered

    points = point_cloud_to_numpy(pcd)
    after_outlier = len(points)
    removed_trim = 0
    if args.scale_cloud_trim_percentile > 0 and len(points):
        low = float(args.scale_cloud_trim_percentile)
        high = 100.0 - low
        lo = np.percentile(points, low, axis=0)
        hi = np.percentile(points, high, axis=0)
        trim_mask = np.all((points >= lo) & (points <= hi), axis=1)
        removed_trim = int(len(points) - np.count_nonzero(trim_mask))
        points = points[trim_mask]
    points = downsample_points(points, args.scale_cloud_max_points)
    return points, {
        "input_points": int(len(raw_points)),
        "after_voxel_downsample": int(after_voxel),
        "removed_statistical_outliers": int(removed_outliers),
        "after_statistical_outliers": int(after_outlier),
        "removed_percentile_trim": int(removed_trim),
        "final_points": int(len(points)),
        "voxel_size": float(args.scale_cloud_voxel_size),
        "trim_percentile": float(args.scale_cloud_trim_percentile),
        "outlier_neighbors": int(args.scale_cloud_outlier_neighbors),
        "outlier_std_ratio": float(args.scale_cloud_outlier_std_ratio),
        "max_points": int(args.scale_cloud_max_points),
    }


def build_scale_cloud(
    record: dict[str, Any],
    clean_points: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, Path | None, dict[str, Any]]:
    raw_path = resolve_raw_point_cloud_path(record)
    raw_points = load_npz_points(raw_path) if raw_path is not None else None
    source = args.scale_cloud_source
    if source == "auto":
        source = "clean-filtered-raw" if raw_points is not None else "clean"

    diagnostics: dict[str, Any] = {
        "requested_source": args.scale_cloud_source,
        "resolved_source": source,
        "clean_points": int(len(clean_points)),
        "raw_path": None if raw_path is None else str(raw_path),
        "raw_points": None if raw_points is None else int(len(raw_points)),
    }

    if source in {"raw", "filtered-raw", "clean-filtered-raw"} and raw_points is None:
        diagnostics["fallback_reason"] = "missing_raw_point_cloud"
        source = "clean"

    if source == "clean":
        scale_points = clean_points
    elif source == "raw":
        scale_points = downsample_points(raw_points, args.scale_cloud_max_points)
    elif source == "filtered-raw":
        scale_points, filter_diagnostics = filter_scale_cloud(raw_points, args, import_open3d())
        diagnostics["filter"] = filter_diagnostics
    elif source == "clean-filtered-raw":
        filtered_raw, filter_diagnostics = filter_scale_cloud(raw_points, args, import_open3d())
        scale_points = np.concatenate([clean_points, filtered_raw], axis=0)
        scale_points = downsample_points(scale_points, args.scale_cloud_max_points)
        diagnostics["filter"] = filter_diagnostics
    else:
        raise ValueError(f"Unsupported scale cloud source: {source}")

    if len(scale_points) == 0:
        raise ValueError(f"{record.get('name')}: scale cloud is empty")

    scale_path = None
    if args.save_scale_cloud:
        scale_path = Path(record["object_dir"]) / "point_cloud_scale.npz"
        np.savez_compressed(scale_path, points=scale_points)

    diagnostics["scale_points"] = int(len(scale_points))
    diagnostics["saved_npz"] = None if scale_path is None else str(scale_path)
    return scale_points, scale_path, diagnostics


def scale_from_extents(
    point_extents: np.ndarray,
    mesh_extents: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, np.ndarray]:
    ratios = extent_scale_ratios(point_extents, mesh_extents, args)
    if len(ratios) == 0:
        raise ValueError("Could not estimate a positive mesh scale from extents")
    scale = float(np.clip(np.median(ratios), args.min_scale, args.max_scale))
    return scale, ratios


def add_scale_candidate(
    candidates: list[dict[str, Any]],
    name: str,
    scale: float,
    ratios: np.ndarray | list[float],
    point_extents: np.ndarray | None,
    args: argparse.Namespace,
) -> None:
    if not np.isfinite(scale) or scale <= 0:
        return
    scale = float(np.clip(scale, args.min_scale, args.max_scale))
    if any(abs(item["scale"] - scale) <= max(1e-6, 1e-4 * scale) for item in candidates):
        return
    candidates.append(
        {
            "name": name,
            "scale": scale,
            "axis_scale_ratios": np.asarray(ratios, dtype=np.float64).tolist(),
            "point_extents": None if point_extents is None else point_extents.tolist(),
        }
    )


def scale_candidates_from_clouds(
    clean_points: np.ndarray,
    scale_points: np.ndarray,
    mesh: trimesh.Trimesh,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    mesh_extents = np.maximum(mesh.extents.astype(np.float64), 1e-8)
    candidates: list[dict[str, Any]] = []
    clean_extents = cloud_extents(clean_points, args.extent_low_percentile, args.extent_high_percentile, args)
    clean_scale, clean_ratios = scale_from_extents(clean_extents, mesh_extents, args)
    add_scale_candidate(candidates, "clean_robust_extents", clean_scale, clean_ratios, clean_extents, args)

    scale_extents = cloud_extents(scale_points, args.scale_extent_low_percentile, args.scale_extent_high_percentile, args)
    scale_cloud_scale, scale_ratios = scale_from_extents(scale_extents, mesh_extents, args)
    add_scale_candidate(candidates, "scale_cloud_extents", scale_cloud_scale, scale_ratios, scale_extents, args)

    if args.scale_extent_frame == "object":
        # The cloud's sides follow its own directions, not the mesh's x/z, so
        # pair long side with long side and short with short.
        cloud_sides = np.sort(scale_extents[[0, 2]])[::-1]
        mesh_sides = np.sort(mesh_extents[[0, 2]])[::-1]
        single_axis = (
            ("vertical_y", scale_extents[1], mesh_extents[1]),
            ("horizontal_long", cloud_sides[0], mesh_sides[0]),
            ("horizontal_short", cloud_sides[1], mesh_sides[1]),
        )
    else:
        single_axis = tuple(
            (axis_name, scale_extents[axis_index], mesh_extents[axis_index])
            for axis_name, axis_index in (("vertical_y", 1), ("horizontal_x", 0), ("horizontal_z", 2))
        )
    for axis_name, cloud_extent, mesh_extent in single_axis:
        ratio = float(cloud_extent / mesh_extent)
        add_scale_candidate(candidates, axis_name, ratio, [ratio], scale_extents, args)

    # Search locally around the two extent-based estimates. This lets the
    # trimmed scoring stage make small corrections without letting distant
    # background trails request arbitrary object sizes.
    for base_name, base_scale in (("clean", clean_scale), ("scale_cloud", scale_cloud_scale)):
        for multiplier in np.linspace(args.scale_search_min_multiplier, args.scale_search_max_multiplier, args.scale_search_steps):
            add_scale_candidate(
                candidates,
                f"{base_name}_search_{multiplier:.3f}x",
                float(base_scale * multiplier),
                [float(multiplier)],
                None,
                args,
            )

    return candidates


def lower_band_anchor(points: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    up = axis_to_vector(args.world_up_axis)
    heights = points @ up
    base_height = float(np.percentile(heights, args.scale_anchor_low_percentile))
    band_mask = heights <= base_height + args.scale_anchor_band
    if int(np.count_nonzero(band_mask)) < args.scale_min_anchor_points:
        fallback_percentile = min(25.0, max(args.scale_anchor_low_percentile + 10.0, 15.0))
        band_mask = heights <= float(np.percentile(heights, fallback_percentile))
    band_points = points[band_mask]
    anchor = np.median(band_points, axis=0)
    anchor = set_axis_coordinate(anchor, up, base_height)
    return anchor, {
        "base_height": base_height,
        "band": float(args.scale_anchor_band),
        "points": int(len(band_points)),
        "low_percentile": float(args.scale_anchor_low_percentile),
        "anchor": anchor.tolist(),
    }


def scaled_mesh_bottom_center(mesh: trimesh.Trimesh, scale: float) -> np.ndarray:
    bounds = mesh.bounds.astype(np.float64) * scale
    return np.array(
        [
            (bounds[0, 0] + bounds[1, 0]) / 2.0,
            bounds[0, 1],
            (bounds[0, 2] + bounds[1, 2]) / 2.0,
        ],
        dtype=np.float64,
    )


def trimmed_distance_rmse(distances: np.ndarray, trim_percentile: float) -> float:
    distances = distances[np.isfinite(distances)]
    if len(distances) == 0:
        return float("inf")
    threshold = np.percentile(distances, np.clip(trim_percentile, 1.0, 100.0))
    kept = distances[distances <= threshold]
    if len(kept) == 0:
        kept = distances
    return float(np.sqrt(np.mean(np.square(kept))))


def consensus_scale_height(
    clean_points: np.ndarray,
    target_points: np.ndarray,
    mesh: trimesh.Trimesh,
    args: argparse.Namespace,
) -> tuple[float, dict[str, Any]]:
    """Estimate a conservative gravity-axis height shared by both target clouds.

    Clean clouds are less likely to contain background trails, while the mildly
    filtered scale cloud can retain real boundary geometry removed by aggressive
    cleanup. A geometric blend keeps the reference between those observations.
    The scale-cloud contribution is clamped around the clean height so one
    coherent raw trail cannot force an arbitrarily large mesh.
    """
    up_axis = int(np.argmax(np.abs(axis_to_vector(args.world_up_axis))))
    clean_extents = robust_extents(
        clean_points,
        args.extent_low_percentile,
        args.extent_high_percentile,
    )
    target_extents = robust_extents(
        target_points,
        args.scale_extent_low_percentile,
        args.scale_extent_high_percentile,
    )
    clean_height = float(clean_extents[up_axis])
    target_height = float(target_extents[up_axis])
    min_target_height = clean_height * args.scale_height_target_min_ratio
    max_target_height = clean_height * args.scale_height_target_max_ratio
    clamped_target_height = float(np.clip(target_height, min_target_height, max_target_height))
    blend = float(np.clip(args.scale_height_target_blend, 0.0, 1.0))
    reference_height = float(
        math.exp(
            (1.0 - blend) * math.log(max(clean_height, 1e-8))
            + blend * math.log(max(clamped_target_height, 1e-8))
        )
    )
    mesh_height = float(max(mesh.extents[up_axis], 1e-8))
    return reference_height, {
        "world_up_axis": args.world_up_axis,
        "axis_index": up_axis,
        "clean_height": clean_height,
        "scale_cloud_height": target_height,
        "clamped_scale_cloud_height": clamped_target_height,
        "target_min_ratio": float(args.scale_height_target_min_ratio),
        "target_max_ratio": float(args.scale_height_target_max_ratio),
        "target_blend": blend,
        "reference_height": reference_height,
        "reference_scale": float(reference_height / mesh_height),
    }


def weighted_scale_score(
    source_to_target_rmse: float,
    target_to_source_rmse: float,
    size_penalty: float,
    height_penalty: float,
    args: argparse.Namespace,
) -> tuple[float, float]:
    """Combine scale errors while accounting for partial observed geometry."""
    distance_score = (
        args.scale_source_to_target_weight * source_to_target_rmse
        + args.scale_target_to_source_weight * target_to_source_rmse
    )
    return float(distance_score + size_penalty + height_penalty), float(distance_score)


def score_scale_candidate(
    candidate: dict[str, Any],
    mesh_points: np.ndarray,
    mesh: trimesh.Trimesh,
    target_points: np.ndarray,
    target_pcd: Any,
    target_anchor: np.ndarray,
    target_extents: np.ndarray,
    reference_height: float,
    args: argparse.Namespace,
    o3d: Any,
) -> dict[str, Any]:
    up = axis_to_vector(args.world_up_axis)
    scale = float(candidate["scale"])
    mesh_anchor = scaled_mesh_bottom_center(mesh, scale)
    scaled_points = mesh_points * scale
    centered_points = scaled_points - mesh_anchor[None, :]
    yaw_count = max(1, int(args.scale_yaw_samples))
    yaw_angles = np.linspace(0.0, 2.0 * math.pi, yaw_count, endpoint=False)

    best: dict[str, Any] | None = None
    for yaw in yaw_angles:
        rotation = rotation_about_axis(up, float(yaw))
        eval_points = (rotation @ centered_points.T).T + target_anchor[None, :]
        eval_pcd = point_cloud_from_numpy(o3d, eval_points, args.scale_eval_voxel_size)
        eval_points_np = point_cloud_to_numpy(eval_pcd)
        if len(eval_points_np) == 0:
            continue

        source_to_target = np.asarray(eval_pcd.compute_point_cloud_distance(target_pcd), dtype=np.float64)
        target_to_source = np.asarray(target_pcd.compute_point_cloud_distance(eval_pcd), dtype=np.float64)
        source_rmse = trimmed_distance_rmse(source_to_target, args.scale_trim_percentile)
        target_rmse = trimmed_distance_rmse(target_to_source, args.scale_trim_percentile)

        # Distance scoring tests a yawed mesh, so its size penalty must use that
        # same pose. The old axis-aligned local bounds mixed one yaw's distances
        # with another yaw's extents and could rank candidates inconsistently.
        mesh_extents = cloud_extents(
            eval_points_np,
            args.scale_extent_low_percentile,
            args.scale_extent_high_percentile,
            args,
        )
        size_log_error = np.abs(np.log(mesh_extents / np.maximum(target_extents, 1e-8)))
        target_diag = max(float(np.linalg.norm(target_extents)), 1e-8)
        size_penalty = args.scale_size_penalty_weight * target_diag * float(np.mean(size_log_error))
        mesh_height = float(mesh.extents[int(np.argmax(np.abs(up)))] * scale)
        height_log_error = abs(math.log(max(mesh_height, 1e-8) / max(reference_height, 1e-8)))
        height_penalty = args.scale_height_penalty_weight * reference_height * height_log_error
        score, distance_score = weighted_scale_score(
            source_rmse,
            target_rmse,
            size_penalty,
            height_penalty,
            args,
        )

        current = {
            **candidate,
            "yaw_degrees": float(math.degrees(yaw)),
            "score": float(score),
            "distance_score": distance_score,
            "source_to_target_rmse": source_rmse,
            "target_to_source_rmse": target_rmse,
            "source_to_target_weight": float(args.scale_source_to_target_weight),
            "target_to_source_weight": float(args.scale_target_to_source_weight),
            "size_penalty": float(size_penalty),
            "height_penalty": float(height_penalty),
            "height_log_error": float(height_log_error),
            "mesh_height": mesh_height,
            "reference_height": float(reference_height),
            "mesh_extents": mesh_extents.tolist(),
            "target_extents": target_extents.tolist(),
            "size_log_error": size_log_error.tolist(),
            "eval_mesh_points": int(len(eval_points_np)),
        }
        if best is None or current["score"] < best["score"]:
            best = current

    if best is None:
        return {**candidate, "score": float("inf"), "reason": "no_eval_points"}
    return best


def estimate_candidate_trimmed_scale(
    clean_points: np.ndarray,
    scale_points: np.ndarray,
    mesh: trimesh.Trimesh,
    args: argparse.Namespace,
    support_height: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Score scale candidates against the clouds.

    With support_height (the support plane's height along the up axis, given
    when --scale-floor-top is on), a floor-to-top candidate is added and every
    candidate is scored with its base on that plane instead of at the cloud's
    lowest band, which sits above the floor when a cloud's bottom is missing.
    """
    o3d = import_open3d()
    initial_scale, initial_diagnostics = estimate_uniform_scale(clean_points, mesh, args)
    candidates = scale_candidates_from_clouds(clean_points, scale_points, mesh, args)
    up = axis_to_vector(args.world_up_axis)
    floor_top_diagnostics = None
    if support_height is not None:
        top_height = float(np.percentile(clean_points @ up, args.scale_floor_top_percentile)) - support_height
        floor_top_scale = top_height / float(max(mesh.extents[int(np.argmax(np.abs(up)))], 1e-8))
        add_scale_candidate(candidates, "floor_top", floor_top_scale, [floor_top_scale], None, args)
        floor_top_diagnostics = {
            "support_height": support_height,
            "top_percentile": float(args.scale_floor_top_percentile),
            "floor_to_top_height": top_height,
            "floor_top_scale": floor_top_scale,
        }

    min_allowed = max(args.min_scale, initial_scale * args.scale_min_multiplier_from_clean)
    max_allowed = min(args.max_scale, initial_scale * args.scale_max_multiplier_from_clean)
    bounded_candidates = [
        item
        for item in candidates
        if min_allowed <= float(item["scale"]) <= max_allowed
    ]
    if not bounded_candidates:
        bounded_candidates = [{"name": "clean_robust_extents_fallback", "scale": initial_scale, "axis_scale_ratios": []}]

    target_points = downsample_points(scale_points, args.scale_samples)
    target_pcd = point_cloud_from_numpy(o3d, target_points, args.scale_eval_voxel_size)
    target_points_eval = point_cloud_to_numpy(target_pcd)
    # Opt-in: the floor-to-top candidate is already computed above, so record
    # it on the fallback paths too. The returned scale is unchanged.
    fallback_extra = {"floor_top": floor_top_diagnostics} if args.scale_fallback_floor_top_diagnostics else {}
    if len(target_points_eval) < args.scale_min_eval_points:
        return initial_scale, {
            **initial_diagnostics,
            "strategy": "candidate_trimmed",
            "accepted": False,
            "reason": "not_enough_target_points",
            "target_points": int(len(target_points_eval)),
            "fallback_scale": initial_scale,
            **fallback_extra,
        }

    mesh_points = mesh_sample_points(mesh, args.scale_samples, seed=args.scale_random_seed)
    if len(mesh_points) < args.scale_min_eval_points:
        return initial_scale, {
            **initial_diagnostics,
            "strategy": "candidate_trimmed",
            "accepted": False,
            "reason": "not_enough_mesh_points",
            "mesh_points": int(len(mesh_points)),
            "fallback_scale": initial_scale,
            **fallback_extra,
        }

    target_anchor, anchor_diagnostics = lower_band_anchor(target_points_eval, args)
    if support_height is not None:
        target_anchor = set_axis_coordinate(target_anchor, up, support_height)
        anchor_diagnostics["moved_to_support_height"] = support_height
    target_extents = cloud_extents(target_points_eval, args.scale_extent_low_percentile, args.scale_extent_high_percentile, args)
    reference_height, height_diagnostics = consensus_scale_height(
        clean_points,
        target_points_eval,
        mesh,
        args,
    )
    scored = [
        score_scale_candidate(
            candidate,
            mesh_points,
            mesh,
            target_points_eval,
            target_pcd,
            target_anchor,
            target_extents,
            reference_height,
            args,
            o3d,
        )
        for candidate in bounded_candidates
    ]
    scored.sort(key=lambda item: item["score"])
    best = scored[0]
    best_scale = float(best["scale"])
    return best_scale, {
        **initial_diagnostics,
        "strategy": "candidate_trimmed",
        "accepted": True,
        "initial_clean_scale": initial_scale,
        "selected_scale": best_scale,
        "selected_candidate": best,
        "candidate_count": int(len(candidates)),
        "bounded_candidate_count": int(len(bounded_candidates)),
        "allowed_scale_range": [float(min_allowed), float(max_allowed)],
        "target_points": int(len(target_points_eval)),
        "mesh_points": int(len(mesh_points)),
        "target_anchor": anchor_diagnostics,
        "floor_top": floor_top_diagnostics,
        "height_reference": height_diagnostics,
        "top_candidates": scored[: min(len(scored), args.scale_report_top_k)],
    }


def estimate_metric_scale(
    clean_points: np.ndarray,
    scale_points: np.ndarray,
    mesh: trimesh.Trimesh,
    args: argparse.Namespace,
    support_height: float | None = None,
) -> tuple[float, dict[str, Any]]:
    if args.scale_strategy == "robust-extents":
        scale, diagnostics = estimate_uniform_scale(clean_points, mesh, args)
        diagnostics["strategy"] = "robust-extents"
        return scale, diagnostics
    return estimate_candidate_trimmed_scale(clean_points, scale_points, mesh, args, support_height)


def normalize_scaled_mesh(mesh: trimesh.Trimesh, scale: float, output_path: Path) -> dict[str, Any]:
    mesh.apply_scale(scale)
    bounds_before_anchor = mesh.bounds.astype(np.float64)
    anchor = np.array(
        [
            (bounds_before_anchor[0, 0] + bounds_before_anchor[1, 0]) / 2.0,
            bounds_before_anchor[0, 1],
            (bounds_before_anchor[0, 2] + bounds_before_anchor[1, 2]) / 2.0,
        ],
        dtype=np.float64,
    )
    # After this translation, the mesh's local origin is its bottom-center
    # contact anchor. The placement JSON translation can therefore mean "put the
    # object base here" instead of "put an arbitrary TRELLIS origin here".
    mesh.apply_translation(-anchor)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path)
    return {
        "bounds_before_anchor": bounds_before_anchor.tolist(),
        "anchor_removed": anchor.tolist(),
        "bounds_after_anchor": mesh.bounds.astype(np.float64).tolist(),
    }


def load_object_records(segments_dir: Path, manifest_name: str, objects: set[str] | None) -> list[dict[str, Any]]:
    manifest_path = segments_dir / manifest_name
    if not manifest_path.exists():
        raise FileNotFoundError(f"Object manifest not found: {manifest_path}")
    manifest = load_json(manifest_path)
    records = []
    for item in manifest.get("objects", []):
        name = item.get("name")
        if not name or objects is not None and name not in objects:
            continue
        records.append(item)
    if not records:
        raise ValueError(f"No matching objects found in {manifest_path}")
    return records


def load_trellis_mesh_paths(segments_dir: Path, trellis_manifest_name: str) -> dict[str, Path]:
    manifest_path = segments_dir / trellis_manifest_name
    if not manifest_path.exists():
        return {}
    manifest = load_json(manifest_path)
    paths: dict[str, Path] = {}
    for item in manifest.get("objects", []):
        object_name = item.get("object")
        glb = item.get("glb")
        if object_name and glb and Path(glb).exists():
            paths[object_name] = Path(glb)
    return paths


def load_object_points(record: dict[str, Any]) -> tuple[np.ndarray, Path]:
    point_path = Path(record.get("point_cloud_npz") or Path(record["object_dir"]) / "point_cloud.npz")
    if not point_path.exists():
        raise FileNotFoundError(f"Point cloud not found for {record.get('name')}: {point_path}")
    data = np.load(point_path)
    if "points" not in data:
        raise ValueError(f"{point_path} does not contain a 'points' array")
    points = np.asarray(data["points"], dtype=np.float64)
    if len(points) == 0:
        raise ValueError(f"{point_path} contains no points")
    return points, point_path


def resolve_mesh_path(record: dict[str, Any], trellis_paths: dict[str, Path], mesh_subdir: str, glb_name: str) -> Path:
    name = record["name"]
    fallback = Path(record["object_dir"]) / mesh_subdir / glb_name
    mesh_path = trellis_paths.get(name, fallback)
    if not mesh_path.exists():
        raise FileNotFoundError(f"TRELLIS mesh not found for {name}: {mesh_path}")
    return mesh_path


def extrinsic_to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    if extrinsic.shape == (4, 4):
        return extrinsic.astype(np.float64)
    if extrinsic.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3, :] = extrinsic
        return full
    raise ValueError(f"Unsupported extrinsic shape: {extrinsic.shape}")


def sample_indices(length: int, max_count: int) -> np.ndarray:
    if max_count <= 0 or length <= max_count:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, max_count).astype(np.int64)


def da3_scene_points(dataset_dir: Path, args: argparse.Namespace) -> np.ndarray:
    cache_path = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if not cache_path.exists():
        raise FileNotFoundError(f"DA3 cache not found: {cache_path}")
    data = np.load(cache_path, allow_pickle=True)
    depth = data["depth"]
    intrinsics = data["intrinsics"]
    extrinsics = data["extrinsics"]
    conf = data["conf"] if "conf" in data.files else None

    scene_points = []
    for view_index in range(depth.shape[0]):
        current_depth = depth[view_index]
        valid = np.isfinite(current_depth) & (current_depth > 0)
        if conf is not None and np.size(conf) and conf[view_index].shape == current_depth.shape:
            finite_conf = conf[view_index][np.isfinite(conf[view_index])]
            if len(finite_conf):
                threshold = np.percentile(finite_conf, args.scene_conf_percentile)
                valid &= conf[view_index] >= threshold

        ys, xs = np.where(valid)
        chosen = sample_indices(len(xs), args.max_scene_points_per_view)
        ys, xs = ys[chosen], xs[chosen]
        z = current_depth[ys, xs].astype(np.float64)
        fx, fy = float(intrinsics[view_index, 0, 0]), float(intrinsics[view_index, 1, 1])
        cx, cy = float(intrinsics[view_index, 0, 2]), float(intrinsics[view_index, 1, 2])
        x = (xs.astype(np.float64) - cx) * z / fx
        y = (ys.astype(np.float64) - cy) * z / fy
        points_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)
        cam_to_world = np.linalg.inv(extrinsic_to_4x4(extrinsics[view_index]))
        points_world = (cam_to_world @ points_cam.T).T[:, :3]
        scene_points.append(points_world)

    if not scene_points:
        raise RuntimeError("No DA3 scene points were reconstructed")
    points = np.concatenate(scene_points, axis=0)
    chosen = sample_indices(len(points), args.max_scene_points)
    return points[chosen].astype(np.float64)


def detect_support_planes(scene_points: np.ndarray, args: argparse.Namespace) -> list[SupportPlane]:
    o3d = import_open3d()

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(scene_points)
    if args.scene_voxel_size > 0:
        pcd = pcd.voxel_down_sample(args.scene_voxel_size)

    up = axis_to_vector(args.world_up_axis)
    planes: list[SupportPlane] = []
    if args.plane_ransac_seed >= 0:
        o3d.utility.random.seed(args.plane_ransac_seed)
    remaining = pcd
    for plane_index in range(args.max_support_planes):
        if len(remaining.points) < args.min_plane_inliers:
            break
        model, inliers = remaining.segment_plane(
            distance_threshold=args.plane_distance_threshold,
            ransac_n=3,
            num_iterations=args.plane_ransac_iterations,
        )
        if len(inliers) < args.min_plane_inliers:
            break

        normal = np.array(model[:3], dtype=np.float64)
        normal /= np.linalg.norm(normal)
        d = float(model[3])
        if float(np.dot(normal, up)) < 0:
            normal *= -1.0
            d *= -1.0
        alignment = float(np.dot(normal, up))
        if alignment >= args.min_support_up_alignment:
            planes.append(
                SupportPlane(
                    name=f"support_{len(planes) + 1:03d}",
                    normal=normal,
                    d=d,
                    num_inliers=int(len(inliers)),
                    up_alignment=alignment,
                )
            )
        remaining = remaining.select_by_index(inliers, invert=True)
        print(
            f"[Support] candidate {plane_index + 1}: "
            f"inliers={len(inliers)} up_alignment={alignment:.3f}"
        )

    return planes


def fallback_support_plane(object_records: list[dict[str, Any]], object_points_by_name: dict[str, np.ndarray], args: argparse.Namespace) -> SupportPlane:
    up = axis_to_vector(args.world_up_axis)
    low_values = []
    for record in object_records:
        points = object_points_by_name[record["name"]]
        heights = points @ up
        low_values.append(float(np.percentile(heights, args.contact_low_percentile)))
    support_height = float(np.median(low_values))
    return SupportPlane(
        name="fallback_support_001",
        normal=up,
        d=-support_height,
        num_inliers=0,
        up_alignment=1.0,
    )


def signed_plane_distances(points: np.ndarray, plane: SupportPlane) -> np.ndarray:
    return points @ plane.normal + plane.d


def project_points_to_plane(points: np.ndarray, plane: SupportPlane) -> np.ndarray:
    distances = signed_plane_distances(points, plane)
    return points - distances[:, None] * plane.normal[None, :]


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    return trimesh.transformations.rotation_matrix(float(angle), axis)[:3, :3]


def yaw_angle_from_rotation(rotation: np.ndarray, up: np.ndarray) -> float:
    basis_a, _ = horizontal_basis(up)
    rotated = rotation @ basis_a
    rotated -= float(rotated @ up) * up
    norm = np.linalg.norm(rotated)
    if norm < 1e-8:
        return 0.0
    rotated /= norm
    return float(math.atan2(float(up @ np.cross(basis_a, rotated)), float(basis_a @ rotated)))


def horizontal_extent_norm(points: np.ndarray, up: np.ndarray, args: argparse.Namespace) -> float:
    basis_a, basis_b = horizontal_basis(up)
    coords = np.stack([points @ basis_a, points @ basis_b], axis=1)
    extents = robust_extents(coords, args.extent_low_percentile, args.extent_high_percentile)
    return float(np.linalg.norm(extents))


def mesh_sample_points(
    mesh: trimesh.Trimesh,
    max_samples: int,
    seed: int | None = None,
) -> np.ndarray:
    if max_samples <= 0:
        return np.asarray(mesh.vertices, dtype=np.float64)
    if len(mesh.faces) > 0:
        points, _ = trimesh.sample.sample_surface(mesh, max_samples, seed=seed)
        return np.asarray(points, dtype=np.float64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    return vertices[sample_indices(len(vertices), max_samples)]


def point_cloud_from_numpy(o3d: Any, points: np.ndarray, voxel_size: float) -> Any:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    if voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    return pcd


def transformed_points(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return (rotation @ points.T).T + translation[None, :]


def trimmed_rmse(source_points: np.ndarray, target_pcd: Any, o3d: Any, trim_percentile: float) -> float:
    source_pcd = point_cloud_from_numpy(o3d, source_points, 0.0)
    distances = np.asarray(source_pcd.compute_point_cloud_distance(target_pcd), dtype=np.float64)
    distances = distances[np.isfinite(distances)]
    if len(distances) == 0:
        return float("inf")
    threshold = np.percentile(distances, np.clip(trim_percentile, 1.0, 100.0))
    kept = distances[distances <= threshold]
    if len(kept) == 0:
        kept = distances
    return float(np.sqrt(np.mean(np.square(kept))))


def auto_icp_correspondence_distance(object_points: np.ndarray, args: argparse.Namespace) -> float:
    extents = robust_extents(object_points, args.extent_low_percentile, args.extent_high_percentile)
    diagonal = float(np.linalg.norm(extents))
    return float(max(0.02, min(0.20, 0.15 * diagonal)))


def refine_alignment_with_icp(
    mesh: trimesh.Trimesh,
    object_points: np.ndarray,
    anchor: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], bool]:
    o3d = import_open3d()
    up = axis_to_vector(args.world_up_axis)
    local_source = mesh_sample_points(mesh, args.icp_samples, seed=args.scale_random_seed + 1)
    if len(local_source) < args.icp_min_points or len(object_points) < args.icp_min_points:
        return anchor, np.eye(3, dtype=np.float64), {
            "accepted": False,
            "reason": "not_enough_points",
            "num_mesh_points": int(len(local_source)),
            "num_object_points": int(len(object_points)),
        }, False

    target_points = object_points[sample_indices(len(object_points), args.icp_samples)]
    target_pcd = point_cloud_from_numpy(o3d, target_points, args.icp_voxel_size)
    source_initial = local_source + anchor[None, :]
    source_pcd = point_cloud_from_numpy(o3d, source_initial, args.icp_voxel_size)
    if len(source_pcd.points) < args.icp_min_points or len(target_pcd.points) < args.icp_min_points:
        return anchor, np.eye(3, dtype=np.float64), {
            "accepted": False,
            "reason": "not_enough_points_after_downsample",
            "num_mesh_points": int(len(source_pcd.points)),
            "num_object_points": int(len(target_pcd.points)),
        }, False

    max_correspondence = args.icp_max_correspondence_distance
    if max_correspondence <= 0:
        max_correspondence = auto_icp_correspondence_distance(object_points, args)

    result = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_correspondence,
        np.eye(4, dtype=np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=args.icp_max_iterations),
    )

    full_transform = np.asarray(result.transformation, dtype=np.float64)
    yaw_angle = yaw_angle_from_rotation(full_transform[:3, :3], up)
    yaw_rotation = rotation_about_axis(up, yaw_angle)
    candidate_anchor = yaw_rotation @ anchor + full_transform[:3, 3]
    candidate_anchor = set_axis_coordinate(candidate_anchor, up, float(anchor @ up))

    initial_eval_points = source_initial
    candidate_eval_points = transformed_points(local_source, yaw_rotation, candidate_anchor)
    initial_rmse = trimmed_rmse(initial_eval_points, target_pcd, o3d, args.icp_rmse_trim_percentile)
    refined_rmse = trimmed_rmse(candidate_eval_points, target_pcd, o3d, args.icp_rmse_trim_percentile)
    improvement = 0.0 if not np.isfinite(initial_rmse) or initial_rmse <= 1e-8 else (initial_rmse - refined_rmse) / initial_rmse

    horizontal_delta = candidate_anchor - anchor
    horizontal_delta -= float(horizontal_delta @ up) * up
    horizontal_delta_norm = float(np.linalg.norm(horizontal_delta))
    max_translation = args.icp_max_translation_frac * max(horizontal_extent_norm(object_points, up, args), 1e-8)
    max_yaw = math.radians(args.icp_max_yaw_deg)

    diagnostics = {
        "accepted": False,
        "num_mesh_points": int(len(source_pcd.points)),
        "num_object_points": int(len(target_pcd.points)),
        "max_correspondence_distance": float(max_correspondence),
        "fitness": float(result.fitness),
        "inlier_rmse": float(result.inlier_rmse),
        "initial_trimmed_rmse": initial_rmse,
        "refined_trimmed_rmse": refined_rmse,
        "rmse_improvement_fraction": improvement,
        "yaw_delta_degrees": math.degrees(yaw_angle),
        "horizontal_translation_delta": horizontal_delta.tolist(),
        "horizontal_translation_delta_norm": horizontal_delta_norm,
        "max_allowed_translation_delta": float(max_translation),
        "full_icp_transform": full_transform.tolist(),
        "constrained_translation": candidate_anchor.tolist(),
        "constrained_quaternion_xyzw": rotation_matrix_to_quaternion_xyzw(yaw_rotation),
    }

    rejection_reasons = []
    if abs(yaw_angle) > max_yaw:
        rejection_reasons.append("yaw_gate")
    if horizontal_delta_norm > max_translation:
        rejection_reasons.append("translation_gate")
    if improvement < args.icp_min_rmse_improvement:
        rejection_reasons.append("rmse_improvement_gate")
    if not np.isfinite(refined_rmse):
        rejection_reasons.append("invalid_rmse")

    if rejection_reasons:
        diagnostics["reason"] = ",".join(rejection_reasons)
        if args.force_icp_result:
            diagnostics["forced"] = True
            diagnostics["would_reject_reason"] = diagnostics["reason"]
            diagnostics["accepted"] = True
            return candidate_anchor, yaw_rotation, diagnostics, True
        return anchor, np.eye(3, dtype=np.float64), diagnostics, False

    diagnostics["accepted"] = True
    return candidate_anchor, yaw_rotation, diagnostics, True


def fit_yaw_xy_from_start(
    mesh_points: np.ndarray,
    mesh_tree: Any,
    cloud: np.ndarray,
    yaw: float,
    translation: np.ndarray,
    args: argparse.Namespace,
) -> tuple[float, np.ndarray, float]:
    """Constrained ICP in the leveled frame: mesh point m lands at Yaw(yaw) m + translation.

    Only yaw about +Y and the x/z translation move; the height stays on the
    support plane. Correspondences run cloud -> mesh (each observed point to its
    nearest mesh point), so the mesh's unobserved side never pulls the fit, and
    the worst matches are trimmed every iteration.
    """
    translation = translation.copy()
    distances = np.zeros(len(cloud))
    for _ in range(args.joint_fit_iterations):
        c, s = math.cos(yaw), math.sin(yaw)
        # Cloud into the mesh frame, so one KD-tree on the mesh serves every iteration.
        local = cloud - translation
        local = np.stack([c * local[:, 0] - s * local[:, 2], local[:, 1], s * local[:, 0] + c * local[:, 2]], axis=1)
        distances, index = mesh_tree.query(local)
        keep = distances <= np.percentile(distances, args.joint_fit_trim_percentile)
        src = mesh_points[index[keep]][:, [0, 2]]
        dst = cloud[keep][:, [0, 2]]
        src_c, dst_c = src - src.mean(axis=0), dst - dst.mean(axis=0)
        # Rotation [[c, s], [-s, c]] on (x, z) matches rotation_about_axis(+Y).
        new_yaw = math.atan2(
            float(np.sum(dst_c[:, 0] * src_c[:, 1] - dst_c[:, 1] * src_c[:, 0])),
            float(np.sum(dst_c[:, 0] * src_c[:, 0] + dst_c[:, 1] * src_c[:, 1])),
        )
        c, s = math.cos(new_yaw), math.sin(new_yaw)
        new_xz = dst.mean(axis=0) - np.array([[c, s], [-s, c]]) @ src.mean(axis=0)
        moved = abs(math.remainder(new_yaw - yaw, math.tau)) + float(np.linalg.norm(new_xz - translation[[0, 2]]))
        yaw, translation[[0, 2]] = new_yaw, new_xz
        if moved < 1e-5:
            break
    c, s = math.cos(yaw), math.sin(yaw)
    local = cloud - translation
    local = np.stack([c * local[:, 0] - s * local[:, 2], local[:, 1], s * local[:, 0] + c * local[:, 2]], axis=1)
    distances, _ = mesh_tree.query(local)
    return yaw, translation, trimmed_distance_rmse(distances, args.joint_fit_trim_percentile)


def visible_mesh_to_cloud_rmse(
    mesh_points: np.ndarray,
    mesh_normals: np.ndarray,
    yaw: float,
    translation: np.ndarray,
    camera_centers: np.ndarray,
    cloud_tree: Any,
    trim_percentile: float,
) -> float:
    """Trimmed RMSE from the mesh surface facing any camera to the cloud.

    Surface facing a camera should have been observed, so cloud should lie near
    it; surface facing away is skipped. Self-occlusion is ignored.
    """
    rotation = rotation_about_axis(np.array([0.0, 1.0, 0.0], dtype=np.float64), yaw)
    placed = mesh_points @ rotation.T + translation
    normals = mesh_normals @ rotation.T
    facing = np.zeros(len(placed), dtype=bool)
    for center in camera_centers:
        facing |= np.einsum("ij,ij->i", normals, center - placed) > 0.0
    if not np.any(facing):
        return 0.0
    distances, _ = cloud_tree.query(placed[facing])
    return trimmed_distance_rmse(distances, trim_percentile)


def joint_fit_yaw_xy(
    mesh: trimesh.Trimesh,
    object_points: np.ndarray,
    anchor: np.ndarray,
    camera_centers: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Global yaw + horizontal-position fit of a base-centred mesh, leveled frame (+Y up).

    Starts from the cloud's horizontal median (not the support anchor, which sits
    wherever the cloud's lowest points happen to be) at --joint-fit-yaw-starts
    evenly spaced yaws and runs fit_yaw_xy_from_start from each. Cloud -> mesh
    distance alone cannot tell facings apart when a half-seen object fits the mesh
    several ways, so the starts are ranked by cloud -> mesh RMSE plus
    --joint-fit-visible-weight times the RMSE from the mesh surface facing the
    object's cameras to the cloud. The best fit facing at least 60 degrees away is
    recorded so ambiguous facings are visible.
    """
    from scipy.spatial import cKDTree

    mesh_points, face_index = trimesh.sample.sample_surface(mesh, args.joint_fit_samples, seed=args.scale_random_seed + 2)
    mesh_points = np.asarray(mesh_points, dtype=np.float64)
    mesh_normals = np.asarray(mesh.face_normals, dtype=np.float64)[face_index]
    cloud = downsample_points(object_points, args.joint_fit_samples)
    mesh_tree = cKDTree(mesh_points)
    cloud_tree = cKDTree(cloud)
    start = anchor.copy()
    start[[0, 2]] = np.median(cloud[:, [0, 2]], axis=0)

    fits = []
    for k in range(args.joint_fit_yaw_starts):
        yaw, translation, rmse = fit_yaw_xy_from_start(
            mesh_points, mesh_tree, cloud, 2.0 * math.pi * k / args.joint_fit_yaw_starts, start, args
        )
        visible = 0.0
        if args.joint_fit_visible_weight > 0.0 and len(camera_centers):
            visible = visible_mesh_to_cloud_rmse(
                mesh_points, mesh_normals, yaw, translation, camera_centers, cloud_tree, args.joint_fit_trim_percentile
            )
        fits.append({"yaw": yaw, "translation": translation, "cloud_to_mesh": rmse, "visible_mesh_to_cloud": visible,
                     "score": rmse + args.joint_fit_visible_weight * visible})
    fits.sort(key=lambda fit: fit["score"])
    best = fits[0]
    runner_up = next((fit for fit in fits[1:] if abs(math.degrees(math.remainder(fit["yaw"] - best["yaw"], math.tau))) >= 60.0), None)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return best["translation"], rotation_about_axis(up, best["yaw"]), {
        "yaw_degrees": math.degrees(best["yaw"]) % 360.0,
        "score": best["score"],
        "cloud_to_mesh_rmse": best["cloud_to_mesh"],
        "visible_mesh_to_cloud_rmse": best["visible_mesh_to_cloud"],
        "visible_weight": float(args.joint_fit_visible_weight),
        "cameras": int(len(camera_centers)),
        "start_translation": start.tolist(),
        "shift_from_support_anchor": float(np.linalg.norm(best["translation"] - anchor)),
        "yaw_starts": int(args.joint_fit_yaw_starts),
        "trim_percentile": float(args.joint_fit_trim_percentile),
        "runner_up": None if runner_up is None else {
            "yaw_degrees": math.degrees(runner_up["yaw"]) % 360.0,
            "score": runner_up["score"],
            "score_ratio": runner_up["score"] / max(best["score"], 1e-12),
        },
    }


def support_anchor_for_object(
    object_points: np.ndarray,
    support_planes: list[SupportPlane],
    args: argparse.Namespace,
) -> tuple[np.ndarray, SupportPlane | None, str, dict[str, Any]]:
    best_plane = None
    best_score = np.inf
    best_low_distance = np.inf
    diagnostics: dict[str, Any] = {}

    for plane in support_planes:
        distances = signed_plane_distances(object_points, plane)
        low_distance = float(np.percentile(distances, args.contact_low_percentile))
        abs_score = abs(low_distance)
        diagnostics[plane.name] = {
            "low_distance": low_distance,
            "abs_low_distance": abs_score,
            "num_points": int(len(object_points)),
        }
        if abs_score < best_score:
            best_score = abs_score
            best_low_distance = low_distance
            best_plane = plane

    if best_plane is None or best_score > args.max_support_distance:
        center = np.median(object_points, axis=0)
        return center, None, "object_median_fallback", {
            "reason": "no_support_plane_within_threshold",
            "best_abs_low_distance": None if best_plane is None else best_score,
            "plane_candidates": diagnostics,
        }

    distances = signed_plane_distances(object_points, best_plane)
    min_distance = float(np.percentile(distances, args.contact_low_percentile))
    contact_mask = distances <= min_distance + args.contact_band_thickness
    contact_points = object_points[contact_mask]
    if len(contact_points) < args.min_contact_points:
        contact_count = int(len(contact_points))
        contact_points = object_points[np.argsort(distances)[: args.min_contact_points]]
    else:
        contact_count = int(len(contact_points))

    projected = project_points_to_plane(contact_points, best_plane)
    anchor = np.median(projected, axis=0)
    return anchor, best_plane, "support_contact_band", {
        "support_plane": best_plane.name,
        "best_low_distance": best_low_distance,
        "best_abs_low_distance": best_score,
        "contact_band_thickness": args.contact_band_thickness,
        "contact_low_percentile": args.contact_low_percentile,
        "contact_points": contact_count,
        "anchor": anchor.tolist(),
        "plane_candidates": diagnostics,
    }


def leveled_frame_rotation(plane: SupportPlane | None, args: argparse.Namespace) -> np.ndarray:
    """Rotation taking the object's support normal (or the world up axis without one) onto +Y."""
    up = plane.normal if plane is not None else axis_to_vector(args.world_up_axis)
    return rotation_matrix_between_vectors(up, np.array([0.0, 1.0, 0.0], dtype=np.float64))


def set_axis_coordinate(point: np.ndarray, axis: np.ndarray, value: float) -> np.ndarray:
    return point + (value - float(point @ axis)) * axis


def horizontal_basis(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(helper, up))) > 0.9:
        helper = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    first = np.cross(up, helper)
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    second /= np.linalg.norm(second)
    return first, second


def flatten_support_heights(
    alignments: list[ObjectAlignment],
    args: argparse.Namespace,
    support_normals: dict[str, np.ndarray] | None = None,
) -> None:
    if args.preserve_support_plane_tilt:
        return
    up = axis_to_vector(args.world_up_axis)
    groups: dict[str, list[ObjectAlignment]] = {}
    for item in alignments:
        groups.setdefault(item.support_plane or "__no_support__", []).append(item)

    for support_name, group in groups.items():
        if len(group) < 2:
            continue
        # Heights along the world axis are off the plane when the floor is
        # tilted against it; along the plane's own normal they are not.
        group_up = up if support_normals is None else support_normals.get(support_name, up)
        height = float(np.median([item.translation @ group_up for item in group]))
        for item in group:
            old_translation = item.translation.copy()
            item.translation = set_axis_coordinate(item.translation, group_up, height)
            item.placement_method += "+flat_support_height"
            item.diagnostics.setdefault("postprocess", {})["flat_support_height"] = {
                "support_group": support_name,
                "height": height,
                "old_translation": old_translation.tolist(),
                "new_translation": item.translation.tolist(),
            }


def split_prompts(raw: str | None) -> set[str]:
    return {item.strip() for item in (raw or "").split(",") if item.strip()}


def rest_eligible(prompt: str | None, elevation: float | None, args: argparse.Namespace) -> bool:
    """True when resting is on, the prompt may rest on a support object, and its cloud starts raised above the plane."""
    if not rest_enabled(args) or elevation is None:
        return False
    return prompt in split_prompts(args.rest_object_prompts) and float(elevation) > args.rest_min_elevation


def rest_enabled(args: argparse.Namespace) -> bool:
    return bool(args.rest_object_prompts and (args.rest_support_prompts or args.rest_on_scene_points))


def scene_layer_under_object(
    scene_points: np.ndarray,
    object_points: np.ndarray,
    plane: SupportPlane,
    cloud_base: float,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    """Height of the highest wide flat layer of room points under an object, or None.

    Looks at scene points within --rest-scene-radius of the object's cloud centre, between
    --rest-min-elevation above the plane and --rest-scene-above over the cloud's base, without the object's
    own points. Walking down in 1 cm steps, the first 3 cm band that covers at least --rest-scene-min-cells
    5 cm cells is the surface: thin things near the object (chair arms, a canister's side) cover too few cells.
    """
    from scipy.spatial import cKDTree

    centre = np.median(object_points, axis=0)
    offsets = scene_points - centre
    horizontal = offsets - np.outer(offsets @ plane.normal, plane.normal)
    heights = signed_plane_distances(scene_points, plane)
    keep = (
        (np.linalg.norm(horizontal, axis=1) < args.rest_scene_radius)
        & (heights > args.rest_min_elevation)
        & (heights <= cloud_base + args.rest_scene_above)
    )
    candidates = scene_points[keep]
    if not len(candidates):
        return None
    not_own = cKDTree(object_points).query(candidates)[0] >= 0.02
    candidates, kept_heights, kept_horizontal = candidates[not_own], heights[keep][not_own], horizontal[keep][not_own]
    if not len(candidates):
        return None
    first, second = horizontal_basis(plane.normal)
    cells = np.floor(np.stack([kept_horizontal @ first, kept_horizontal @ second], axis=1) / 0.05).astype(np.int64)
    for bottom in np.arange(float(kept_heights.max()), args.rest_min_elevation, -0.01):
        band = (kept_heights >= bottom - 0.03) & (kept_heights < bottom)
        covered = len(np.unique(cells[band], axis=0)) if band.any() else 0
        if covered >= args.rest_scene_min_cells:
            layer = (kept_heights >= bottom - 0.05) & (kept_heights < bottom)
            return {"height": float(np.median(kept_heights[layer])), "cells": int(covered), "points": int(layer.sum())}
    return None


def rest_objects_on_supports(
    alignments: list[ObjectAlignment],
    support_planes: list[SupportPlane],
    object_points_by_name: dict[str, np.ndarray],
    args: argparse.Namespace,
    scene_points: np.ndarray | None = None,
) -> None:
    """Put raised objects (a monitor on a table) on the top of the support mesh under them.

    Runs after every object is placed. For each eligible object whose cloud starts more than
    --rest-min-elevation above its support plane, the placed meshes of the --rest-support-prompts objects
    are searched within --rest-search-radius of the object's cloud centre; the highest surface there is the
    support's top. The support whose top is closest to the cloud's base (within --rest-max-gap) wins and the
    object's base is set to that height. Without such a support the base keeps the cloud's own height
    instead of the plane's. Only the height changes; the horizontal position and yaw stay as fitted.

    With --rest-on-scene-points, an object with no support mesh under it (or every object, when no support
    prompts are given) rests on the highest wide flat layer of room points under it, so a table that is only
    points in the scene can still carry objects.
    """
    if not rest_enabled(args):
        return
    support_prompts = split_prompts(args.rest_support_prompts)
    planes = {plane.name: plane for plane in support_planes}
    supports = []
    for item in alignments:
        if item.prompt not in support_prompts:
            continue
        # Even surface samples, so the top is found however coarsely the mesh is triangulated.
        local = np.asarray(trimesh.load(item.aligned_mesh, force="mesh").sample(50_000), dtype=np.float64)
        supports.append((item, local @ item.rotation.T + item.translation))
    print(f"[Rest] {len(supports)} support object(s): {', '.join(item.name for item, _ in supports) or 'none'}")

    for item in alignments:
        support_info = item.diagnostics.get("support", {})
        elevation = support_info.get("best_low_distance")
        plane = planes.get(item.support_plane or "")
        if plane is None or not rest_eligible(item.prompt, elevation, args):
            continue
        points = object_points_by_name[item.name]
        centre = np.median(points, axis=0)
        cloud_base = float(elevation)
        best = None
        for support, vertices in supports:
            offsets = vertices - centre
            horizontal = offsets - np.outer(offsets @ plane.normal, plane.normal)
            near = vertices[np.linalg.norm(horizontal, axis=1) < args.rest_search_radius]
            if len(near) < 20:
                continue
            top = float(np.percentile(signed_plane_distances(near, plane), 98.0))
            gap = abs(top - cloud_base)
            if gap <= args.rest_max_gap and (best is None or gap < best[2]):
                best = (support, top, gap)
        scene_layer = None
        if best is None and args.rest_on_scene_points and scene_points is not None:
            scene_layer = scene_layer_under_object(scene_points, points, plane, cloud_base, args)
        old_translation = item.translation.copy()
        target = best[1] if best is not None else scene_layer["height"] if scene_layer is not None else cloud_base
        item.translation = item.translation + (target - float(signed_plane_distances(item.translation[None, :], plane)[0])) * plane.normal
        if "anchor" in support_info:
            support_info["anchor"] = item.translation.tolist()
        method = f"rest_on_{best[0].name}" if best is not None else "rest_on_scene_layer" if scene_layer is not None else "rest_on_cloud_base"
        item.placement_method += f"+{method}"
        item.diagnostics.setdefault("postprocess", {})["rest_on_support"] = {
            "support_object": None if best is None else best[0].name,
            "support_top_height": None if best is None else best[1],
            "cloud_base_height": cloud_base,
            "gap": None if best is None else best[2],
            "scene_layer": scene_layer,
            "old_translation": old_translation.tolist(),
            "new_translation": item.translation.tolist(),
        }
        where = f"{best[0].name} top" if best is not None else (
            f"the scene layer ({scene_layer['cells']} cells, {scene_layer['points']} points)" if scene_layer is not None else "its cloud base (no surface found under it)"
        )
        print(f"[Rest] {item.name}: base {float(signed_plane_distances(old_translation[None, :], plane)[0]):+.3f} -> {target:+.3f} m on {where}")


def horizontal_candidate_axes(up: np.ndarray) -> list[tuple[str, np.ndarray]]:
    candidates = []
    for name in ("x", "y", "z"):
        axis = axis_to_vector(name)
        if abs(float(np.dot(axis, up))) < 0.5:
            candidates.append((name, axis))
    if len(candidates) < 2:
        raise ValueError("Could not find two horizontal axes for line snapping")
    return candidates


def axis_aligned_line_projection(
    translations: np.ndarray,
    up: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    candidates = horizontal_candidate_axes(up)
    if args.line_snap_axis == "auto":
        variances = [(name, axis, float(np.var(translations @ axis))) for name, axis in candidates]
        line_name, line_axis, _ = max(variances, key=lambda item: item[2])
    else:
        line_axis = axis_to_vector(args.line_snap_axis)
        if abs(float(np.dot(line_axis, up))) >= 0.5:
            raise ValueError(f"--line-snap-axis {args.line_snap_axis} is not horizontal for --world-up-axis {args.world_up_axis}")
        line_name = args.line_snap_axis

    cross_candidates = [(name, axis) for name, axis in candidates if abs(float(np.dot(axis, line_axis))) < 0.5]
    if not cross_candidates:
        raise ValueError(f"No horizontal cross-axis found for line snap axis {line_name}")
    cross_name, cross_axis = cross_candidates[0]
    cross_value = float(np.median(translations @ cross_axis))

    projected = []
    residuals = []
    for point in translations:
        snapped = set_axis_coordinate(point, cross_axis, cross_value)
        projected.append(snapped)
        residuals.append(float(np.linalg.norm(snapped - point)))

    return np.stack(projected, axis=0), {
        "line_snap_mode": "axis",
        "line_axis": line_name,
        "fixed_axis": cross_name,
        "fixed_axis_value": cross_value,
        "residuals": residuals,
    }


def best_fit_line_projection(
    translations: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    basis_a, basis_b = horizontal_basis(up)
    coords = np.array([[point @ basis_a, point @ basis_b] for point in translations], dtype=np.float64)
    center = coords.mean(axis=0)
    centered = coords - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    projected_coords = center + np.outer(centered @ direction, direction)

    projected = []
    residuals = []
    for point, projected_coord in zip(translations, projected_coords):
        height = float(point @ up)
        snapped = projected_coord[0] * basis_a + projected_coord[1] * basis_b + height * up
        projected.append(snapped)
        residuals.append(float(np.linalg.norm(snapped - point)))
    return np.stack(projected, axis=0), {
        "line_snap_mode": "best_fit",
        "line_center_2d": center.tolist(),
        "line_direction_2d": direction.tolist(),
        "residuals": residuals,
    }


def snap_object_lines(alignments: list[ObjectAlignment], args: argparse.Namespace) -> None:
    if not args.snap_object_lines:
        return
    up = axis_to_vector(args.world_up_axis)
    groups: dict[tuple[str | None, str | None], list[ObjectAlignment]] = {}
    for item in alignments:
        support_key = item.support_plane if args.line_snap_group == "prompt-support" else None
        groups.setdefault((support_key, item.prompt), []).append(item)

    for (support_name, prompt), group in groups.items():
        if len(group) < args.min_line_snap_objects:
            continue
        shared_height = float(np.median([item.translation @ up for item in group]))
        translations = np.stack([set_axis_coordinate(item.translation, up, shared_height) for item in group], axis=0)
        if args.line_snap_mode == "best-fit":
            projected_translations, line_info = best_fit_line_projection(translations, up)
        else:
            projected_translations, line_info = axis_aligned_line_projection(translations, up, args)

        for index, (item, projected_translation) in enumerate(zip(group, projected_translations)):
            old_translation = item.translation.copy()
            item.translation = projected_translation
            item.placement_method += "+line_snap"
            item.diagnostics.setdefault("postprocess", {})["line_snap"] = {
                "support_plane": support_name,
                "prompt": prompt,
                "line_snap_group": args.line_snap_group,
                "shared_height": shared_height,
                "old_translation": old_translation.tolist(),
                "new_translation": item.translation.tolist(),
                "residual_before_snap": line_info["residuals"][index],
                **{key: value for key, value in line_info.items() if key != "residuals"},
            }


def process_objects(args: argparse.Namespace) -> tuple[list[ObjectAlignment], list[SupportPlane], Path, Path]:
    dataset_dir = DATA_ROOT / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    records = load_object_records(segments_dir, args.manifest_name, parse_object_filter(args.objects))
    trellis_paths = load_trellis_mesh_paths(segments_dir, args.trellis_manifest_name)
    if args.scale_frame == "leveled" and args.mesh_up_axis.startswith("-"):
        print(
            f"[Warn] --scale-frame leveled stands meshes on --mesh-up-axis {args.mesh_up_axis}; TRELLIS meshes are +Y up, "
            "so this scores them upside down. The old -y/-y workaround needs --scale-frame world"
        )

    object_points_by_name = {}
    object_point_paths = {}
    for record in records:
        points, point_path = load_object_points(record)
        object_points_by_name[record["name"]] = points
        object_point_paths[record["name"]] = point_path

    # Camera centres for the joint fit's check that camera-facing mesh surface was observed.
    camera_centers = np.empty((0, 3), dtype=np.float64)
    cache_path = dataset_dir / "da3_outputs" / DA3_CACHE_NAME
    if args.pose_fit == "joint" and cache_path.exists():
        extrinsics = np.load(cache_path, allow_pickle=True)["extrinsics"]
        camera_centers = np.stack([np.linalg.inv(extrinsic_to_4x4(extrinsic))[:3, 3] for extrinsic in extrinsics])

    scene_points = None
    if args.no_scene_planes:
        support_planes = [fallback_support_plane(records, object_points_by_name, args)]
        print("[Support] Using fallback object-low-percentile support plane")
    else:
        scene_points = da3_scene_points(dataset_dir, args)
        support_planes = detect_support_planes(scene_points, args)
        if not support_planes:
            print("[Support] No horizontal scene support plane found; using fallback")
            support_planes = [fallback_support_plane(records, object_points_by_name, args)]

    alignments: list[ObjectAlignment] = []
    for record in records:
        name = record["name"]
        points = object_points_by_name[name]
        mesh_path = resolve_mesh_path(record, trellis_paths, args.mesh_subdir, args.glb_name)
        mesh = load_mesh_as_single_geometry(mesh_path)
        anchor, plane, placement_method, support_diagnostics = support_anchor_for_object(points, support_planes, args)

        # Leveled frame: rotate the clouds so the support normal is +Y and stand
        # the mesh on its own up axis, so scoring compares an upright mesh with
        # an upright cloud. World frame: score in DA3 coordinates, as before.
        if args.scale_frame == "leveled":
            frame_rotation = leveled_frame_rotation(plane, args)
            frame_args = argparse.Namespace(**{**vars(args), "world_up_axis": "y"})
            orient_mesh_up_axis(mesh, args.mesh_up_axis, "y")
        else:
            frame_rotation = np.eye(3, dtype=np.float64)
            frame_args = args
            orient_mesh_up_axis(mesh, args.mesh_up_axis, args.world_up_axis)
        frame_points = points @ frame_rotation.T

        if args.scale_strategy == "robust-extents":
            scale_points = points
            scale_cloud_diagnostics = {
                "requested_source": args.scale_cloud_source,
                "resolved_source": "clean",
                "clean_points": int(len(points)),
                "scale_points": int(len(points)),
                "saved_npz": None,
                "skipped": True,
                "reason": "robust_extents_strategy",
            }
        else:
            scale_points, scale_cloud_path, scale_cloud_diagnostics = build_scale_cloud(record, points, args)
        # In the leveled frame the support plane n.p + d = 0 sits at height y = -d.
        support_height = -plane.d if args.scale_floor_top and args.scale_frame == "leveled" and plane is not None else None
        elevation = support_diagnostics.get("best_low_distance")
        raised = rest_eligible(record.get("prompt"), elevation, args)
        if raised and support_height is not None:
            # Floor-to-top scaling assumes the object stands on this plane; a raised object (on a table)
            # would be stretched from the floor to its top, so score it against its own cloud instead.
            support_height = None
            support_diagnostics["rest_raised"] = {"elevation": float(elevation), "floor_top_scaling": "disabled"}
        scale, scale_diagnostics = estimate_metric_scale(
            frame_points, scale_points @ frame_rotation.T, mesh, frame_args, support_height
        )
        scale_diagnostics["scale_cloud"] = scale_cloud_diagnostics

        output_mesh = Path(record["object_dir"]) / args.aligned_subdir / args.glb_name
        mesh_diagnostics = normalize_scaled_mesh(mesh, scale, output_mesh)

        # The scorer turns the mesh about its base, which normalize_scaled_mesh
        # just made the mesh origin, so its yaw is the placement's yaw. The world
        # frame keeps the identity rotation it always wrote.
        rotation = np.eye(3, dtype=np.float64)
        if args.scale_frame == "leveled":
            yaw_degrees = float(scale_diagnostics.get("selected_candidate", {}).get("yaw_degrees", 0.0))
            rotation = rotation_about_axis(np.array([0.0, 1.0, 0.0], dtype=np.float64), math.radians(yaw_degrees))
        frame_anchor = frame_rotation @ anchor
        icp_diagnostics = None
        if args.pose_fit == "joint":
            views = [view["view_index"] for view in record.get("segmented_views", []) if "view_index" in view]
            object_cameras = camera_centers[views] if views and len(camera_centers) else camera_centers
            # A raised object is rested onto its support only after this fit. Fitting it on the plane,
            # 0.6-0.9 m below its cloud, makes every yaw score the same, so fit it at its own cloud base
            # and put the plane height back afterwards for flattening and resting.
            plane_height = float(frame_anchor[1])
            fit_anchor = frame_anchor.copy()
            if raised:
                fit_anchor[1] = float(np.percentile(frame_points[:, 1], args.contact_low_percentile))
            frame_anchor, rotation, joint_diagnostics = joint_fit_yaw_xy(
                mesh, frame_points, fit_anchor, object_cameras @ frame_rotation.T, frame_args
            )
            frame_anchor[1] = plane_height
            joint_diagnostics["fit_height"] = float(fit_anchor[1])
            joint_diagnostics["fit_at_cloud_base"] = bool(raised)
            scale_diagnostics["joint_fit"] = joint_diagnostics
            yaw_degrees = joint_diagnostics["yaw_degrees"]
            placement_method += "+joint_yaw_xy"
        elif args.pose_fit == "icp":
            yawed_mesh = mesh.copy()
            yawed_mesh.vertices = transformed_points(np.asarray(mesh.vertices, dtype=np.float64), rotation, np.zeros(3))
            frame_anchor, icp_rotation, icp_diagnostics, icp_accepted = refine_alignment_with_icp(
                yawed_mesh, frame_points, frame_anchor, frame_args
            )
            rotation = icp_rotation @ rotation
            if icp_accepted:
                placement_method += "+icp_yaw_xy_forced" if icp_diagnostics.get("forced") else "+icp_yaw_xy"
        anchor = frame_rotation.T @ frame_anchor
        rotation = frame_rotation.T @ rotation
        # The exporter and viewer place meshes at diagnostics.support.anchor by
        # default (--placement-source support-anchor), so a pose fit that moved
        # the mesh must update it or they show the fitted yaw at the old spot.
        if "anchor" in support_diagnostics and ("+joint_yaw_xy" in placement_method or "+icp_yaw_xy" in placement_method):
            support_diagnostics["contact_band_anchor"] = support_diagnostics["anchor"]
            support_diagnostics["anchor"] = anchor.tolist()
        if args.scale_frame == "leveled":
            scale_diagnostics["leveled_frame"] = {
                "support_normal": None if plane is None else plane.normal.tolist(),
                "frame_rotation": frame_rotation.tolist(),
                "yaw_degrees": yaw_degrees,
            }

        alignments.append(
            ObjectAlignment(
                name=name,
                prompt=record.get("prompt"),
                source_mesh=mesh_path,
                aligned_mesh=output_mesh,
                point_cloud=object_point_paths[name],
                scale=scale,
                translation=anchor,
                rotation=rotation,
                support_plane=None if plane is None else plane.name,
                placement_method=placement_method,
                diagnostics={
                    "scale": scale_diagnostics,
                    "mesh": mesh_diagnostics,
                    "support": support_diagnostics,
                    **({} if icp_diagnostics is None else {"icp": icp_diagnostics}),
                    "source_centroid_world": record.get("centroid_world"),
                },
            )
        )
        print(
            f"[Align] {name}: scale={scale:.4f} "
            f"scale_strategy={scale_diagnostics.get('strategy')} "
            f"placement={placement_method} translation={anchor.round(4).tolist()}"
            + (
                ""
                if icp_diagnostics is None
                else f" icp={'accepted' if icp_diagnostics.get('accepted') else 'rejected'}"
            )
        )

    support_normals = {plane.name: plane.normal for plane in support_planes} if args.scale_frame == "leveled" else None
    flatten_support_heights(alignments, args, support_normals)
    snap_object_lines(alignments, args)
    rest_objects_on_supports(alignments, support_planes, object_points_by_name, args, scene_points)

    output_dir = segments_dir / args.output_name
    placements_path = output_dir / "placements.json"
    manifest_path = output_dir / "manifest.json"
    return alignments, support_planes, placements_path, manifest_path


def write_outputs(
    args: argparse.Namespace,
    alignments: list[ObjectAlignment],
    support_planes: list[SupportPlane],
    placements_path: Path,
    manifest_path: Path,
) -> None:
    support_payload = [
        {
            "name": plane.name,
            "normal": plane.normal.tolist(),
            "d": plane.d,
            "num_inliers": plane.num_inliers,
            "up_alignment": plane.up_alignment,
        }
        for plane in support_planes
    ]

    objects_payload = [
        {
            "name": item.name,
            "prompt": item.prompt,
            "source_mesh": str(item.source_mesh),
            "aligned_mesh": str(item.aligned_mesh),
            "point_cloud": str(item.point_cloud),
            "scale": item.scale,
            "translation": item.translation.tolist(),
            "quaternion_xyzw": rotation_matrix_to_quaternion_xyzw(item.rotation),
            "mesh_scale": 1.0,
            "support_plane": item.support_plane,
            "placement_method": item.placement_method,
            "diagnostics": item.diagnostics,
        }
        for item in alignments
    ]

    placements = {
        "dataset": args.dataset,
        "segments_dir": args.segments_dir,
        "coordinate_frame": "da3_world",
        "world_up_axis": args.world_up_axis,
        "mesh_up_axis": args.mesh_up_axis,
        "scale_frame": args.scale_frame,
        "aligned_subdir": args.aligned_subdir,
        "objects": objects_payload,
    }
    manifest = {
        **placements,
        "params": vars(args),
        "support_planes": support_payload,
    }
    write_json(placements_path, placements)
    write_json(manifest_path, manifest)
    print(f"[Done] Placements: {placements_path}")
    print(f"[Done] Manifest: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Metric-scale TRELLIS meshes and compute support-aware DA3 world placements.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--manifest-name", default="manifest.json", help="Object segmentation manifest filename")
    parser.add_argument("--trellis-manifest-name", default="trellis_manifest.json", help="TRELLIS mesh manifest filename")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to align")
    parser.add_argument("--mesh-subdir", default="trellis", help="Input mesh subfolder inside each object folder")
    parser.add_argument("--aligned-subdir", default="metric_aligned", help="Output mesh subfolder inside each object folder")
    parser.add_argument("--glb-name", default="mesh.glb", help="Mesh filename inside input/output mesh subfolders")
    parser.add_argument("--output-name", default="metric_alignment", help="Output folder inside the segments directory")

    parser.add_argument("--world-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Up axis in DA3 world coordinates")
    parser.add_argument("--mesh-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Up axis in TRELLIS mesh coordinates")
    parser.add_argument(
        "--scale-frame",
        choices=("world", "leveled"),
        default="leveled",
        help="Frame for scale and yaw scoring: leveled rotates each object's clouds so its support-plane normal is +Y, "
        "stands the mesh on --mesh-up-axis, and writes the scored yaw and the tilt back into the placement rotation; "
        "--world-up-axis is then only the hint for finding planes. world is the old behaviour: score in DA3 coordinates "
        "with --world-up-axis as up and write an identity rotation",
    )
    parser.add_argument("--extent-low-percentile", type=float, default=2.5, help="Low percentile for robust point-cloud extents")
    parser.add_argument("--extent-high-percentile", type=float, default=97.5, help="High percentile for robust point-cloud extents")
    parser.add_argument("--min-scale", type=float, default=0.05, help="Minimum allowed uniform scale")
    parser.add_argument("--max-scale", type=float, default=20.0, help="Maximum allowed uniform scale")
    parser.add_argument(
        "--scale-strategy",
        choices=("candidate-trimmed", "robust-extents"),
        default="candidate-trimmed",
        help="Scale with trimmed candidate scoring or the legacy robust-extent median",
    )
    parser.add_argument(
        "--scale-cloud-source",
        choices=("auto", "clean", "raw", "filtered-raw", "clean-filtered-raw"),
        default="auto",
        help="Point cloud used for scale scoring; auto uses clean plus mildly filtered raw when available",
    )
    parser.add_argument("--scale-cloud-voxel-size", type=float, default=0.005, help="Voxel size for scale-cloud filtering; 0 disables downsampling")
    parser.add_argument("--scale-cloud-trim-percentile", type=float, default=1.0, help="Coordinate percentile trim for long scale-cloud trails; 0 disables")
    parser.add_argument("--scale-cloud-outlier-neighbors", type=int, default=12, help="Neighbor count for mild scale-cloud statistical filtering")
    parser.add_argument("--scale-cloud-outlier-std-ratio", type=float, default=3.0, help="Std-ratio for mild scale-cloud statistical filtering")
    parser.add_argument("--scale-cloud-max-points", type=int, default=120_000, help="Maximum points kept in the scale target cloud")
    parser.add_argument("--no-save-scale-cloud", dest="save_scale_cloud", action="store_false", help="Do not write objects/<object>/point_cloud_scale.npz")
    parser.set_defaults(save_scale_cloud=True)
    parser.add_argument("--scale-extent-low-percentile", type=float, default=1.0, help="Low percentile for scale-cloud candidate extents")
    parser.add_argument("--scale-extent-high-percentile", type=float, default=99.0, help="High percentile for scale-cloud candidate extents")
    parser.add_argument("--scale-samples", type=int, default=20_000, help="Maximum mesh/target samples used for trimmed scale scoring")
    parser.add_argument("--scale-min-eval-points", type=int, default=128, help="Minimum mesh/target points required for trimmed scale scoring")
    parser.add_argument("--scale-eval-voxel-size", type=float, default=0.01, help="Voxel size for scale scoring evaluation clouds")
    parser.add_argument("--scale-trim-percentile", type=float, default=80.0, help="Trim percentile for candidate scale nearest-neighbor RMSE")
    parser.add_argument("--scale-source-to-target-weight", type=float, default=0.25, help="Weight of mesh-to-observation trimmed RMSE; keep below target coverage for partial clouds")
    parser.add_argument("--scale-target-to-source-weight", type=float, default=1.0, help="Weight of observation-to-mesh trimmed RMSE used to resist shrink-biased fits")
    parser.add_argument("--scale-size-penalty-weight", type=float, default=0.08, help="Weight of robust extent mismatch penalty in scale scoring")
    parser.add_argument("--scale-height-penalty-weight", type=float, default=0.05, help="Weight of gravity-axis consensus-height mismatch in scale scoring")
    parser.add_argument("--scale-height-target-blend", type=float, default=0.50, help="Blend from clean-cloud height (0) to filtered scale-cloud height (1)")
    parser.add_argument("--scale-height-target-min-ratio", type=float, default=0.85, help="Minimum scale-cloud height retained relative to clean-cloud height")
    parser.add_argument("--scale-height-target-max-ratio", type=float, default=1.20, help="Maximum scale-cloud height retained relative to clean-cloud height")
    parser.add_argument("--scale-random-seed", type=int, default=0, help="Deterministic seed for mesh surface samples used by scale scoring and ICP")
    parser.add_argument("--scale-yaw-samples", type=int, default=8, help="Yaw samples tested for each scale candidate during scoring")
    parser.add_argument(
        "--scale-extent-frame",
        choices=("frame", "object"),
        default="object",
        help="Axes for the cloud widths in scale guesses and the size penalty: frame uses the scoring frame's x/z; "
        "object uses the cloud's own principal horizontal directions, so turned long objects are not boxed too deep",
    )
    parser.add_argument(
        "--scale-flat-height-ratio",
        type=float,
        default=0.5,
        help="Leave the height ratio out of extent scale guesses when the cloud's height is below this fraction of its "
        "shorter side (flat objects, whose measured thickness is mostly noise); 0 keeps it always",
    )
    parser.add_argument("--scale-search-min-multiplier", type=float, default=0.80, help="Lowest local search multiplier around extent-derived scale candidates")
    parser.add_argument("--scale-search-max-multiplier", type=float, default=1.25, help="Highest local search multiplier around extent-derived scale candidates")
    parser.add_argument("--scale-search-steps", type=int, default=7, help="Number of local scale multipliers tested around extent-derived candidates")
    parser.add_argument("--scale-min-multiplier-from-clean", type=float, default=0.50, help="Smallest accepted scale relative to clean-cloud robust scale")
    parser.add_argument("--scale-max-multiplier-from-clean", type=float, default=2.00, help="Largest accepted scale relative to clean-cloud robust scale")
    parser.add_argument("--scale-anchor-low-percentile", type=float, default=1.0, help="Low height percentile used to anchor mesh during scale scoring")
    parser.add_argument("--scale-anchor-band", type=float, default=0.12, help="Height band above the low percentile used for scale-score anchoring")
    parser.add_argument("--scale-min-anchor-points", type=int, default=64, help="Minimum lower-band points for scale-score anchoring")
    parser.add_argument(
        "--scale-floor-top",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Leveled frame only: add a floor-to-top scale candidate (clean cloud's top above the support plane / mesh "
        "height) and score every candidate with its base on the support plane instead of the cloud's lowest band; "
        "--no-scale-floor-top scores from the cloud's lowest band as before",
    )
    parser.add_argument("--scale-floor-top-percentile", type=float, default=99.5, help="Clean-cloud height percentile used as the top for --scale-floor-top")
    parser.add_argument(
        "--scale-fallback-floor-top-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When scale scoring falls back (too few points), still record the floor-to-top candidate in the "
        "diagnostics; diagnostics only, the chosen scale is unchanged",
    )
    parser.add_argument("--scale-report-top-k", type=int, default=8, help="Number of scored scale candidates stored in diagnostics")

    parser.add_argument("--no-scene-planes", action="store_true", help="Skip DA3 scene plane detection and use object-low fallback support")
    parser.add_argument("--scene-conf-percentile", type=float, default=5.0, help="Drop DA3 scene points below this confidence percentile")
    parser.add_argument("--max-scene-points-per-view", type=int, default=120_000, help="Maximum scene depth samples per view")
    parser.add_argument("--max-scene-points", type=int, default=250_000, help="Maximum fused scene points used for plane detection")
    parser.add_argument("--scene-voxel-size", type=float, default=0.02, help="Voxel size for scene plane detection; 0 disables downsampling")
    parser.add_argument("--max-support-planes", type=int, default=4, help="Maximum RANSAC planes to test")
    parser.add_argument("--plane-distance-threshold", type=float, default=0.035, help="RANSAC plane inlier distance threshold")
    parser.add_argument("--plane-ransac-iterations", type=int, default=1000, help="RANSAC iterations per support plane")
    parser.add_argument(
        "--plane-ransac-seed",
        type=int,
        default=0,
        help="Seed Open3D's RANSAC so reruns find the same support planes; a negative value leaves it random",
    )
    parser.add_argument("--min-plane-inliers", type=int, default=2000, help="Minimum support plane inlier count after downsampling")
    parser.add_argument("--min-support-up-alignment", type=float, default=0.85, help="Minimum dot(normal, up) for horizontal support planes")
    parser.add_argument("--max-support-distance", type=float, default=0.35, help="Maximum object low-percentile distance from a support plane")
    parser.add_argument("--contact-low-percentile", type=float, default=5.0, help="Object point percentile used to identify the lower/contact side")
    parser.add_argument("--contact-band-thickness", type=float, default=0.06, help="Distance above the low side kept as the contact band")
    parser.add_argument("--min-contact-points", type=int, default=64, help="Minimum points used to estimate the contact anchor")
    parser.add_argument(
        "--preserve-support-plane-tilt",
        action="store_true",
        help="Keep support-plane tilt in object heights; by default same-plane objects are flattened to one support height for simulation inspection",
    )
    parser.add_argument(
        "--snap-object-lines",
        action="store_true",
        help="Project same-prompt objects on the same support plane onto a best-fit horizontal line",
    )
    parser.add_argument(
        "--line-snap-mode",
        choices=("axis", "best-fit"),
        default="axis",
        help="Line snapping mode; axis keeps one horizontal world coordinate constant, best-fit preserves an arbitrary row angle",
    )
    parser.add_argument(
        "--line-snap-axis",
        choices=("auto", "x", "y", "z"),
        default="auto",
        help="World axis the snapped row should run along when --line-snap-mode axis; auto chooses the horizontal axis with largest spread",
    )
    parser.add_argument(
        "--line-snap-group",
        choices=("prompt", "prompt-support"),
        default="prompt",
        help="Which objects are snapped together; prompt is useful when support-plane IDs are unstable",
    )
    parser.add_argument("--min-line-snap-objects", type=int, default=3, help="Minimum same-prompt same-support objects needed for line snapping")
    parser.add_argument(
        "--pose-fit",
        choices=("none", "icp", "joint"),
        default=None,
        help="How each mesh's yaw and floor position are refined after scaling: none keeps the scorer's yaw and the "
        "support anchor; icp runs the gated constrained ICP (--icp-* flags) from there; joint (needs --scale-frame "
        "leveled) searches --joint-fit-yaw-starts yaws from the cloud's horizontal median with cloud-to-mesh yaw+x/z ICP. "
        "Default: joint with --scale-frame leveled, none with --scale-frame world",
    )
    parser.add_argument("--refine-icp", action="store_true", help="Same as --pose-fit icp")
    parser.add_argument("--joint-fit-yaw-starts", type=int, default=36, help="Evenly spaced starting yaws for --pose-fit joint")
    parser.add_argument("--joint-fit-iterations", type=int, default=30, help="Maximum iterations per start for --pose-fit joint")
    parser.add_argument("--joint-fit-samples", type=int, default=8000, help="Mesh samples and cloud points used by --pose-fit joint")
    parser.add_argument("--joint-fit-trim-percentile", type=float, default=80.0, help="Keep cloud-to-mesh matches up to this distance percentile in --pose-fit joint")
    parser.add_argument(
        "--joint-fit-visible-weight",
        type=float,
        default=0.5,
        help="Weight of the camera-facing mesh-to-cloud RMSE when --pose-fit joint ranks its starts; 0 ranks by cloud-to-mesh RMSE alone",
    )
    parser.add_argument("--icp-voxel-size", type=float, default=0.01, help="Voxel size for ICP source/target clouds; 0 disables downsampling")
    parser.add_argument("--icp-samples", type=int, default=20_000, help="Maximum mesh and object points sampled for ICP")
    parser.add_argument("--icp-min-points", type=int, default=128, help="Minimum source/target points required to attempt ICP")
    parser.add_argument("--icp-max-iterations", type=int, default=50, help="Maximum Open3D ICP iterations")
    parser.add_argument("--icp-max-correspondence-distance", type=float, default=0.0, help="ICP correspondence distance; 0 chooses an object-size-based value")
    parser.add_argument("--icp-rmse-trim-percentile", type=float, default=90.0, help="Trimmed RMSE percentile used to accept/reject ICP")
    parser.add_argument("--icp-min-rmse-improvement", type=float, default=0.05, help="Minimum fractional trimmed-RMSE improvement required to accept ICP")
    parser.add_argument("--icp-max-yaw-deg", type=float, default=45.0, help="Maximum absolute yaw correction accepted from ICP")
    parser.add_argument("--icp-max-translation-frac", type=float, default=0.25, help="Maximum horizontal ICP translation as a fraction of object horizontal size")
    parser.add_argument(
        "--force-icp-result",
        action="store_true",
        help="Debug only: apply the constrained ICP pose even when RMSE/yaw/translation gates would reject it",
    )
    rest = parser.add_argument_group(
        "resting objects on other surfaces (opt-in; needs --rest-object-prompts and either --rest-support-prompts or --rest-on-scene-points)"
    )
    rest.add_argument(
        "--rest-support-prompts",
        default=None,
        help="Comma-separated prompts whose placed meshes can carry other objects, e.g. 'table'",
    )
    rest.add_argument(
        "--rest-object-prompts",
        default=None,
        help="Comma-separated prompts allowed to rest on them, e.g. 'monitor,keyboard' (run_pipeline.py fills this from "
        "the VLM inventory's support=table entries). Chairs and other floor objects must not be listed: a chair cloud "
        "without its legs also starts well above the floor",
    )
    rest.add_argument(
        "--rest-min-elevation",
        type=float,
        default=0.25,
        help="An eligible object counts as raised when its cloud's low percentile sits this far (m) above its support plane",
    )
    rest.add_argument(
        "--rest-search-radius",
        type=float,
        default=0.15,
        help="Horizontal radius (m) around the object's cloud centre in which a support mesh's top surface is measured",
    )
    rest.add_argument(
        "--rest-max-gap",
        type=float,
        default=0.25,
        help="Largest distance (m) between a support mesh's top and the object's cloud base for the support to be accepted",
    )
    rest.add_argument(
        "--rest-on-scene-points",
        action="store_true",
        help="Rest eligible objects on the highest wide flat layer of DA3 room points under them, for tables that are not objects",
    )
    rest.add_argument("--rest-scene-radius", type=float, default=0.30, help="Horizontal radius (m) searched around the object for that layer")
    rest.add_argument("--rest-scene-above", type=float, default=0.05, help="How far (m) above the object's cloud base the layer may be")
    rest.add_argument("--rest-scene-min-cells", type=int, default=30, help="5 cm cells a 3 cm band of points must cover to count as a surface")
    args = parser.parse_args()
    if args.refine_icp or args.force_icp_result:
        if args.pose_fit not in (None, "icp"):
            parser.error(f"--refine-icp/--force-icp-result select --pose-fit icp; drop them or --pose-fit {args.pose_fit}")
        args.pose_fit = "icp"
    if args.pose_fit is None:
        args.pose_fit = "joint" if args.scale_frame == "leveled" else "none"
    if args.pose_fit == "joint" and args.scale_frame != "leveled":
        parser.error("--pose-fit joint works in the leveled frame; use it with --scale-frame leveled")

    alignments, support_planes, placements_path, manifest_path = process_objects(args)
    write_outputs(args, alignments, support_planes, placements_path, manifest_path)


if __name__ == "__main__":
    main()
