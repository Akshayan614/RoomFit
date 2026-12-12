#!/usr/bin/env python3
"""
Validate metric-aligned mesh scale against DA3 object point clouds and scene.glb.

Examples:
    python validate_metric_mesh_scale.py \
        --dataset perch_plant \
        --objects plant_001,plant_002,plant_003
"""

from __future__ import annotations

import argparse
import os
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points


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


def import_open3d() -> Any:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError(
            "open3d is required for scene.glb object-region validation. Install it with:\n"
            "  python scripts/install.py --stage runtime"
        ) from exc
    return o3d


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1), dtype=np.float64)], axis=1)
    return (transform @ homogeneous.T).T[:, :3]


def robust_extents(points: np.ndarray, low: float, high: float) -> np.ndarray:
    lo = np.percentile(points, low, axis=0)
    hi = np.percentile(points, high, axis=0)
    return np.maximum(hi - lo, 1e-8)


def robust_bounds(points: np.ndarray, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(points, low, axis=0), np.percentile(points, high, axis=0)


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


def mesh_sample_points(
    mesh: trimesh.Trimesh,
    max_samples: int,
    seed: int | None = None,
) -> np.ndarray:
    if max_samples <= 0 or len(mesh.faces) == 0:
        return np.asarray(mesh.vertices, dtype=np.float64)
    points, _ = trimesh.sample.sample_surface(mesh, max_samples, seed=seed)
    return np.asarray(points, dtype=np.float64)


def estimate_uniform_scale_from_extents(target_extents: np.ndarray, source_mesh_extents: np.ndarray) -> dict[str, Any]:
    point_horizontal = np.sort(target_extents[[0, 2]])
    mesh_horizontal = np.sort(np.maximum(source_mesh_extents[[0, 2]], 1e-8))
    ratios = np.array(
        [
            target_extents[1] / max(source_mesh_extents[1], 1e-8),
            point_horizontal[0] / mesh_horizontal[0],
            point_horizontal[1] / mesh_horizontal[1],
        ],
        dtype=np.float64,
    )
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    return {
        "scale": float(np.median(ratios)),
        "axis_scale_ratios": ratios.tolist(),
    }


def point_cloud_from_numpy(o3d: Any, points: np.ndarray) -> Any:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    return pcd


def load_da3_scene_points_and_transform(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    scene_path = dataset_dir / "da3_outputs" / "scene.glb"
    if not scene_path.exists():
        return np.empty((0, 3), dtype=np.float64), None, {"available": False, "reason": "missing_scene_glb"}

    scene = trimesh.load(scene_path, force="scene")
    points = []
    for node_name in scene.graph.nodes_geometry:
        node_transform, geometry_name = scene.graph[node_name]
        geometry = scene.geometry[geometry_name]
        if isinstance(geometry, trimesh.points.PointCloud):
            cloud = geometry.copy()
            cloud.apply_transform(node_transform)
            points.append(np.asarray(cloud.vertices, dtype=np.float64))

    transform = None
    metadata_transform = scene.metadata.get("hf_alignment") if isinstance(scene.metadata, dict) else None
    if metadata_transform is not None:
        candidate = np.asarray(metadata_transform, dtype=np.float64)
        if candidate.shape == (4, 4):
            transform = candidate

    return (
        np.concatenate(points, axis=0) if points else np.empty((0, 3), dtype=np.float64),
        transform,
        {
            "available": bool(points),
            "scene_glb": str(scene_path),
            "points": int(sum(len(item) for item in points)),
            "world_to_scene_glb_transform": None if transform is None else transform.tolist(),
        },
    )


def extract_scene_object_points(
    scene_points: np.ndarray,
    world_to_scene: np.ndarray | None,
    raw_object_points: np.ndarray | None,
    args: argparse.Namespace,
    o3d: Any,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if world_to_scene is None:
        return None, {"available": False, "reason": "scene_glb_missing_hf_alignment"}
    if raw_object_points is None or len(raw_object_points) == 0:
        return None, {"available": False, "reason": "missing_raw_object_cloud"}
    if len(scene_points) == 0:
        return None, {"available": False, "reason": "missing_scene_points"}

    raw_scene = transform_points(raw_object_points, world_to_scene)
    bbox_min = raw_scene.min(axis=0) - args.scene_bbox_padding
    bbox_max = raw_scene.max(axis=0) + args.scene_bbox_padding
    candidate_mask = np.all((scene_points >= bbox_min) & (scene_points <= bbox_max), axis=1)
    candidates = scene_points[candidate_mask]
    if len(candidates) == 0:
        return None, {"available": False, "reason": "no_scene_candidates_in_raw_bbox"}

    raw_pcd = point_cloud_from_numpy(o3d, raw_scene)
    candidate_pcd = point_cloud_from_numpy(o3d, candidates)
    distances = np.asarray(candidate_pcd.compute_point_cloud_distance(raw_pcd), dtype=np.float64)
    keep = distances <= args.scene_match_radius
    matched_scene = candidates[keep]
    if len(matched_scene) == 0:
        return None, {
            "available": False,
            "reason": "no_scene_candidates_within_match_radius",
            "candidate_points": int(len(candidates)),
        }

    # DA3's scene GLB frame can be translated and axis-flipped for display.
    # Convert matched scene points back to DA3 world so scale comparisons use
    # the same axes as metric_alignment/placements.json.
    matched_world = transform_points(matched_scene, np.linalg.inv(world_to_scene))
    return matched_world, {
        "available": True,
        "candidate_points": int(len(candidates)),
        "matched_points": int(len(matched_world)),
        "match_radius": float(args.scene_match_radius),
        "bbox_padding": float(args.scene_bbox_padding),
    }


def low_height_slice(points: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    up = axis_to_vector(args.world_up_axis)
    heights = points @ up
    base_height = float(np.percentile(heights, args.base_slice_low_percentile))
    mask = (heights >= base_height) & (heights <= base_height + args.base_slice_height)
    used_fallback = False
    if int(np.count_nonzero(mask)) < args.min_base_slice_points:
        fallback_percentile = max(args.base_slice_low_percentile + 10.0, 15.0)
        mask = heights <= float(np.percentile(heights, fallback_percentile))
        used_fallback = True
    return points[mask], {
        "base_height": base_height,
        "slice_height": float(args.base_slice_height),
        "points": int(np.count_nonzero(mask)),
        "used_fallback": used_fallback,
    }


def horizontal_pca_extents(points: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    """Return yaw-invariant robust extents in the plane orthogonal to gravity."""
    up_axis = int(np.argmax(np.abs(axis_to_vector(args.world_up_axis))))
    horizontal_axes = [axis for axis in range(3) if axis != up_axis]
    coords = points[:, horizontal_axes].astype(np.float64)
    coords -= np.median(coords, axis=0, keepdims=True)
    if len(coords) >= 3:
        covariance = np.cov(coords, rowvar=False)
        _, basis = np.linalg.eigh(covariance)
        coords = coords @ basis
    lo, hi = robust_bounds(coords, args.extent_low_percentile, args.extent_high_percentile)
    return np.sort(np.maximum(hi - lo, 1e-8))


def cloud_metrics(label: str, points: np.ndarray, args: argparse.Namespace) -> dict[str, Any]:
    lo, hi = robust_bounds(points, args.extent_low_percentile, args.extent_high_percentile)
    extents = hi - lo
    up_axis = int(np.argmax(np.abs(axis_to_vector(args.world_up_axis))))
    horizontal_axes = [axis for axis in range(3) if axis != up_axis]
    horizontal_extents = horizontal_pca_extents(points, args)
    base_points, base_info = low_height_slice(points, args)
    base_lo, base_hi = robust_bounds(base_points, args.extent_low_percentile, args.extent_high_percentile)
    base_axis_extents = base_hi[horizontal_axes] - base_lo[horizontal_axes]
    base_horizontal_extents = horizontal_pca_extents(base_points, args)
    base_payload = {
        **base_info,
        "robust_extents": (base_hi - base_lo).tolist(),
        "horizontal_axis_extents": base_axis_extents.tolist(),
        "horizontal_pca_extents": base_horizontal_extents.tolist(),
        "horizontal_pca_geometric_mean": float(np.sqrt(np.prod(base_horizontal_extents))),
    }
    if up_axis == 1:
        # Retain the original Y-up field for consumers of older validation JSON.
        base_payload["horizontal_xz_extents"] = base_axis_extents.tolist()
    return {
        "label": label,
        "points": int(len(points)),
        "robust_bounds": {"low": lo.tolist(), "high": hi.tolist()},
        "robust_extents": extents.tolist(),
        "height_extent": float(extents[up_axis]),
        "horizontal_pca_extents": horizontal_extents.tolist(),
        "horizontal_pca_geometric_mean": float(np.sqrt(np.prod(horizontal_extents))),
        "base_slice": base_payload,
    }


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(denominator, 1e-8))


def abs_log_error(ratio: float) -> float:
    return float(abs(math.log(max(ratio, 1e-8))))


def scale_quality_metrics(
    aligned: dict[str, Any],
    clean: dict[str, Any],
    scene: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build stable scale metrics that do not depend on horizontal mesh yaw."""
    clean_height_ratio = safe_ratio(aligned["height_extent"], clean["height_extent"])
    clean_horizontal_ratio = safe_ratio(
        aligned["horizontal_pca_geometric_mean"],
        clean["horizontal_pca_geometric_mean"],
    )
    result: dict[str, Any] = {
        "clean_height_ratio": clean_height_ratio,
        "clean_horizontal_pca_geometric_mean_ratio": clean_horizontal_ratio,
        "clean_height_abs_log_error": abs_log_error(clean_height_ratio),
        "clean_horizontal_abs_log_error": abs_log_error(clean_horizontal_ratio),
    }
    if scene is None:
        result["composite_abs_log_error"] = float(
            0.60 * result["clean_height_abs_log_error"]
            + 0.40 * result["clean_horizontal_abs_log_error"]
        )
        result["composite_weights"] = {
            "clean_height": 0.60,
            "clean_horizontal": 0.40,
        }
        return result

    scene_height_ratio = safe_ratio(aligned["height_extent"], scene["height_extent"])
    scene_horizontal_ratio = safe_ratio(
        aligned["horizontal_pca_geometric_mean"],
        scene["horizontal_pca_geometric_mean"],
    )
    scene_base_ratio = safe_ratio(
        aligned["base_slice"]["horizontal_pca_geometric_mean"],
        scene["base_slice"]["horizontal_pca_geometric_mean"],
    )
    result.update(
        {
            "scene_height_ratio": scene_height_ratio,
            "scene_horizontal_pca_geometric_mean_ratio": scene_horizontal_ratio,
            "scene_base_pca_geometric_mean_ratio": scene_base_ratio,
            "scene_height_abs_log_error": abs_log_error(scene_height_ratio),
            "scene_horizontal_abs_log_error": abs_log_error(scene_horizontal_ratio),
            "scene_base_abs_log_error": abs_log_error(scene_base_ratio),
        }
    )
    # Clean height is the most reliable uniform-scale signal. Horizontal scene
    # and base footprints remain useful but receive less weight because raw
    # segmentation trails and TRELLIS shape mismatch can inflate them.
    result["composite_abs_log_error"] = float(
        0.45 * result["clean_height_abs_log_error"]
        + 0.30 * result["clean_horizontal_abs_log_error"]
        + 0.15 * result["scene_horizontal_abs_log_error"]
        + 0.10 * result["scene_base_abs_log_error"]
    )
    result["composite_weights"] = {
        "clean_height": 0.45,
        "clean_horizontal": 0.30,
        "scene_horizontal": 0.15,
        "scene_base": 0.10,
    }
    return result


def process_object(
    item: dict[str, Any],
    scene_points: np.ndarray,
    world_to_scene: np.ndarray | None,
    args: argparse.Namespace,
    o3d: Any,
) -> dict[str, Any]:
    name = item["name"]
    point_cloud = Path(item["point_cloud"])
    clean_points = np.load(point_cloud)["points"].astype(np.float64)

    raw_path = point_cloud.with_name("point_cloud_raw.npz")
    raw_points = None
    if raw_path.exists():
        raw_points = np.load(raw_path)["points"].astype(np.float64)

    source_mesh = load_mesh_as_single_geometry(Path(item["source_mesh"]))
    up_rotation = np.eye(4, dtype=np.float64)
    up_rotation[:3, :3] = rotation_matrix_between_vectors(
        axis_to_vector(args.mesh_up_axis),
        axis_to_vector(args.world_up_axis),
    )
    source_mesh.apply_transform(up_rotation)
    aligned_mesh = load_mesh_as_single_geometry(Path(item["aligned_mesh"]))

    scene_object_points, scene_info = extract_scene_object_points(
        scene_points,
        world_to_scene,
        raw_points,
        args,
        o3d,
    )

    source_mesh_extents = np.maximum(source_mesh.extents.astype(np.float64), 1e-8)
    aligned_mesh_extents = aligned_mesh.extents.astype(np.float64)
    aligned_mesh_samples = mesh_sample_points(
        aligned_mesh,
        args.mesh_samples,
        seed=args.random_seed,
    )
    aligned_mesh_metrics = cloud_metrics("aligned_mesh_surface", aligned_mesh_samples, args)
    aligned_mesh_metrics["mesh_extents"] = aligned_mesh_extents.tolist()

    clean_metrics = cloud_metrics("clean_object_cloud", clean_points, args)
    raw_metrics = None if raw_points is None else cloud_metrics("raw_object_cloud", raw_points, args)
    scene_metrics = None if scene_object_points is None else cloud_metrics("scene_glb_object_region", scene_object_points, args)

    scale_targets = {"clean_object_cloud": estimate_uniform_scale_from_extents(np.asarray(clean_metrics["robust_extents"]), source_mesh_extents)}
    if raw_metrics is not None:
        scale_targets["raw_object_cloud"] = estimate_uniform_scale_from_extents(np.asarray(raw_metrics["robust_extents"]), source_mesh_extents)
    if scene_metrics is not None:
        scale_targets["scene_glb_object_region"] = estimate_uniform_scale_from_extents(
            np.asarray(scene_metrics["robust_extents"]),
            source_mesh_extents,
        )

    current_scale = float(item["scale"])
    for target in scale_targets.values():
        target["multiplier_vs_current_scale"] = float(target["scale"] / max(current_scale, 1e-8))

    comparisons = {
        "aligned_mesh_to_clean_extent_ratio": (
            aligned_mesh_extents / np.maximum(np.asarray(clean_metrics["robust_extents"]), 1e-8)
        ).tolist(),
    }
    if scene_metrics is not None:
        comparisons["aligned_mesh_to_scene_extent_ratio"] = (
            aligned_mesh_extents / np.maximum(np.asarray(scene_metrics["robust_extents"]), 1e-8)
        ).tolist()
        if "horizontal_xz_extents" in aligned_mesh_metrics["base_slice"]:
            mesh_base_xz = np.asarray(aligned_mesh_metrics["base_slice"]["horizontal_xz_extents"])
            scene_base_xz = np.asarray(scene_metrics["base_slice"]["horizontal_xz_extents"])
            comparisons["aligned_mesh_base_to_scene_base_xz_ratio"] = (
                mesh_base_xz / np.maximum(scene_base_xz, 1e-8)
            ).tolist()
    quality = scale_quality_metrics(aligned_mesh_metrics, clean_metrics, scene_metrics)

    return {
        "name": name,
        "current_scale": current_scale,
        "source_mesh_extents_before_scale": source_mesh_extents.tolist(),
        "aligned_mesh": aligned_mesh_metrics,
        "clean_object_cloud": clean_metrics,
        "raw_object_cloud": raw_metrics,
        "scene_glb_object_region": scene_metrics,
        "scene_extraction": scene_info,
        "scale_targets": scale_targets,
        "comparisons": comparisons,
        "quality": quality,
    }


def summarize_quality(reports: list[dict[str, Any]]) -> dict[str, Any]:
    numeric_keys = sorted(
        {
            key
            for report in reports
            for key, value in report["quality"].items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    )
    return {
        "objects": int(len(reports)),
        "macro_mean": {
            key: float(np.mean([report["quality"][key] for report in reports if key in report["quality"]]))
            for key in numeric_keys
        },
        "note": "PCA footprint metrics are yaw-invariant; lower absolute-log errors are better.",
    }


def validate_metric_mesh_scale(args: argparse.Namespace) -> Path:
    dataset_dir = DATA_ROOT / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    placements_path = Path(args.placements_json) if args.placements_json else segments_dir / "metric_alignment" / "placements.json"
    output_path = Path(args.output) if args.output else segments_dir / "metric_alignment" / "scale_validation.json"

    placements = load_json(placements_path)
    object_filter = parse_object_filter(args.objects)
    objects = [
        item
        for item in placements.get("objects", [])
        if object_filter is None or item.get("name") in object_filter
    ]
    if not objects:
        raise ValueError(f"No matching objects found in {placements_path}")

    scene_points, world_to_scene, scene_info = load_da3_scene_points_and_transform(dataset_dir)
    o3d = import_open3d()
    reports = [process_object(item, scene_points, world_to_scene, args, o3d) for item in objects]

    payload = {
        "dataset": args.dataset,
        "segments_dir": args.segments_dir,
        "placements_json": str(placements_path),
        "params": vars(args),
        "scene_glb": scene_info,
        "objects": reports,
        "quality_summary": summarize_quality(reports),
    }
    write_json(output_path, payload)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate metric mesh scale against clean/raw DA3 object clouds and scene.glb object regions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--placements-json", default=None, help="Placement JSON; defaults to <segments-dir>/metric_alignment/placements.json")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to validate")
    parser.add_argument("--output", default=None, help="Output JSON; defaults to <segments-dir>/metric_alignment/scale_validation.json")
    parser.add_argument("--world-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Up axis in DA3 world coordinates")
    parser.add_argument("--mesh-up-axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y", help="Up axis in source mesh coordinates")
    parser.add_argument("--extent-low-percentile", type=float, default=2.5, help="Low percentile for robust extents")
    parser.add_argument("--extent-high-percentile", type=float, default=97.5, help="High percentile for robust extents")
    parser.add_argument("--mesh-samples", type=int, default=80_000, help="Surface samples used for aligned-mesh base-slice metrics")
    parser.add_argument("--random-seed", type=int, default=0, help="Deterministic seed for aligned-mesh surface sampling")
    parser.add_argument("--base-slice-low-percentile", type=float, default=1.0, help="Height percentile where base-slice measurement starts")
    parser.add_argument("--base-slice-height", type=float, default=0.12, help="Metric height above the base used for pot/base footprint checks")
    parser.add_argument("--min-base-slice-points", type=int, default=64, help="Minimum points before widening the base slice")
    parser.add_argument("--scene-bbox-padding", type=float, default=0.04, help="Padding around raw object cloud bbox in scene.glb frame")
    parser.add_argument("--scene-match-radius", type=float, default=0.04, help="Keep scene.glb points within this distance of raw object observations")
    args = parser.parse_args()

    output_path = validate_metric_mesh_scale(args)
    print(f"[Done] Scale validation: {output_path}")


if __name__ == "__main__":
    main()
