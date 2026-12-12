#!/usr/bin/env python3
"""Register each object's per-view point-cloud copies onto its dominant view.

The crops stage fuses an object's point cloud by concatenating the points
backprojected from every view that saw it. When DA3's depth for that object
disagrees between views, the copies land side by side and the fused cloud is
too wide (chair_005 in office_chairs_v3b: single-view copies 0.5-0.6 m wide,
fused 0.97 m against a real 0.46 m). Scene-level pose refinement
(``refine_da3_poses.py``) fixes the part caused by camera poses; this stage
handles the part that is local to the object.

For every object with at least two views it:

1. attributes each raw point to the view it came from, by reprojecting it into
   each view's depth map (exact match, no masks needed);
2. picks the dominant view (most points; closest camera breaks ties);
3. registers every other copy onto the dominant copy with coarse-to-fine
   point-to-plane ICP, initialised by the centroid offset so a nearly
   symmetric object cannot snap to a flipped match;
4. gates each registration (minimum points, fitness, residual, extra rotation
   and shift beyond the centroid initialisation) and drops copies that fail,
   or keeps them unregistered with ``--on-fail keep``;
5. re-fuses the accepted copies and reruns the crops stage's own clean-cloud
   refinement (same trim, voxel and outlier settings from the manifest).

Outputs replace ``point_cloud_raw.*`` and ``point_cloud.*`` in each object
folder; the originals are kept as ``*_unregistered.*``. The manifest gains a
``view_registration`` entry per object and its point counts are updated.
Run after ``--stage crops`` (which needs ``--save-raw-point-clouds``) and
before alignment. ``--restore`` puts the unregistered clouds back.
"""

from __future__ import annotations

import argparse
import os
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points


def resolve_local_path(raw: str, dataset_dir: Path) -> Path:
    """Manifests store absolute paths from the machine that ran the pipeline."""
    path = Path(raw)
    if path.exists():
        return path
    parts = path.parts
    if dataset_dir.name in parts:
        index = len(parts) - 1 - parts[::-1].index(dataset_dir.name)
        candidate = dataset_dir.joinpath(*parts[index + 1 :])
        if candidate.exists():
            return candidate
    return path


def to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    full = np.eye(4, dtype=np.float64)
    full[:3, :] = extrinsic[:3, :]
    return full


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rotation_angle_deg(matrix: np.ndarray) -> float:
    cos_angle = (np.trace(matrix[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def attribute_points_to_views(
    points: np.ndarray, views: list[int], depth: np.ndarray, intrinsics: np.ndarray, w2c: list[np.ndarray]
) -> np.ndarray:
    """Return the source view index per point (-1 if none matched).

    Raw points are exact backprojections of depth pixels, so a point belongs to
    the view where it projects onto an integer pixel at that pixel's depth.
    """
    owner = np.full(len(points), -1, dtype=np.int64)
    h, w = depth.shape[1:]
    for view in views:
        cam = transform_points(w2c[view], points)
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = intrinsics[view][0, 0] * cam[:, 0] / z + intrinsics[view][0, 2]
            v = intrinsics[view][1, 1] * cam[:, 1] / z + intrinsics[view][1, 2]
        cols = np.rint(u).astype(np.int64)
        rows = np.rint(v).astype(np.int64)
        ok = (z > 0) & (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h) & (owner < 0)
        ok &= (np.abs(u - cols) < 0.02) & (np.abs(v - rows) < 0.02)
        if not np.any(ok):
            continue
        dz = np.abs(z[ok] - depth[view, rows[ok], cols[ok]])
        hit = np.flatnonzero(ok)[dz < 1e-3]
        owner[hit] = view
    return owner


def make_o3d_cloud(points: np.ndarray, voxel: float, normal_radius: float):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if voxel > 0:
        cloud = cloud.voxel_down_sample(voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))
    return cloud


def register_copy(
    source: np.ndarray,
    target: np.ndarray,
    init: np.ndarray,
    thresholds: list[float],
    voxel: float,
    normal_radius: float,
    iterations: int,
) -> tuple[np.ndarray, float, float]:
    import open3d as o3d

    src = make_o3d_cloud(source, voxel, normal_radius)
    dst = make_o3d_cloud(target, voxel, normal_radius)
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=iterations)
    transform = init.copy()
    fitness, rmse = 0.0, float("inf")
    for threshold in thresholds:
        result = o3d.pipelines.registration.registration_icp(src, dst, threshold, transform, estimation, criteria)
        transform = np.asarray(result.transformation, dtype=np.float64)
        fitness, rmse = float(result.fitness), float(result.inlier_rmse)
    return transform, fitness, rmse


def parse_thresholds(raw: str) -> list[float]:
    values = [float(item) for item in raw.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("thresholds must be positive metres, e.g. 0.10,0.05,0.03")
    return values


def restore(objects_dir: Path, manifest_path: Path, manifest: dict[str, Any]) -> None:
    restored = 0
    for entry in manifest["objects"]:
        object_dir = objects_dir / entry["name"]
        for stem in ("point_cloud_raw", "point_cloud"):
            for suffix in (".npz", ".ply"):
                backup = object_dir / f"{stem}_unregistered{suffix}"
                if backup.exists():
                    shutil.move(backup, object_dir / f"{stem}{suffix}")
                    restored += 1
        registration = entry.pop("view_registration", None)
        if registration and "original_manifest_fields" in registration:
            entry.update(registration["original_manifest_fields"])
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"[Register] Restored {restored} files and the manifest fields")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset folder name inside data/")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to process")
    parser.add_argument("--min-view-points", type=int, default=500, help="Copies with fewer raw points are not registered (dropped or kept per --on-fail)")
    parser.add_argument(
        "--icp-thresholds",
        type=parse_thresholds,
        default=[0.10, 0.05, 0.03],
        help="Coarse-to-fine ICP correspondence distances in metres, applied after the centroid initialisation",
    )
    parser.add_argument("--icp-voxel", type=float, default=0.01, help="Downsampling voxel (m) for the ICP copies; 0 keeps every point")
    parser.add_argument("--normal-radius", type=float, default=0.05, help="Radius (m) for normal estimation")
    parser.add_argument("--icp-iterations", type=int, default=100, help="Max ICP iterations per level")
    parser.add_argument("--min-fitness", type=float, default=0.3, help="Reject registrations whose final fitness is lower")
    parser.add_argument("--max-rmse", type=float, default=0.03, help="Reject registrations whose inlier RMSE (m) is higher")
    parser.add_argument("--max-rotation-deg", type=float, default=25.0, help="Reject registrations that rotate a copy more than this")
    parser.add_argument("--max-extra-shift", type=float, default=0.2, help="Reject registrations that move a copy more than this (m) beyond the centroid initialisation")
    parser.add_argument("--on-fail", choices=("drop", "keep"), default="drop", help="What to do with copies that are too small or fail the gates")
    parser.add_argument("--dry-run", action="store_true", help="Report only; write nothing")
    parser.add_argument("--restore", action="store_true", help="Put the unregistered clouds and manifest fields back and exit")
    args = parser.parse_args()

    dataset_dir = DATA_DIR / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    manifest_path = segments_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}. Run --stage crops first.")
    manifest = json.loads(manifest_path.read_text())
    objects_dir = segments_dir / "objects"
    if args.restore:
        restore(objects_dir, manifest_path, manifest)
        return

    # The crops stage's own refinement, so the clean cloud is built exactly as before.
    from generate_mv_object_segments import refine_fused_point_cloud, write_ply

    cache_path = resolve_local_path(manifest["da3_output"], dataset_dir)
    if not cache_path.exists():
        cache_path = dataset_dir / "da3_outputs" / "da3_output.npz"
    cache = np.load(cache_path, allow_pickle=True)
    depth = np.asarray(cache["depth"], dtype=np.float32)
    intrinsics = np.asarray(cache["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(cache["extrinsics"], dtype=np.float64)  # the poses the crops stage used
    w2c = [to_4x4(extrinsics[i]) for i in range(len(extrinsics))]
    camera_centers = [np.linalg.inv(m)[:3, 3] for m in w2c]

    params = manifest.get("params", {})
    refine_args = argparse.Namespace(
        point_cloud_trim_percentile=float(params.get("point_cloud_trim_percentile", 1.0)),
        point_cloud_voxel_size=float(params.get("point_cloud_voxel_size", 0.005)),
        point_cloud_outlier_neighbors=int(params.get("point_cloud_outlier_neighbors", 16)),
        point_cloud_outlier_std_ratio=float(params.get("point_cloud_outlier_std_ratio", 2.0)),
        max_points_per_object=int(params.get("max_points_per_object", 500000)),
    )
    selected = {name.strip() for name in args.objects.split(",")} if args.objects else None

    summary: list[dict[str, Any]] = []
    for entry in manifest["objects"]:
        name = entry["name"]
        if selected and name not in selected:
            continue
        object_dir = objects_dir / name
        views = sorted({int(view["view_index"]) for view in entry.get("segmented_views", [])})
        if "view_registration" not in entry and not args.dry_run:
            # The crops stage rewrites the manifest (dropping this record) and the clouds,
            # but never deletes old files. Backups from an earlier registration are stale,
            # and the hybrid export would carve the background with them.
            for stale in object_dir.glob("point_cloud*_unregistered.*"):
                stale.unlink()
        raw_path = object_dir / ("point_cloud_raw_unregistered.npz" if (object_dir / "point_cloud_raw_unregistered.npz").exists() else "point_cloud_raw.npz")
        if not raw_path.exists():
            print(f"[Register] {name}: no raw point cloud ({raw_path.name}); rerun crops with --save-raw-point-clouds. Skipped.")
            continue
        raw = np.load(raw_path)
        points = np.asarray(raw["points"], dtype=np.float64)
        colors = np.asarray(raw["colors"], dtype=np.uint8)
        if len(views) < 2:
            print(f"[Register] {name}: single view, nothing to register")
            continue

        owner = attribute_points_to_views(points, views, depth, intrinsics, w2c)
        counts = {view: int((owner == view).sum()) for view in views}
        unassigned = int((owner < 0).sum())
        if unassigned:
            print(f"[Register] {name}: {unassigned} raw points could not be attributed to a view (cache poses differ from the crops run?)")
        dominant = max(views, key=lambda v: (counts[v], -np.linalg.norm(np.median(points[owner == v], axis=0) - camera_centers[v]) if counts[v] else 0.0))
        target = points[owner == dominant]
        target_center = np.median(target, axis=0)
        print(f"[Register] {name}: views {views}, counts {counts}, dominant view {dominant}")

        keep = owner == dominant
        registered = points.copy()
        per_view: list[dict[str, Any]] = []
        for view in views:
            if view == dominant:
                per_view.append({"view": view, "points": counts[view], "role": "dominant"})
                continue
            mask = owner == view
            record: dict[str, Any] = {"view": view, "points": counts[view]}
            if counts[view] < args.min_view_points:
                record.update({"role": "too_small", "accepted": False})
                print(f"[Register] {name}: view {view} has {counts[view]} points < {args.min_view_points}; {args.on_fail}")
                if args.on_fail == "keep":
                    keep |= mask
                per_view.append(record)
                continue
            source = points[mask]
            init = np.eye(4)
            init[:3, 3] = target_center - np.median(source, axis=0)
            transform, fitness, rmse = register_copy(
                source, target, init, args.icp_thresholds, args.icp_voxel, args.normal_radius, args.icp_iterations
            )
            before = float(np.linalg.norm(init[:3, 3]))
            rotation = rotation_angle_deg(transform)
            moved_center = transform_points(transform, np.median(source, axis=0)[None])[0]
            extra_shift = float(np.linalg.norm(moved_center - target_center))
            reasons = []
            if fitness < args.min_fitness:
                reasons.append(f"fitness {fitness:.2f} < {args.min_fitness}")
            if rmse > args.max_rmse:
                reasons.append(f"rmse {rmse:.3f} > {args.max_rmse}")
            if rotation > args.max_rotation_deg:
                reasons.append(f"rotation {rotation:.1f} deg > {args.max_rotation_deg}")
            if extra_shift > args.max_extra_shift:
                reasons.append(f"extra shift {extra_shift:.3f} m > {args.max_extra_shift}")
            accepted = not reasons
            record.update({
                "role": "registered" if accepted else "failed",
                "accepted": accepted,
                "centroid_offset_before_m": before,
                "rotation_deg": rotation,
                "extra_shift_m": extra_shift,
                "fitness": fitness,
                "inlier_rmse_m": rmse,
                "reasons": reasons,
                "transform": transform.tolist(),
            })
            status = "accepted" if accepted else f"{args.on_fail} ({'; '.join(reasons)})"
            print(
                f"[Register] {name}: view {view} -> {dominant}: offset {before:.3f} m, rotation {rotation:.1f} deg, "
                f"extra shift {extra_shift:.3f} m, fitness {fitness:.2f}, rmse {rmse:.4f} -> {status}"
            )
            if accepted:
                registered[mask] = transform_points(transform, source)
                keep |= mask
            elif args.on_fail == "keep":
                keep |= mask
            per_view.append(record)

        fused_points = registered[keep].astype(np.float32)
        fused_colors = colors[keep]
        clean_points, clean_colors, stats = refine_fused_point_cloud(fused_points, fused_colors, refine_args)
        used_views = sorted({int(v) for v in np.unique(owner[keep]) if v >= 0})
        print(f"[Register] {name}: fused {len(fused_points)} raw -> {len(clean_points)} clean points from views {used_views}")
        summary.append({"object": name, "dominant": dominant, "views": per_view, "raw_points": len(fused_points), "clean_points": len(clean_points)})
        if args.dry_run:
            continue

        for stem in ("point_cloud_raw", "point_cloud"):
            for suffix in (".npz", ".ply"):
                current = object_dir / f"{stem}{suffix}"
                backup = object_dir / f"{stem}_unregistered{suffix}"
                if current.exists() and not backup.exists():
                    shutil.copy2(current, backup)
        np.savez_compressed(object_dir / "point_cloud_raw.npz", points=fused_points, colors=fused_colors)
        write_ply(object_dir / "point_cloud_raw.ply", fused_points, fused_colors)
        np.savez_compressed(object_dir / "point_cloud.npz", points=clean_points, colors=clean_colors)
        write_ply(object_dir / "point_cloud.ply", clean_points, clean_colors)

        original_fields = {key: entry[key] for key in ("num_points", "num_points_raw", "point_cloud_refinement", "centroid_world") if key in entry}
        previous = entry.get("view_registration", {}).get("original_manifest_fields", original_fields)
        entry["num_points"] = int(len(clean_points))
        entry["num_points_raw"] = int(len(fused_points))
        entry["point_cloud_refinement"] = stats
        if len(clean_points):
            entry["centroid_world"] = np.median(clean_points, axis=0).astype(float).tolist()
        entry["view_registration"] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "dominant_view": dominant,
            "views": per_view,
            "params": {k: v for k, v in vars(args).items() if k not in {"dataset", "segments_dir", "objects", "dry_run", "restore"}},
            "original_manifest_fields": previous,
        }

    if not args.dry_run:
        manifest["view_registration_stage"] = {"timestamp": datetime.now(timezone.utc).isoformat(), "objects": [s["object"] for s in summary]}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"[Register] Updated {manifest_path}")
    (segments_dir / "view_registration.json").write_text(json.dumps({"dataset": args.dataset, "dry_run": args.dry_run, "objects": summary}, indent=2))
    print(f"[Register] Report: {segments_dir / 'view_registration.json'}")


if __name__ == "__main__":
    main()
