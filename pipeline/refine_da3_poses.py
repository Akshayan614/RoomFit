#!/usr/bin/env python3
"""Refine DA3 camera poses with pairwise rigid ICP before any backprojection.

DA3 predicts a depth map and a camera pose per view. The depth maps are
usually consistent, but the relative poses between views that overlap only
partly can be off by several degrees and tens of centimetres. Every point
backprojected from such a view is then displaced together, which shows up as
doubled walls in ``scene.glb``, as object clouds whose per-view copies sit side
by side (inflated widths), and as duplicate objects when the offset exceeds the
association distance.

This stage runs after ``--stage da3`` and before ``--stage crops``:

1. backproject every view into a world cloud with DA3's poses (confidence
   filtered, voxel downsampled);
2. estimate how much every pair of views overlaps by projecting one view's
   points into the other camera and comparing with its depth map;
3. build a tree from a fixed reference view where each view hangs off the
   already-aligned view it overlaps most;
4. walk the tree and register each view onto its parent with coarse-to-fine
   point-to-plane ICP, starting from DA3's pose and never with a correspondence
   threshold large enough to pair unrelated structure;
5. gate every correction (overlap, fitness, residual, rotation, translation),
   keep DA3's pose for views that fail, and write the refined ``extrinsics``
   back into ``da3_output.npz`` with the originals kept as ``extrinsics_da3``.

Depth, confidence and intrinsics are untouched. Re-running the stage always
starts again from the original DA3 poses; ``--restore`` puts them back.
"""

from __future__ import annotations

import argparse
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points
DA3_CACHE_NAME = "da3_output.npz"
ORIGINAL_KEY = "extrinsics_da3"
REPORT_NAME = "pose_refinement.json"


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    full = np.eye(4, dtype=np.float64)
    full[:3, :] = extrinsic[:3, :]
    return full


def rotation_angle_deg(matrix: np.ndarray) -> float:
    cos_angle = (np.trace(matrix[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def backproject_view(
    depth: np.ndarray, conf: np.ndarray | None, intrinsics: np.ndarray, conf_percentile: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return camera-frame points (N, 3) and their pixel indices (N, 2) as (row, col)."""
    valid = np.isfinite(depth) & (depth > 0)
    if conf is not None and conf.shape == depth.shape and conf_percentile > 0:
        finite = conf[np.isfinite(conf)]
        if finite.size:
            valid &= conf >= np.percentile(finite, conf_percentile)
    rows, cols = np.nonzero(valid)
    z = depth[rows, cols].astype(np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    return np.stack([x, y, z], axis=1), np.stack([rows, cols], axis=1)


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def project_to_view(points_world: np.ndarray, w2c: np.ndarray, intrinsics: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam = transform_points(w2c, points_world)
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intrinsics[0, 0] * cam[:, 0] / z + intrinsics[0, 2]
        v = intrinsics[1, 1] * cam[:, 1] / z + intrinsics[1, 2]
    return u, v, z


def overlap_fraction(
    points_world: np.ndarray, w2c: np.ndarray, intrinsics: np.ndarray, depth: np.ndarray, depth_tolerance: float
) -> float:
    """Fraction of ``points_world`` that land inside the target image on a surface the target also saw."""
    if len(points_world) == 0:
        return 0.0
    h, w = depth.shape
    u, v, z = project_to_view(points_world, w2c, intrinsics)
    cols = np.rint(u).astype(np.int64)
    rows = np.rint(v).astype(np.int64)
    inside = (z > 0) & (cols >= 0) & (cols < w) & (rows >= 0) & (rows < h)
    if not np.any(inside):
        return 0.0
    target_depth = depth[rows[inside], cols[inside]]
    ok = np.isfinite(target_depth) & (target_depth > 0)
    agree = np.abs(z[inside][ok] - target_depth[ok]) <= depth_tolerance * target_depth[ok]
    return float(agree.sum() / len(points_world))


# ---------------------------------------------------------------------------
# ICP (Open3D)
# ---------------------------------------------------------------------------


def make_o3d_cloud(points: np.ndarray, normal_radius: float):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=30))
    return cloud


def icp_point_to_plane(
    source_points: np.ndarray,
    target_points: np.ndarray,
    thresholds: list[float],
    normal_radius: float,
    max_iterations: int,
) -> tuple[np.ndarray, float, float, list[dict[str, float]]]:
    """Coarse-to-fine point-to-plane ICP. Returns (T, fitness, rmse, per-level log).

    ``T`` maps source points onto the target cloud (both in world coordinates).
    """
    import open3d as o3d

    source = make_o3d_cloud(source_points, normal_radius)
    target = make_o3d_cloud(target_points, normal_radius)
    estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
    transform = np.eye(4)
    fitness = 0.0
    rmse = float("inf")
    levels: list[dict[str, float]] = []
    for threshold in thresholds:
        result = o3d.pipelines.registration.registration_icp(source, target, threshold, transform, estimation, criteria)
        transform = np.asarray(result.transformation, dtype=np.float64)
        fitness = float(result.fitness)
        rmse = float(result.inlier_rmse)
        levels.append({"threshold": threshold, "fitness": fitness, "inlier_rmse": rmse})
    return transform, fitness, rmse, levels


# ---------------------------------------------------------------------------
# tree construction
# ---------------------------------------------------------------------------


def build_alignment_tree(overlap: np.ndarray, reference: int, min_overlap: float) -> list[tuple[int, int | None, float]]:
    """Greedy maximum spanning tree from the reference view.

    Returns the visiting order as (view, parent, overlap). Views whose best link
    to the aligned set is below ``min_overlap`` get ``parent=None``: they keep
    their DA3 pose but still count as aligned so later views can hang off them.
    """
    num_views = overlap.shape[0]
    order: list[tuple[int, int | None, float]] = [(reference, None, 1.0)]
    aligned = {reference}
    while len(aligned) < num_views:
        best: tuple[float, int, int] | None = None
        for child in range(num_views):
            if child in aligned:
                continue
            for parent in aligned:
                score = float(overlap[child, parent])
                if best is None or score > best[0]:
                    best = (score, child, parent)
        assert best is not None
        score, child, parent = best
        order.append((child, parent if score >= min_overlap else None, score))
        aligned.add(child)
    return order


# ---------------------------------------------------------------------------
# optional GLB export for visual comparison
# ---------------------------------------------------------------------------


def load_view_colors(dataset_dir: Path, image_file: str, pixels: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    candidates = [Path(image_file), dataset_dir / Path(image_file).name]
    for candidate in candidates:
        if candidate.exists():
            with Image.open(candidate) as image:
                rgb = np.asarray(image.convert("RGB").resize((size_hw[1], size_hw[0]), Image.BILINEAR))
            return rgb[pixels[:, 0], pixels[:, 1]].astype(np.uint8)
    return np.full((len(pixels), 3), 160, dtype=np.uint8)


def gltf_alignment(w2c_reference: np.ndarray, points_world: np.ndarray) -> np.ndarray:
    """Same frame as DA3's own scene.glb: reference camera axes, converted from the
    computer-vision convention (y down, z forward) to glTF (y up, z backward), then
    centred on the median point. Without this the raw DA3 world renders upside down.
    """
    flip = np.eye(4)
    flip[1, 1] = -1.0
    flip[2, 2] = -1.0
    aligned = flip @ w2c_reference
    center = np.median(transform_points(aligned, points_world), axis=0) if len(points_world) else np.zeros(3)
    recenter = np.eye(4)
    recenter[:3, 3] = -center
    return recenter @ aligned


def export_scene_glb(path: Path, clouds_world: list[np.ndarray], colors: list[np.ndarray], alignment: np.ndarray) -> None:
    import trimesh

    points = transform_points(alignment, np.concatenate(clouds_world, axis=0))
    rgb = np.concatenate(colors, axis=0)
    scene = trimesh.Scene()
    scene.metadata["hf_alignment"] = alignment
    scene.add_geometry(trimesh.points.PointCloud(vertices=points, colors=rgb))
    scene.export(path)


# ---------------------------------------------------------------------------
# main stage
# ---------------------------------------------------------------------------


def parse_thresholds(raw: str) -> list[float]:
    values = [float(item) for item in raw.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("thresholds must be positive metres, e.g. 0.15,0.08,0.04")
    return values


def restore_original(cache_path: Path) -> None:
    cached = np.load(cache_path, allow_pickle=True)
    data = {key: cached[key] for key in cached.files}
    if ORIGINAL_KEY not in data:
        print(f"[Poses] {cache_path} has no {ORIGINAL_KEY}; nothing to restore")
        return
    data["extrinsics"] = data.pop(ORIGINAL_KEY)
    np.savez_compressed(cache_path, **data)
    report = cache_path.parent / REPORT_NAME
    if report.exists():
        report.unlink()
    print(f"[Poses] Restored DA3 extrinsics in {cache_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset folder name inside data/")
    parser.add_argument("--reference", type=int, default=0, help="View index that stays fixed")
    parser.add_argument("--conf-percentile", type=float, default=10.0, help="Drop the lowest-confidence percent of pixels per view")
    parser.add_argument("--voxel-size", type=float, default=0.02, help="Downsampling voxel (m) for overlap and ICP clouds")
    parser.add_argument(
        "--icp-thresholds",
        type=parse_thresholds,
        default=[0.15, 0.08, 0.04],
        help="Coarse-to-fine ICP correspondence distances in metres. Keep the first one well below "
        "the spacing between similar objects; 0.5 pairs unrelated walls",
    )
    parser.add_argument("--icp-iterations", type=int, default=100, help="Max ICP iterations per level")
    parser.add_argument("--normal-radius", type=float, default=0.1, help="Radius (m) for normal estimation")
    parser.add_argument("--overlap-depth-tolerance", type=float, default=0.2, help="Relative depth agreement that counts as overlap")
    parser.add_argument("--min-overlap", type=float, default=0.05, help="Below this overlap a view keeps its DA3 pose")
    parser.add_argument("--min-fitness", type=float, default=0.10, help="Reject corrections whose final ICP fitness is lower")
    parser.add_argument("--max-rmse", type=float, default=0.05, help="Reject corrections whose inlier RMSE (m) is higher")
    parser.add_argument("--max-rotation-deg", type=float, default=30.0, help="Reject corrections that rotate a view more than this")
    parser.add_argument("--max-translation", type=float, default=1.0, help="Reject corrections that move a camera centre more (m)")
    parser.add_argument(
        "--global-passes",
        type=int,
        default=0,
        help="After the tree pass, re-register every non-reference view against the union of all other "
        "views this many times (reduces drift along long chains)",
    )
    parser.add_argument("--export-glb", action="store_true", help="Write scene_poses_da3.glb and scene_poses_refined.glb for comparison")
    parser.add_argument("--dry-run", action="store_true", help="Compute and report, but do not modify the cache")
    parser.add_argument("--restore", action="store_true", help="Put the original DA3 extrinsics back and exit")
    args = parser.parse_args()

    dataset_dir = DATA_DIR / args.dataset
    da3_dir = dataset_dir / "da3_outputs"
    cache_path = da3_dir / DA3_CACHE_NAME
    if not cache_path.exists():
        raise SystemExit(f"DA3 cache not found: {cache_path}. Run --stage da3 first.")
    if args.restore:
        restore_original(cache_path)
        return

    cached = np.load(cache_path, allow_pickle=True)
    data = {key: cached[key] for key in cached.files}
    depth = np.asarray(data["depth"], dtype=np.float32)
    conf = np.asarray(data["conf"], dtype=np.float32) if "conf" in data and data["conf"].size else None
    intrinsics = np.asarray(data["intrinsics"], dtype=np.float64)
    # Always start from DA3's own poses so the stage is idempotent.
    original = np.asarray(data.get(ORIGINAL_KEY, data["extrinsics"]), dtype=np.float64)
    num_views = depth.shape[0]
    if not 0 <= args.reference < num_views:
        raise SystemExit(f"--reference must be in [0, {num_views - 1}]")
    image_files = [str(item) for item in data.get("image_files", [])]

    import open3d as o3d

    print(f"[Poses] {num_views} views at {depth.shape[1]}x{depth.shape[2]}, reference view {args.reference}")
    w2c_da3 = [to_4x4(original[i]) for i in range(num_views)]
    c2w = [np.linalg.inv(m) for m in w2c_da3]

    # 1) per-view camera-frame clouds (downsampled once; world coordinates follow the current pose)
    cam_clouds: list[np.ndarray] = []
    full_cam_clouds: list[np.ndarray] = []  # every confident pixel, for the GLB export only
    full_pixels: list[np.ndarray] = []
    for i in range(num_views):
        points, pixels = backproject_view(depth[i], None if conf is None else conf[i], intrinsics[i], args.conf_percentile)
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        down = cloud.voxel_down_sample(args.voxel_size)
        cam_clouds.append(np.asarray(down.points))
        full_cam_clouds.append(points)
        full_pixels.append(pixels)
        print(f"[Poses] view {i}: {len(points)} confident pixels -> {len(cam_clouds[-1])} points after {args.voxel_size} m voxels")

    def world_cloud(i: int) -> np.ndarray:
        return transform_points(c2w[i], cam_clouds[i])

    # 2) overlap matrix with DA3 poses
    overlap = np.zeros((num_views, num_views))
    for i in range(num_views):
        points_i = world_cloud(i)
        for j in range(num_views):
            if i == j:
                continue
            overlap[i, j] = overlap_fraction(points_i, w2c_da3[j], intrinsics[j], depth[j], args.overlap_depth_tolerance)
    symmetric = np.minimum(overlap, overlap.T)
    print("[Poses] Symmetric overlap (fraction of points seen by both views):")
    header = "        " + " ".join(f"{j:>6d}" for j in range(num_views))
    print(header)
    for i in range(num_views):
        print(f"view {i:2d} " + " ".join("   -- " if i == j else f"{symmetric[i, j]:6.3f}" for j in range(num_views)))

    # 3) alignment tree
    order = build_alignment_tree(symmetric, args.reference, args.min_overlap)
    print("[Poses] Alignment order (view <- parent, overlap): " + ", ".join(
        f"{v}<-{p if p is not None else 'none'} ({s:.2f})" for v, p, s in order
    ))

    # 4) tree pass
    results: list[dict[str, Any]] = []

    def try_register(view: int, target_points: np.ndarray, label: str) -> dict[str, Any]:
        source_points = world_cloud(view)
        transform, fitness, rmse, levels = icp_point_to_plane(
            source_points, target_points, args.icp_thresholds, args.normal_radius, args.icp_iterations
        )
        new_c2w = transform @ c2w[view]
        rotation = rotation_angle_deg(transform)
        camera_shift = float(np.linalg.norm(new_c2w[:3, 3] - c2w[view][:3, 3]))
        reasons = []
        if fitness < args.min_fitness:
            reasons.append(f"fitness {fitness:.3f} < {args.min_fitness}")
        if rmse > args.max_rmse:
            reasons.append(f"rmse {rmse:.3f} > {args.max_rmse}")
        if rotation > args.max_rotation_deg:
            reasons.append(f"rotation {rotation:.1f} deg > {args.max_rotation_deg}")
        if camera_shift > args.max_translation:
            reasons.append(f"camera shift {camera_shift:.3f} m > {args.max_translation}")
        accepted = not reasons
        if accepted:
            c2w[view] = new_c2w
        status = "accepted" if accepted else "rejected: " + "; ".join(reasons)
        print(
            f"[Poses] {label} view {view}: rotation {rotation:5.2f} deg, camera shift {camera_shift:.3f} m, "
            f"fitness {fitness:.3f}, rmse {rmse:.4f} m -> {status}"
        )
        return {
            "view": view,
            "pass": label,
            "rotation_deg": rotation,
            "camera_shift_m": camera_shift,
            "fitness": fitness,
            "inlier_rmse_m": rmse,
            "levels": levels,
            "accepted": accepted,
            "reasons": reasons,
        }

    for view, parent, score in order:
        if parent is None:
            if view != args.reference:
                print(f"[Poses] tree view {view}: best overlap {score:.3f} < {args.min_overlap}; keeping DA3 pose")
            results.append({"view": view, "pass": "tree", "parent": parent, "overlap": score, "accepted": False,
                            "reasons": ["reference view"] if view == args.reference else [f"overlap {score:.3f} < min_overlap"]})
            continue
        entry = try_register(view, world_cloud(parent), "tree")
        entry.update({"parent": parent, "overlap": score})
        results.append(entry)

    # 5) optional global passes against the union of all other views
    for pass_index in range(args.global_passes):
        for view, parent, score in order:
            if view == args.reference or parent is None:
                continue
            others = np.concatenate([world_cloud(j) for j in range(num_views) if j != view], axis=0)
            entry = try_register(view, others, f"global{pass_index + 1}")
            results.append(entry)

    # summary of the final correction per view relative to DA3
    per_view: list[dict[str, Any]] = []
    for i in range(num_views):
        delta = c2w[i] @ w2c_da3[i]
        per_view.append({
            "view": i,
            "image": image_files[i] if i < len(image_files) else None,
            "rotation_deg": rotation_angle_deg(delta),
            "camera_shift_m": float(np.linalg.norm(c2w[i][:3, 3] - np.linalg.inv(w2c_da3[i])[:3, 3])),
        })
    print("[Poses] Final correction per view vs DA3: " + ", ".join(
        f"{v['view']}: {v['rotation_deg']:.1f} deg / {v['camera_shift_m']:.3f} m" for v in per_view
    ))

    refined = np.stack([np.linalg.inv(m)[:3, :] for m in c2w], axis=0).astype(np.float32)
    report = {
        "dataset": args.dataset,
        "cache": str(cache_path),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "params": {k: v for k, v in vars(args).items() if k not in {"dataset", "restore", "dry_run"}},
        "overlap_matrix": overlap.tolist(),
        "symmetric_overlap": symmetric.tolist(),
        "alignment_order": [{"view": v, "parent": p, "overlap": s} for v, p, s in order],
        "registrations": results,
        "final_corrections": per_view,
        "dry_run": args.dry_run,
    }

    if args.export_glb:
        size_hw = (depth.shape[1], depth.shape[2])
        colors = [load_view_colors(dataset_dir, image_files[i] if i < len(image_files) else "", full_pixels[i], size_hw) for i in range(num_views)]
        da3_clouds = [transform_points(np.linalg.inv(w2c_da3[i]), full_cam_clouds[i]) for i in range(num_views)]
        refined_clouds = [transform_points(c2w[i], full_cam_clouds[i]) for i in range(num_views)]
        # One alignment for both files (the reference view never moves), so they overlay exactly.
        alignment = gltf_alignment(w2c_da3[args.reference], np.concatenate(da3_clouds, axis=0))
        export_scene_glb(da3_dir / "scene_poses_da3.glb", da3_clouds, colors, alignment)
        export_scene_glb(da3_dir / "scene_poses_refined.glb", refined_clouds, colors, alignment)
        print(f"[Poses] Wrote {da3_dir / 'scene_poses_da3.glb'} and {da3_dir / 'scene_poses_refined.glb'}")

    if args.dry_run:
        print("[Poses] Dry run: cache not modified")
        (da3_dir / REPORT_NAME).write_text(json.dumps(report, indent=2))
        return

    data[ORIGINAL_KEY] = original.astype(np.float32)
    data["extrinsics"] = refined
    np.savez_compressed(cache_path, **data)
    (da3_dir / REPORT_NAME).write_text(json.dumps(report, indent=2))
    accepted = sum(1 for r in results if r.get("accepted"))
    print(f"[Poses] Wrote refined extrinsics to {cache_path} ({accepted} accepted corrections; originals kept as '{ORIGINAL_KEY}')")
    print(f"[Poses] Report: {da3_dir / REPORT_NAME}")


if __name__ == "__main__":
    main()
