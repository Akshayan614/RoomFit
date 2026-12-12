#!/usr/bin/env python3
"""
Generate SAM 3D Objects meshes from the multi-view object crops produced by
generate_mv_object_segments.py, one best view per object.

Drop-in alternative to generate_trellis_meshes.py. For every object it picks one
view, rebuilds the full-resolution SAM3 mask from the stored crop, optionally
builds a metric pointmap from the DA3 depth of that view, runs SAM 3D Objects and
writes:

    objects/<name>/sam3d/mesh.glb        canonical mesh, +Y up (same role as trellis/mesh.glb)
    objects/<name>/sam3d/mesh_world.glb  the same mesh placed in the DA3 world frame
    objects/<name>/sam3d/pose.json       SAM 3D layout (rotation, translation, scale) and
                                         the 4x4 matrices that take mesh.glb into the world
    mv_object_segments/sam3d_manifest.json

Pass the manifest to the aligner with
    align_metric_object_meshes.py --trellis-manifest-name sam3d_manifest.json

Runs inside the SAM 3D Objects environment (see its doc/setup.md), not the Real2Sim venv.

Example:
    python generate_sam3d_meshes.py \
        --dataset experiments/sam3d_tests/ycbv_s59_generic \
        --sam3d-root ~/sam3d/sam-3d-objects --device cuda --seed 1
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points

# sam3d_objects/__init__.py imports a module that does not ship with the repo unless
# this is set; the reference notebook sets it the same way.
os.environ.setdefault("LIDRA_SKIP_INIT", "true")
# notebook/inference.py reads CONDA_PREFIX at import; when this runs from the SAM 3D env's
# python without `conda activate` (as scripts/run_pipeline.py does), derive it from the interpreter.
os.environ.setdefault("CONDA_PREFIX", str(Path(sys.executable).resolve().parents[1]))
os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])

# to_glb rotates the canonical (z-up) mesh to y-up before export. We undo it to
# express the pose relative to the exported file.
GLB_FROM_CANONICAL = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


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


def parse_forced_views(items: list[str] | None) -> dict[str, int]:
    forced: dict[str, int] = {}
    for item in items or []:
        name, _, index = item.partition("=")
        if not name or not index.isdigit():
            raise ValueError(f"--force-view expects name=view_index, got {item!r}")
        forced[name.strip()] = int(index)
    return forced


def clear_torch_gpu_cache(label: str) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"[GPU] Cleared cached CUDA memory after {label}")


def load_pipeline(args: argparse.Namespace):
    """Mirror notebook/inference.py's Inference.__init__ with a few overrides exposed as flags."""
    root = Path(args.sam3d_root).expanduser().resolve()
    notebook_dir = root / "notebook"
    if not notebook_dir.exists():
        raise FileNotFoundError(f"SAM 3D Objects checkout not found at {root}")
    sys.path.insert(0, str(notebook_dir))
    from hydra.utils import instantiate
    from inference import BLACKLIST_FILTERS, WHITELIST_FILTERS, check_hydra_safety  # noqa: E402
    from omegaconf import OmegaConf

    config_file = Path(args.config) if args.config else root / "checkpoints" / args.checkpoint_tag / "pipeline.yaml"
    if not config_file.exists():
        raise FileNotFoundError(f"SAM 3D pipeline config not found: {config_file}")
    print(f"[SAM3D] Loading pipeline: {config_file}")
    config = OmegaConf.load(str(config_file))
    config.rendering_engine = "pytorch3d"  # as in the reference notebook: no nvdiffrast
    config.compile_model = args.compile
    config.workspace_dir = str(config_file.parent)
    if args.dtype is not None:
        config.dtype = args.dtype
    if args.downsample_ss_dist is not None:
        config.downsample_ss_dist = args.downsample_ss_dist
    check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)
    pipeline = instantiate(config)
    print(f"[SAM3D] dtype={getattr(pipeline, 'dtype', None)} downsample_ss_dist={getattr(pipeline, 'downsample_ss_dist', None)}")
    return pipeline


def unload_pipeline(pipeline: Any | None) -> None:
    if pipeline is not None:
        del pipeline
    clear_torch_gpu_cache("SAM 3D pipeline unload")


def load_segments_manifest(segments_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = segments_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Crop manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    return {record["name"]: record for record in manifest["objects"]}


def discover_object_dirs(segments_dir: Path, object_filter: set[str] | None) -> list[Path]:
    objects_root = segments_dir / "objects"
    if not objects_root.exists():
        raise FileNotFoundError(f"Object crop folder not found: {objects_root}")
    object_dirs = sorted([path for path in objects_root.iterdir() if path.is_dir()], key=natural_sort_key)
    if object_filter is not None:
        object_dirs = [path for path in object_dirs if path.name in object_filter]
    if not object_dirs:
        raise ValueError(f"No object folders found in {objects_root}")
    return object_dirs


def resolve_dataset_file(dataset_dir: Path, recorded: str) -> Path:
    # Manifests store absolute paths from the machine that made them; the run
    # folder may have been copied or synced since, so prefer the local file.
    local = dataset_dir / Path(recorded).name
    if local.exists():
        return local
    recorded_path = Path(recorded)
    if recorded_path.exists():
        return recorded_path
    raise FileNotFoundError(f"Cannot find {recorded} (looked in {dataset_dir})")


def touches_border(bbox: list[int], width: int, height: int, margin: int) -> bool:
    x0, y0, x1, y1 = bbox
    return x0 <= margin or y0 <= margin or x1 >= width - 1 - margin or y1 >= height - 1 - margin


def choose_view(views: list[dict[str, Any]], image_sizes: dict[int, tuple[int, int]], args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    inside = [view for view in views if not touches_border(view["bbox_xyxy"], *image_sizes[int(view["view_index"])], args.border_margin)]
    reason = "largest mask not touching the border"
    candidates = inside
    if not candidates:
        candidates = views
        reason = "largest mask (every view touches the border)"
    if args.view_policy == "score":
        key = lambda view: (float(view.get("score", 0.0)), int(view["mask_area"]))  # noqa: E731
        reason = reason.replace("largest mask", "highest SAM score")
    else:
        key = lambda view: (int(view["mask_area"]), float(view.get("score", 0.0)))  # noqa: E731
    return max(candidates, key=key), reason


def rebuild_full_mask(object_dir: Path, view: dict[str, Any], image_size: tuple[int, int]) -> np.ndarray:
    """Invert save_centered_segment_crop: the crop alpha resized back into crop_xyxy."""
    width, height = image_size
    crop_path = object_dir / Path(view["path"]).name
    crop = Image.open(crop_path).convert("RGBA")
    alpha = crop.getchannel("A")
    x0, y0, x1, y1 = [int(round(v)) for v in view["crop_xyxy"]]
    box_w, box_h = max(1, x1 - x0), max(1, y1 - y0)
    alpha = alpha.resize((box_w, box_h), Image.Resampling.NEAREST)
    alpha_np = np.array(alpha) > 127

    full = np.zeros((height, width), dtype=bool)
    ix0, iy0 = max(x0, 0), max(y0, 0)
    ix1, iy1 = min(x1, width), min(y1, height)
    if ix1 > ix0 and iy1 > iy0:
        full[iy0:iy1, ix0:ix1] = alpha_np[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
    return full


def build_pointmap(
    depth: np.ndarray,
    conf: np.ndarray | None,
    intrinsics: np.ndarray,
    conf_percentile: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unproject a DA3 depth map into camera coordinates (DA3/OpenCV convention), NaN where invalid."""
    h, w = depth.shape
    valid = np.isfinite(depth) & (depth > 0)
    conf_threshold = None
    if conf is not None and conf.shape == depth.shape and conf_percentile is not None:
        finite_conf = conf[np.isfinite(conf)]
        if len(finite_conf):
            conf_threshold = float(np.percentile(finite_conf, conf_percentile))
            valid &= conf >= conf_threshold

    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    ys, xs = np.mgrid[0:h, 0:w]
    z = depth.astype(np.float64)
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    pointmap = np.stack([x, y, z], axis=-1).astype(np.float32)
    pointmap[~valid] = np.nan
    stats = {
        "depth_shape": [int(h), int(w)],
        "valid_pixels": int(valid.sum()),
        "confidence_threshold": conf_threshold,
    }
    return pointmap, stats


def opencv_to_pytorch3d_transform(device: str):
    """The same camera-convention change SAM 3D applies to MoGe pointmaps (OpenCV -> PyTorch3D)."""
    from pytorch3d.transforms import Transform3d
    from sam3d_objects.pipeline.inference_pipeline_pointmap import camera_to_pytorch3d_camera

    return Transform3d().rotate(camera_to_pytorch3d_camera(device=device).rotation).to(device)


def row_to_column_matrix(matrix_row: np.ndarray) -> np.ndarray:
    # PyTorch3D stores transforms for row vectors (p' = p @ M); we store column form (p' = M @ p).
    return np.asarray(matrix_row, dtype=np.float64).T


def extrinsic_to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    extrinsic = np.asarray(extrinsic, dtype=np.float64)
    if extrinsic.shape == (4, 4):
        return extrinsic
    if extrinsic.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3, :4] = extrinsic
        return full
    raise ValueError(f"Unsupported extrinsic shape: {extrinsic.shape}")


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (matrix @ homogeneous.T).T[:, :3]


def run_sam3d_for_object(
    pipeline: Any,
    object_dir: Path,
    record: dict[str, Any],
    dataset_dir: Path,
    da3: dict[str, np.ndarray],
    args: argparse.Namespace,
    forced_view: int | None,
) -> dict[str, Any]:
    from pytorch3d.transforms import quaternion_to_matrix
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

    output_dir = object_dir / args.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    glb_path = output_dir / args.glb_name
    world_glb_path = output_dir / args.world_glb_name
    pose_path = output_dir / "pose.json"

    views = record["segmented_views"]
    if not views:
        raise ValueError(f"{object_dir.name}: no segmented views in manifest")
    # Photos in one scene need not share a resolution (phone shots in both orientations).
    image_sizes = {}
    for candidate in views:
        with Image.open(resolve_dataset_file(dataset_dir, candidate["source_image"])) as handle:
            image_sizes[int(candidate["view_index"])] = handle.size

    if forced_view is not None:
        matches = [view for view in views if int(view["view_index"]) == forced_view]
        if not matches:
            raise ValueError(f"{object_dir.name}: forced view {forced_view} is not one of its views")
        view, reason = matches[0], "forced with --force-view"
    else:
        view, reason = choose_view(views, image_sizes, args)
    view_index = int(view["view_index"])
    image_size = image_sizes[view_index]

    image_path = resolve_dataset_file(dataset_dir, view["source_image"])
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = rebuild_full_mask(object_dir, view, image_size)
    rgba = np.concatenate([image, (mask.astype(np.uint8) * 255)[..., None]], axis=-1)
    print(
        f"[SAM3D] {object_dir.name}: view {view_index} ({reason}); "
        f"mask {int(mask.sum())} px rebuilt vs {view['mask_area']} px recorded; score {view.get('score')}"
    )
    if mask.sum() == 0:
        raise ValueError(f"{object_dir.name}: rebuilt mask is empty")

    pointmap_tensor = None
    pointmap_stats: dict[str, Any] = {"used": False}
    if not args.no_pointmap:
        depth = da3["depth"][view_index]
        conf = da3["conf"][view_index] if "conf" in da3 else None
        pointmap_cv, pointmap_stats = build_pointmap(depth, conf, da3["intrinsics"][view_index], args.conf_percentile)
        pointmap_stats["used"] = True
        # Hand SAM 3D the pointmap in the convention it uses for its own depth model.
        convention = opencv_to_pytorch3d_transform(args.device)
        pts = torch.from_numpy(pointmap_cv.reshape(-1, 3)).to(args.device)
        pts = convention.transform_points(pts)
        pointmap_tensor = pts.reshape(pointmap_cv.shape).float()
        masked_depth = depth[mask_at_depth_resolution(mask, depth.shape)]
        masked_depth = masked_depth[np.isfinite(masked_depth) & (masked_depth > 0)]
        pointmap_stats["object_depth_median_m"] = float(np.median(masked_depth)) if len(masked_depth) else None
        print(
            f"[SAM3D] {object_dir.name}: pointmap {pointmap_stats['depth_shape']} "
            f"valid {pointmap_stats['valid_pixels']} px, object depth median "
            f"{pointmap_stats['object_depth_median_m']}"
        )

    outputs = None
    glb = None
    try:
        outputs = pipeline.run(
            rgba,
            None,
            args.seed,
            stage1_only=False,
            with_mesh_postprocess=args.mesh_postprocess,
            with_texture_baking=args.texture_baking,
            with_layout_postprocess=args.layout_postprocess,
            use_vertex_color=not args.texture_baking,
            stage1_inference_steps=args.stage1_steps,
            stage2_inference_steps=args.stage2_steps,
            pointmap=pointmap_tensor,
        )
        glb = outputs.get("glb")
        if glb is None:
            raise RuntimeError(f"{object_dir.name}: SAM 3D returned no mesh")
        print(f"[SAM3D] {object_dir.name}: exporting GLB -> {glb_path}")
        glb.export(glb_path)

        rotation = outputs["rotation"].detach().float().cpu()  # (1, 4) quaternion, w first
        translation = outputs["translation"].detach().float().cpu()  # (1, 3)
        scale = outputs["scale"].detach().float().cpu()  # (1, 3)
        quaternion = rotation[0].numpy().tolist()
        scale_values = scale[0].numpy().tolist()

        # Canonical mesh (z-up, verts in [-0.5, 0.5]) -> PyTorch3D camera frame, exactly as
        # the reference notebook's make_scene does for the Gaussians.
        tfm = compose_transform(scale=scale, rotation=quaternion_to_matrix(rotation), translation=translation)
        cam_p3d_from_canonical = row_to_column_matrix(tfm.get_matrix()[0].numpy())
        # PyTorch3D camera -> DA3/OpenCV camera (undo the convention change) -> DA3 world.
        convention = opencv_to_pytorch3d_transform("cpu")
        cam_cv_from_cam_p3d = row_to_column_matrix(convention.inverse().get_matrix()[0].numpy())
        world_from_cam_cv = np.linalg.inv(extrinsic_to_4x4(da3["extrinsics"][view_index]))
        world_from_canonical = world_from_cam_cv @ cam_cv_from_cam_p3d @ cam_p3d_from_canonical
        # to_glb applies GLB_FROM_CANONICAL to row vectors (v @ M), i.e. M.T in column form;
        # its inverse in column form is therefore M itself.
        canonical_from_glb = np.eye(4)
        canonical_from_glb[:3, :3] = GLB_FROM_CANONICAL
        world_from_glb = world_from_canonical @ canonical_from_glb

        raw_mesh = outputs["mesh"][0]
        raw_vertices = raw_mesh.vertices.detach().float().cpu().numpy().astype(np.float64)
        raw_faces = raw_mesh.faces.detach().cpu().numpy()
        raw_colors = raw_mesh.vertex_attrs[:, :3].detach().float().cpu().numpy()
        world_mesh = trimesh.Trimesh(vertices=apply_transform(raw_vertices, world_from_canonical), faces=raw_faces, process=False)
        world_mesh.visual.vertex_colors = (np.clip(raw_colors, 0, 1) * 255).astype(np.uint8)
        world_mesh.export(world_glb_path)
        world_extent = world_mesh.extents.tolist()

        pose = {
            "object": object_dir.name,
            "view_index": view_index,
            "view_reason": reason,
            "source_image": str(image_path),
            "image_size": [int(image_size[0]), int(image_size[1])],
            "mask_pixels": int(mask.sum()),
            "seed": args.seed,
            "pointmap": pointmap_stats,
            "rotation_quaternion_wxyz": quaternion,
            "translation_camera_pytorch3d": translation[0].numpy().tolist(),
            "scale": scale_values,
            "scale_uniform": float(np.mean(scale_values)),
            "cam_pytorch3d_from_canonical": cam_p3d_from_canonical.tolist(),
            "world_from_canonical": world_from_canonical.tolist(),
            "world_from_glb": world_from_glb.tolist(),
            "extrinsic_w2c": extrinsic_to_4x4(da3["extrinsics"][view_index]).tolist(),
            "world_mesh_extent_m": world_extent,
            "world_mesh_center": world_mesh.bounds.mean(axis=0).tolist(),
            "iou": float(outputs["iou"]) if "iou" in outputs else None,
        }
        with pose_path.open("w", encoding="utf-8") as handle:
            json.dump(pose, handle, indent=2)
        print(
            f"[SAM3D] {object_dir.name}: scale {scale_values[0]:.4f} m/unit, "
            f"world extent {np.round(world_extent, 3).tolist()} m, centre {np.round(pose['world_mesh_center'], 3).tolist()}"
        )

        return {
            "object": object_dir.name,
            "skipped": False,
            "image_files": [str(image_path)],
            "num_views": 1,
            "view_index": view_index,
            "glb": str(glb_path),
            "world_glb": str(world_glb_path),
            "pose": str(pose_path),
            "scale": float(np.mean(scale_values)),
            "video": None,
        }
    finally:
        if outputs is not None:
            del outputs
        if glb is not None:
            del glb
        clear_torch_gpu_cache(object_dir.name)


def mask_at_depth_resolution(mask: np.ndarray, depth_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == depth_shape:
        return mask
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize((depth_shape[1], depth_shape[0]), Image.Resampling.NEAREST)
    return np.array(resized) > 127


def existing_result_for_object(object_dir: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    output_dir = object_dir / args.output_subdir
    glb_path = output_dir / args.glb_name
    pose_path = output_dir / "pose.json"
    if not args.skip_existing or not glb_path.exists() or not pose_path.exists():
        return None
    with pose_path.open("r", encoding="utf-8") as handle:
        pose = json.load(handle)
    print(f"[Skip] {object_dir.name}: outputs already exist")
    return {
        "object": object_dir.name,
        "skipped": True,
        "image_files": [pose.get("source_image")],
        "num_views": 1,
        "view_index": pose.get("view_index"),
        "glb": str(glb_path),
        "world_glb": str(output_dir / args.world_glb_name),
        "pose": str(pose_path),
        "scale": pose.get("scale_uniform"),
        "video": None,
    }


def write_manifest(output_path: Path, manifest: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SAM 3D Objects meshes (one best view per object) from Real2Sim multi-view object crops.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Crop output folder from generate_mv_object_segments.py")
    parser.add_argument("--da3-dir", default="da3_outputs", help="DA3 cache folder inside the dataset (depth, intrinsics, extrinsics)")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object folder names, e.g. can_001,drill_001")
    parser.add_argument("--output-subdir", default="sam3d", help="Subfolder created inside each object folder")
    parser.add_argument("--manifest-name", default="sam3d_manifest.json", help="Manifest written next to manifest.json; pass it to the aligner with --trellis-manifest-name")

    parser.add_argument("--sam3d-root", default=str(SCRIPT_DIR / "external" / "sam-3d-objects"), help="SAM 3D Objects checkout")
    parser.add_argument("--checkpoint-tag", default="hf", help="Checkpoint folder under <sam3d-root>/checkpoints")
    parser.add_argument("--config", default=None, help="Explicit pipeline.yaml (overrides --checkpoint-tag)")
    parser.add_argument("--device", default="cuda", help="Device for SAM 3D. CUDA is expected")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for SAM 3D generation")
    parser.add_argument("--dtype", default=None, choices=(None, "bfloat16", "float16", "float32"), help="Override the pipeline dtype (bf16 is emulated on V100)")
    parser.add_argument("--downsample-ss-dist", type=int, default=None, help="Override pipeline downsample_ss_dist (lower VRAM; 0 = off)")
    parser.add_argument("--compile", action="store_true", help="torch.compile the models (slow first run)")
    parser.add_argument("--stage1-steps", type=int, default=None, help="Override sparse-structure sampling steps")
    parser.add_argument("--stage2-steps", type=int, default=None, help="Override structured-latent sampling steps")

    parser.add_argument("--view-policy", default="largest", choices=("largest", "score"), help="How to pick the view: largest mask or highest SAM score (both prefer views away from the border)")
    parser.add_argument("--border-margin", type=int, default=2, help="A bbox within this many pixels of the image edge counts as touching the border")
    parser.add_argument("--force-view", action="append", default=None, help="name=view_index to override the view for an object (repeatable)")
    parser.add_argument("--no-pointmap", action="store_true", help="Run from the image alone, without the DA3 pointmap")
    parser.add_argument("--conf-percentile", type=float, default=10.0, help="Drop the least confident DA3 depth pixels from the pointmap (NaN)")

    parser.add_argument("--mesh-postprocess", action="store_true", help="Simplify and fill holes in the exported mesh (SAM 3D with_mesh_postprocess)")
    parser.add_argument("--texture-baking", action="store_true", help="Bake a texture instead of vertex colours (slower)")
    parser.add_argument("--layout-postprocess", action="store_true", help="SAM 3D render-and-compare pose refinement against the pointmap")
    parser.add_argument("--glb-name", default="mesh.glb", help="Canonical mesh filename inside the output subfolder")
    parser.add_argument("--world-glb-name", default="mesh_world.glb", help="World-frame mesh filename inside the output subfolder")
    parser.add_argument("--skip-existing", action="store_true", help="Skip an object when its GLB and pose.json already exist")
    args = parser.parse_args()

    dataset_dir = DATA_ROOT / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    records = load_segments_manifest(segments_dir)
    object_dirs = discover_object_dirs(segments_dir, parse_object_filter(args.objects))
    forced_views = parse_forced_views(args.force_view)
    print(f"[Input] Found {len(object_dirs)} object folder(s) in {segments_dir / 'objects'}")

    da3_path = dataset_dir / args.da3_dir / "da3_output.npz"
    if not da3_path.exists():
        raise FileNotFoundError(f"DA3 cache not found: {da3_path}")
    with np.load(da3_path, allow_pickle=True) as cache:
        da3 = {key: cache[key] for key in ("depth", "conf", "intrinsics", "extrinsics") if key in cache.files}

    pipeline = load_pipeline(args)
    results = []
    try:
        for object_dir in object_dirs:
            existing = existing_result_for_object(object_dir, args)
            if existing is not None:
                results.append(existing)
                continue
            record = records.get(object_dir.name)
            if record is None:
                print(f"[Warn] {object_dir.name}: not in manifest.json, skipping")
                continue
            results.append(
                run_sam3d_for_object(
                    pipeline=pipeline,
                    object_dir=object_dir,
                    record=record,
                    dataset_dir=dataset_dir,
                    da3=da3,
                    args=args,
                    forced_view=forced_views.get(object_dir.name),
                )
            )
    finally:
        pipeline_to_unload = pipeline
        pipeline = None
        unload_pipeline(pipeline_to_unload)

    manifest = {
        "dataset": args.dataset,
        "segments_dir": str(segments_dir),
        "model": "facebook/sam-3d-objects",
        "params": vars(args),
        "objects": results,
    }
    manifest_path = segments_dir / args.manifest_name
    write_manifest(manifest_path, manifest)
    print(f"[Done] Processed {len(results)} object(s)")
    print(f"[Done] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
