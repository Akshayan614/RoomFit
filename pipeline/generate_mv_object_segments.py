#!/usr/bin/env python3
"""
Generate centered multi-view object crops and fused object point clouds for
prompted objects in a Real2Sim dataset.

The script uses DA3 depth/camera outputs to associate SAM3 masks across views
and to backproject cleaned per-object point clouds in the DA3 world frame.

Examples:
    # Best VRAM workflow: run each heavy model in a separate process.
    python generate_mv_object_segments.py --dataset perch_plant --stage da3 --device cuda
    python generate_mv_object_segments.py --dataset perch_plant --stage crops --objects plant --device cuda

    # Convenience workflow: DA3, SAM3, association, and crop export in one run.
    python generate_mv_object_segments.py --dataset perch_plant --objects plant --device cuda
"""

from __future__ import annotations

import argparse
import os
import gc
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points
DA3_CACHE_NAME = "da3_output.npz"


@dataclass
class MaskDetection:
    prompt_name: str
    prompt_text: str
    view_index: int
    image_path: Path
    mask: np.ndarray
    score: float
    bbox_xyxy: tuple[int, int, int, int]
    centroid_world: np.ndarray
    depth_pixel_count: int
    points_world: np.ndarray
    colors: np.ndarray
    raw_depth_pixel_count: int
    # "text" for the SAM3 text prompt, "vlm_box" for the box fallback (see run_box_fallback).
    source: str = "text"


@dataclass
class ObjectTrack:
    prompt_name: str
    detection_indices: list[int] = field(default_factory=list)
    centroid_world: np.ndarray | None = None
    # Other prompts that produced the same physical object (see merge_cross_prompt_duplicates).
    alternative_prompts: list[dict[str, Any]] = field(default_factory=list)


def natural_sort_key(path: Path) -> tuple[int, int, str]:
    try:
        return (0, int(path.stem), path.stem)
    except ValueError:
        return (1, 0, path.stem)


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "object"


def parse_object_prompts(raw_objects: str) -> dict[str, str]:
    """
    Parse comma-separated prompts.

    Supported forms:
      plant
      plant=small green plant
    """
    prompts: dict[str, str] = {}
    for item in raw_objects.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, prompt = item.split("=", 1)
            prompts[slugify(name)] = prompt.strip()
        else:
            prompts[slugify(item)] = item
    if not prompts:
        raise ValueError("--objects must contain at least one prompt")
    return prompts


def find_images(dataset_dir: Path) -> list[Path]:
    image_files: list[Path] = []
    for pattern in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        image_files.extend(dataset_dir.glob(pattern))
    return sorted(image_files, key=natural_sort_key)


def clear_torch_gpu_cache(label: str) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        print(f"[GPU] Cleared cached CUDA memory after {label}")


def load_da3_cache(image_files: list[Path], da3_dir: Path, validate_images: bool = True) -> dict[str, Any]:
    cache_path = da3_dir / DA3_CACHE_NAME
    if not cache_path.exists():
        raise FileNotFoundError(
            f"DA3 cache not found: {cache_path}\n"
            "Run DA3 first, for example:\n"
            "  python generate_mv_object_segments.py --dataset perch_plant --stage da3 --device cuda"
        )

    cached = np.load(cache_path, allow_pickle=True)
    data = {key: cached[key] for key in cached.files}
    missing_keys = {"depth", "extrinsics", "intrinsics"} - set(data)
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"DA3 cache is missing required arrays: {missing}")

    if validate_images:
        cached_images = [str(path) for path in data.get("image_files", [])]
        current_images = [str(path) for path in image_files]
        if cached_images != current_images:
            raise ValueError(
                "DA3 cache image list differs from current dataset images. "
                "Re-run with --stage da3 --force-da3."
            )
    return data


def run_or_load_da3(
    image_files: list[Path],
    da3_dir: Path,
    process_res: int,
    device: str,
    force: bool,
    save_visualization: bool,
    vis_conf_percentile: float = 40.0,
    precision: str = "auto",
    attention_chunk: int = 0,
) -> dict[str, Any]:
    da3_dir.mkdir(parents=True, exist_ok=True)
    cache_path = da3_dir / DA3_CACHE_NAME
    if cache_path.exists() and not force:
        print(f"[DA3] Reusing cached output: {cache_path}")
        try:
            return load_da3_cache(image_files, da3_dir)
        except ValueError as exc:
            print(f"[DA3] {exc}")
            print("[DA3] Recomputing cache")

    from depth_anything_3.api import DepthAnything3

    export_format = "mini_npz"
    if save_visualization:
        export_format += "-glb-depth_vis"

    print(f"[DA3] Loading model on {device}")
    model = DepthAnything3.from_pretrained("depth-anything/da3nested-giant-large").to(device)

    # DA3 autocasts to bfloat16 whenever torch.cuda.is_bf16_supported() is true. On a V100 that is
    # true only through emulation, and PyTorch then has no memory-efficient attention kernel, so the
    # global attention materialises the full token-by-token matrix (16 GiB at ~9k tokens, i.e. 18
    # portrait views at 448 px). float16 keeps the efficient kernel (0.2 GiB for the same call).
    # "auto" leaves DA3's own choice untouched, so existing caches reproduce.
    # Measured on office_chairs_v3b (2026-11-07): float16 keeps depth within ~1% but breaks the camera
    # poses (cross-view depth agreement 44% -> 8%), so it is not a usable fix. The exact alternative is
    # attention_chunk: run attention on blocks of query rows. Each output row depends only on its own
    # query, so the result matches the full call while the largest buffer shrinks by the number of blocks.
    original_bf16_check = torch.cuda.is_bf16_supported
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    if precision == "float16":
        torch.cuda.is_bf16_supported = lambda *a, **k: False
    if attention_chunk > 0:
        def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
            rows = query.shape[-2]
            if is_causal or rows <= attention_chunk:
                return original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
            pieces = []
            for start in range(0, rows, attention_chunk):
                stop = min(rows, start + attention_chunk)
                mask = attn_mask
                if attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == rows:
                    mask = attn_mask[..., start:stop, :]
                pieces.append(original_sdpa(query[..., start:stop, :], key, value, attn_mask=mask, dropout_p=dropout_p, scale=scale, **kwargs))
            return torch.cat(pieces, dim=-2)

        torch.nn.functional.scaled_dot_product_attention = chunked_sdpa
    print(f"[DA3] Running inference on {len(image_files)} views (precision {precision}, attention chunk {attention_chunk or 'off'})")
    try:
        prediction = model.inference(
            image=[str(path) for path in image_files],
            process_res=process_res,
            export_dir=str(da3_dir),
            export_format=export_format,
            show_cameras=True,
            # Only affects the scene.glb visualization; the cached depth and
            # confidence used by every later stage are unfiltered.
            conf_thresh_percentile=vis_conf_percentile,
        )
    finally:
        torch.cuda.is_bf16_supported = original_bf16_check
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
    for name in ("depth", "conf", "extrinsics", "intrinsics"):
        value = getattr(prediction, name, None)
        if value is not None and not np.all(np.isfinite(np.asarray(value))):
            raise RuntimeError(f"DA3 returned non-finite {name} (precision {precision}); rerun with --da3-precision auto")

    data = {
        "depth": prediction.depth,
        "conf": prediction.conf if prediction.conf is not None else np.array([]),
        "extrinsics": prediction.extrinsics,
        "intrinsics": prediction.intrinsics,
        "image_files": np.array([str(path) for path in image_files]),
        "process_res": np.array(process_res),
        "precision": np.array(precision),
        "attention_chunk": np.array(attention_chunk),
    }
    np.savez_compressed(cache_path, **data)
    print(f"[DA3] Saved cache: {cache_path}")

    del prediction
    del model
    clear_torch_gpu_cache("DA3")
    return data


class SAM3InstanceSegmenter:
    def __init__(self, confidence_threshold: float, device: str) -> None:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.confidence_threshold = confidence_threshold
        self.amp_enabled = device.startswith("cuda")
        self.amp_device_type = "cuda" if self.amp_enabled else "cpu"
        self.amp_dtype = (
            torch.bfloat16
            if self.amp_enabled and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )

        print(f"[SAM3] Loading image model on {device}")
        model = build_sam3_image_model().to(device).eval()
        self.processor = Sam3Processor(model)

    def segment(self, image_path: Path, prompt: str) -> list[tuple[np.ndarray, float]]:
        image = Image.open(image_path).convert("RGB")
        with torch.autocast(
            device_type=self.amp_device_type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        ):
            inference_state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(state=inference_state, prompt=prompt)

        masks_and_scores = self.masks_from_output(output, image)
        if not masks_and_scores:
            return []
        keep = [item for item in masks_and_scores if item[1] >= self.confidence_threshold]
        return keep or [max(masks_and_scores, key=lambda item: item[1])]

    def segment_boxes(
        self,
        image_path: Path,
        queries: list[tuple[str, tuple[int, int, int, int]]],
        min_score: float,
    ) -> list[list[tuple[np.ndarray, float]]]:
        """Text plus one positive box per query, all on one photo. SAM3 treats the box as an example of
        the concept, so it can return other instances too; callers pick the mask that fits the box.
        min_score replaces the processor's own 0.5 cut for these calls only."""
        if not queries:
            return []
        image = Image.open(image_path).convert("RGB")
        previous = self.processor.confidence_threshold
        self.processor.confidence_threshold = min_score
        results: list[list[tuple[np.ndarray, float]]] = []
        try:
            with torch.autocast(
                device_type=self.amp_device_type,
                dtype=self.amp_dtype,
                enabled=self.amp_enabled,
            ):
                state = self.processor.set_image(image)
                for prompt, (x0, y0, x1, y1) in queries:
                    self.processor.reset_all_prompts(state)
                    self.processor.set_text_prompt(state=state, prompt=prompt)
                    # SAM3 boxes are [centre x, centre y, width, height] as fractions of the photo.
                    box = [(x0 + x1) / 2 / image.width, (y0 + y1) / 2 / image.height, (x1 - x0) / image.width, (y1 - y0) / image.height]
                    output = self.processor.add_geometric_prompt(box=box, label=True, state=state)
                    results.append(self.masks_from_output(output, image))
        finally:
            self.processor.confidence_threshold = previous
        return results

    @staticmethod
    def masks_from_output(output: dict[str, Any], image: Image.Image) -> list[tuple[np.ndarray, float]]:
        """Every mask in a SAM3 processor output as a full-size boolean array with its score."""
        masks = output["masks"]
        scores = output["scores"]
        if len(masks) == 0:
            return []

        scores_np = scores.detach().cpu().float().numpy() if torch.is_tensor(scores) else np.asarray(scores)
        result: list[tuple[np.ndarray, float]] = []
        for idx in range(len(masks)):
            mask = masks[idx]
            mask_np = mask.squeeze(0).detach().cpu().float().numpy() if torch.is_tensor(mask) else np.asarray(mask).squeeze(0)
            if mask_np.shape != (image.height, image.width):
                mask_img = Image.fromarray((mask_np > 0.5).astype(np.uint8) * 255)
                mask_img = mask_img.resize((image.width, image.height), Image.Resampling.NEAREST)
                mask_np = np.asarray(mask_img) > 0
            else:
                mask_np = mask_np > 0.5
            result.append((mask_np, float(scores_np[idx])))
        return result


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(intersection / union) if union else 0.0


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return float(ix * iy / union) if union > 0 else 0.0


def pick_box_mask(
    candidates: list[tuple[np.ndarray, float]], box: tuple[int, int, int, int]
) -> tuple[np.ndarray, float, float] | None:
    """The candidate whose outline best matches the box: (mask, score, IoU of its bounding box with the box)."""
    best = None
    for mask, score in candidates:
        bbox = mask_bbox(mask)
        if bbox is None:
            continue
        iou = box_iou(bbox, box)
        if best is None or (iou, score) > (best[2], best[1]):
            best = (mask, score, iou)
    return best


def nms_masks(masks_and_scores: list[tuple[np.ndarray, float]], iou_threshold: float) -> list[tuple[np.ndarray, float]]:
    kept: list[tuple[np.ndarray, float]] = []
    for mask, score in sorted(masks_and_scores, key=lambda item: item[1], reverse=True):
        if all(mask_iou(mask, existing) < iou_threshold for existing, _ in kept):
            kept.append((mask, score))
    return kept


def resize_mask(mask: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = size_hw
    if mask.shape == (target_h, target_w):
        return mask
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    mask_img = mask_img.resize((target_w, target_h), Image.Resampling.NEAREST)
    return np.asarray(mask_img) > 0


def extrinsic_to_4x4(extrinsic: np.ndarray) -> np.ndarray:
    if extrinsic.shape == (4, 4):
        return extrinsic.astype(np.float64)
    if extrinsic.shape == (3, 4):
        full = np.eye(4, dtype=np.float64)
        full[:3, :] = extrinsic
        return full
    raise ValueError(f"Unsupported extrinsic shape: {extrinsic.shape}")


def mask_world_centroid(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsic_w2c: np.ndarray,
    mask: np.ndarray,
    max_samples: int,
    conf: np.ndarray | None = None,
    conf_percentile: float | None = None,
) -> tuple[np.ndarray | None, int]:
    h, w = depth.shape
    mask_depth = resize_mask(mask, (h, w))
    valid = mask_depth & np.isfinite(depth) & (depth > 0)
    if conf is not None and conf.size and conf.shape == depth.shape and conf_percentile is not None:
        finite_conf = conf[np.isfinite(conf)]
        if len(finite_conf):
            valid &= conf >= np.percentile(finite_conf, conf_percentile)

    ys, xs = np.where(valid)
    if len(xs) == 0:
        return None, 0

    if len(xs) > max_samples:
        chosen = np.linspace(0, len(xs) - 1, max_samples).astype(np.int64)
        xs = xs[chosen]
        ys = ys[chosen]

    z = depth[ys, xs].astype(np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    points_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)

    # DA3 gives world-to-camera extrinsics. We only compute a robust centroid
    # here for cross-view association; no object point cloud is retained/exported.
    cam_to_world = np.linalg.inv(extrinsic_to_4x4(extrinsic_w2c))
    points_world = (cam_to_world @ points_cam.T).T[:, :3]
    return np.median(points_world, axis=0).astype(np.float32), int(len(xs))


def erode_binary_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    padded = np.pad(mask.astype(bool), radius, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            eroded &= padded[radius + dy : radius + dy + mask.shape[0], radius + dx : radius + dx + mask.shape[1]]
    return eroded


def depth_gradient_magnitude(depth: np.ndarray) -> np.ndarray:
    finite_depth = depth[np.isfinite(depth)]
    fill_value = float(np.median(finite_depth)) if len(finite_depth) else 0.0
    stable_depth = np.where(np.isfinite(depth), depth, fill_value)
    grad_y, grad_x = np.gradient(stable_depth.astype(np.float64))
    return np.hypot(grad_x, grad_y)


def resize_color_image(image_rgb: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    target_h, target_w = size_hw
    if image_rgb.shape[:2] == (target_h, target_w):
        return image_rgb
    image = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    return np.asarray(image.resize((target_w, target_h), Image.Resampling.BILINEAR))


def depth_band(
    depths: np.ndarray,
    bin_size: float,
    gap: float,
    min_fraction: float,
) -> tuple[float, float]:
    """Depth range of the object itself within one view's masked pixels.

    A mask covers whatever shows between the object's parts (wall through leaf
    gaps, floor between chair legs) and DA3 gives those pixels the background's
    depth, so they land as points a metre or more behind the object. In a depth
    histogram of the mask the object is one continuous populated band and that
    background is a separate band with empty bins between them. Starting at the
    bin holding the median depth, grow the band outward on both sides and stop
    at the first run of near-empty bins at least `gap` metres long. Nothing is
    cut when there is no gap, so an object touching a wall keeps all its pixels.
    """
    depths = depths[np.isfinite(depths)]
    edges = np.arange(0.0, float(depths.max()) + 2.0 * bin_size, bin_size)
    counts, _ = np.histogram(depths, edges)
    threshold = max(1.0, min_fraction * len(depths))
    gap_bins = max(1, int(round(gap / bin_size)))
    start = int(np.clip(np.searchsorted(edges, np.median(depths)) - 1, 0, len(counts) - 1))

    high = start
    empty_run = 0
    while high + 1 < len(counts):
        high += 1
        empty_run = empty_run + 1 if counts[high] < threshold else 0
        if empty_run >= gap_bins:
            high -= gap_bins
            break
    low = start
    empty_run = 0
    while low - 1 >= 0:
        low -= 1
        empty_run = empty_run + 1 if counts[low] < threshold else 0
        if empty_run >= gap_bins:
            low += gap_bins
            break
    return float(edges[low]), float(edges[high + 1])


def backproject_mask_to_world(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsic_w2c: np.ndarray,
    mask: np.ndarray,
    image_rgb: np.ndarray,
    max_points: int,
    conf: np.ndarray | None = None,
    conf_percentile: float | None = None,
    mask_erode_pixels: int = 0,
    depth_edge_percentile: float | None = None,
    depth_band_bin: float = 0.0,
    depth_band_gap: float = 0.15,
    depth_band_min_fraction: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float | None]]:
    h, w = depth.shape
    mask_depth = resize_mask(mask, (h, w))
    raw_valid = mask_depth & np.isfinite(depth) & (depth > 0)
    valid = erode_binary_mask(mask_depth, mask_erode_pixels) & np.isfinite(depth) & (depth > 0)

    conf_threshold = None
    if conf is not None and conf.size and conf.shape == depth.shape and conf_percentile is not None:
        finite_conf = conf[np.isfinite(conf)]
        if len(finite_conf):
            conf_threshold = float(np.percentile(finite_conf, conf_percentile))
            valid &= conf >= conf_threshold

    depth_edge_threshold = None
    if depth_edge_percentile is not None and 0.0 < depth_edge_percentile < 100.0 and np.any(valid):
        depth_edges = depth_gradient_magnitude(depth)
        finite_edges = depth_edges[valid & np.isfinite(depth_edges)]
        if len(finite_edges):
            depth_edge_threshold = float(np.percentile(finite_edges, depth_edge_percentile))
            # Depth spikes at mask boundaries are a common source of streaks and
            # floor/background leakage, so discard the noisiest masked depth
            # discontinuities before projecting pixels into 3D.
            valid &= depth_edges <= depth_edge_threshold

    depth_band_range = None
    depth_band_removed = 0
    if depth_band_bin > 0.0 and np.any(valid):
        band_low, band_high = depth_band(depth[valid], depth_band_bin, depth_band_gap, depth_band_min_fraction)
        in_band = valid & (depth >= band_low) & (depth <= band_high)
        depth_band_removed = int(valid.sum() - in_band.sum())
        depth_band_range = [band_low, band_high]
        valid = in_band

    ys, xs = np.where(valid)
    if len(xs) == 0:
        stats = {
            "raw_depth_pixels": int(raw_valid.sum()),
            "filtered_depth_pixels": 0,
            "sampled_points": 0,
            "confidence_threshold": conf_threshold,
            "depth_edge_threshold": depth_edge_threshold,
            "depth_band": depth_band_range,
            "depth_band_removed_pixels": depth_band_removed,
        }
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), stats

    if len(xs) > max_points:
        chosen = np.linspace(0, len(xs) - 1, max_points).astype(np.int64)
        xs = xs[chosen]
        ys = ys[chosen]

    z = depth[ys, xs].astype(np.float64)
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    points_cam = np.stack([x, y, z, np.ones_like(z)], axis=1)

    cam_to_world = np.linalg.inv(extrinsic_to_4x4(extrinsic_w2c))
    points_world = (cam_to_world @ points_cam.T).T[:, :3]

    color_img = resize_color_image(image_rgb, (h, w))
    point_colors = color_img[ys, xs, :3].astype(np.uint8)
    stats = {
        "raw_depth_pixels": int(raw_valid.sum()),
        "filtered_depth_pixels": int(valid.sum()),
        "sampled_points": int(len(xs)),
        "confidence_threshold": conf_threshold,
        "depth_edge_threshold": depth_edge_threshold,
        "depth_band": depth_band_range,
        "depth_band_removed_pixels": depth_band_removed,
    }
    return points_world.astype(np.float32), point_colors, stats


def voxel_downsample_average(
    points: np.ndarray,
    colors: np.ndarray,
    voxel_size: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if voxel_size is None or voxel_size <= 0 or len(points) == 0:
        return points, colors
    coords = np.floor(points / voxel_size).astype(np.int64)
    _, inverse = np.unique(coords, axis=0, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    point_sums = np.stack([np.bincount(inverse, weights=points[:, axis]) for axis in range(3)], axis=1)
    color_sums = np.stack([np.bincount(inverse, weights=colors[:, axis]) for axis in range(3)], axis=1)
    down_points = (point_sums / counts[:, None]).astype(np.float32)
    down_colors = np.clip(color_sums / counts[:, None], 0, 255).astype(np.uint8)
    return down_points, down_colors


def trim_point_cloud_percentiles(
    points: np.ndarray,
    colors: np.ndarray,
    trim_percent: float,
) -> tuple[np.ndarray, np.ndarray]:
    if trim_percent <= 0 or len(points) == 0:
        return points, colors
    low = np.percentile(points, trim_percent, axis=0)
    high = np.percentile(points, 100.0 - trim_percent, axis=0)
    keep = np.all((points >= low) & (points <= high), axis=1)
    return points[keep], colors[keep]


def statistical_outlier_filter(
    points: np.ndarray,
    colors: np.ndarray,
    neighbors: int,
    std_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    if neighbors <= 0 or std_ratio <= 0 or len(points) <= neighbors:
        return points, colors
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        print("[PointCloud] scipy is not installed; skipping statistical outlier filtering")
        return points, colors

    tree = cKDTree(points)
    try:
        distances, _ = tree.query(points, k=neighbors + 1, workers=-1)
    except TypeError:
        distances, _ = tree.query(points, k=neighbors + 1)
    mean_neighbor_distance = distances[:, 1:].mean(axis=1)
    threshold = float(mean_neighbor_distance.mean() + std_ratio * mean_neighbor_distance.std())
    keep = mean_neighbor_distance <= threshold
    return points[keep], colors[keep]


def cap_point_count(points: np.ndarray, colors: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if max_points <= 0 or len(points) <= max_points:
        return points, colors
    chosen = np.linspace(0, len(points) - 1, max_points).astype(np.int64)
    return points[chosen], colors[chosen]


def refine_fused_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    stats: dict[str, int | float] = {"raw_points": int(len(points))}
    points, colors = trim_point_cloud_percentiles(points, colors, args.point_cloud_trim_percentile)
    stats["after_percentile_trim"] = int(len(points))

    voxel_size = args.point_cloud_voxel_size if args.point_cloud_voxel_size > 0 else None
    points, colors = voxel_downsample_average(points, colors, voxel_size)
    stats["after_voxel_downsample"] = int(len(points))

    points, colors = statistical_outlier_filter(
        points=points,
        colors=colors,
        neighbors=args.point_cloud_outlier_neighbors,
        std_ratio=args.point_cloud_outlier_std_ratio,
    )
    stats["after_statistical_outlier_filter"] = int(len(points))

    points, colors = cap_point_count(points, colors, args.max_points_per_object)
    stats["final_points"] = int(len(points))
    stats["voxel_size"] = float(args.point_cloud_voxel_size)
    stats["trim_percentile"] = float(args.point_cloud_trim_percentile)
    stats["outlier_neighbors"] = int(args.point_cloud_outlier_neighbors)
    stats["outlier_std_ratio"] = float(args.point_cloud_outlier_std_ratio)
    return points, colors, stats


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for point, color in zip(points, colors):
            handle.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def save_full_rgba_mask(image_path: Path, mask: np.ndarray, output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)
    rgba = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = image_np
    rgba[..., 3] = mask.astype(np.uint8) * 255
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(output_path)


def save_mask_overlay(
    image_path: Path,
    mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    color: tuple[int, int, int] = (255, 64, 64),
    alpha: float = 0.45,
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image).astype(np.float32)
    mask_bool = mask.astype(bool)
    overlay_color = np.array(color, dtype=np.float32)

    image_np[mask_bool] = (1.0 - alpha) * image_np[mask_bool] + alpha * overlay_color
    overlay = Image.fromarray(np.clip(image_np, 0, 255).astype(np.uint8), mode="RGB")

    # Draw the bbox last so the instance boundary stays legible on busy scenes.
    x0, y0, x1, y1 = bbox_xyxy
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(64, 255, 128), width=3)

    return overlay


def make_segmentation_preview(image_path: Path, mask: np.ndarray) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)
    mask_bool = mask.astype(bool)

    # JPEG has no alpha channel, so use a neutral light background for the
    # isolated object preview while preserving the original object colors.
    preview = np.full_like(image_np, 245, dtype=np.uint8)
    preview[mask_bool] = image_np[mask_bool]
    return Image.fromarray(preview, mode="RGB")


def constrain_image_size(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    width, height = image.size
    longest_side = max(width, height)
    if longest_side <= max_side:
        return image
    scale = max_side / longest_side
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def save_jpeg_under_size(
    image: Image.Image,
    output_path: Path,
    max_side: int,
    quality: int,
    max_megabytes: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidate = constrain_image_size(image.convert("RGB"), max_side)
    max_bytes = int(max_megabytes * 1024 * 1024)

    # First reduce JPEG quality, then reduce dimensions if a very detailed
    # source image still exceeds the target debug size.
    for _ in range(6):
        for current_quality in range(quality, 39, -10):
            buffer = io.BytesIO()
            candidate.save(buffer, format="JPEG", quality=current_quality, optimize=True, progressive=True)
            if max_bytes <= 0 or buffer.tell() <= max_bytes:
                output_path.write_bytes(buffer.getvalue())
                return

        width, height = candidate.size
        if max(width, height) <= 384:
            break
        candidate = candidate.resize(
            (max(1, int(width * 0.8)), max(1, int(height * 0.8))),
            Image.Resampling.LANCZOS,
        )

    candidate.save(output_path, format="JPEG", quality=40, optimize=True, progressive=True)


def save_sam_debug_outputs(
    image_path: Path,
    mask: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    debug_dir: Path,
    prompt_name: str,
    instance_name: str,
    max_side: int,
    jpeg_quality: int,
    max_megabytes: float,
) -> dict[str, str]:
    instance_dir = debug_dir / prompt_name
    segmentation_path = instance_dir / f"{instance_name}_segmentation.jpg"
    overlay_path = instance_dir / f"{instance_name}_overlay.jpg"

    save_jpeg_under_size(
        make_segmentation_preview(image_path, mask),
        segmentation_path,
        max_side=max_side,
        quality=jpeg_quality,
        max_megabytes=max_megabytes,
    )
    save_jpeg_under_size(
        save_mask_overlay(image_path, mask, bbox_xyxy),
        overlay_path,
        max_side=max_side,
        quality=jpeg_quality,
        max_megabytes=max_megabytes,
    )

    return {
        "segmentation": str(segmentation_path),
        "overlay": str(overlay_path),
    }


def collect_detections(
    image_files: list[Path],
    prompts: dict[str, str],
    da3_data: dict[str, Any],
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[MaskDetection], dict[str, Any] | None]:
    """SAM3 text-prompt detections for every prompt and view, then (with --box-fallback) box-prompted
    detections where the text missed. Returns the detections and the box fallback summary."""
    segmenter = SAM3InstanceSegmenter(
        confidence_threshold=args.sam_confidence,
        device=args.device,
    )

    depth = da3_data["depth"]
    intrinsics = da3_data["intrinsics"]
    extrinsics = da3_data["extrinsics"]
    conf = da3_data.get("conf")
    image_arrays = [np.asarray(Image.open(path).convert("RGB")) for path in image_files]
    raw_mask_dir = output_dir / "raw_sam3_masks"
    debug_dir = output_dir / "debug_sam3"

    def make_detection(
        prompt_name: str,
        prompt_text: str,
        view_index: int,
        mask: np.ndarray,
        score: float,
        instance_name: str,
        source: str = "text",
    ) -> MaskDetection | None:
        """Backproject one mask; None when it has too few mask or depth pixels."""
        image_path = image_files[view_index]
        if mask.sum() < args.min_mask_pixels:
            return None
        bbox = mask_bbox(mask)
        if bbox is None:
            return None

        if args.save_debug_segmentations:
            save_sam_debug_outputs(
                image_path=image_path,
                mask=mask,
                bbox_xyxy=bbox,
                debug_dir=debug_dir,
                prompt_name=prompt_name,
                instance_name=instance_name,
                max_side=args.debug_max_side,
                jpeg_quality=args.debug_jpeg_quality,
                max_megabytes=args.debug_max_mb,
            )

        points_world, colors, point_stats = backproject_mask_to_world(
            depth=depth[view_index],
            intrinsics=intrinsics[view_index],
            extrinsic_w2c=extrinsics[view_index],
            mask=mask,
            image_rgb=image_arrays[view_index],
            max_points=args.max_points_per_mask,
            conf=conf[view_index] if conf is not None and np.size(conf) else None,
            conf_percentile=args.conf_percentile,
            mask_erode_pixels=args.point_cloud_mask_erode_pixels,
            depth_edge_percentile=args.point_cloud_depth_edge_percentile,
            depth_band_bin=args.point_cloud_depth_band_bin,
            depth_band_gap=args.point_cloud_depth_band_gap,
            depth_band_min_fraction=args.point_cloud_depth_band_min_fraction,
        )
        if len(points_world) < args.min_depth_pixels:
            return None
        centroid_world = np.median(points_world, axis=0).astype(np.float32)

        if args.save_raw_masks:
            raw_mask_path = raw_mask_dir / prompt_name / f"{instance_name}.png"
            save_full_rgba_mask(image_path, mask, raw_mask_path)

        return MaskDetection(
            prompt_name=prompt_name,
            prompt_text=prompt_text,
            view_index=view_index,
            image_path=image_path,
            mask=mask,
            score=score,
            bbox_xyxy=bbox,
            centroid_world=centroid_world,
            depth_pixel_count=int(point_stats["filtered_depth_pixels"]),
            points_world=points_world,
            colors=colors,
            raw_depth_pixel_count=int(point_stats["raw_depth_pixels"]),
            source=source,
        )

    detections: list[MaskDetection] = []
    # Masks SAM3 kept per (prompt name, view) before the pixel filters; 0 marks a text-prompt miss.
    text_mask_counts: dict[tuple[str, int], int] = {}
    for prompt_name, prompt_text in prompts.items():
        print(f"[SAM3] Prompt '{prompt_text}'")
        for view_index, image_path in enumerate(image_files):
            masks_and_scores = segmenter.segment(image_path, prompt_text)
            masks_and_scores = nms_masks(masks_and_scores, args.mask_nms_iou)
            print(f"  view {view_index}: {len(masks_and_scores)} kept masks")
            text_mask_counts[(prompt_name, view_index)] = len(masks_and_scores)

            for instance_index, (mask, score) in enumerate(masks_and_scores):
                detection = make_detection(prompt_name, prompt_text, view_index, mask, score, f"{image_path.stem}_inst_{instance_index:03d}")
                if detection is not None:
                    detections.append(detection)

    box_summary = None
    if args.box_fallback:
        box_summary = run_box_fallback(segmenter, detections, text_mask_counts, image_files, prompts, make_detection, output_dir, args)
    return detections, box_summary


BOX_CACHE_NAME = "vlm_boxes.json"
# A VLM box whose IoU with a text-prompt detection of the same prompt in the same photo reaches this
# counts as already found (only matters with --box-fallback-mode listed).
COVERED_BOX_IOU = 0.3


def plan_box_queries(
    inventory: dict[str, Any],
    prompts: dict[str, str],
    image_names: list[str],
    text_mask_counts: dict[tuple[str, int], int],
    mode: str,
) -> tuple[dict[int, list[str]], list[str]]:
    """Photos to ask the VLM for boxes in, as {view index: [prompt names]}, plus notes on skipped prompts.

    The inventory's photo_indices say where each object is visible; they are mapped to views by file
    name. 'missing' keeps the photos where the text prompt found no mask, 'listed' keeps them all."""
    by_slug = {o["slug"]: o for o in inventory.get("objects", [])}
    inventory_images = inventory.get("images", [])
    view_of = {name: index for index, name in enumerate(image_names)}
    plan: dict[int, list[str]] = {}
    notes: list[str] = []
    for prompt_name in prompts:
        obj = by_slug.get(prompt_name)
        if obj is None:
            notes.append(f"{prompt_name}: not in the inventory, so no photo list; skipped")
            continue
        views = sorted({view_of[inventory_images[i]] for i in obj.get("photo_indices", []) if 0 <= i < len(inventory_images) and inventory_images[i] in view_of})
        for view in views:
            if mode == "listed" or text_mask_counts.get((prompt_name, view), 0) == 0:
                plan.setdefault(view, []).append(prompt_name)
    return plan, notes


def box_to_pixels(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    """0-1000 box from the VLM to pixel corners in the photo."""
    import propose_object_prompts as vlm

    x0, y0, x1, y1 = box
    return (
        int(math.floor(x0 * width / vlm.BOX_SCALE)),
        int(math.floor(y0 * height / vlm.BOX_SCALE)),
        int(math.ceil(x1 * width / vlm.BOX_SCALE)),
        int(math.ceil(y1 * height / vlm.BOX_SCALE)),
    )


def box_kind(slug: str, prompt: str, entry: dict[str, Any]) -> dict[str, Any]:
    """What the box request calls an object: the inventory's own wording, not the SAM3 prompt, which may
    have been cut down for SAM3 (perch_room_new: 'wipes container' became 'container', and the VLM then
    boxed the tissue box)."""
    return {"slug": slug, "description": entry.get("sam3_prompt") or prompt or slug, "notes": entry.get("notes", "")}


def run_box_fallback(
    segmenter: SAM3InstanceSegmenter,
    detections: list[MaskDetection],
    text_mask_counts: dict[tuple[str, int], int],
    image_files: list[Path],
    prompts: dict[str, str],
    make_detection: Any,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Give SAM3 a second try where its text prompt missed: ask the VLM for a box around each instance in
    those photos, run SAM3 with text plus box, and append the masks that fit their box to `detections`.

    New masks go through the same pixel filters and later the same cross-view association as text
    masks, so the boxes only need to be right within one photo. Every VLM answer is cached in
    vlm_boxes.json, so rerunning the crops stage costs nothing for photos already asked about."""
    import propose_object_prompts as vlm

    inventory_path = Path(args.inventory) if args.inventory else output_dir / vlm.INVENTORY_NAME
    if not inventory_path.exists():
        raise SystemExit(f"--box-fallback needs the VLM inventory (its photo lists) at {inventory_path}; run propose_object_prompts.py or pass --inventory")
    inventory = json.loads(inventory_path.read_text())
    by_slug = {o["slug"]: o for o in inventory.get("objects", [])}
    plan, notes = plan_box_queries(inventory, prompts, [p.name for p in image_files], text_mask_counts, args.box_fallback_mode)
    for note in notes:
        print(f"[Boxes] {note}")

    settings = argparse.Namespace(
        model=args.box_fallback_model or inventory.get("model") or "gpt-6.1-sol",
        image_size=args.box_fallback_image_size or int(inventory.get("image_size", 1024)),
        detail=inventory.get("detail", "auto"),
        max_output_tokens=4000,
        reasoning_effort=None,
        timeout=300.0,
        api_key_env="OPENAI_API_KEY",
        api_key_file="~/.openai_api_key",
    )
    prices = inventory.get("prices_per_million", {"input": 2.0, "output": 10.0})
    cache_path = output_dir / BOX_CACHE_NAME
    cache: dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.exists() else {"calls": []}
    cached = {call["key"]: call for call in cache["calls"]}
    # Answers given under older box instructions are not reused.
    instructions_id = hashlib.sha1(vlm.BOXES_INSTRUCTIONS.encode()).hexdigest()[:12]
    api_key = None

    # Photos missing the most objects first, so a low --box-fallback-max-calls goes where it helps most.
    order = sorted(plan, key=lambda view: (-len(plan[view]), view))
    print(f"[Boxes] mode '{args.box_fallback_mode}': {sum(len(v) for v in plan.values())} (object, photo) pair(s) in {len(plan)} photo(s); model {settings.model}")
    decisions: list[dict[str, Any]] = []
    new_calls = reused_calls = added = 0
    skipped_views: list[int] = []
    for view in order:
        image_path = image_files[view]
        names = plan[view]
        kinds = [box_kind(name, prompts[name], by_slug.get(name, {})) for name in names]
        others = sorted({box_kind(slug, prompts.get(slug, ""), by_slug.get(slug, {}))["description"] for slug in set(by_slug) | set(prompts) if slug not in names})
        key = json.dumps([image_path.name, settings.model, settings.image_size, instructions_id, sorted((k["slug"], k["description"]) for k in kinds), others])
        if key in cached:
            boxes = vlm.parse_view_boxes(cached[key]["response_json"], names)
            reused_calls += 1
        elif new_calls >= args.box_fallback_max_calls:
            skipped_views.append(view)
            continue
        else:
            api_key = api_key or vlm.resolve_api_key(settings)
            boxes, call = vlm.request_view_boxes(settings, api_key, image_path, kinds, others)
            call["key"] = key
            cache["calls"].append(call)
            cached[key] = call
            cache_path.write_text(json.dumps(cache, indent=2) + "\n")
            new_calls += 1

        with Image.open(image_path) as image:
            width, height = image.size
        queries: list[tuple[str, int, tuple[int, int, int, int], dict[str, Any]]] = []
        for name in names:
            for number, box in enumerate(boxes.get(name, [])):
                pixels = box_to_pixels(box, width, height)
                decision = {"view": view, "image": image_path.name, "prompt": name, "box_1000": box, "box_pixels": list(pixels)}
                decisions.append(decision)
                covered = max((box_iou(pixels, d.bbox_xyxy) for d in detections if d.view_index == view and d.prompt_name == name), default=0.0)
                if covered >= COVERED_BOX_IOU:
                    decision.update(result="already found by the text prompt", iou=round(covered, 3))
                    continue
                queries.append((name, number, pixels, decision))
        results = segmenter.segment_boxes(image_path, [(prompts[name], pixels) for name, _, pixels, _ in queries], args.box_fallback_sam_confidence)
        view_added: dict[str, int] = {}
        for (name, number, pixels, decision), candidates in zip(queries, results):
            picked = pick_box_mask(candidates, pixels)
            if picked is None:
                decision["result"] = f"no SAM3 mask above score {args.box_fallback_sam_confidence}"
                continue
            mask, score, iou = picked
            decision.update(score=round(score, 3), iou=round(iou, 3))
            if iou < args.box_fallback_min_iou:
                decision["result"] = f"best mask fits the box at IoU {iou:.2f} < {args.box_fallback_min_iou}"
                continue
            if any(d.view_index == view and d.prompt_name == name and mask_iou(mask, d.mask) >= args.mask_nms_iou for d in detections):
                decision["result"] = "same mask as an existing detection"
                continue
            detection = make_detection(name, prompts[name], view, mask, score, f"{image_path.stem}_box_{number:03d}", source="vlm_box")
            if detection is None:
                decision["result"] = "too few mask or depth pixels"
                continue
            detections.append(detection)
            decision["result"] = "added"
            view_added[name] = view_added.get(name, 0) + 1
            added += 1
        found = ", ".join(f"{name} {len(boxes.get(name, []))} box(es) -> {view_added.get(name, 0)} mask(s)" for name in names)
        print(f"[Boxes] view {view} ({image_path.name}): {found}")

    if skipped_views:
        print(f"[Boxes] --box-fallback-max-calls {args.box_fallback_max_calls} reached; {len(skipped_views)} photo(s) not asked: {sorted(skipped_views)}")
    usage_in = sum(int(c["usage"].get("input_tokens", 0)) for c in cache["calls"])
    usage_out = sum(int(c["usage"].get("output_tokens", 0)) for c in cache["calls"])
    summary = {
        "mode": args.box_fallback_mode,
        "model": settings.model,
        "inventory": str(inventory_path),
        "photos_planned": len(plan),
        "vlm_calls_new": new_calls,
        "vlm_calls_reused": reused_calls,
        "photos_skipped_over_cap": sorted(skipped_views),
        "masks_added": added,
        "notes": notes,
        "decisions": decisions,
        "cache": str(cache_path),
        "cache_usage_total": {"input_tokens": usage_in, "output_tokens": usage_out},
        "cache_cost_usd_estimate": round(usage_in * prices["input"] / 1e6 + usage_out * prices["output"] / 1e6, 5),
    }
    print(f"[Boxes] added {added} mask(s) from {new_calls} new and {reused_calls} cached VLM call(s); all box calls so far about ${summary['cache_cost_usd_estimate']:.4f}")
    return summary


def connected_components_from_weighted_edges(
    n_nodes: int,
    weighted_edges: list[tuple[float, int, int]],
    view_ids: np.ndarray,
) -> list[list[int]]:
    parents = list(range(n_nodes))
    component_views = [{int(view_id)} for view_id in view_ids]

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for _, left, right in sorted(weighted_edges, key=lambda item: item[0]):
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            continue

        # A physical object can appear at most once in a single input image.
        # This lets us use a larger auto-eps while preventing a transitive chain
        # from merging two masks that came from the same view.
        if component_views[root_left] & component_views[root_right]:
            continue

        parents[root_right] = root_left
        component_views[root_left] |= component_views[root_right]

    components: dict[int, list[int]] = {}
    for index in range(n_nodes):
        components.setdefault(find(index), []).append(index)
    return list(components.values())


def estimate_association_eps(detections: list[MaskDetection], indices: list[int], centroids: np.ndarray) -> float:
    if len(indices) <= 1:
        return 0.0

    distances = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
    view_ids = np.array([detections[index].view_index for index in indices])
    same_view = view_ids[:, None] == view_ids[None, :]

    cross_view_distances = distances.copy()
    cross_view_distances[same_view] = np.inf
    nearest_cross_view = np.min(cross_view_distances, axis=1)
    finite_cross = nearest_cross_view[np.isfinite(nearest_cross_view)]
    if len(finite_cross) == 0:
        return 0.0

    scene_diag = float(np.linalg.norm(centroids.max(axis=0) - centroids.min(axis=0)))
    q75_cross = float(np.percentile(finite_cross, 75))
    eps = max(float(np.median(finite_cross) * 2.35), q75_cross * 1.35, scene_diag * 0.04, 1e-4)

    # Same-view detections for one prompt are treated as separate instances.
    # This ceiling helps avoid merging two neighboring objects across all views.
    same_view_distances = distances.copy()
    same_view_distances[~same_view] = np.inf
    same_view_distances[same_view & (same_view_distances == 0)] = np.inf
    nearest_same_view = np.min(same_view_distances, axis=1)
    finite_same = nearest_same_view[np.isfinite(nearest_same_view)]
    if len(finite_same):
        eps = min(eps, float(np.median(finite_same) * 0.85))
    return eps


@dataclass
class ReprojectionLinkSettings:
    """Optional second way to link masks: they agree when each is projected into the other's photo (--reprojection-links)."""

    depth: np.ndarray
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    min_score: float
    depth_tolerance: float
    min_points: int
    min_width: float


def matched_points_in_view(
    points_world: np.ndarray,
    view_index: int,
    view_mask: np.ndarray,
    settings: ReprojectionLinkSettings,
) -> tuple[float, np.ndarray]:
    """Project points into a view. Return the share of in-frame points that land in the mask at a matching depth, and those points."""
    depth = settings.depth[view_index]
    height, width = depth.shape
    world_to_camera = extrinsic_to_4x4(settings.extrinsics[view_index])
    points_camera = (world_to_camera[:3, :3] @ points_world.T).T + world_to_camera[:3, 3]
    z = points_camera[:, 2]
    in_front = z > 0
    points_world, points_camera, z = points_world[in_front], points_camera[in_front], z[in_front]
    fx, fy = float(settings.intrinsics[view_index][0, 0]), float(settings.intrinsics[view_index][1, 1])
    cx, cy = float(settings.intrinsics[view_index][0, 2]), float(settings.intrinsics[view_index][1, 2])
    columns = np.round(points_camera[:, 0] / z * fx + cx).astype(np.int64)
    rows = np.round(points_camera[:, 1] / z * fy + cy).astype(np.int64)
    in_frame = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
    if not in_frame.any():
        return 0.0, points_world[:0]
    columns, rows, z, points_world = columns[in_frame], rows[in_frame], z[in_frame], points_world[in_frame]
    matched = view_mask[rows, columns] & (np.abs(depth[rows, columns] - z) < settings.depth_tolerance * z)
    return float(matched.mean()), points_world[matched]


def patch_narrow_width(points: np.ndarray) -> float:
    """Spread in metres (5th to 95th percentile) of a roughly flat patch along its narrower in-plane axis; a sliver measures small."""
    if len(points) < 10:
        return 0.0
    centred = points.astype(np.float64) - points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(centred.T))
    low, high = np.percentile(centred @ axes[:, -2], [5, 95])
    return float(high - low)


def reprojection_link_score(
    left: MaskDetection,
    right: MaskDetection,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    settings: ReprojectionLinkSettings,
) -> float | None:
    """Link score of two masks from different views (the lower direction), or None when they fall short of any limit."""
    scores = []
    for source, view_index, view_mask in ((left, right.view_index, right_mask), (right, left.view_index, left_mask)):
        score, matched = matched_points_in_view(source.points_world, view_index, view_mask, settings)
        if score < settings.min_score or len(matched) < settings.min_points or patch_narrow_width(matched) < settings.min_width:
            return None
        scores.append(score)
    return min(scores)


def build_object_tracks(
    detections: list[MaskDetection],
    association_eps: float | None,
    reprojection: ReprojectionLinkSettings | None = None,
) -> list[ObjectTrack]:
    tracks: list[ObjectTrack] = []
    by_prompt: dict[str, list[int]] = {}
    for index, detection in enumerate(detections):
        by_prompt.setdefault(detection.prompt_name, []).append(index)

    for prompt_name, indices in by_prompt.items():
        centroids = np.stack([detections[index].centroid_world for index in indices], axis=0)
        eps = association_eps if association_eps is not None else estimate_association_eps(detections, indices, centroids)
        weighted_edges: list[tuple[float, int, int]] = []
        depth_masks: dict[int, np.ndarray] = {}
        if reprojection is not None:
            for index in indices:
                depth_masks[index] = resize_mask(detections[index].mask, reprojection.depth[detections[index].view_index].shape)
        if eps > 0 or reprojection is not None:
            for left in range(len(indices)):
                for right in range(left + 1, len(indices)):
                    # Same-view detections cannot be the same physical object.
                    if detections[indices[left]].view_index == detections[indices[right]].view_index:
                        continue
                    distance = float(np.linalg.norm(centroids[left] - centroids[right]))
                    if eps > 0 and distance <= eps:
                        weighted_edges.append((distance, left, right))
                    elif reprojection is not None:
                        score = reprojection_link_score(
                            detections[indices[left]],
                            detections[indices[right]],
                            depth_masks[indices[left]],
                            depth_masks[indices[right]],
                            reprojection,
                        )
                        if score is not None:
                            # Weights above eps: applied after every centre link, strongest first.
                            weighted_edges.append((eps + 2.0 - score, left, right))
                            print(
                                f"[Reproject] {prompt_name}: views {detections[indices[left]].view_index} and "
                                f"{detections[indices[right]].view_index} link at score {score:.2f} "
                                f"(centres {distance:.2f} m apart)"
                            )

        view_ids = np.array([detections[index].view_index for index in indices])
        components = connected_components_from_weighted_edges(len(indices), weighted_edges, view_ids)
        print(f"[Associate] {prompt_name}: {len(indices)} masks -> {len(components)} objects (eps={eps:.5f})")
        if reprojection is not None:
            centre_edges = [edge for edge in weighted_edges if edge[0] <= eps]
            centres_only = len(connected_components_from_weighted_edges(len(indices), centre_edges, view_ids))
            print(f"[Reproject] {prompt_name}: {centres_only} objects from centres alone, {len(components)} with reprojection links")

        for component in components:
            detection_indices = [indices[local_index] for local_index in component]
            track_centroids = np.stack([detections[index].centroid_world for index in detection_indices], axis=0)
            tracks.append(
                ObjectTrack(
                    prompt_name=prompt_name,
                    detection_indices=detection_indices,
                    centroid_world=np.median(track_centroids, axis=0),
                )
            )
    tracks.sort(key=lambda track: (track.prompt_name, track.centroid_world[0] if track.centroid_world is not None else 0.0))
    return tracks


def parse_expected_counts(raw: str | None) -> dict[str, int]:
    """'office_chair=2,gray_counter_stool=3' -> {'office_chair': 2, 'gray_counter_stool': 3}."""
    counts: dict[str, int] = {}
    for item in (raw or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, _, value = item.partition("=")
        try:
            counts[slugify(name)] = int(value)
        except ValueError:
            raise ValueError(f"--expected-counts entry '{item}' is not name=integer")
    return counts


def track_mean_iou(a: ObjectTrack, b: ObjectTrack, detections: list[MaskDetection]) -> tuple[float, int]:
    """Mean mask IoU over the views both tracks were detected in, and the number of such views."""
    by_view_a = {detections[i].view_index: detections[i] for i in a.detection_indices}
    by_view_b = {detections[i].view_index: detections[i] for i in b.detection_indices}
    shared = sorted(set(by_view_a) & set(by_view_b))
    if not shared:
        return 0.0, 0
    ious = []
    for view in shared:
        mask_a, mask_b = by_view_a[view].mask, by_view_b[view].mask
        if mask_a.shape != mask_b.shape:
            mask_b = resize_mask(mask_b, mask_a.shape)
        ious.append(mask_iou(mask_a, mask_b))
    return float(np.mean(ious)), len(shared)


def merge_cross_prompt_duplicates(
    tracks: list[ObjectTrack],
    detections: list[MaskDetection],
    iou_threshold: float,
    expected_counts: dict[str, int],
) -> list[ObjectTrack]:
    """Objects that two different prompts both produced are one object: their masks cover the same pixels
    in every shared view (IoU ~0.98 for a stool matched by both 'office chair' and 'counter stool'), while
    a part inside a larger object (a pot inside 'plant with pot') overlaps far less. Groups of tracks whose
    mean IoU in shared views reaches the threshold are merged into one track.

    Which prompt keeps the object: the prompt that is furthest below its expected instance count
    (from the VLM inventory) wins; with no counts, or on a tie, the higher mean SAM3 score wins. SAM3's
    score alone is unreliable here (it scored 'black office chair' above 'gray counter stool' on the stools).
    The losing prompts are recorded on the track as alternative_prompts.
    """
    if iou_threshold <= 0 or len(tracks) < 2:
        return tracks
    parent = list(range(len(tracks)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pair_iou: dict[tuple[int, int], tuple[float, int]] = {}
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            if tracks[i].prompt_name == tracks[j].prompt_name:
                continue
            iou, shared = track_mean_iou(tracks[i], tracks[j], detections)
            if shared and iou >= iou_threshold:
                pair_iou[(i, j)] = (iou, shared)
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(tracks)):
        groups.setdefault(find(i), []).append(i)
    contested = [members for members in groups.values() if len(members) > 1]
    if not contested:
        print(f"[Dedupe] no cross-prompt duplicates (IoU threshold {iou_threshold:.2f})")
        return tracks

    def mean_score(track: ObjectTrack) -> float:
        return float(np.mean([detections[i].score for i in track.detection_indices]))

    # Instances each prompt already holds outright (not part of any contested group).
    contested_ids = {i for members in contested for i in members}
    assigned: dict[str, int] = {}
    for i, track in enumerate(tracks):
        if i not in contested_ids:
            assigned[track.prompt_name] = assigned.get(track.prompt_name, 0) + 1

    merged: list[ObjectTrack] = []
    dropped: set[int] = set()
    for members in sorted(contested, key=len, reverse=True):
        def preference(i: int) -> tuple[float, float]:
            prompt = tracks[i].prompt_name
            deficit = float(expected_counts[prompt] - assigned.get(prompt, 0)) if prompt in expected_counts else float("-inf")
            return (deficit, mean_score(tracks[i]))

        winner_index = max(members, key=preference)
        winner = tracks[winner_index]
        assigned[winner.prompt_name] = assigned.get(winner.prompt_name, 0) + 1
        covered_views = {detections[i].view_index for i in winner.detection_indices}
        for i in members:
            if i == winner_index:
                continue
            loser = tracks[i]
            key = (min(i, winner_index), max(i, winner_index))
            iou, shared = pair_iou.get(key, (float("nan"), 0))
            winner.alternative_prompts.append({
                "prompt": loser.prompt_name,
                "mean_score": round(mean_score(loser), 4),
                "num_masks": len(loser.detection_indices),
                "mean_iou_with_winner": round(iou, 4),
                "shared_views": shared,
            })
            for index in loser.detection_indices:
                if detections[index].view_index not in covered_views:
                    winner.detection_indices.append(index)
                    covered_views.add(detections[index].view_index)
            dropped.add(i)
        winner.detection_indices.sort()
        centroids = np.stack([detections[i].centroid_world for i in winner.detection_indices], axis=0)
        winner.centroid_world = np.median(centroids, axis=0)
        losers = ", ".join(f"{tracks[i].prompt_name} (score {mean_score(tracks[i]):.2f})" for i in members if i != winner_index)
        reason = "expected-count deficit" if winner.prompt_name in expected_counts else "higher SAM3 score"
        print(f"[Dedupe] {winner.prompt_name} (score {mean_score(winner):.2f}) keeps the object; dropped {losers}; by {reason}")
    for i, track in enumerate(tracks):
        if i not in dropped:
            merged.append(track)
    merged.sort(key=lambda track: (track.prompt_name, track.centroid_world[0] if track.centroid_world is not None else 0.0))
    print(f"[Dedupe] {len(tracks)} objects -> {len(merged)} after merging cross-prompt duplicates")
    return merged


def square_crop_box(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    box_w, box_h = x1 - x0, y1 - y0
    side = int(math.ceil(max(box_w, box_h) * (1.0 + padding * 2.0)))
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    right = left + side
    bottom = top + side

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > width:
        left -= right - width
        right = width
    if bottom > height:
        top -= bottom - height
        bottom = height
    return max(left, 0), max(top, 0), min(right, width), min(bottom, height)


def save_centered_segment_crop(
    image_path: Path,
    mask: np.ndarray,
    output_path: Path,
    padding: float,
    crop_size: int | None,
) -> dict[str, Any] | None:
    bbox = mask_bbox(mask)
    if bbox is None:
        return None

    image = Image.open(image_path).convert("RGB")
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
    crop_box = square_crop_box(bbox, image.width, image.height, padding)

    image_crop = image.crop(crop_box)
    mask_crop = mask_img.crop(crop_box)
    if crop_size is not None and crop_size > 0:
        image_crop = image_crop.resize((crop_size, crop_size), Image.Resampling.LANCZOS)
        mask_crop = mask_crop.resize((crop_size, crop_size), Image.Resampling.NEAREST)

    image_np = np.asarray(image_crop)
    alpha = np.asarray(mask_crop)
    rgba = np.zeros((image_np.shape[0], image_np.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = image_np
    rgba[..., 3] = alpha

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(output_path)
    return {
        "path": str(output_path),
        "source_image": str(image_path),
        "bbox_xyxy": list(bbox),
        "crop_xyxy": list(crop_box),
        "mask_area": int(mask.sum()),
    }


def export_tracks(
    tracks: list[ObjectTrack],
    detections: list[MaskDetection],
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    manifest_objects: list[dict[str, Any]] = []
    prompt_counts: dict[str, int] = {}

    for track in tracks:
        prompt_counts[track.prompt_name] = prompt_counts.get(track.prompt_name, 0) + 1
        object_name = f"{track.prompt_name}_{prompt_counts[track.prompt_name]:03d}"
        object_dir = output_dir / "objects" / object_name
        object_dir.mkdir(parents=True, exist_ok=True)

        object_centroid = track.centroid_world
        point_cloud_ply = None
        point_cloud_npz = None
        raw_point_cloud_ply = None
        raw_point_cloud_npz = None
        point_cloud_stats: dict[str, Any] = {}
        if not args.no_point_clouds:
            object_points = np.concatenate([detections[index].points_world for index in track.detection_indices], axis=0)
            object_colors = np.concatenate([detections[index].colors for index in track.detection_indices], axis=0)

            if args.save_raw_point_clouds:
                raw_point_cloud_ply = object_dir / "point_cloud_raw.ply"
                raw_point_cloud_npz = object_dir / "point_cloud_raw.npz"
                write_ply(raw_point_cloud_ply, object_points, object_colors)
                np.savez_compressed(raw_point_cloud_npz, points=object_points, colors=object_colors)

            refined_points, refined_colors, point_cloud_stats = refine_fused_point_cloud(object_points, object_colors, args)
            point_cloud_ply = object_dir / "point_cloud.ply"
            point_cloud_npz = object_dir / "point_cloud.npz"
            write_ply(point_cloud_ply, refined_points, refined_colors)
            np.savez_compressed(point_cloud_npz, points=refined_points, colors=refined_colors)
            if len(refined_points):
                object_centroid = np.median(refined_points, axis=0).astype(np.float32)

        masks_by_view: dict[int, np.ndarray] = {}
        view_sources: dict[int, Path] = {}
        view_scores: dict[int, float] = {}
        view_prompt_sources: dict[int, set[str]] = {}
        for detection_index in track.detection_indices:
            detection = detections[detection_index]
            view_prompt_sources.setdefault(detection.view_index, set()).add(detection.source)
            if detection.view_index in masks_by_view:
                masks_by_view[detection.view_index] |= detection.mask
                view_scores[detection.view_index] = max(view_scores[detection.view_index], detection.score)
            else:
                masks_by_view[detection.view_index] = detection.mask.copy()
                view_sources[detection.view_index] = detection.image_path
                view_scores[detection.view_index] = detection.score

        view_exports = []
        for view_index, mask in sorted(masks_by_view.items()):
            image_path = view_sources[view_index]
            crop_path = object_dir / f"{image_path.stem}.png"
            export_info = save_centered_segment_crop(
                image_path=image_path,
                mask=mask,
                output_path=crop_path,
                padding=args.crop_padding,
                crop_size=args.crop_size,
            )
            if export_info is not None:
                export_info["view_index"] = view_index
                export_info["score"] = view_scores[view_index]
                export_info["mask_sources"] = sorted(view_prompt_sources[view_index])
                view_exports.append(export_info)

        manifest_objects.append(
            {
                "name": object_name,
                "prompt": track.prompt_name,
                "alternative_prompts": track.alternative_prompts,
                "object_dir": str(object_dir),
                "num_source_masks": len(track.detection_indices),
                "num_segmented_views": len(view_exports),
                "centroid_world": object_centroid.tolist() if object_centroid is not None else None,
                "association_centroid_world": track.centroid_world.tolist() if track.centroid_world is not None else None,
                "point_cloud_ply": str(point_cloud_ply) if point_cloud_ply is not None else None,
                "point_cloud_npz": str(point_cloud_npz) if point_cloud_npz is not None else None,
                "point_cloud_raw_ply": str(raw_point_cloud_ply) if raw_point_cloud_ply is not None else None,
                "point_cloud_raw_npz": str(raw_point_cloud_npz) if raw_point_cloud_npz is not None else None,
                "num_points": int(point_cloud_stats.get("final_points", 0)),
                "num_points_raw": int(point_cloud_stats.get("raw_points", 0)),
                "point_cloud_refinement": point_cloud_stats,
                "segmented_views": view_exports,
            }
        )
    return manifest_objects


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate centered multi-view object crops from Real2Sim dataset images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument(
        "--stage",
        choices=("all", "da3", "crops", "segment"),
        default="all",
        help="'da3' only writes DA3 outputs; 'crops'/'segment' loads saved DA3 and runs SAM3 plus crop export; 'all' does both",
    )
    parser.add_argument(
        "--objects",
        default=None,
        help="Comma-separated SAM3 prompts, e.g. 'plant' or 'plant=green potted plant,pot=flower pot'",
    )
    parser.add_argument("--output-name", default="mv_object_segments", help="Output subfolder created inside the dataset folder")
    parser.add_argument("--process-res", type=int, default=504, help="DA3 processing resolution")
    parser.add_argument(
        "--da3-precision",
        choices=("auto", "float16"),
        default="auto",
        help="DA3 autocast precision. 'auto' keeps DA3's choice (emulated bfloat16 on V100). 'float16' fits "
        "many views on a V100 but degrades the camera poses (measured: cross-view agreement 44%% -> 8%%); "
        "prefer --da3-attention-chunk",
    )
    parser.add_argument(
        "--da3-attention-chunk",
        type=int,
        default=0,
        help="Run DA3 attention on blocks of this many query tokens (0 = off). Same result as the full call "
        "with far less memory; lets many views fit on a V100 at the default precision (e.g. 2048)",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device")
    parser.add_argument("--force-da3", action="store_true", help="Re-run DA3 even if cached outputs exist")
    parser.add_argument("--no-da3-vis", action="store_true", help="Skip DA3 GLB/depth visualization exports")
    parser.add_argument(
        "--da3-vis-conf-percentile",
        type=float,
        default=40.0,
        help="Drop the lowest-confidence percent of DA3 pixels per view from scene.glb. Lower keeps more "
        "(e.g. 10 keeps distant or thin objects); only the visualization changes, not the cached depth",
    )
    parser.add_argument("--sam-confidence", type=float, default=0.3, help="Minimum SAM3 mask score")
    parser.add_argument("--mask-nms-iou", type=float, default=0.85, help="Drop duplicate masks above this IoU")
    parser.add_argument(
        "--association-eps",
        "--eps",
        dest="association_eps",
        type=float,
        default=None, # For now 0.2 worked for the perch plant dataset, along with the auto-tunning method.
        help="World-space distance for joining same-object masks across views; auto if omitted",
    )
    parser.add_argument(
        "--reprojection-links",
        action="store_true",
        help="Also link masks whose 3D points land inside each other's masks when projected into each other's photos; added after the --eps links, so it can only join more masks (off by default)",
    )
    parser.add_argument("--reprojection-min-score", type=float, default=0.4, help="Minimum share of in-frame points that must land in the other mask at a matching depth, in both directions")
    parser.add_argument("--reprojection-depth-tolerance", type=float, default=0.10, help="A projected point matches when its depth is within this fraction of DA3's depth at that pixel")
    parser.add_argument("--reprojection-min-points", type=int, default=200, help="Minimum matched points in each direction")
    parser.add_argument("--reprojection-min-width", type=float, default=0.20, help="Minimum width in metres of the matched patch along its narrower side, in each direction; rejects slivers")
    parser.add_argument(
        "--cross-prompt-iou",
        type=float,
        default=0.9,
        help="Merge objects from different prompts whose masks overlap at least this much (mean IoU over shared views); 0 disables",
    )
    parser.add_argument(
        "--expected-counts",
        default=None,
        help="Expected instances per prompt name, e.g. 'office_chair=2,gray_counter_stool=3' (from the VLM inventory); decides which prompt keeps a merged duplicate",
    )
    parser.add_argument(
        "--box-fallback",
        action="store_true",
        help="Where the text prompt found nothing in a photo the VLM inventory lists for that object, ask the VLM "
        "for a box around each instance there and rerun SAM3 with text plus box (needs vlm_inventory.json and an "
        "OpenAI key; answers are cached in vlm_boxes.json; off by default)",
    )
    parser.add_argument(
        "--box-fallback-mode",
        choices=("missing", "listed"),
        default="missing",
        help="'missing': only photos where the text prompt kept no mask; 'listed': every photo the inventory lists "
        "for the object, adding boxes the text masks do not already cover (catches 2 of 3 chairs found; many more calls)",
    )
    parser.add_argument("--box-fallback-max-calls", type=int, default=30, help="New VLM calls allowed per run (one per photo, covering all its missed objects); cached answers are free")
    parser.add_argument("--box-fallback-sam-confidence", type=float, default=0.3, help="Minimum SAM3 score for a box-prompted mask (the box itself is evidence, so this sits below --sam-confidence)")
    parser.add_argument("--box-fallback-min-iou", type=float, default=0.5, help="Keep a box-prompted mask only if its bounding box overlaps the VLM box at least this much (IoU)")
    parser.add_argument("--box-fallback-model", default=None, help="OpenAI model for the box calls (default: the inventory's model)")
    parser.add_argument("--box-fallback-image-size", type=int, default=None, help="Long side photos are downscaled to for the box calls (default: the inventory's size)")
    parser.add_argument("--inventory", default=None, help="VLM inventory JSON for --box-fallback (default <output dir>/vlm_inventory.json)")
    parser.add_argument("--min-mask-pixels", type=int, default=128, help="Ignore tiny 2D masks")
    parser.add_argument("--min-depth-pixels", type=int, default=128, help="Ignore masks with too few valid DA3 depth pixels")
    parser.add_argument("--max-points-per-mask", type=int, default=100_000, help="Maximum point-cloud samples backprojected per mask")
    parser.add_argument("--max-points-per-object", type=int, default=500_000, help="Maximum refined points saved per object")
    parser.add_argument("--conf-percentile", type=float, default=10.0, help="Drop DA3 depth pixels below this confidence percentile")
    parser.add_argument("--no-point-clouds", action="store_true", help="Skip per-object fused point-cloud exports")
    parser.add_argument("--save-raw-point-clouds", action="store_true", help="Also save fused point clouds before object-level refinement")
    parser.add_argument("--point-cloud-mask-erode-pixels", type=int, default=2, help="Erode SAM3 masks before backprojection to reduce edge/background leakage")
    parser.add_argument(
        "--point-cloud-depth-edge-percentile",
        type=float,
        default=90.0,
        help="Drop masked depth pixels with depth-gradient magnitude above this percentile; use 100 to disable",
    )
    parser.add_argument(
        "--point-cloud-depth-band-bin",
        type=float,
        default=0.0,
        help="Per view, keep only masked pixels in the continuous depth band around the object's median depth, "
        "using a histogram with this bin size in meters; removes background seen through gaps in the object "
        "(wall between leaves) without touching the object's own extremes. 0 disables",
    )
    parser.add_argument(
        "--point-cloud-depth-band-gap",
        type=float,
        default=0.15,
        help="Run of near-empty depth bins, in meters, that ends the object's depth band",
    )
    parser.add_argument(
        "--point-cloud-depth-band-min-fraction",
        type=float,
        default=0.001,
        help="A depth bin holding less than this fraction of the mask's pixels counts as empty",
    )
    parser.add_argument("--point-cloud-voxel-size", type=float, default=0.005, help="World-space voxel size for fused point-cloud downsampling; 0 disables it")
    parser.add_argument("--point-cloud-trim-percentile", type=float, default=0.5, help="Trim this coordinate percentile from each side before downsampling")
    parser.add_argument("--point-cloud-outlier-neighbors", type=int, default=16, help="Neighbor count for statistical point-cloud outlier filtering; 0 disables it")
    parser.add_argument("--point-cloud-outlier-std-ratio", type=float, default=0.5, help="Statistical outlier threshold in standard deviations")
    parser.add_argument("--crop-padding", type=float, default=0.25, help="Padding around the object bbox for centered crops")
    parser.add_argument("--crop-size", type=int, default=512, help="Resize centered crops to this square size; 0 keeps crop size")
    parser.add_argument("--save-raw-masks", action="store_true", help="Also save full-size SAM3 RGBA masks for debugging")
    parser.add_argument(
        "--save-debug-segmentations",
        "--save-debug-overlays",
        action="store_true",
        help="Save compressed per-detection segmentation and overlay JPEG debug images",
    )
    parser.add_argument("--debug-max-side", type=int, default=1280, help="Maximum long side for debug JPEG images")
    parser.add_argument("--debug-jpeg-quality", type=int, default=85, help="Initial JPEG quality for debug images")
    parser.add_argument("--debug-max-mb", type=float, default=2.0, help="Target maximum size per debug JPEG in MB")
    args = parser.parse_args()

    dataset_dir = DATA_ROOT / args.dataset
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_dir}")

    image_files = find_images(dataset_dir)
    if not image_files:
        raise ValueError(f"No input images found directly inside {dataset_dir}")

    da3_dir = dataset_dir / "da3_outputs"
    if args.stage in ("all", "da3"):
        da3_data = run_or_load_da3(
            image_files=image_files,
            da3_dir=da3_dir,
            process_res=args.process_res,
            device=args.device,
            force=args.force_da3,
            save_visualization=not args.no_da3_vis,
            vis_conf_percentile=args.da3_vis_conf_percentile,
            precision=args.da3_precision,
            attention_chunk=args.da3_attention_chunk,
        )
        if args.stage == "da3":
            print(f"[Done] DA3 outputs are ready in: {da3_dir}")
            return
    else:
        print(f"[DA3] Loading saved output from: {da3_dir / DA3_CACHE_NAME}")
        da3_data = load_da3_cache(image_files, da3_dir)

    if not args.objects:
        raise ValueError("--objects is required for --stage all, --stage crops, and --stage segment")

    prompts = parse_object_prompts(args.objects)
    output_dir = dataset_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    detections, box_fallback = collect_detections(
        image_files=image_files,
        prompts=prompts,
        da3_data=da3_data,
        output_dir=output_dir,
        args=args,
    )
    if not detections:
        raise RuntimeError("No usable SAM3 detections produced valid DA3 association centroids")

    reprojection = None
    if args.reprojection_links:
        reprojection = ReprojectionLinkSettings(
            depth=da3_data["depth"],
            intrinsics=da3_data["intrinsics"],
            extrinsics=da3_data["extrinsics"],
            min_score=args.reprojection_min_score,
            depth_tolerance=args.reprojection_depth_tolerance,
            min_points=args.reprojection_min_points,
            min_width=args.reprojection_min_width,
        )
    tracks = build_object_tracks(
        detections=detections,
        association_eps=args.association_eps,
        reprojection=reprojection,
    )
    tracks = merge_cross_prompt_duplicates(
        tracks,
        detections,
        iou_threshold=args.cross_prompt_iou,
        expected_counts=parse_expected_counts(args.expected_counts),
    )
    objects = export_tracks(tracks, detections, output_dir, args)

    manifest = {
        "dataset": args.dataset,
        "dataset_dir": str(dataset_dir),
        "image_files": [str(path) for path in image_files],
        "objects_prompt_map": prompts,
        "da3_output": str(da3_dir / DA3_CACHE_NAME),
        "output_dir": str(output_dir),
        "num_mask_detections": len(detections),
        "num_box_fallback_detections": sum(d.source == "vlm_box" for d in detections),
        "box_fallback": box_fallback,
        "num_objects": len(objects),
        "params": vars(args),
        "objects": objects,
    }
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"[Done] Exported centered crops for {len(objects)} object tracks")
    print(f"[Done] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
