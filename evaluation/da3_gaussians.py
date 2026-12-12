#!/usr/bin/env python3
"""Baseline for the splat benchmark: Depth Anything 3's own feed-forward Gaussians.

DA3's nested giant model has a Gaussian head: one forward pass over the photos gives a 3D Gaussian for
every pixel, with no optimisation at all. This script runs it on the training photos of a benchmark
split and saves the Gaussians in the frame of the scene's DA3 cameras (one similarity fit between the
cameras this run predicts and the scene's), so that `train_background_splat.py --external-splat` can
score them on the same held-out photos as every other row.

Run with the pipeline's own Python (the one that has depth_anything_3):
    python evaluation/da3_gaussians.py --dataset perch_room_dense --leave-out 3,9,15,21,27,33,45,46 --output da3_gs.npz
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def umeyama(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (scale, rotation, translation) with target ~ scale * rotation @ source + translation."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    xs, xt = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(xt.T @ xs / len(source))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / (xs ** 2).sum(axis=1).mean())
    return scale, rotation, mu_t - scale * rotation @ mu_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset whose photos and da3_outputs/da3_output.npz (the scene's cameras) to use")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--leave-out", default="", help="Comma-separated photo indices not shown to the model (held-out and excluded photos)")
    parser.add_argument("--pose-only", default="", help="Comma-separated photo indices (the held-out ones) passed through the model for their cameras only: the Gaussians their pixels produce are thrown away")
    parser.add_argument("--max-views", type=int, default=0, help="Use at most this many of the remaining photos, evenly spread (0 = all)")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--attention-chunk", type=int, default=256)
    parser.add_argument("--output", required=True)
    cli = parser.parse_args()

    import torch
    from depth_anything_3.api import DepthAnything3

    data_root = Path(cli.data_root).expanduser() if cli.data_root else Path(os.environ.get("ROOMFIT_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data")
    dataset_dir = data_root / cli.dataset
    cache = np.load(dataset_dir / "da3_outputs" / "da3_output.npz", allow_pickle=True)
    names = [Path(str(p)).name for p in cache["image_files"]]
    pose_only = sorted({int(v) for v in cli.pose_only.split(",") if v.strip()})
    left_out = {int(v) for v in cli.leave_out.split(",") if v.strip()} | set(pose_only)
    views = [i for i in range(len(names)) if i not in left_out]
    if cli.max_views and len(views) > cli.max_views:
        views = [views[int(round(p))] for p in np.linspace(0, len(views) - 1, cli.max_views)]
    scene_w2c = np.tile(np.eye(4), (len(names), 1, 1))
    scene_w2c[:, : cache["extrinsics"].shape[1], :] = cache["extrinsics"]
    scene_centres = np.linalg.inv(scene_w2c)[views, :3, 3]
    forwarded = views + pose_only          # the photos whose Gaussians are kept come first

    model = DepthAnything3.from_pretrained("depth-anything/da3nested-giant-large").to("cuda")
    original_sdpa = torch.nn.functional.scaled_dot_product_attention
    if cli.attention_chunk > 0:   # the same exact, memory-saving attention the pipeline's DA3 stage uses
        def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
            rows = query.shape[-2]
            if is_causal or rows <= cli.attention_chunk:
                return original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
            pieces = []
            for start in range(0, rows, cli.attention_chunk):
                stop = min(rows, start + cli.attention_chunk)
                mask = attn_mask[..., start:stop, :] if attn_mask is not None and attn_mask.dim() >= 2 and attn_mask.shape[-2] == rows else attn_mask
                pieces.append(original_sdpa(query[..., start:stop, :], key, value, attn_mask=mask, dropout_p=dropout_p, scale=scale, **kwargs))
            return torch.cat(pieces, dim=-2)

        torch.nn.functional.scaled_dot_product_attention = chunked_sdpa
    started = time.monotonic()
    print(f"[DA3-GS] {len(views)} photos of {cli.dataset} (+{len(pose_only)} for their cameras only), Gaussian head on", flush=True)
    try:
        prediction = model.inference(image=[str(dataset_dir / names[i]) for i in forwarded], process_res=cli.process_res, infer_gs=True, export_dir=None)
    finally:
        torch.nn.functional.scaled_dot_product_attention = original_sdpa
    seconds = time.monotonic() - started
    gaussians = prediction.gaussians
    own_w2c = np.tile(np.eye(4), (len(forwarded), 1, 1))
    own = np.asarray(prediction.extrinsics, dtype=np.float64)
    own_w2c[:, : own.shape[1], :] = own
    own_c2w = np.linalg.inv(own_w2c)

    # 1. The Gaussians' own frame -> the frame of the cameras this run reports. The model makes one Gaussian
    #    per pixel, next to that pixel's depth point, but (in the nested model) before depth and cameras are
    #    put in metres; the similarity between the two point sets recovers that step.
    depth = np.asarray(prediction.depth, dtype=np.float64)
    k = np.asarray(prediction.intrinsics, dtype=np.float64)
    count, rows, columns = depth.shape
    means = gaussians.means.detach().float().cpu().numpy().reshape(count, rows * columns, 3).astype(np.float64)
    ys, xs = np.mgrid[0:rows, 0:columns]
    pixel_points = []
    for i in range(count):
        cam = np.stack([(xs - k[i, 0, 2]) * depth[i] / k[i, 0, 0], (ys - k[i, 1, 2]) * depth[i] / k[i, 1, 1], depth[i]], axis=-1).reshape(-1, 3)
        pixel_points.append(cam @ own_c2w[i, :3, :3].T + own_c2w[i, :3, 3])
    pixel_points = np.stack(pixel_points)
    usable = np.isfinite(pixel_points).all(axis=-1) & (depth.reshape(count, -1) > 0)
    rng = np.random.default_rng(0)
    pick = rng.choice(int(usable.sum()), min(200_000, int(usable.sum())), replace=False)
    theirs, ours = means[usable][pick], pixel_points[usable][pick]
    # Both frames have the reference camera at the origin, so the step is a scale.
    exact = getattr(prediction, "scale_factor", None)
    if exact is not None:
        scale_a = float(exact)              # the factor the nested model itself reports for that step
    else:
        scale_a = float(np.median(np.linalg.norm(ours, axis=1) / np.maximum(np.linalg.norm(theirs, axis=1), 1e-9)))
    rotation_a, translation_a = np.eye(3), np.zeros(3)
    residual_a = np.linalg.norm(scale_a * theirs - ours, axis=1)
    print(f"[DA3-GS] Gaussians against this run's depth points: scale {scale_a:.4f} ({'reported by the model' if exact is not None else 'median ratio'}), "
          f"median distance {100 * np.median(residual_a):.1f} cm (the Gaussian head moves each one off its depth point)", flush=True)

    # 2. This run's cameras -> the scene's cameras (the same photos in both).
    kept = len(views)
    scale_b, rotation_b, translation_b = umeyama(own_c2w[:kept, :3, 3], scene_centres)
    residual = np.linalg.norm(scale_b * own_c2w[:kept, :3, 3] @ rotation_b.T + translation_b - scene_centres, axis=1)
    print(f"[DA3-GS] forward pass {seconds:.0f} s; cameras against the scene's after one similarity fit: {100 * residual.mean():.1f} cm mean, {100 * residual.max():.1f} cm max (scale {scale_b:.4f})", flush=True)
    scale, rotation, translation = scale_b * scale_a, rotation_b @ rotation_a, scale_b * rotation_b @ translation_a + translation_b
    # This run's own cameras, moved into the scene's frame with the same fit: the Gaussians are scored from these.
    own_in_scene = np.tile(np.eye(4), (len(forwarded), 1, 1))
    own_in_scene[:, :3, :3] = rotation_b @ own_c2w[:, :3, :3]
    own_in_scene[:, :3, 3] = scale_b * own_c2w[:, :3, 3] @ rotation_b.T + translation_b
    own_in_scene = np.linalg.inv(own_in_scene)
    keep_gaussians = kept * rows * columns

    def flat(tensor, tail):
        return tensor.detach().float().cpu().numpy().reshape(-1, *tail)[:keep_gaussians]

    harmonics = flat(gaussians.harmonics, gaussians.harmonics.shape[-2:])          # (G, 3, d_sh)
    np.savez(cli.output,
             means=flat(gaussians.means, (3,)), scales=flat(gaussians.scales, (3,)), quats=flat(gaussians.rotations, (4,)),
             opacities=flat(gaussians.opacities, ()), harmonics=harmonics.transpose(0, 2, 1),   # (G, d_sh, 3), as gsplat takes them
             to_scene_scale=scale, to_scene_rotation=rotation, to_scene_translation=translation,
             views=np.array(views), forwarded_views=np.array(forwarded), own_world_to_cam=own_in_scene, own_intrinsics=k, grid=np.array([rows, columns]), scale_exact=exact is not None, forward_seconds=seconds, camera_fit_cm=100 * residual, own_frame_fit_cm=100 * np.median(residual_a))
    print(f"[DA3-GS] wrote {cli.output}: {len(harmonics):,} Gaussians, SH degree {int(round(np.sqrt(harmonics.shape[-1]))) - 1}", flush=True)


if __name__ == "__main__":
    main()
