#!/usr/bin/env python3
"""Bring a second, larger DA3 run into the frame of a scene that is already reconstructed.

A scene was reconstructed from a few photos (the base dataset). More photos of the same room,
with the base photos first under the same names, were then run through DA3 on their own (the
dense dataset; see extract_video_frames.py --keep). DA3 puts every run in its own frame and
scale, so the dense run is moved onto the base one here:

1. a similarity transform (scale, rotation, translation) is fitted to the camera positions of
   the photos the two runs share;
2. the shared photos keep the base run's cameras, depth and intrinsics exactly, so everything
   already built from them (objects, meshes, placement) still lines up;
3. the new photos get the dense run's cameras and depth, moved by the transform. The two runs
   also disagree a little from place to place (centimetres), so when the dense dataset's
   source_frames.json says which video frame each photo is, every new photo is moved further by
   the correction its neighbours in the video needed: the shared photos before and after it;
4. the base run's scene.glb is copied over, because it carries the DA3-world to scene transform.

The dense run's own output is kept as da3_output_own_frame.npz. The splat stage can then train
on all the photos:  train_background_splat.py --dataset <base> --da3-dataset <dense> --pose-opt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def to_4x4(extrinsics: np.ndarray) -> np.ndarray:
    full = np.tile(np.eye(4), (len(extrinsics), 1, 1))
    full[:, : extrinsics.shape[1], :] = extrinsics
    return full


def similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama: scale s, rotation R, translation t with target ~ s R source + t."""
    mu_s, mu_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mu_s, target - mu_t
    u, d, vt = np.linalg.svd(b.T @ a / len(source))
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])
    rotation = u @ sign @ vt
    scale = float(np.trace(np.diag(d) @ sign) / (a ** 2).sum(axis=1).mean())
    return scale, rotation, mu_t - scale * rotation @ mu_s


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def rotation_exp(vector: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def blend(times: np.ndarray, values: np.ndarray, at: float, skip: int | None = None) -> np.ndarray:
    """Linear interpolation of `values` (one row per shared photo, at video time `times`) at time `at`;
    constant beyond the ends. `skip` leaves one shared photo out (to test on it)."""
    order = [i for i in np.argsort(times) if i != skip]
    t, v = times[order], values[order]
    if at <= t[0]:
        return v[0]
    if at >= t[-1]:
        return v[-1]
    right = int(np.searchsorted(t, at))
    weight = (at - t[right - 1]) / max(t[right] - t[right - 1], 1e-9)
    return (1 - weight) * v[right - 1] + weight * v[right]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Base dataset: the reconstructed scene")
    parser.add_argument("--dense", required=True, help="Dense dataset: base photos first, then the new ones, with its own DA3 run")
    parser.add_argument("--data-root", default=None)
    cli = parser.parse_args()
    root = Path(cli.data_root).expanduser().resolve() if cli.data_root else Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")
    base_dir, dense_dir = root / cli.dataset / "da3_outputs", root / cli.dense / "da3_outputs"
    own = dense_dir / "da3_output_own_frame.npz"
    if not own.exists():
        shutil.copy2(dense_dir / "da3_output.npz", own)
    base, dense = np.load(base_dir / "da3_output.npz", allow_pickle=True), np.load(own, allow_pickle=True)
    base_names = [Path(str(p)).name for p in base["image_files"]]
    dense_names = [Path(str(p)).name for p in dense["image_files"]]
    shared = len(base_names)
    if dense_names[:shared] != base_names:
        raise SystemExit("The dense dataset must start with the base dataset's photos, in the same order")

    base_w2c, dense_w2c = to_4x4(base["extrinsics"].astype(np.float64)), to_4x4(dense["extrinsics"].astype(np.float64))
    base_c, dense_c = np.linalg.inv(base_w2c)[:, :3, 3], np.linalg.inv(dense_w2c)[:, :3, 3]
    scale, rotation, translation = similarity(dense_c[:shared], base_c)
    moved_c = scale * dense_c @ rotation.T + translation
    residual = np.linalg.norm(moved_c[:shared] - base_c, axis=1)

    # x_base = s R x_dense + t, and camera coordinates grow by s:  w2c' = [R_wc R^T | s t_wc - R_wc R^T t]
    aligned = np.tile(np.eye(4), (len(dense_w2c), 1, 1))
    aligned[:, :3, :3] = dense_w2c[:, :3, :3] @ rotation.T
    aligned[:, :3, 3] = scale * dense_w2c[:, :3, 3] - aligned[:, :3, :3] @ translation
    turn = []
    for index in range(shared):
        relative = aligned[index, :3, :3] @ base_w2c[index, :3, :3].T
        turn.append(float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))))
    depth_ratio = []
    for index in range(shared):
        a, b = scale * dense["depth"][index].astype(np.float64), base["depth"][index].astype(np.float64)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0.1)
        depth_ratio.append(float(np.median(a[ok] / b[ok])))

    # Local correction from the neighbours in the video.
    local = None
    frames_path = root / cli.dense / "source_frames.json"
    depth_scale = np.full(len(dense_w2c), scale)
    if frames_path.exists():
        times = np.asarray(json.loads(frames_path.read_text())["frame_indices"], dtype=np.float64)
        aligned_c2w = np.linalg.inv(aligned)
        base_c2w = np.linalg.inv(base_w2c)
        # per shared photo: how far its camera has to move, how it has to turn (world frame), and its depth ratio
        shift = base_c2w[:, :3, 3] - aligned_c2w[:shared, :3, 3]
        twist = np.stack([rotation_log(base_c2w[i, :3, :3] @ aligned_c2w[i, :3, :3].T) for i in range(shared)])
        ratio = 1.0 / np.asarray(depth_ratio)

        def corrected(index: int, skip: int | None = None) -> tuple[np.ndarray, float]:
            pose = aligned_c2w[index].copy()
            pose[:3, :3] = rotation_exp(blend(times[:shared], twist, times[index], skip)) @ pose[:3, :3]
            pose[:3, 3] += blend(times[:shared], shift, times[index], skip)
            return pose, float(blend(times[:shared], ratio[:, None], times[index], skip)[0])

        # leave-one-out on the shared photos: predict each from its neighbours only
        left_out_position, left_out_turn = [], []
        for index in range(shared):
            pose, _ = corrected(index, skip=index)
            left_out_position.append(float(np.linalg.norm(pose[:3, 3] - base_c2w[index, :3, 3])))
            relative = pose[:3, :3] @ base_c2w[index, :3, :3].T
            left_out_turn.append(float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))))
        for index in range(shared, len(aligned)):
            pose, own_ratio = corrected(index)
            aligned[index] = np.linalg.inv(pose)
            depth_scale[index] = scale * own_ratio
        local = {"position_m": {"mean": float(np.mean(left_out_position)), "max": float(np.max(left_out_position))}, "turn_deg": {"mean": float(np.mean(left_out_turn)), "max": float(np.max(left_out_turn))},
                 "how": "each shared photo predicted from the shared photos before and after it in the video (twice the gap a new photo sees)"}

    out = {key: dense[key] for key in dense.files}
    extrinsics = aligned[:, : dense["extrinsics"].shape[1], :].astype(dense["extrinsics"].dtype)
    depth = (depth_scale[:, None, None] * dense["depth"].astype(np.float64)).astype(dense["depth"].dtype)
    extrinsics[:shared] = base["extrinsics"][:, : extrinsics.shape[1], :]
    depth[:shared] = base["depth"]
    out["extrinsics"], out["depth"] = extrinsics, depth
    for key in ("intrinsics", "conf"):
        if key in base.files and key in out and base[key].shape[1:] == out[key].shape[1:]:
            out[key] = out[key].copy()
            out[key][:shared] = base[key]
    np.savez_compressed(dense_dir / "da3_output.npz", **out)

    own_glb = dense_dir / "scene.glb"
    if own_glb.exists() and not (dense_dir / "scene_own_frame.glb").exists():
        own_glb.rename(dense_dir / "scene_own_frame.glb")
    shutil.copy2(base_dir / "scene.glb", own_glb)

    report = {
        "base": cli.dataset, "dense": cli.dense, "shared_photos": shared, "new_photos": len(dense_names) - shared,
        "scale": scale, "rotation": rotation.tolist(), "translation": translation.tolist(),
        "shared_camera_position_residual_m": {"mean": float(residual.mean()), "median": float(np.median(residual)), "max": float(residual.max())},
        "shared_camera_turn_residual_deg": {"mean": float(np.mean(turn)), "max": float(np.max(turn))},
        "shared_depth_ratio_after_scaling": {"median": float(np.median(depth_ratio)), "min": float(np.min(depth_ratio)), "max": float(np.max(depth_ratio))},
        "after_local_correction_leave_one_out": local,
        "base_camera_extent_m": float(np.linalg.norm(base_c - base_c.mean(axis=0), axis=1).max()),
        "note": "Shared photos keep the base run's cameras, depth and intrinsics; new photos use the dense run's, moved by the transform.",
    }
    (dense_dir / "extend_views.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"[Extend] {shared} shared + {report['new_photos']} new photos; scale {scale:.4f}; shared cameras after the fit: position {100 * residual.mean():.1f} cm mean, {100 * residual.max():.1f} cm max; "
          f"turn {np.mean(turn):.2f} deg mean, {np.max(turn):.2f} deg max; depth ratio {np.median(depth_ratio):.3f} ({np.min(depth_ratio):.3f} to {np.max(depth_ratio):.3f})")
    if local:
        print(f"[Extend] with the correction of the neighbours in the video (leave-one-out on the shared photos): position {100 * local['position_m']['mean']:.1f} cm mean, {100 * local['position_m']['max']:.1f} cm max; turn {local['turn_deg']['mean']:.2f} deg mean, {local['turn_deg']['max']:.2f} deg max")


if __name__ == "__main__":
    main()
