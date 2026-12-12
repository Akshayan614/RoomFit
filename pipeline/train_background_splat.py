#!/usr/bin/env python3
"""RoomFit stage: a Gaussian-splat background for the room.

Until this stage the room behind the furniture meshes was DA3's point cloud: fixed-size
dots with gaps between them and a hole wherever a piece of furniture was cut out. This
stage trains a 3D Gaussian splat of the room alone, from files the earlier stages already
wrote, and nothing else:

    photos                      the training images
    da3_outputs/da3_output.npz  cameras (used as they are) and depth (the starting points and a depth loss)
    mv_object_segments/         SAM3 masks and point clouds of the objects that became meshes

Furniture pixels are left out of every loss, and furniture points out of the starting
cloud, so the splat is the room only. A patch of floor or wall hidden behind a chair in
one photo is filled in by the photos that do see it.

A furniture pixel is one covered by any of: the object's SAM3 mask in that photo, or the
object's point cloud or placed mesh projected into that photo where the photo's own depth
agrees the object is what is seen there. The projections cover photos in which SAM3 did
not find the object. Three things keep the splat on the room's surfaces: a Gaussian's
longest axis may be at most --max-axis-ratio times its middle one (no needles); Gaussians
farther than --surface-distance from every DA3 starting point are removed (no floaters);
and any left inside a placed mesh's box, off the floor, are removed at the end, because
the editor draws the mesh there.

Outputs, in mv_object_segments/background_splat/ :

    splat.npz      means, scales, quats (wxyz), opacities, colors, normals, seen_from, views; DA3 world frame
    splat.ply      the same splat in the usual 3DGS .ply layout, for any other viewer
    metrics.json   settings, timings and the evaluation numbers
    renders/       photo | point cloud | splat, per evaluated view

Evaluation. --holdout-every N keeps every Nth photo out of training and renders those
views from the point cloud and from the splat (PSNR and SSIM on room pixels, share of room
pixels left empty). Held-out runs write to background_splat/holdout_<N>/ and leave the
product splat alone.

    python pipeline/train_background_splat.py --dataset hallway
    python pipeline/train_background_splat.py --dataset hallway --holdout-views 3

Runs in the splat environment (gsplat on CUDA); see README "Environments".
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
EDITOR_CLEAR_COLOR = (18 / 255.0, 20 / 255.0, 24 / 255.0)  # what an empty pixel looks like in the editor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset folder name inside the data root")
    parser.add_argument("--data-root", default=None, help="Folder holding the dataset (default: RoomFit/data, or $ROOMFIT_DATA_ROOT)")
    parser.add_argument("--segments-dir", default="mv_object_segments")
    parser.add_argument("--da3-dataset", default=None, help="Dataset whose da3_outputs and photos to use, when this one borrows them")
    parser.add_argument("--output-name", default="background_splat", help="Output folder inside the segments folder")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    # Data
    parser.add_argument("--train-long-side", type=int, default=1008, help="Photos are resized so the long side is this many pixels (DA3 itself works at 504)")
    parser.add_argument("--conf-percentile", type=float, default=25.0, help="Per photo, DA3 pixels below this confidence percentile give no starting points and no depth loss")
    parser.add_argument("--depth-edge", type=float, default=0.04, help="Pixels whose depth changes by more than this fraction to a neighbour are depth edges: no starting point, no depth loss")
    parser.add_argument("--mask-dilate", type=float, default=0.008, help="Furniture masks are grown by this fraction of the long side")
    parser.add_argument("--no-geometric-masks", action="store_true", help="Ablation: do not mask where an object's point cloud projects into a photo")
    parser.add_argument("--no-mesh-masks", action="store_true", help="Ablation: do not mask where the placed meshes project into a photo")
    parser.add_argument("--keep-objects", action="store_true", help="Ablation: no furniture masks at all (the splat then contains the furniture)")
    parser.add_argument("--init-points", type=int, default=700_000, help="Starting Gaussians after voxel thinning")
    parser.add_argument("--max-gaussians", type=int, default=1_500_000, help="Densification stops adding Gaussians above this count")
    # Optimisation
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--ssim-weight", type=float, default=0.2)
    parser.add_argument("--pose-opt", action="store_true", help="Also learn a small correction to each photo's DA3 camera (rotation and position)")
    parser.add_argument("--pose-lr", type=float, default=1e-4, help="Learning rate of the camera corrections (decays to 1%% of this)")
    parser.add_argument("--exposure-opt", action="store_true", help="Also learn a colour gain and offset per photo, for a phone's changing exposure and white balance; the splat keeps the average")
    parser.add_argument("--antialiased", action="store_true", help="Train with gsplat's antialiased mode: the one-pixel low-pass dims a Gaussian instead of fattening it (the editor draws it the same way when scene.json says so)")
    parser.add_argument("--surfels", action="store_true", help="Train flat Gaussians (2D Gaussian splatting): each is a disk lying in a surface, so walls and floor hold together when seen from where no photo was taken")
    parser.add_argument("--normal-weight", type=float, default=0.05, help="Surfels: weight of the loss that turns each disk to face the way the rendered depth says the surface faces")
    parser.add_argument("--distortion-weight", type=float, default=0.01, help="Surfels: weight of the loss that pulls the disks along a ray onto one surface")
    parser.add_argument("--surface-losses-start", type=int, default=2000, help="Surfels: step at which the two losses above start")
    parser.add_argument("--planes", action="store_true", help="Find the room's large flat surfaces (floor, walls, ceiling) in DA3's points and hold the Gaussians near each one on it, facing along its normal: a thin sheet instead of a slab several centimetres thick")
    parser.add_argument("--plane-band", type=float, default=0.10, help="Planes: a Gaussian within this many metres of a plane, over the part of it DA3 saw, belongs to it")
    parser.add_argument("--plane-slab", type=float, default=0.03, help="Planes: half-thickness in metres of the sheet a plane's Gaussians are held in (0 = exactly on the plane). A little room lets training absorb what DA3's cameras get wrong")
    parser.add_argument("--plane-pull", type=float, default=0.1, help="Planes: share of the remaining distance and tilt taken out at every step")
    parser.add_argument("--plane-min-share", type=float, default=0.012, help="Planes: a plane needs this share of the starting points within 3 cm")
    parser.add_argument("--max-planes", type=int, default=14)
    parser.add_argument("--fill-hidden", action="store_true", help="After training, continue each plane over the parts of it that no photo could see (under and behind furniture), in the colour of what surrounds them. Parts a photo looked through, such as an open door, are left open")
    parser.add_argument("--fill-reach", type=float, default=0.7, help="Fill: gaps up to about twice this many metres across are closed")
    parser.add_argument("--sh-degree", type=int, default=0, help="Colour that changes with viewing direction (spherical harmonics of this degree), as in the original 3DGS recipe. The editor draws the direction-free part only")
    parser.add_argument("--opacity-reset", type=int, default=0, help="Reset opacities every this many steps while densifying, as in the original 3DGS recipe (0 = never)")
    parser.add_argument("--external-splat", default=None, help="Benchmark: score Gaussians made by something else (an .npz from evaluation/da3_gaussians.py) on this run's held-out photos. Nothing is trained and nothing is cleaned up")
    parser.add_argument("--cameras", default=None, help="cameras.npz of an earlier run of this script: start from its corrected cameras and colour gains")
    parser.add_argument("--depth-weight-end", type=float, default=None, help="Depth weight at the last step, reached linearly (default: constant)")
    parser.add_argument("--eval-align-steps", type=int, default=0, help="Held-out photos: before scoring, fit the photo's camera and colour to the finished splat for this many steps (Gaussians frozen). Both scores are written")
    parser.add_argument("--overview-views", type=int, default=0, help="Also render this many views from above and outside the room, where no photo was taken (needs placed meshes for the leveled frame)")
    parser.add_argument("--depth-weight", type=float, default=0.2, help="Weight of the relative L1 loss between rendered depth and DA3 depth (0 = off)")
    parser.add_argument("--alpha-weight", type=float, default=0.05, help="Weight of the loss that makes room pixels opaque")
    parser.add_argument("--flat-weight", type=float, default=0.01, help="Weight of the loss on each Gaussian's thinnest axis (surfaces, not blobs)")
    parser.add_argument("--max-axis-ratio", type=float, default=5.0, help="A Gaussian's longest axis may be at most this many times its middle axis (0 = no limit)")
    parser.add_argument("--max-axis", type=float, default=0.1, help="Longest axis allowed during training, metres")
    parser.add_argument("--surface-distance", type=float, default=0.0, help="Ablation: remove Gaussians farther than this from every DA3 starting point, every 500 steps and at the end. Off by default: where DA3's depths disagree between photos it removes Gaussians the photos need (hallway: 25.2 dB without, 20.7 dB with 0.10)")
    parser.add_argument("--no-densify", action="store_true", help="Keep the starting Gaussians; only move and recolour them")
    parser.add_argument("--init-only", action="store_true", help="Ablation: no training at all, export the DA3 starting Gaussians")
    parser.add_argument("--grow-grad2d", type=float, default=2e-4)
    parser.add_argument("--refine-start", type=int, default=500)
    parser.add_argument("--refine-stop-fraction", type=float, default=0.6)
    # Clean-up and export
    parser.add_argument("--min-opacity", type=float, default=0.05, help="Gaussians fainter than this are dropped at the end")
    parser.add_argument("--keep-inside-furniture", action="store_true", help="Ablation: do not remove the Gaussians left inside the placed meshes' boxes")
    parser.add_argument("--max-scale", type=float, default=0.6, help="Gaussians longer than this many metres are dropped at the end")
    # Evaluation
    parser.add_argument("--holdout-every", type=int, default=0, help="Keep every Nth photo out of training and evaluate on those (0 = train on all)")
    parser.add_argument("--holdout-views", default=None, help="Comma-separated photo indices to keep out of training instead")
    parser.add_argument("--exclude-views", default=None, help="Comma-separated photo indices to leave out of training without scoring them (e.g. video frames next to the held-out ones)")
    parser.add_argument("--eval-views", type=int, default=8, help="Without a holdout: how many training photos to render for the metrics and figures")
    parser.add_argument("--point-size-pixels", default="1.2,7", help="Point-cloud baseline: min,max on-screen point size, as in the editor")
    parser.add_argument("--tag", default=None, help="Suffix for the output folder (ablations)")
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------
# Loading: photos, cameras, depth, furniture masks
# ---------------------------------------------------------------------------------------------
def natural_key(path: Path) -> tuple[int, str]:
    return (len(path.stem), path.stem)


def resolve_image(name: str, folders: list[Path]) -> Path:
    for folder in folders:
        candidate = folder / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"photo {name} not found in {[str(f) for f in folders]}")


def extrinsic_4x4(extrinsic: np.ndarray) -> np.ndarray:
    full = np.eye(4, dtype=np.float64)
    full[: extrinsic.shape[0], :] = extrinsic
    return full


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    from scipy import ndimage

    return ndimage.binary_dilation(mask, structure=np.ones((3, 3), dtype=bool), iterations=radius)


def depth_edges(depth: np.ndarray, threshold: float) -> np.ndarray:
    """True where depth jumps by more than `threshold` (relative) to a 4-neighbour."""
    edge = np.zeros(depth.shape, dtype=bool)
    safe = np.maximum(depth, 1e-6)
    dx = np.abs(np.diff(depth, axis=1)) / np.minimum(safe[:, 1:], safe[:, :-1])
    dy = np.abs(np.diff(depth, axis=0)) / np.minimum(safe[1:, :], safe[:-1, :])
    edge[:, 1:] |= dx > threshold
    edge[:, :-1] |= dx > threshold
    edge[1:, :] |= dy > threshold
    edge[:-1, :] |= dy > threshold
    return edge


def placed_mesh_points(cli: argparse.Namespace, data_root: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[float, np.ndarray, np.ndarray]]] | None:
    """Points sampled on every placed mesh (DA3 world frame), the DA3-world -> leveled transform, and one
    box per mesh in the leveled frame as (yaw, min corner, max corner) with the yaw taken out.

    The meshes are put where the editor will draw them, with the same functions the editor export uses,
    then moved back into DA3's frame. Returns None when the scene has no placed meshes yet.
    """
    os.environ["ROOMFIT_DATA_ROOT"] = str(data_root)
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        import trimesh
        import view_scene as vs
        from export_hybrid_scene_glb import estimate_da3_world_to_scene_glb_transform, level_scene_transform, load_json, mesh_export_transform, placement_objects, transform_points
    except ImportError as error:
        print(f"[Splat] mesh masks off: {error}", flush=True)
        return None
    dataset_dir = data_root / cli.dataset
    placements_path = dataset_dir / cli.segments_dir / "metric_alignment" / "placements.json"
    argv = ["--dataset", cli.dataset, "--segments-dir", cli.segments_dir, "--frame", "leveled", "--mesh-anchor-source", "placement", "--mesh-max-triangles", "0"]
    if cli.da3_dataset:
        argv += ["--da3-dataset", cli.da3_dataset]
    args = vs.build_parser().parse_args(argv)
    da3_dir = vs.resolve_da3_dir(dataset_dir, args)
    if not placements_path.exists() or not (da3_dir / "da3_outputs" / "scene.glb").exists():
        print("[Splat] mesh masks off: no placements.json or no DA3 scene.glb", flush=True)
        return None
    objects = placement_objects(placements_path, None)
    for item in objects:
        vs.remap_placement_paths(item, dataset_dir)
    base_transform, _ = estimate_da3_world_to_scene_glb_transform(da3_dir, args)
    args.viewer_up_axis = vs.frame_up_axis("leveled", args.viewer_up_axis, load_json(placements_path).get("world_up_axis", "-y"))
    args.level_scene = True
    level_transform, _ = level_scene_transform(objects, placements_path, base_transform, args)
    frame_transform = level_transform @ base_transform
    to_da3 = np.linalg.inv(frame_transform)
    samples, boxes = [], []
    for item in objects:
        mesh_path = Path(item["aligned_mesh"])
        if not mesh_path.exists():
            continue
        loaded = trimesh.load(str(mesh_path), process=False)
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
        transform, _, _, _ = mesh_export_transform(item, frame_transform, args)
        placed = trimesh.Trimesh(transform_points(np.asarray(loaded.vertices, dtype=np.float64), transform), np.asarray(loaded.faces), process=False)
        wanted = int(np.clip(placed.area / (0.012 ** 2), 3000, 80000))  # about one point per 1.2 cm square
        surface, _ = trimesh.sample.sample_surface(placed, wanted)
        samples.append(transform_points(np.asarray(surface, dtype=np.float64), to_da3))
        yaw = float(np.arctan2(transform[0, 2], transform[0, 0]))
        c, sn = np.cos(-yaw), np.sin(-yaw)
        unturned = np.asarray(placed.vertices) @ np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]]).T
        boxes.append((yaw, unturned.min(axis=0), unturned.max(axis=0)))
    if not samples:
        return None
    return np.concatenate(samples).astype(np.float32), frame_transform, boxes


def load_scene(cli: argparse.Namespace) -> dict[str, Any]:
    from PIL import Image

    data_root = Path(cli.data_root).expanduser().resolve() if cli.data_root else Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")
    dataset_dir = data_root / cli.dataset
    da3_dir = data_root / cli.da3_dataset if cli.da3_dataset else dataset_dir
    segments_dir = dataset_dir / cli.segments_dir
    cache = np.load(da3_dir / "da3_outputs" / "da3_output.npz", allow_pickle=True)
    depth = cache["depth"].astype(np.float32)
    conf = cache["conf"].astype(np.float32) if "conf" in cache.files else np.ones_like(depth)
    intrinsics = cache["intrinsics"].astype(np.float64)
    world_to_cam = np.stack([extrinsic_4x4(e) for e in cache["extrinsics"].astype(np.float64)])
    names = [Path(str(p)).name for p in cache["image_files"]]
    count, h0, w0 = depth.shape
    if cli.cameras:
        # Corrected cameras of an earlier run: the furniture masks below are then projected with them too.
        earlier = np.load(cli.cameras, allow_pickle=True)
        if [str(n) for n in earlier["names"]] != names:
            raise SystemExit(f"{cli.cameras} is for other photos")
        world_to_cam = earlier["world_to_cam"].astype(np.float64)

    first = Image.open(resolve_image(names[0], [dataset_dir, da3_dir]))
    native_w, native_h = first.size
    scale = min(cli.train_long_side, max(native_w, native_h)) / max(h0, w0)
    height, width = int(round(h0 * scale)), int(round(w0 * scale))
    sx, sy = width / w0, height / h0

    # The pipeline back-projects with pixel centres at integer coordinates; gsplat puts them at +0.5.
    train_k = intrinsics.copy()
    train_k[:, 0, 0] *= sx
    train_k[:, 1, 1] *= sy
    train_k[:, 0, 2] = (intrinsics[:, 0, 2] + 0.5) * sx
    train_k[:, 1, 2] = (intrinsics[:, 1, 2] + 0.5) * sy

    images = np.zeros((count, height, width, 3), dtype=np.uint8)
    for index, name in enumerate(names):
        image = Image.open(resolve_image(name, [dataset_dir, da3_dir])).convert("RGB")
        # DA3 resizes each side on its own to a multiple of 14, so the same (slightly anisotropic) resize is right here.
        images[index] = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))

    # Furniture masks, from three sources. All three are always built: together they say where furniture is
    # in each photo, which is what every variant is scored against, whatever it trained with.
    placed: list[str] = []
    placements_path = segments_dir / "metric_alignment" / "placements.json"
    if placements_path.exists():
        placed = [item["name"] for item in json.loads(placements_path.read_text()).get("objects", []) if item.get("name")]
    manifest_path = segments_dir / "manifest.json"
    manifest_objects = json.loads(manifest_path.read_text()).get("objects", []) if manifest_path.exists() else []
    if not placed:
        placed = [item["name"] for item in manifest_objects]
    placed_set = set(placed)

    # 1. SAM3's mask of every object that became a mesh, in every photo it was found in.
    sam_masks = np.zeros((count, height, width), dtype=bool)
    object_clouds: list[np.ndarray] = []
    used_masks = 0
    for item in manifest_objects:
        if item["name"] not in placed_set:
            continue
        object_dir = segments_dir / "objects" / item["name"]
        for view in item.get("segmented_views", []):
            view_index = int(view["view_index"])
            crop_path = object_dir / Path(view["path"]).name
            if not crop_path.exists() or not 0 <= view_index < count:
                continue
            x0, y0, x1, y1 = [float(v) for v in view["crop_xyxy"]]
            # crop_xyxy is in the photo's own pixels; the crop itself was saved at a fixed size.
            left, top = int(round(x0 * width / native_w)), int(round(y0 * height / native_h))
            right, bottom = int(round(x1 * width / native_w)), int(round(y1 * height / native_h))
            right, bottom = max(right, left + 1), max(bottom, top + 1)
            alpha = Image.open(crop_path).getchannel("A").resize((right - left, bottom - top), Image.Resampling.BILINEAR)
            patch = np.asarray(alpha) > 96
            right_c, bottom_c = min(right, width), min(bottom, height)
            sam_masks[view_index, top:bottom_c, left:right_c] |= patch[: bottom_c - top, : right_c - left]
            used_masks += 1
        for cloud_name in ("point_cloud_raw_unregistered.npz", "point_cloud_raw.npz", "point_cloud.npz"):
            cloud_path = object_dir / cloud_name
            if cloud_path.exists():
                object_clouds.append(np.load(cloud_path)["points"].astype(np.float32))
                break

    depth_valid0 = np.isfinite(depth) & (depth > 0)
    for index in range(count):
        finite = conf[index][np.isfinite(conf[index])]
        if cli.conf_percentile > 0 and len(finite):
            depth_valid0[index] &= conf[index] >= np.percentile(finite, cli.conf_percentile)
        depth_valid0[index] &= ~depth_edges(depth[index], cli.depth_edge)

    def projected_mask(points: np.ndarray) -> np.ndarray:
        """Per photo, the pixels where these 3D points land and the photo's own depth agrees they are the
        surface seen there. Requiring agreement is what keeps this from masking everything behind an object."""
        from scipy import ndimage

        masks = np.zeros((count, h0, w0), dtype=bool)
        points = points.astype(np.float64)
        if len(points) > 4_000_000:
            points = points[np.linspace(0, len(points) - 1, 4_000_000).astype(np.int64)]
        for index in range(count):
            cam = points @ world_to_cam[index, :3, :3].T + world_to_cam[index, :3, 3]
            z = cam[:, 2]
            front = z > 0.05
            u = np.rint(cam[front, 0] / z[front] * intrinsics[index, 0, 0] + intrinsics[index, 0, 2]).astype(np.int64)
            v = np.rint(cam[front, 1] / z[front] * intrinsics[index, 1, 1] + intrinsics[index, 1, 2]).astype(np.int64)
            zf = z[front]
            inside = (u >= 0) & (u < w0) & (v >= 0) & (v < h0)
            u, v, zf = u[inside], v[inside], zf[inside]
            agrees = np.abs(zf - depth[index, v, u]) <= 0.08 + 0.04 * zf
            masks[index, v[agrees], u[agrees]] = True
            # Close pinholes, then drop specks: a real object covers a connected patch.
            closed = ndimage.binary_closing(masks[index], structure=np.ones((3, 3), dtype=bool), iterations=1)
            labels, found = ndimage.label(closed)
            if found:
                sizes = ndimage.sum(closed, labels, index=np.arange(1, found + 1))
                closed = np.isin(labels, 1 + np.nonzero(sizes >= 40)[0])
            masks[index] = closed
        return masks

    # 2. Each object's own point cloud, projected into every photo: covers photos in which SAM3 missed it.
    cloud_masks0 = projected_mask(np.concatenate(object_clouds, axis=0)) if object_clouds else np.zeros((count, h0, w0), dtype=bool)
    # 3. Each placed mesh, projected the same way: the mesh has the thin legs the point clouds lose.
    mesh_points, frame_transform, boxes = None, None, []
    placed_meshes = placed_mesh_points(cli, data_root)
    if placed_meshes is not None:
        mesh_points, frame_transform, boxes = placed_meshes
    mesh_masks0 = projected_mask(mesh_points) if mesh_points is not None else np.zeros((count, h0, w0), dtype=bool)

    radius = max(1, int(round(cli.mask_dilate * max(height, width))))
    radius0 = max(1, int(round(cli.mask_dilate * max(h0, w0))))

    def combine(use_sam: bool, use_cloud: bool, use_mesh: bool) -> tuple[np.ndarray, np.ndarray]:
        """The chosen sources as one mask per photo, at the training size and at DA3's size, both grown a little."""
        full, small = np.zeros((count, height, width), dtype=bool), np.zeros((count, h0, w0), dtype=bool)
        for index in range(count):
            geometric = (cloud_masks0[index] if use_cloud else False) | (mesh_masks0[index] if use_mesh else False) | np.zeros((h0, w0), dtype=bool)
            raw = np.asarray(Image.fromarray(geometric).resize((width, height), Image.Resampling.NEAREST)) | (sam_masks[index] if use_sam else False)
            full[index] = dilate(raw, radius) if raw.any() else raw
            raw0 = geometric | (np.asarray(Image.fromarray(sam_masks[index]).resize((w0, h0), Image.Resampling.NEAREST)) if use_sam else False)
            small[index] = dilate(raw0, radius0) if raw0.any() else raw0
        return full, small

    furniture_masks, _ = combine(True, True, True)                 # scoring: where furniture is, as well as we know
    use_cloud, use_mesh = not cli.no_geometric_masks, mesh_points is not None and not cli.no_mesh_masks
    if cli.keep_objects:
        object_masks, object_masks0 = np.zeros_like(furniture_masks), np.zeros((count, h0, w0), dtype=bool)
    else:
        object_masks, object_masks0 = combine(True, use_cloud, use_mesh)   # training: what is left out of the losses

    sources = "none (furniture kept)" if cli.keep_objects else f"{used_masks} SAM3 masks, cloud masks {'on' if use_cloud else 'off'}, mesh masks {'on' if use_mesh else 'off'}"
    print(f"[Splat] {cli.dataset}: {count} photos, DA3 grid {w0}x{h0}, training at {width}x{height}; {len(placed)} objects; "
          f"masked out of training: {sources} = {100.0 * object_masks.mean():.1f}% of the pixels (furniture for scoring: {100.0 * furniture_masks.mean():.1f}%)", flush=True)
    return {
        "dataset_dir": dataset_dir, "segments_dir": segments_dir, "names": names, "count": count,
        "h0": h0, "w0": w0, "height": height, "width": width,
        "depth0": depth, "depth_valid0": depth_valid0, "intrinsics0": intrinsics, "world_to_cam": world_to_cam,
        "train_k": train_k, "images": images, "object_masks": object_masks, "object_masks0": object_masks0,
        "furniture_masks": furniture_masks,
        "placed": placed, "mesh_points": mesh_points, "frame_transform": frame_transform, "boxes": boxes,
    }


def backproject(scene: dict[str, Any], views: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """DA3 depth pixels of the given photos as coloured world points, furniture and unreliable pixels left out."""
    from PIL import Image

    points, colors = [], []
    for index in views:
        valid = scene["depth_valid0"][index] & ~scene["object_masks0"][index]
        ys, xs = np.nonzero(valid)
        z = scene["depth0"][index][ys, xs].astype(np.float64)
        k = scene["intrinsics0"][index]
        cam = np.stack([(xs - k[0, 2]) * z / k[0, 0], (ys - k[1, 2]) * z / k[1, 1], z], axis=1)
        cam_to_world = np.linalg.inv(scene["world_to_cam"][index])
        points.append(cam @ cam_to_world[:3, :3].T + cam_to_world[:3, 3])
        small = np.asarray(Image.fromarray(scene["images"][index]).resize((scene["w0"], scene["h0"]), Image.Resampling.BILINEAR))
        colors.append(small[ys, xs])
    return np.concatenate(points).astype(np.float32), np.concatenate(colors).astype(np.uint8)


def voxel_thin(points: np.ndarray, colors: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Average points per voxel, growing the voxel until at most `target` remain."""
    voxel = 0.008
    while True:
        keys = np.floor(points / voxel).astype(np.int64)
        keys -= keys.min(axis=0)
        span = keys.max(axis=0) + 1
        flat = (keys[:, 0] * span[1] + keys[:, 1]) * span[2] + keys[:, 2]
        unique, inverse = np.unique(flat, return_inverse=True)
        if len(unique) <= target or voxel > 0.2:
            counts = np.bincount(inverse, minlength=len(unique)).astype(np.float64)
            mean_points = np.stack([np.bincount(inverse, weights=points[:, a], minlength=len(unique)) / counts for a in range(3)], axis=1)
            mean_colors = np.stack([np.bincount(inverse, weights=colors[:, a].astype(np.float64), minlength=len(unique)) / counts for a in range(3)], axis=1)
            return mean_points.astype(np.float32), mean_colors.astype(np.float32) / 255.0, voxel
        voxel *= 1.2


# ---------------------------------------------------------------------------------------------
# Rendering and losses
# ---------------------------------------------------------------------------------------------
SH_C0 = 0.28209479177387814
SH_DEGREE_NOW = 0            # spherical-harmonics degree in use (raised during training with --sh-degree)


def splat_colors(torch, params):
    """Colours for the rasteriser: plain RGB, or spherical-harmonics coefficients whose first term is that RGB."""
    base = torch.sigmoid(params["colors"])
    if "sh" not in params or SH_DEGREE_NOW == 0:
        return base, None
    return torch.cat([((base - 0.5) / SH_C0)[:, None, :], params["sh"]], dim=1), SH_DEGREE_NOW


RASTERIZE_MODE = "classic"   # "antialiased" with --antialiased
SURFELS = False              # True with --surfels
THIN = 1e-3                  # metres: a surfel's third axis, which the surfel rasteriser ignores and the editor draws


def render_splat(torch, params, viewmat, k, width: int, height: int, surface_terms: bool = False):
    point_colors, sh_degree = splat_colors(torch, params)
    if SURFELS:
        from gsplat import rasterization_2dgs

        colors, alphas, normals, surface_normals, distortion, _, info = rasterization_2dgs(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), point_colors if sh_degree else point_colors[None],
            viewmat[None], k[None], width, height, near_plane=0.05, far_plane=1000.0, render_mode="RGB+ED", packed=False, distloss=surface_terms, sh_degree=sh_degree,
        )
        if surface_terms:
            info["surface"] = (normals[0], surface_normals[0], distortion[0, ..., 0])
        return colors[0, ..., :3], colors[0, ..., 3], alphas[0, ..., 0], info
    from gsplat import rasterization

    colors, alphas, info = rasterization(
        params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]), point_colors,
        viewmat[None], k[None], width, height, near_plane=0.05, far_plane=1000.0, render_mode="RGB+ED", packed=False,
        rasterize_mode=RASTERIZE_MODE, sh_degree=sh_degree,
    )
    return colors[0, ..., :3], colors[0, ..., 3], alphas[0, ..., 0], info


PLANE_CELL = 0.1   # metres: grid on each plane that records where DA3 saw it


def detect_planes(torch, points, min_share: float, max_planes: int, clear: float, seed: int = 0) -> list[dict[str, Any]]:
    """The large flat surfaces in a point cloud, by repeated RANSAC: the plane with most points within 2 cm,
    refitted to the points within 3 cm, kept if it holds `min_share` of all points; its points (within
    `clear`) are then set aside and the search repeats. Each plane keeps a 10 cm grid of where its points are,
    so that it ends where the wall or floor ends."""
    generator = torch.Generator(device=points.device).manual_seed(seed)
    total = len(points)
    remaining = torch.ones(total, dtype=torch.bool, device=points.device)
    planes: list[dict[str, Any]] = []
    for _ in range(max_planes):
        candidates = points[remaining]
        if len(candidates) < max(3, int(min_share * total)):
            break
        sample = candidates[torch.randint(len(candidates), (min(40_000, len(candidates)),), generator=generator, device=points.device)]
        best_count, best = 0, None
        for _ in range(8):
            # Three points from one neighbourhood (0.2 to 1 m apart): three points anywhere in the room rarely share a surface.
            anchors = candidates[torch.randint(len(candidates), (512,), generator=generator, device=points.device)]
            pool = candidates[torch.randint(len(candidates), (4096,), generator=generator, device=points.device)]
            apart = torch.cdist(anchors, pool)
            weights = ((apart > 0.2) & (apart < 1.0)).float() + 1e-6
            others = pool[torch.multinomial(weights, 2, generator=generator)]
            picks = torch.cat([anchors[:, None], others], dim=1)
            normal = torch.linalg.cross(picks[:, 1] - picks[:, 0], picks[:, 2] - picks[:, 0])
            length = normal.norm(dim=-1)
            normal = normal[length > 1e-8] / length[length > 1e-8, None]
            offset = -(normal * picks[length > 1e-8, 0]).sum(dim=-1)
            counts = ((sample @ normal.T + offset).abs() < 0.02).sum(dim=0)
            top = int(counts.argmax())
            if int(counts[top]) > best_count:
                best_count, best = int(counts[top]), (normal[top], offset[top])
        if best is None:
            break
        normal, offset = best
        for _ in range(4):
            inliers = candidates[(candidates @ normal + offset).abs() < 0.03]
            if len(inliers) < 100:
                break
            centre = inliers.mean(dim=0)
            thinned = inliers[:: max(1, len(inliers) // 60_000)] - centre
            fitted = torch.linalg.eigh(thinned.T @ thinned).eigenvectors[:, 0]
            normal = fitted * torch.sign((fitted * normal).sum()).clamp(min=-1.0, max=1.0)
            offset = -(normal * centre).sum()
        distance = (points @ normal + offset).abs()
        inlier_mask = remaining & (distance < 0.03)
        if int(inlier_mask.sum()) < min_share * total:
            break
        inliers = points[inlier_mask]
        centre = inliers.mean(dim=0)
        helper = torch.tensor([1.0, 0.0, 0.0], device=points.device) if abs(float(normal[0])) < 0.8 else torch.tensor([0.0, 1.0, 0.0], device=points.device)
        u = torch.nn.functional.normalize(torch.linalg.cross(normal, helper), dim=0)
        v = torch.linalg.cross(normal, u)
        coords = torch.stack([(inliers - centre) @ u, (inliers - centre) @ v], dim=1)
        low = coords.min(dim=0).values - 2 * PLANE_CELL
        size = ((coords.max(dim=0).values + 2 * PLANE_CELL - low) / PLANE_CELL).ceil().long() + 1
        cells = ((coords - low) / PLANE_CELL).floor().long()
        filled = torch.zeros(int(size[0]) * int(size[1]), device=points.device)
        filled.scatter_add_(0, cells[:, 0] * int(size[1]) + cells[:, 1], torch.ones(len(cells), device=points.device))
        grid = (filled.view(int(size[0]), int(size[1])) >= 3).float()
        grid = torch.nn.functional.max_pool2d(grid[None, None], 3, stride=1, padding=1)[0, 0] > 0   # one cell of margin
        planes.append({"normal": normal, "offset": offset, "centre": centre, "u": u, "v": v, "low": low, "grid": grid,
                       "points": int(inlier_mask.sum()), "area_m2": float(grid.sum()) * PLANE_CELL ** 2})
        remaining &= ~(distance < clear)
    return planes


def bind_to_planes(torch, planes: list[dict[str, Any]], means, band: float):
    """For every point: the plane it belongs to (-1 for none) and its signed distance to that plane."""
    which = torch.full((len(means),), -1, dtype=torch.long, device=means.device)
    signed = torch.zeros(len(means), device=means.device)
    nearest = torch.full((len(means),), float("inf"), device=means.device)
    for number, plane in enumerate(planes):
        distance = means @ plane["normal"] + plane["offset"]
        index = torch.nonzero(distance.abs() < band)[:, 0]
        if len(index) == 0:
            continue
        relative = means[index] - plane["centre"]
        cu = ((relative @ plane["u"] - plane["low"][0]) / PLANE_CELL).floor().long()
        cv = ((relative @ plane["v"] - plane["low"][1]) / PLANE_CELL).floor().long()
        rows, columns = plane["grid"].shape
        on_plane = (cu >= 0) & (cu < rows) & (cv >= 0) & (cv < columns)
        on_plane &= plane["grid"][cu.clamp(0, rows - 1), cv.clamp(0, columns - 1)]
        index = index[on_plane & (distance[index].abs() < nearest[index])]
        which[index], signed[index], nearest[index] = number, distance[index], distance[index].abs()
    return which, signed


FILL_CELL = 0.025   # metres: one filled-in Gaussian per cell of this size


def fill_hidden_surface(torch, planes, params, band: float, reach_m: float, views, room_masks, centers, width: int, height: int):
    """Flat Gaussians for the parts of each plane that are missing and that no photo could have seen.

    On each plane the trained Gaussians are drawn into a 2.5 cm grid. A gap in that grid is a candidate when
    it lies inside the plane's outline (gaps up to about 2 x reach_m across). A candidate is dropped if any
    training photo looks at it on a room pixel with nothing nearer in the way: training has then already put
    there whatever is there, a surface or an opening. The rest is hidden behind furniture (or outside the
    picture) in every photo; it gets the colour of its surroundings (Telea inpainting).
    `views` is a list of (world-to-camera, intrinsics, room mask, rendered depth with inf where empty)."""
    import cv2

    which, _ = bind_to_planes(torch, planes, params["means"], band)
    opacity, colour = torch.sigmoid(params["opacities"]), torch.sigmoid(params["colors"])
    device = params["means"].device
    added = {"means": [], "colors": [], "normals": []}
    report = []
    for number, plane in enumerate(planes):
        mine = which == number
        if int(mine.sum()) < 500:
            continue
        relative = params["means"][mine] - plane["centre"]
        coords = torch.stack([relative @ plane["u"], relative @ plane["v"]], dim=1)
        margin = int(round(reach_m / FILL_CELL)) + 2
        low = coords.min(dim=0).values - margin * FILL_CELL
        size = ((coords.max(dim=0).values - low) / FILL_CELL).ceil().long() + margin
        cells = ((coords - low) / FILL_CELL).floor().long()
        flat = cells[:, 0] * int(size[1]) + cells[:, 1]
        weight = torch.zeros(int(size[0]) * int(size[1]), device=device).scatter_add_(0, flat, opacity[mine])
        summed = torch.zeros(int(size[0]) * int(size[1]), 3, device=device).index_add_(0, flat, colour[mine] * opacity[mine, None])
        covered = (weight > 0.3).view(int(size[0]), int(size[1])).cpu().numpy().astype(np.uint8)
        covered = cv2.morphologyEx(covered, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))      # pinholes between neighbours are not gaps
        radius = int(round(reach_m / FILL_CELL))
        outline = cv2.morphologyEx(covered, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
        gaps = (outline > 0) & (covered == 0)
        if not gaps.any():
            continue
        gu, gv = [torch.from_numpy(a).to(device) for a in np.nonzero(gaps)]
        centres = plane["centre"] + ((gu + 0.5) * FILL_CELL + low[0])[:, None] * plane["u"] + ((gv + 0.5) * FILL_CELL + low[1])[:, None] * plane["v"]
        observed = torch.zeros(len(centres), dtype=torch.bool, device=device)
        for viewmat, k, room, depth in views:
            cam = centres @ viewmat[:3, :3].T + viewmat[:3, 3]
            z = cam[:, 2]
            u = (cam[:, 0] / z.clamp(min=1e-6) * k[0, 0] + k[0, 2]).floor().long()
            v = (cam[:, 1] / z.clamp(min=1e-6) * k[1, 1] + k[1, 2]).floor().long()
            inside = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            uu, vv = u.clamp(0, width - 1), v.clamp(0, height - 1)
            # Looking along the plane says little about one cell of it: only photos that face it count.
            ray = torch.nn.functional.normalize(centres - torch.linalg.inv(viewmat)[:3, 3], dim=-1)
            facing = (ray @ plane["normal"]).abs() > 0.1
            # The photo observed this spot if it looks at it on a room pixel and nothing nearer is in the way:
            # then training already put there whatever is there (a surface, or nothing: an opening).
            observed |= inside & facing & room[vv, uu] & (depth[vv, uu] > z - 0.05 - 0.03 * z)
        seen_through = observed
        keep = ~observed
        if not bool(keep.any()):
            continue
        image = (summed / weight.clamp(min=1e-6)[:, None]).view(int(size[0]), int(size[1]), 3).cpu().numpy()
        painted = cv2.inpaint((np.clip(image, 0, 1) * 255).astype(np.uint8), (covered == 0).astype(np.uint8), 4, cv2.INPAINT_TELEA)
        painted = cv2.GaussianBlur(painted, (0, 0), 1.0)
        colours = torch.from_numpy(painted).to(device).float()[gu[keep], gv[keep]] / 255.0
        towards_cameras = (centers.mean(dim=0) - plane["centre"]) @ plane["normal"]
        added["means"].append(centres[keep])
        added["colors"].append(colours)
        added["normals"].append((plane["normal"] * (1.0 if float(towards_cameras) >= 0 else -1.0)).expand(int(keep.sum()), 3))
        report.append({"plane": number, "filled_m2": round(float(keep.sum()) * FILL_CELL ** 2, 2), "left_open_m2": round(float(seen_through.sum()) * FILL_CELL ** 2, 2)})
    if not added["means"]:
        return None, report
    means, colours, normals = torch.cat(added["means"]), torch.cat(added["colors"]).clamp(0.02, 0.98), torch.cat(added["normals"])
    count = len(means)
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(count, 1)
    new = {
        "means": means, "quats": turn_towards(torch, identity, normals, 1.0),
        "scales": torch.log(torch.tensor([0.6 * FILL_CELL, 0.6 * FILL_CELL, THIN], device=device)).repeat(count, 1),
        "opacities": torch.full((count,), math.log(0.9 / 0.1), device=device), "colors": torch.log(colours / (1.0 - colours)),
    }
    return (new, normals), report


def quaternion_multiply(torch, a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


def third_axis(torch, quats):
    """The disk normal of a flat Gaussian: the third column of its rotation."""
    w, x, y, z = torch.nn.functional.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)


def turn_towards(torch, quats, targets, share: float):
    """Rotate each Gaussian so that its third axis comes `share` of the way to +-target (whichever is nearer)."""
    quats = torch.nn.functional.normalize(quats, dim=-1)
    normal = third_axis(torch, quats)
    targets = targets * torch.where((normal * targets).sum(dim=-1, keepdim=True) < 0, -1.0, 1.0)
    axis = torch.linalg.cross(normal, targets)
    sine = axis.norm(dim=-1).clamp(min=1e-9)
    half = 0.5 * share * torch.atan2(sine, (normal * targets).sum(dim=-1))
    turn = torch.cat([torch.cos(half)[:, None], torch.sin(half)[:, None] * axis / sine[:, None]], dim=-1)
    return torch.nn.functional.normalize(quaternion_multiply(torch, turn, quats), dim=-1)


def camera_correction(torch, delta):
    """4x4 rigid transform from six numbers (rotation vector, translation), applied in the camera's own frame."""
    zero = torch.zeros((), device=delta.device, dtype=delta.dtype)
    skew = torch.stack([
        torch.stack([zero, -delta[2], delta[1]]),
        torch.stack([delta[2], zero, -delta[0]]),
        torch.stack([-delta[1], delta[0], zero]),
    ])
    top = torch.cat([torch.linalg.matrix_exp(skew), delta[3:, None]], dim=1)
    bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=delta.device, dtype=delta.dtype)
    return torch.cat([top, bottom], dim=0)


def ssim_map(torch, a, b):
    """Per-pixel SSIM of two HxWx3 images in [0, 1] (11x11 Gaussian window)."""
    import torch.nn.functional as F

    coords = torch.arange(11, dtype=torch.float32, device=a.device) - 5
    g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())[:, None] * (g / g.sum())[None, :]
    window = g.expand(3, 1, 11, 11).contiguous()
    x, y = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    mu_x, mu_y = F.conv2d(x, window, padding=5, groups=3), F.conv2d(y, window, padding=5, groups=3)
    sxx = F.conv2d(x * x, window, padding=5, groups=3) - mu_x ** 2
    syy = F.conv2d(y * y, window, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, window, padding=5, groups=3) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    value = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return value[0].mean(dim=0)


def render_points(torch, points, colors, viewmat, k, width: int, height: int, size_m: float, min_px: float, max_px: float, background):
    """The editor's point cloud as it draws it: z-buffered squares of a fixed world size, clamped on screen."""
    cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    keep = z > 0.05
    cam, z, rgb = cam[keep], z[keep], colors[keep]
    u = cam[:, 0] / z * k[0, 0] + k[0, 2]
    v = cam[:, 1] / z * k[1, 1] + k[1, 2]
    half = torch.clamp(size_m * k[1, 1] / z, min_px, max_px) / 2.0
    zbuf = torch.full((height * width,), float("inf"), device=points.device)
    reach = int(math.ceil(max_px / 2.0))
    fragments = []
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            px, py = torch.floor(u).long() + dx, torch.floor(v).long() + dy
            hit = (torch.abs(px.float() + 0.5 - u) <= half) & (torch.abs(py.float() + 0.5 - v) <= half) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
            if not bool(hit.any()):
                continue
            index = (py[hit] * width + px[hit])
            zbuf.scatter_reduce_(0, index, z[hit], reduce="amin")
            fragments.append((index, z[hit], rgb[hit]))
    image = background.expand(height * width, 3).clone()
    for index, depth, rgb_hit in fragments:
        winner = depth <= zbuf[index] + 1e-6
        image[index[winner]] = rgb_hit[winner]
    covered = torch.isfinite(zbuf)
    return image.view(height, width, 3), covered.view(height, width)


def masked_scores(torch, image, photo, mask) -> dict[str, float]:
    total = mask.sum().clamp(min=1.0)
    mse = (((image - photo) ** 2).mean(dim=-1) * mask).sum() / total
    ssim = (ssim_map(torch, image * mask[..., None], photo * mask[..., None]) * mask).sum() / total
    return {"psnr": float(-10.0 * torch.log10(mse.clamp(min=1e-10))), "ssim": float(ssim)}


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main() -> None:
    global RASTERIZE_MODE, SURFELS, SH_DEGREE_NOW
    cli = parse_args()
    import torch

    started = time.monotonic()
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)
    device = torch.device(cli.device)
    scene = load_scene(cli)
    count, height, width = scene["count"], scene["height"], scene["width"]

    holdout: list[int] = []
    if cli.holdout_views:
        holdout = sorted({int(v) for v in cli.holdout_views.split(",") if v.strip()})
    elif cli.holdout_every > 1:
        holdout = [i for i in range(count) if i % cli.holdout_every == cli.holdout_every // 2]
    excluded = {int(v) for v in cli.exclude_views.split(",") if v.strip()} if cli.exclude_views else set()
    train_views = [i for i in range(count) if i not in holdout and i not in excluded]
    folder = cli.output_name
    if holdout:
        folder += "/holdout_" + (cli.holdout_views.replace(",", "-") if cli.holdout_views else f"every{cli.holdout_every}")
    if cli.tag:
        folder += ("_" if holdout else "/") + cli.tag
    output = scene["segments_dir"] / folder
    (output / "renders").mkdir(parents=True, exist_ok=True)

    # Starting Gaussians: the DA3 points of the training photos, furniture left out.
    raw_points, raw_colors = backproject(scene, train_views)
    init_points, init_colors, voxel = voxel_thin(raw_points, raw_colors, cli.init_points)
    from scipy.spatial import cKDTree

    planes = detect_planes(torch, torch.from_numpy(init_points).to(device), cli.plane_min_share, cli.max_planes, max(1.2 * cli.plane_band, 0.05), cli.seed)
    print(f"[Splat] flat surfaces in DA3's points: {len(planes)}, " + ", ".join(f"{plane['area_m2']:.1f} m2" for plane in planes), flush=True)
    if cli.planes and planes:
        start = torch.from_numpy(init_points).to(device)
        which, signed = bind_to_planes(torch, planes, start, cli.plane_band)
        bound = which >= 0
        start[bound] -= signed[bound, None] * torch.stack([plane["normal"] for plane in planes])[which[bound]]
        before = len(init_points)
        # Layers that DA3 put a few centimetres apart are now one sheet: thin again so the sheet is not doubled up.
        init_points, init_colors, voxel = voxel_thin(start.cpu().numpy(), init_colors * 255.0, cli.init_points)
        print(f"[Splat] planes: {int(bound.sum()):,} of {before:,} starting points put on a plane -> {len(init_points):,} after thinning", flush=True)
    surface_tree = cKDTree(init_points)
    distances, _ = surface_tree.query(init_points, k=4, workers=-1)
    spacing = np.clip(distances[:, 1:].mean(axis=1), 0.3 * voxel, 4.0 * voxel)
    centers = np.linalg.inv(scene["world_to_cam"])[:, :3, 3]
    scene_scale = float(np.linalg.norm(centers[train_views] - centers[train_views].mean(axis=0), axis=1).max() * 1.1) or 1.0
    print(f"[Splat] start: {len(raw_points):,} DA3 points from {len(train_views)} photos -> {len(init_points):,} Gaussians (voxel {voxel * 100:.1f} cm); "
          f"camera extent {scene_scale:.2f} m" + (f"; held out: {holdout}" if holdout else ""), flush=True)

    def logit(x: np.ndarray) -> np.ndarray:
        return np.log(x / (1.0 - x))

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(init_points)),
        "scales": torch.nn.Parameter(torch.from_numpy(np.log(spacing)[:, None].repeat(3, axis=1).astype(np.float32))),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(len(init_points), 1)),
        "opacities": torch.nn.Parameter(torch.full((len(init_points),), float(logit(np.array(0.5))))),
        "colors": torch.nn.Parameter(torch.from_numpy(logit(np.clip(init_colors, 0.02, 0.98)).astype(np.float32))),
    }).to(device)
    learning_rates = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 5e-3}
    if cli.sh_degree > 0:
        params["sh"] = torch.nn.Parameter(torch.zeros(len(init_points), (cli.sh_degree + 1) ** 2 - 1, 3, device=device))
        learning_rates["sh"] = 5e-3 / 20
    plane_normals = torch.stack([plane["normal"] for plane in planes]) if planes else None

    def hold_on_planes(share: float) -> int:
        """Move the Gaussians near a plane `share` of the way onto it, and turn flat ones to lie in it."""
        which, signed = bind_to_planes(torch, planes, params["means"], cli.plane_band)
        bound = which >= 0
        normal = plane_normals[which[bound]]
        excess = torch.sign(signed[bound]) * (signed[bound].abs() - cli.plane_slab).clamp(min=0.0)   # what sticks out of the sheet
        params["means"][bound] -= share * excess[:, None] * normal
        if SURFELS:
            params["quats"][bound] = turn_towards(torch, params["quats"][bound], normal, share)
        return int(bound.sum())

    optimizers = {name: torch.optim.Adam([{"params": params[name], "lr": rate, "name": name}], eps=1e-15) for name, rate in learning_rates.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / max(cli.steps, 1)))

    if cli.external_splat:
        # Someone else's Gaussians, moved into this scene's frame: positions, sizes, orientations, and the
        # direction-dependent colour (its coefficients are turned with a matrix fitted on sample directions).
        from gsplat import spherical_harmonics
        from scipy.spatial.transform import Rotation

        external = np.load(cli.external_splat)
        to_scale, to_rotation, to_translation = float(external["to_scene_scale"]), external["to_scene_rotation"].astype(np.float64), external["to_scene_translation"].astype(np.float64)
        x, y, z, w = Rotation.from_matrix(to_rotation).as_quat()
        turn = torch.tensor([w, x, y, z], dtype=torch.float32, device=device)
        harmonics = torch.from_numpy(external["harmonics"]).float().to(device)             # (G, K, 3)
        terms = harmonics.shape[1]
        degree = int(round(math.sqrt(terms))) - 1
        directions = torch.nn.functional.normalize(torch.randn(4096, 3, device=device, generator=torch.Generator(device=device).manual_seed(0)), dim=-1)

        def basis(dirs):
            return torch.stack([spherical_harmonics(degree, dirs, torch.nn.functional.one_hot(torch.full((len(dirs),), j, device=device), terms).float()[:, :, None].expand(-1, -1, 3))[:, 0] for j in range(terms)], dim=1)

        mixing = torch.linalg.pinv(basis(directions)) @ basis(directions @ torch.from_numpy(to_rotation).float().to(device))
        harmonics = torch.einsum("jk,gkc->gjc", mixing, harmonics)
        base = (0.5 + SH_C0 * harmonics[:, 0]).clamp(1e-4, 1 - 1e-4)
        opacity = torch.from_numpy(external["opacities"]).float().to(device).clamp(1e-6, 1 - 1e-6)
        turned_means = torch.from_numpy(external["means"].astype(np.float64) @ to_rotation.T).float().to(device)
        raw_scales = torch.from_numpy(external["scales"]).float().to(device)
        shift = torch.from_numpy(to_translation).float().to(device)

        def external_params(scale: float):
            made = {
                "means": scale * turned_means + shift, "scales": torch.log((scale * raw_scales).clamp(min=1e-6)),
                "quats": quaternion_multiply(torch, turn[None], torch.nn.functional.normalize(torch.from_numpy(external["quats"]).float().to(device), dim=-1)),
                "opacities": torch.log(opacity / (1 - opacity)), "colors": torch.log(base / (1 - base)),
            }
            if terms > 1:
                made["sh"] = harmonics[:, 1:].contiguous()
            return made

        # If the size of the Gaussians' frame against the scene's is not known exactly, take the size at which
        # they best reproduce the photos they were made from (every 12th of them, whole image).
        SH_DEGREE_NOW = degree
        # Its photos, and the held-out ones, are drawn from the cameras that run itself predicted for them.
        for position, index in enumerate(external["forwarded_views"]):
            scene["world_to_cam"][int(index)] = external["own_world_to_cam"][position]
            own_k = external["own_intrinsics"][position].astype(np.float64)
            sx, sy = width / float(external["grid"][1]), height / float(external["grid"][0])
            scene["train_k"][int(index)] = np.array([[own_k[0, 0] * sx, 0.0, (own_k[0, 2] + 0.5) * sx], [0.0, own_k[1, 1] * sy, (own_k[1, 2] + 0.5) * sy], [0.0, 0.0, 1.0]])
        shown = [int(v) for v in external["views"]][::12]
        tried = {}
        with torch.no_grad():
            for factor in ([1.0] if "scale_exact" in external.files and bool(external["scale_exact"]) else np.linspace(0.90, 1.10, 21)):
                candidate = external_params(to_scale * float(factor))
                errors = []
                for index in shown:
                    rgb, _, alpha, _ = render_splat(torch, candidate, torch.from_numpy(scene["world_to_cam"][index]).float().to(device), torch.from_numpy(scene["train_k"][index]).float().to(device), width, height)
                    photo = torch.from_numpy(scene["images"][index]).to(device).float() / 255.0
                    errors.append(float(((rgb.clamp(0, 1) - photo) ** 2).mean()))
                tried[round(float(factor), 3)] = round(-10.0 * math.log10(float(np.mean(errors))), 2)
        best_factor = max(tried, key=tried.get)
        print(f"[Splat] external Gaussians, PSNR on their own photos by size factor: {tried} -> {best_factor}", flush=True)
        to_scale *= best_factor
        params = torch.nn.ParameterDict({name: torch.nn.Parameter(value) for name, value in external_params(to_scale).items()})
        cli.sh_degree, cli.init_only = degree, True
        print(f"[Splat] external Gaussians from {cli.external_splat}: {len(params['means']):,}, colour of degree {degree}; scored as they are", flush=True)

    images = torch.from_numpy(scene["images"]).to(device)                       # uint8, converted per step
    room_masks = torch.from_numpy(~scene["object_masks"]).to(device)             # training: True where the losses apply
    furniture_masks = torch.from_numpy(scene["furniture_masks"]).to(device)      # scoring: True where furniture is in the photo
    viewmats = torch.from_numpy(scene["world_to_cam"]).float().to(device)
    ks = torch.from_numpy(scene["train_k"]).float().to(device)
    depth0 = torch.from_numpy(scene["depth0"]).to(device)
    depth_ok0 = torch.from_numpy(scene["depth_valid0"]).to(device)
    upsample = lambda t, mode: torch.nn.functional.interpolate(t[None, None].float(), size=(height, width), mode=mode, **({"align_corners": False} if mode == "bilinear" else {}))[0, 0]  # noqa: E731

    def targets(index: int):
        photo = images[index].float() / 255.0
        room = room_masks[index].float()
        depth = upsample(depth0[index], "bilinear")
        depth_ok = (upsample(depth_ok0[index], "nearest") > 0.5) & room_masks[index]
        return photo, room, depth, depth_ok

    RASTERIZE_MODE = "antialiased" if cli.antialiased else "classic"
    SURFELS = bool(cli.surfels)
    if SURFELS:
        with torch.no_grad():
            params["scales"][:, 2] = math.log(THIN)
    if cli.planes and planes:
        with torch.no_grad():
            hold_on_planes(1.0)
    pose_delta = torch.nn.Parameter(torch.zeros(count, 6, device=device))     # per photo: rotation vector, translation
    exposure = torch.nn.Parameter(torch.zeros(count, 6, device=device))       # per photo: log gain per channel, offset per channel
    extra_optimizers, extra_schedulers = [], []
    for wanted, parameter, rate in ((cli.pose_opt, pose_delta, cli.pose_lr), (cli.exposure_opt, exposure, 2e-3)):
        if wanted and not cli.init_only and cli.steps > 0:
            extra_optimizers.append(torch.optim.Adam([parameter], lr=rate))
            extra_schedulers.append(torch.optim.lr_scheduler.ExponentialLR(extra_optimizers[-1], gamma=0.01 ** (1.0 / max(cli.steps, 1))))

    if cli.cameras:
        earlier = np.load(cli.cameras, allow_pickle=True)
        if [str(n) for n in earlier["names"]] != scene["names"]:
            raise SystemExit(f"{cli.cameras} is for other photos")
        viewmats = torch.from_numpy(earlier["world_to_cam"]).float().to(device)
        with torch.no_grad():
            exposure.copy_(torch.from_numpy(earlier["exposure"]).float().to(device))
        centers = np.linalg.inv(earlier["world_to_cam"].astype(np.float64))[:, :3, 3]
        print(f"[Splat] cameras and colour gains from {cli.cameras}", flush=True)

    def view_matrix(index: int):
        return camera_correction(torch, pose_delta[index]) @ viewmats[index] if cli.pose_opt else viewmats[index]

    def exposed(image, index: int):
        return image * torch.exp(exposure[index, :3]) + exposure[index, 3:] if cli.exposure_opt or cli.cameras else image

    train_index = torch.tensor(train_views, device=device, dtype=torch.long)
    train_seconds = 0.0
    if not cli.init_only and cli.steps > 0:
        from gsplat.strategy import DefaultStrategy

        strategy = DefaultStrategy(
            prune_opa=0.005, grow_grad2d=cli.grow_grad2d, grow_scale3d=0.01, prune_scale3d=0.1,
            refine_start_iter=cli.refine_start, refine_stop_iter=int(cli.steps * cli.refine_stop_fraction),
            reset_every=cli.opacity_reset or 10 ** 9,  # by default no opacity reset: with few photos it throws away geometry DA3 already gave us
            refine_every=100, verbose=False, key_for_gradient="gradient_2dgs" if SURFELS else "means2d",
        )
        if cli.no_densify:
            strategy.refine_start_iter = strategy.refine_stop_iter = 10 ** 9
        strategy.check_sanity(params, optimizers)
        state = strategy.initialize_state(scene_scale=scene_scale)
        train_start = time.monotonic()
        order = np.random.permutation(train_views)
        running = None
        for step in range(cli.steps):
            SH_DEGREE_NOW = min(cli.sh_degree, step // 1000)
            if step % len(order) == 0:
                order = np.random.permutation(train_views)
            index = int(order[step % len(order)])
            photo, room, depth, depth_ok = targets(index)
            surface_terms = SURFELS and step >= cli.surface_losses_start
            rgb, rendered_depth, alpha, info = render_splat(torch, params, view_matrix(index), ks[index], width, height, surface_terms)
            background = torch.rand(3, device=device)
            composite = exposed(rgb, index) + (1.0 - alpha)[..., None] * background
            room_total = room.sum().clamp(min=1.0)
            l1 = ((composite - photo).abs().mean(dim=-1) * room).sum() / room_total
            ssim = (ssim_map(torch, composite * room[..., None], photo * room[..., None]) * room).sum() / room_total
            loss = (1.0 - cli.ssim_weight) * l1 + cli.ssim_weight * (1.0 - ssim)
            depth_weight = cli.depth_weight if cli.depth_weight_end is None else cli.depth_weight + (cli.depth_weight_end - cli.depth_weight) * step / max(cli.steps - 1, 1)
            if depth_weight > 0:
                where = depth_ok & (alpha.detach() > 0.5)
                if bool(where.any()):
                    loss = loss + depth_weight * ((rendered_depth - depth).abs() / depth.clamp(min=0.1))[where].mean()
            if cli.alpha_weight > 0:
                loss = loss + cli.alpha_weight * ((1.0 - alpha) * room).sum() / room_total
            if surface_terms:
                disk_normals, depth_normals, distortion = info["surface"]
                facing_error = (1.0 - (disk_normals * depth_normals * alpha.detach()[..., None]).sum(dim=-1)) * room
                loss = loss + cli.normal_weight * facing_error.sum() / room_total + cli.distortion_weight * (distortion * room).sum() / room_total
            if cli.flat_weight > 0:
                loss = loss + cli.flat_weight * torch.relu(torch.exp(params["scales"]).min(dim=-1).values - 0.002).mean() / max(voxel, 1e-3)
            strategy.step_pre_backward(params, optimizers, state, step, info)
            loss.backward()
            if len(params["means"]) > cli.max_gaussians:
                strategy.refine_stop_iter = 0
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
            for optimizer in optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            for optimizer, extra_scheduler in zip(extra_optimizers, extra_schedulers):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                extra_scheduler.step()
            if cli.exposure_opt:
                # Only differences between photos mean anything: keep the average photo at gain 1, offset 0.
                with torch.no_grad():
                    exposure -= exposure[train_index].mean(dim=0, keepdim=True)
            if cli.surface_distance > 0 and step >= cli.refine_start and (step + 1) % 500 == 0 and step + 1 < cli.steps:
                # No floaters: every surface a photo can supervise has DA3 points on it, so a Gaussian far from all of them is on no surface.
                from gsplat.strategy.ops import remove

                nearest, _ = surface_tree.query(params["means"].detach().cpu().numpy(), k=1, distance_upper_bound=cli.surface_distance, workers=-1)
                floating = torch.from_numpy(~np.isfinite(nearest)).to(device)
                if bool(floating.any()):
                    remove(params=params, optimizers=optimizers, state=state, mask=floating)
            if cli.max_axis_ratio > 0:
                # No needles: the longest axis is held to a multiple of the middle one, and to an absolute length.
                with torch.no_grad():
                    log_scales = params["scales"]
                    middle = log_scales.sort(dim=-1).values[:, 1:2]
                    limit = torch.clamp(middle + math.log(cli.max_axis_ratio), max=math.log(cli.max_axis))
                    log_scales.copy_(torch.minimum(log_scales, limit).clamp(min=math.log(5e-4)))
            if SURFELS:
                with torch.no_grad():
                    params["scales"][:, 2] = math.log(THIN)
            if cli.planes and planes:
                with torch.no_grad():
                    hold_on_planes(cli.plane_pull)
            running = float(l1) if running is None else 0.98 * running + 0.02 * float(l1)
            if (step + 1) % 500 == 0 or step + 1 == cli.steps:
                print(f"[Splat] step {step + 1}/{cli.steps}  L1 {running:.4f}  Gaussians {len(params['means']):,}  ({time.monotonic() - train_start:.0f} s)", flush=True)
        train_seconds = time.monotonic() - train_start
    SH_DEGREE_NOW = cli.sh_degree

    # Clean-up. A Gaussian is kept only if at least one training photo actually saw it on a room pixel:
    # anything that only ever sat behind a furniture mask was never supervised.
    with torch.no_grad():
        if cli.pose_opt:
            # From here on the corrected cameras are the cameras.
            original = viewmats.clone()
            viewmats = torch.stack([view_matrix(index) for index in range(count)])
            old_c, new_c = torch.linalg.inv(original)[train_index, :3, 3], torch.linalg.inv(viewmats)[train_index, :3, 3]
            moved = (new_c - old_c).norm(dim=-1)
            turned = torch.rad2deg(pose_delta[train_index, :3].norm(dim=-1))
            common = (new_c - old_c).mean(dim=0).norm()
            camera_shift = {"centre_shift_m_mean": float(moved.mean()), "centre_shift_m_max": float(moved.max()), "turn_deg_mean": float(turned.mean()), "turn_deg_max": float(turned.max()), "common_shift_m": float(common)}
            print(f"[Splat] cameras corrected: {camera_shift}", flush=True)
            centers = torch.linalg.inv(viewmats)[:, :3, 3].cpu().numpy().astype(np.float64)
        else:
            camera_shift = None
        means = params["means"]
        seen = torch.zeros(len(means), dtype=torch.int32, device=device)
        toward = torch.zeros_like(means)
        centers_t = torch.from_numpy(centers).float().to(device)
        for index in train_views:
            _, rendered_depth, alpha, _ = render_splat(torch, params, viewmats[index], ks[index], width, height)
            cam = means @ viewmats[index][:3, :3].T + viewmats[index][:3, 3]
            z = cam[:, 2]
            u = (cam[:, 0] / z.clamp(min=1e-6) * ks[index][0, 0] + ks[index][0, 2]).floor().long()
            v = (cam[:, 1] / z.clamp(min=1e-6) * ks[index][1, 1] + ks[index][1, 2]).floor().long()
            inside = (z > 0.05) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            uu, vv = u.clamp(0, width - 1), v.clamp(0, height - 1)
            visible = inside & room_masks[index][vv, uu] & (z <= rendered_depth[vv, uu] + 0.05 + 0.03 * z)
            seen += visible.int()
            direction = torch.nn.functional.normalize(centers_t[index][None] - means, dim=-1)
            toward += direction * visible[:, None].float()
        scales = torch.exp(params["scales"])
        opacity = torch.sigmoid(params["opacities"])
        keep = (seen > 0) & (opacity >= cli.min_opacity) & (scales.max(dim=-1).values <= cli.max_scale)
        floating_count = 0
        if cli.surface_distance > 0:
            nearest, _ = surface_tree.query(means.cpu().numpy(), k=1, distance_upper_bound=cli.surface_distance, workers=-1)
            floating = torch.from_numpy(~np.isfinite(nearest)).to(device)
            floating_count = int(floating.sum())
            keep &= ~floating
        # Splat left where furniture stands: Gaussians inside a placed mesh's box (2 cm in from its sides) and
        # more than 5 cm off the floor. The floor under a table or chair is kept.
        inside_furniture = None
        log_sorted = params["scales"].sort(dim=-1).values
        needle_share = float(((log_sorted[:, 2] - log_sorted[:, 1]) > math.log(10.0)).float().mean())
        if scene["boxes"]:
            frame = torch.from_numpy(scene["frame_transform"]).float().to(device)
            leveled = means @ frame[:3, :3].T + frame[:3, 3]
            inside = torch.zeros(len(means), dtype=torch.bool, device=device)
            for yaw, low, high in scene["boxes"]:
                c, sn = math.cos(-yaw), math.sin(-yaw)
                x = c * leveled[:, 0] + sn * leveled[:, 2]
                zz = -sn * leveled[:, 0] + c * leveled[:, 2]
                inside |= (x > low[0] + 0.02) & (x < high[0] - 0.02) & (zz > low[2] + 0.02) & (zz < high[2] - 0.02) & (leveled[:, 1] > max(0.05, low[1])) & (leveled[:, 1] < high[1])
            inside_furniture = int((inside & (opacity >= cli.min_opacity) & (seen > 0)).sum())
            if not cli.keep_inside_furniture:
                keep &= ~inside
        if cli.external_splat:
            keep = torch.ones_like(keep)
        dropped = {"inside_furniture": inside_furniture, "inside_furniture_removed": bool(scene["boxes"]) and not cli.keep_inside_furniture, "needle_share_before_cleanup": round(needle_share, 4), "far_from_every_da3_point": floating_count, "never_seen_on_room_pixels": int((seen == 0).sum()), "faint": int((opacity < cli.min_opacity).sum()), "oversized": int((scales.max(dim=-1).values > cli.max_scale).sum())}
        before = len(means)
        for name in list(params.keys()):
            params[name] = torch.nn.Parameter(params[name][keep])
        toward, seen = toward[keep], seen[keep]
        print(f"[Splat] clean-up: {before:,} -> {int(keep.sum()):,} Gaussians  {dropped}", flush=True)

        filled = torch.zeros(len(params["means"]), dtype=torch.bool, device=device)
        fill_report = None
        if cli.fill_hidden and planes:
            photo_views = []
            for index in train_views:
                _, rendered_depth, alpha, _ = render_splat(torch, params, viewmats[index], ks[index], width, height)
                photo_views.append((viewmats[index], ks[index], room_masks[index], torch.where(alpha > 0.5, rendered_depth, torch.full_like(rendered_depth, float("inf")))))
            fill, fill_report = fill_hidden_surface(torch, planes, params, cli.plane_band, cli.fill_reach, photo_views, room_masks, centers_t[train_index], width, height)
            del photo_views
            if fill is not None:
                new, new_normals = fill
                for name in list(params.keys()):
                    extra = new[name] if name in new else torch.zeros((len(new_normals),) + tuple(params[name].shape[1:]), device=device)
                    params[name] = torch.nn.Parameter(torch.cat([params[name].detach(), extra]))
                toward = torch.cat([toward, new_normals])
                seen = torch.cat([seen, torch.zeros(len(new_normals), dtype=seen.dtype, device=device)])
                filled = torch.cat([filled, torch.ones(len(new_normals), dtype=torch.bool, device=device)])
            print(f"[Splat] filled where no photo could see: {int(filled.sum()):,} Gaussians, {sum(item['filled_m2'] for item in fill_report):.1f} m2; gaps left as trained (some photo saw them): {sum(item['left_open_m2'] for item in fill_report):.1f} m2", flush=True)

        # Normal of each Gaussian: its thinnest axis, pointing at the cameras that saw it. The editor uses it
        # to hide walls and ceilings seen from behind.
        quats = torch.nn.functional.normalize(params["quats"], dim=-1)
        w, x, y, z = quats.unbind(-1)
        rotation = torch.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ], dim=-1).view(-1, 3, 3)
        thin = torch.exp(params["scales"]).argmin(dim=-1)
        if SURFELS:
            thin = torch.full_like(thin, 2)   # a flat Gaussian's normal is its third axis, however small the other two are
        normals = rotation[torch.arange(len(thin), device=device), :, thin]
        normals = normals * torch.where((normals * toward).sum(dim=-1) < 0, -1.0, 1.0)[:, None]
        on_plane = torch.zeros(len(normals), dtype=torch.bool, device=device)
        if cli.planes and planes:
            # A Gaussian held in a plane's sheet takes the plane's normal, pointing to the side the cameras
            # were on: reliable even for a wall the photos only saw at a glancing angle.
            which, _ = bind_to_planes(torch, planes, params["means"], cli.plane_band)
            on_plane = which >= 0
            cameras_side = torch.stack([torch.sign(torch.sign((centers_t[train_index] - plane["centre"]) @ plane["normal"]).sum() + 0.5) for plane in planes])
            normals[on_plane] = plane_normals[which[on_plane]] * cameras_side[which[on_plane], None]

        result = {
            "means": params["means"].cpu().numpy().astype(np.float32),
            "scales": torch.exp(params["scales"]).cpu().numpy().astype(np.float32),
            "quats": quats.cpu().numpy().astype(np.float32),
            "opacities": torch.sigmoid(params["opacities"]).cpu().numpy().astype(np.float32),
            "colors": torch.sigmoid(params["colors"]).cpu().numpy().astype(np.float32),
            "normals": normals.cpu().numpy().astype(np.float32),
            # Where it was looked at from: the mean direction to the cameras that saw it, and how many did.
            "seen_from": torch.nn.functional.normalize(toward, dim=-1).cpu().numpy().astype(np.float32),
            "views": seen.clamp(max=255).cpu().numpy().astype(np.uint8),
            "filled": filled.cpu().numpy(),   # True for Gaussians added by --fill-hidden, not trained
            # True for Gaussians held in a plane's sheet: their normal is the plane's, whatever angle the photos saw them from.
            "on_plane": on_plane.cpu().numpy(),
        }
        if not cli.external_splat:
            np.savez_compressed(output / "splat.npz", **result)
            write_gaussian_ply(output / "splat.ply", result)

        # How thin the flat surfaces came out: the Gaussians within 10 cm of a plane found in DA3's points.
        flatness = None
        if planes:
            which, signed = bind_to_planes(torch, planes, params["means"], 0.10)
            near = (which >= 0) & ~filled
            if bool(near.any()):
                tilt = (normals[near] * plane_normals[which[near]]).sum(dim=-1).abs()
                flatness = {
                    "planes": len(planes), "plane_area_m2": round(sum(plane["area_m2"] for plane in planes), 1),
                    "gaussians_within_10cm": int(near.sum()), "share_of_all_gaussians": float(near.float().mean()),
                    "rms_distance_cm": float(100.0 * signed[near].pow(2).mean().sqrt()), "median_distance_cm": float(100.0 * signed[near].abs().median()),
                    "within_1cm": float((signed[near].abs() < 0.01).float().mean()),
                    "normals_within_20deg": float((tilt > math.cos(math.radians(20.0))).float().mean()),
                    "held_on_planes": bool(cli.planes),
                }
                print(f"[Splat] flat surfaces: {flatness}", flush=True)

        # Evaluation: the held-out photos, or a spread of training photos when nothing was held out.
        eval_views = holdout or sorted({int(v) for v in np.linspace(0, count - 1, min(cli.eval_views, count)).round()})
        cloud_points = torch.from_numpy(raw_points).to(device)
        cloud_colors = torch.from_numpy(raw_colors).float().to(device) / 255.0
        if len(cloud_points) > 2_500_000:  # the editor's cap on room points
            pick = torch.linspace(0, len(cloud_points) - 1, 2_500_000, device=device).long()
            cloud_points, cloud_colors = cloud_points[pick], cloud_colors[pick]
        low, high = np.percentile(raw_points, 0.5, axis=0), np.percentile(raw_points, 99.5, axis=0)
        extent = np.sort(high - low)
        point_size = float(np.clip(1.7 * math.sqrt(extent[1] * extent[2] * 3.0 / max(len(cloud_points), 1)), 0.012, 0.06))  # as editor/app.js
        min_px, max_px = [float(v) * height / 900.0 for v in cli.point_size_pixels.split(",")]  # the editor clamps in CSS pixels of a ~900 px viewport
        clear = torch.tensor(EDITOR_CLEAR_COLOR, device=device)
        per_view = []
        from PIL import Image

        frozen = {name: value.detach() for name, value in params.items()}
        try:
            import lpips as lpips_package

            lpips_net = lpips_package.LPIPS(net="vgg", verbose=False).to(device).eval()
        except Exception as error:  # noqa: BLE001  (not installed, or no weights: the other scores still stand)
            lpips_net = None
            print(f"[Splat] LPIPS not computed: {error}", flush=True)

        def with_lpips(scores: dict[str, float], image, photo, room) -> dict[str, float]:
            """LPIPS (VGG) with the furniture pixels of the photo pasted into the render, so that they do not count."""
            if lpips_net is not None:
                pasted = image * room[..., None] + photo * (1.0 - room[..., None])
                scores["lpips"] = float(lpips_net(pasted.permute(2, 0, 1)[None] * 2 - 1, photo.permute(2, 0, 1)[None] * 2 - 1))
            return scores

        def align_to_photo(index: int, photo, room):
            """A held-out photo's camera and colour, fitted to the finished splat (which stays as it is)."""
            delta = torch.zeros(6, device=device, requires_grad=True)
            tone = torch.zeros(6, device=device, requires_grad=True)
            optimizer = torch.optim.Adam([{"params": [delta], "lr": 5e-4}, {"params": [tone], "lr": 5e-3}])
            decay = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1 ** (1.0 / cli.eval_align_steps))
            with torch.enable_grad():
                for _ in range(cli.eval_align_steps):
                    rgb, _, alpha, _ = render_splat(torch, frozen, camera_correction(torch, delta) @ viewmats[index], ks[index], width, height)
                    image = rgb * torch.exp(tone[:3]) + tone[3:] + (1.0 - alpha)[..., None] * clear
                    loss = ((image - photo).abs().mean(dim=-1) * room).sum() / room.sum().clamp(min=1.0)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    decay.step()
            return (camera_correction(torch, delta) @ viewmats[index]).detach(), tone.detach()

        for index in eval_views:
            photo = images[index].float() / 255.0
            furniture = furniture_masks[index].float()
            room = 1.0 - furniture
            rgb, _, alpha, _ = render_splat(torch, params, viewmats[index], ks[index], width, height)
            splat_image = (rgb + (1.0 - alpha)[..., None] * clear).clamp(0, 1)
            # The same splat with this photo's own camera correction and colour: fitted now for a held-out
            # photo, learned in training for a training photo.
            aligned_image = None
            if index in holdout and cli.eval_align_steps > 0:
                fitted_view, tone = align_to_photo(index, photo, room)
                rgb_a, _, alpha_a, _ = render_splat(torch, params, fitted_view, ks[index], width, height)
                aligned_image = (rgb_a * torch.exp(tone[:3]) + tone[3:] + (1.0 - alpha_a)[..., None] * clear).clamp(0, 1)
            elif index not in holdout and (cli.exposure_opt or cli.cameras):
                aligned_image = (exposed(rgb, index) + (1.0 - alpha)[..., None] * clear).clamp(0, 1)
            # gsplat's pixel centres are at +0.5; the point renderer uses the same K.
            point_image, point_cover = render_points(torch, cloud_points, cloud_colors, viewmats[index], ks[index], width, height, point_size, min_px, max_px, clear)
            splat_cover = alpha > 0.5
            entry = {
                "view": int(index), "photo": scene["names"][index], "held_out": index in holdout,
                "room_pixel_share": float(room.mean()),
                "points": {**with_lpips(masked_scores(torch, point_image, photo, room), point_image, photo, room), "empty_room_pixels": float(((~point_cover).float() * room).sum() / room.sum().clamp(min=1.0))},
                "splat": {**with_lpips(masked_scores(torch, splat_image, photo, room), splat_image, photo, room), "empty_room_pixels": float(((~splat_cover).float() * room).sum() / room.sum().clamp(min=1.0))},
            }
            if aligned_image is not None:
                entry["splat_aligned"] = with_lpips(masked_scores(torch, aligned_image, photo, room), aligned_image, photo, room)
            if "sh" in params:
                # As the editor draws it: the colour that does not change with direction.
                plain = {name: value for name, value in params.items() if name != "sh"}
                rgb_p, _, alpha_p, _ = render_splat(torch, plain, viewmats[index], ks[index], width, height)
                plain_image = (rgb_p + (1.0 - alpha_p)[..., None] * clear).clamp(0, 1)
                entry["splat_plain_colour"] = with_lpips(masked_scores(torch, plain_image, photo, room), plain_image, photo, room)
            if float(furniture.sum()) > 0:
                entry["points"]["filled_behind_furniture"] = float((point_cover.float() * furniture).sum() / furniture.sum())
                entry["splat"]["filled_behind_furniture"] = float((splat_cover.float() * furniture).sum() / furniture.sum())
            per_view.append(entry)
            dimmed = photo * (0.35 + 0.65 * room[..., None])  # furniture pixels are not scored: shown dimmed
            strip = torch.cat([dimmed, point_image, splat_image], dim=1)
            Image.fromarray((strip.cpu().numpy() * 255).round().astype(np.uint8)).save(output / "renders" / f"view_{index:03d}.jpg", quality=90)

        # Views no photo was taken from: looking down into the room from outside it, the way the editor opens.
        # Gaussians facing away from the camera are left out, as the editor leaves them out.
        if cli.overview_views > 0 and scene["frame_transform"] is not None:
            (output / "overview").mkdir(exist_ok=True)
            frame = scene["frame_transform"]
            frame_scale = float(np.cbrt(abs(np.linalg.det(frame[:3, :3]))))
            frame_rotation = frame[:3, :3] / frame_scale
            leveled = result["means"].astype(np.float64) @ frame[:3, :3].T + frame[:3, 3]
            low, high = np.percentile(leveled, 2, axis=0), np.percentile(leveled, 98, axis=0)
            target = np.array([(low[0] + high[0]) / 2, 0.8, (low[2] + high[2]) / 2])
            reach = 0.5 * float(np.hypot(high[0] - low[0], high[2] - low[2]))
            focal = 0.9 * width
            overview_k = torch.tensor([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]], device=device)
            normals_t = torch.from_numpy(result["normals"]).to(device)
            for number in range(cli.overview_views):
                top = number == cli.overview_views - 1 and cli.overview_views > 1
                azimuth = 2 * math.pi * number / max(cli.overview_views - (1 if cli.overview_views > 1 else 0), 1) + 0.6
                elevation = math.radians(80.0 if top else 38.0)
                distance = reach * (2.6 if top else 2.2)
                eye = target + distance * np.array([math.cos(elevation) * math.cos(azimuth), math.sin(elevation), math.cos(elevation) * math.sin(azimuth)])
                forward = (target - eye) / np.linalg.norm(target - eye)
                right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
                right /= np.linalg.norm(right)
                down = np.cross(forward, right)
                rotation_leveled = np.stack([right, down, forward])                    # leveled -> camera (x right, y down, z forward)
                eye_da3 = (eye - frame[:3, 3]) @ frame[:3, :3] / frame_scale ** 2      # inverse of the leveled transform
                view = np.eye(4)
                view[:3, :3] = rotation_leveled @ frame_rotation
                view[:3, 3] = -view[:3, :3] @ eye_da3
                view_t = torch.from_numpy(view).float().to(device)
                facing = (normals_t * torch.nn.functional.normalize(torch.from_numpy(eye_da3).float().to(device)[None] - params["means"], dim=-1)).sum(dim=-1) > 0.05
                shown = {name: value[facing] for name, value in params.items()}
                rgb, _, alpha, _ = render_splat(torch, shown, view_t, overview_k, width, height)
                image = (rgb + (1.0 - alpha)[..., None] * clear).clamp(0, 1)
                Image.fromarray((image.cpu().numpy() * 255).round().astype(np.uint8)).save(output / "overview" / f"overview_{number}.jpg", quality=92)

        np.savez_compressed(output / "cameras.npz", world_to_cam=viewmats.cpu().numpy(), intrinsics=ks.cpu().numpy(), exposure=exposure.detach().cpu().numpy(), names=np.array(scene["names"]), train_views=np.array(train_views), width=width, height=height)

    def mean_of(method: str, key: str) -> float | None:
        values = [entry[method][key] for entry in per_view if key in entry[method]]
        return float(np.mean(values)) if values else None

    summary = {method: {key: mean_of(method, key) for key in ("psnr", "ssim", "lpips", "empty_room_pixels", "filled_behind_furniture")} for method in ("points", "splat")}
    if any("splat_plain_colour" in entry for entry in per_view):
        summary["splat_plain_colour"] = {key: mean_of("splat_plain_colour", key) for key in ("psnr", "ssim", "lpips")}
    if any("splat_aligned" in entry for entry in per_view):
        aligned = [entry["splat_aligned"] for entry in per_view if "splat_aligned" in entry]
        summary["splat_aligned"] = {"psnr": float(np.mean([a["psnr"] for a in aligned])), "ssim": float(np.mean([a["ssim"] for a in aligned])),
                                    "lpips": float(np.mean([a["lpips"] for a in aligned])) if all("lpips" in a for a in aligned) else None, "views": len(aligned),
                                    "how": f"held-out photos: camera and colour fitted to the finished splat for {cli.eval_align_steps} steps" if holdout else "training photos: with the colour gain and offset learned for each"}
    metrics = {
        "dataset": cli.dataset, "photos": count, "train_views": train_views, "holdout_views": holdout,
        "evaluated_on": "held-out photos" if holdout else "training photos",
        "resolution": [width, height], "objects_masked": len(scene["placed"]),
        "masked_out_of_training": float(scene["object_masks"].mean()), "furniture_pixel_share": float(scene["furniture_masks"].mean()),
        "gaussians_inside_furniture": dropped["inside_furniture"], "needle_share": dropped["needle_share_before_cleanup"],
        "start_gaussians": int(len(init_points)), "start_voxel_m": voxel, "final_gaussians": int(len(result["means"])), "dropped": dropped,
        "steps": 0 if cli.init_only else cli.steps, "train_seconds": round(train_seconds, 1), "total_seconds": round(time.monotonic() - started, 1),
        "point_cloud_baseline": {"points": int(len(cloud_points)), "point_size_m": point_size, "pixel_clamp": [min_px, max_px]},
        "summary": summary, "flat_surfaces": flatness, "filled_hidden_surface": fill_report, "cameras_corrected": camera_shift, "rasterize_mode": RASTERIZE_MODE, "surfels": SURFELS, "per_view": per_view,
        "settings": {key: value for key, value in vars(cli).items() if key != "data_root"},
        "figure": "renders/view_XXX.jpg: photo (furniture dimmed, not scored) | point cloud | splat",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    label = "held-out photos" if holdout else "training photos"
    print(f"[Splat] {label} ({len(per_view)}):", flush=True)
    if "splat_aligned" in summary:
        print(f"[Splat]   splat, aligned  PSNR {summary['splat_aligned']['psnr']:.2f} dB  SSIM {summary['splat_aligned']['ssim']:.3f}  LPIPS {summary['splat_aligned']['lpips'] or float('nan'):.3f}  ({summary['splat_aligned']['how']})", flush=True)
    for method in ("points", "splat"):
        s = summary[method]
        behind = "" if s["filled_behind_furniture"] is None else f"  filled behind furniture {100 * s['filled_behind_furniture']:.1f}%"
        print(f"[Splat]   {method:6s}  PSNR {s['psnr']:.2f} dB  SSIM {s['ssim']:.3f}  LPIPS {s['lpips'] or float('nan'):.3f}  empty room pixels {100 * s['empty_room_pixels']:.1f}%{behind}", flush=True)
    print(f"[Splat] wrote {output}  ({len(result['means']):,} Gaussians, training {train_seconds:.0f} s, total {time.monotonic() - started:.0f} s)", flush=True)


def write_gaussian_ply(path: Path, splat: dict[str, np.ndarray]) -> None:
    """The standard 3DGS .ply (degree-0 colour), so the splat opens in other viewers."""
    count = len(splat["means"])
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    table = np.zeros(count, dtype=[(name, "<f4") for name in names])
    opacity = np.clip(splat["opacities"], 1e-6, 1 - 1e-6)
    columns = np.concatenate([
        splat["means"], splat["normals"], (splat["colors"] - 0.5) / 0.28209479177387814,
        np.log(opacity / (1 - opacity))[:, None], np.log(splat["scales"]), splat["quats"],
    ], axis=1)
    for position, name in enumerate(names):
        table[name] = columns[:, position]
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {count}\n" + "".join(f"property float {name}\n" for name in names) + "end_header\n"
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(table.tobytes())


if __name__ == "__main__":
    main()
