#!/usr/bin/env python3
"""RoomFit stage 8: pack a finished reconstruction into a bundle the browser editor opens.

This is the one stage that is new in RoomFit. It reads what the earlier stages wrote
(DA3 cache and scene.glb, per-object point clouds, metric_aligned meshes, placements.json),
puts everything in the leveled frame (floor at height 0, +Y up, metres) with exactly the
functions the scene export uses, and writes:

    <output>/scene.json     objects (name, kind, position, yaw, size), bounds, cameras, offsets
    <output>/points.bin     room point cloud with the objects' own points carved out
    <output>/meshes.bin     one thinned, vertex-coloured mesh per object, in its own local frame
    <output>/splat.bin      the Gaussian-splat room background, if the splat stage has run
    <output>/photos/*.jpg   a few input photos, for the editor's photo strip

Every mesh is stored about a pivot at the centre of its base, with its yaw taken out, so
the editor moves a piece by changing one position and one angle:

    world = Ry(yaw) @ local + position

    python pipeline/export_editor_scene.py --dataset hallway
    python pipeline/export_editor_scene.py --dataset perch_room_new_vlm --data-root ~/SceneAnything/data --name meeting_room
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Dataset folder name inside the data root")
    parser.add_argument("--data-root", default=None, help="Folder holding the dataset (default: RoomFit/data, or $ROOMFIT_DATA_ROOT). Only read from")
    parser.add_argument("--name", default=None, help="Scene name in the editor (default: the dataset folder name)")
    parser.add_argument("--title", default=None, help="Human-readable title shown in the editor")
    parser.add_argument("--output", default=None, help="Bundle folder (default: RoomFit/scenes/<name>)")
    parser.add_argument("--segments-dir", default="mv_object_segments")
    parser.add_argument("--da3-dataset", default=None, help="Dataset whose da3_outputs to use, when this one borrows them")
    parser.add_argument("--objects", default=None, help="Comma-separated object names to include (default: all placed objects)")
    parser.add_argument("--hide-objects", default=None, help="Comma-separated object names to leave out; their points are still carved out of the room")
    parser.add_argument("--mesh-max-triangles", type=int, default=30_000, help="Thin each mesh to at most this many triangles (0 = keep all)")
    parser.add_argument("--scene-source", choices=("scene-glb", "da3-cache"), default="da3-cache", help="Room cloud: DA3's scene.glb, or every depth pixel in the DA3 cache (denser)")
    parser.add_argument("--scene-conf-percentile", type=float, default=25.0, help="da3-cache: drop pixels below this DA3 confidence percentile in each photo")
    parser.add_argument("--max-scene-points", type=int, default=2_500_000, help="Cap on room points (0 = keep all)")
    parser.add_argument("--object-removal-radius", type=float, default=0.10, help="Metres; room points this close to an object's cloud are removed (0 = off)")
    parser.add_argument("--object-removal-keep-surfaces", type=float, default=0.06, help="Keep floor and wall points within this band even inside the removal radius (0 = off)")
    parser.add_argument("--object-removal-surface-radius", type=float, default=0.02)
    parser.add_argument("--splat", default=None, help="Background splat to bundle (default: <segments>/background_splat/splat.npz if it exists)")
    parser.add_argument("--no-splat", action="store_true", help="Leave the splat out even if one exists")
    parser.add_argument("--max-splats", type=int, default=1_200_000, help="Cap on Gaussians in the bundle; the faintest and smallest go first (0 = keep all)")
    parser.add_argument("--photo-count", type=int, default=12, help="Input photos copied into the bundle (evenly spaced)")
    parser.add_argument("--photo-size", type=int, default=640, help="Long side of the copied photos, pixels")
    return parser.parse_args()


def simplify(vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray, max_triangles: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadric decimation; colours follow the nearest original vertex."""
    if max_triangles <= 0 or len(faces) <= max_triangles:
        return vertices, faces, colors
    try:
        import fast_simplification

        new_vertices, new_faces = fast_simplification.simplify(vertices.astype(np.float32), faces.astype(np.int32), target_count=int(max_triangles))
        new_vertices, new_faces = np.asarray(new_vertices, dtype=np.float64), np.asarray(new_faces, dtype=np.int64)
    except ImportError:
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces.astype(np.int32)))
        mesh = mesh.simplify_quadric_decimation(int(max_triangles))
        new_vertices, new_faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.triangles, dtype=np.int64)
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(vertices).query(new_vertices, workers=-1)
    return new_vertices, new_faces, colors[nearest]


def load_object_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All geometry of a metric_aligned GLB as one (vertices, faces, uint8 RGB colours)."""
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    vertices = np.asarray(loaded.vertices, dtype=np.float64)
    faces = np.asarray(loaded.faces, dtype=np.int64)
    visual = loaded.visual
    if getattr(visual, "kind", None) == "texture":
        visual = visual.to_color()
    colors = np.asarray(getattr(visual, "vertex_colors", None))
    if colors is None or colors.ndim != 2 or len(colors) != len(vertices):
        colors = np.full((len(vertices), 3), 180, dtype=np.uint8)
    return vertices, faces, colors[:, :3].astype(np.uint8)


EDGE_ON_COSINE = 0.3   # thin axis more than about 73 degrees from the direction it was seen from


def write_splat(source: Path, frame_transform: np.ndarray, output: Path, max_splats: int) -> dict[str, Any]:
    """The background splat, moved into the leveled frame, as splat.bin.

    Layout, little-endian, one block after another for N Gaussians:
        centres      N x 3 float32
        covariances  N x 6 float32   (xx, xy, xz, yy, yz, zz), metres squared, leveled frame
        facing       N x 4 int8      (x, y, z, 0): a direction the Gaussian can be looked at from (see below)
        colours      N x 4 uint8     (r, g, b, opacity), sRGB
    Covariances are stored ready to use, so the editor needs no quaternion maths.

    Facing. A Gaussian lying flat on a wall has a thin axis that points at the cameras that saw it:
    that normal is stored at full length (127), and the editor hides the Gaussian from behind. A
    Gaussian that every camera saw edge-on (its thin axis is across the viewing rays; common where only
    one or two photos see a surface) looks right from where it was photographed and is a streak from
    anywhere else: for those the mean direction to the cameras that saw it is stored at half length
    (64), and the editor fades it out as the view leaves that direction.
    """
    data = np.load(source)
    means, scales, quats = data["means"].astype(np.float64), data["scales"].astype(np.float64), data["quats"].astype(np.float64)
    opacities, colors, normals = data["opacities"].astype(np.float64), data["colors"].astype(np.float64), data["normals"].astype(np.float64)
    seen_from = data["seen_from"].astype(np.float64) if "seen_from" in data.files else normals
    total = len(means)
    if max_splats > 0 and total > max_splats:
        importance = opacities * np.sort(scales, axis=1)[:, 1:].prod(axis=1)  # opacity x the area it covers
        keep = np.sort(np.argsort(-importance)[:max_splats])
        means, scales, quats, opacities, colors, normals, seen_from = means[keep], scales[keep], quats[keep], opacities[keep], colors[keep], normals[keep], seen_from[keep]
    linear, shift = frame_transform[:3, :3], frame_transform[:3, 3]
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    w, x, y, z = quats.T
    rotation = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)
    axes = (linear @ rotation) * scales[:, None, :]          # columns: the three scaled axes in the leveled frame
    covariance = axes @ axes.transpose(0, 2, 1)
    packed = covariance[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    centres = means @ linear.T + shift
    edge_on = (normals * seen_from).sum(axis=1) < EDGE_ON_COSINE
    if "on_plane" in data.files:
        # A Gaussian held on a wall or floor plane has that plane's normal: it can be trusted even when
        # the photos only saw the surface at a glancing angle.
        edge_on &= ~(data["on_plane"][keep] if max_splats > 0 and total > max_splats else data["on_plane"])
    turned = np.where(edge_on[:, None], seen_from, normals) @ linear.T
    turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-9)
    normal_bytes = np.zeros((len(means), 4), dtype=np.int8)
    normal_bytes[:, :3] = np.clip(np.rint(turned * np.where(edge_on, 64.0, 127.0)[:, None]), -127, 127)
    rgba = np.clip(np.rint(np.concatenate([colors, opacities[:, None]], axis=1) * 255.0), 0, 255).astype(np.uint8)
    with (output / "splat.bin").open("wb") as handle:
        handle.write(np.ascontiguousarray(centres, dtype="<f4").tobytes())
        handle.write(np.ascontiguousarray(packed, dtype="<f4").tobytes())
        handle.write(normal_bytes.tobytes())
        handle.write(rgba.tobytes())
    return {"file": "splat.bin", "count": int(len(means)), "trained": int(total), "bytes_per_splat": 44, "edge_on": int(edge_on.sum())}


def yaw_matrix(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def pretty(name: str) -> str:
    head, _, tail = name.rpartition("_")
    if tail.isdigit() and head:
        return f"{head.replace('_', ' ').capitalize()} {int(tail)}"
    return name.replace("_", " ").capitalize()


def main() -> None:
    cli = parse_args()
    if cli.data_root:
        os.environ["ROOMFIT_DATA_ROOT"] = str(Path(cli.data_root).expanduser().resolve())
    sys.path.insert(0, str(SCRIPT_DIR))
    # Imported after the data root is settled: these modules read it at import time.
    import view_scene as vs
    from export_hybrid_scene_glb import (
        axis_to_vector,
        estimate_da3_world_to_scene_glb_transform,
        extrinsic_to_4x4,
        level_scene_transform,
        load_da3_scene_glb_points,
        load_json,
        load_npz_points,
        load_support_planes_for_placements,
        mesh_export_transform,
        parse_object_filter,
        placement_objects,
        resolve_removal_cloud_path,
        transform_points,
    )

    started = time.monotonic()
    name = cli.name or Path(cli.dataset).name
    output = Path(cli.output).expanduser() if cli.output else ROOT / "scenes" / name
    (output / "photos").mkdir(parents=True, exist_ok=True)

    # The viewer's own argument set, so every helper below sees the fields it expects.
    viewer_argv = [
        "--dataset", cli.dataset, "--segments-dir", cli.segments_dir,
        "--frame", "leveled", "--mesh-anchor-source", "placement",
        "--scene-source", cli.scene_source, "--scene-conf-percentile", str(cli.scene_conf_percentile),
        "--max-scene-points", str(cli.max_scene_points),
        "--object-removal-radius", str(cli.object_removal_radius),
        "--object-removal-keep-surfaces", str(cli.object_removal_keep_surfaces),
        "--object-removal-surface-radius", str(cli.object_removal_surface_radius),
        "--object-removal-bbox-padding", "0.15",
        "--mesh-max-triangles", "0",
    ]
    if cli.da3_dataset:
        viewer_argv += ["--da3-dataset", cli.da3_dataset]
    if cli.objects:
        viewer_argv += ["--objects", cli.objects]
    args = vs.build_parser().parse_args(viewer_argv)

    o3d = vs.import_open3d()
    dataset_dir = vs.DATA_ROOT / cli.dataset
    da3_dir = vs.resolve_da3_dir(dataset_dir, args)
    segments_dir = dataset_dir / cli.segments_dir
    placements_path = segments_dir / "metric_alignment" / "placements.json"
    if not placements_path.exists():
        raise SystemExit(f"No placements at {placements_path}; run the place stage first")
    placements_payload = load_json(placements_path)
    world_up_axis = placements_payload.get("world_up_axis", "-y")
    objects = placement_objects(placements_path, parse_object_filter(cli.objects))
    for item in objects:
        vs.remap_placement_paths(item, dataset_dir)
    hidden = parse_object_filter(cli.hide_objects) or set()

    # Frames, as in view_scene.assemble_scene. frame_transform: DA3 world -> leveled display frame.
    scene_points_glb, scene_colors, _ = load_da3_scene_glb_points(da3_dir)
    base_transform, _ = estimate_da3_world_to_scene_glb_transform(da3_dir, args)
    if cli.scene_source == "da3-cache":
        scene_points_world = transform_points(scene_points_glb, np.linalg.inv(base_transform))
        cache_points, scene_colors, _ = vs.reconstruct_da3_cache_points(da3_dir, args, scene_points_world, scene_colors)
        scene_points_glb = transform_points(cache_points, base_transform)
    elif cli.max_scene_points > 0 and len(scene_points_glb) > cli.max_scene_points:
        chosen = np.linspace(0, len(scene_points_glb) - 1, cli.max_scene_points).astype(np.int64)
        scene_points_glb, scene_colors = scene_points_glb[chosen], scene_colors[chosen]
    up_axis = vs.frame_up_axis("leveled", args.viewer_up_axis, world_up_axis)
    args.viewer_up_axis = up_axis
    args.level_scene = True
    level_transform, level_info = level_scene_transform(objects, placements_path, base_transform, args)
    frame_transform = level_transform @ base_transform
    glb_to_display = frame_transform @ np.linalg.inv(base_transform)
    up = axis_to_vector(up_axis)
    if not np.allclose(up, [0.0, 1.0, 0.0]):
        raise SystemExit(f"The editor expects +Y up in the leveled frame, got {up_axis}")
    print(f"[Editor] {cli.dataset}: {len(objects)} objects, {len(scene_points_glb):,} room points before removal", flush=True)

    # Room cloud with the objects' own points carved out (same rule as the scene export).
    background = {"points_glb": scene_points_glb, "colors": scene_colors, "objects": objects, "base_transform": base_transform, "glb_to_display": glb_to_display, "up": up}
    layers, keep_mask, _ = vs.build_background_layers(o3d, background, args)
    room_points = np.asarray(layers[0].geometry.points, dtype=np.float32)
    room_colors = scene_colors[keep_mask].astype(np.uint8)[:, :3]
    finite = np.isfinite(room_points).all(axis=1)
    room_points, room_colors = room_points[finite], room_colors[finite]
    print(f"[Editor] room cloud: {len(room_points):,} points kept, {int((~keep_mask).sum()):,} removed for objects", flush=True)
    with (output / "points.bin").open("wb") as handle:
        handle.write(np.ascontiguousarray(room_points, dtype="<f4").tobytes())
        handle.write(np.ascontiguousarray(room_colors, dtype=np.uint8).tobytes())

    near_floor = np.abs(room_points[:, 1]) < 0.04
    floor_color = np.median(room_colors[near_floor], axis=0) if near_floor.sum() > 100 else np.array([150, 150, 150])
    low, high = np.percentile(room_points, 0.5, axis=0), np.percentile(room_points, 99.5, axis=0)

    # Tape measurements, where a scene has them.
    measured: dict[str, dict[str, Any]] = {}
    measured_path = segments_dir / "metric_alignment" / "measured_dimensions.json"
    if measured_path.exists():
        measured = load_json(measured_path).get("objects", {})

    records: list[dict[str, Any]] = []
    offset = 0
    with (output / "meshes.bin").open("wb") as handle:
        for index, item in enumerate(objects):
            object_name = item["name"]
            if object_name in hidden:
                continue
            mesh_path = Path(item["aligned_mesh"])
            if not mesh_path.exists():
                print(f"[Editor] {object_name}: no metric_aligned mesh at {mesh_path}, skipped", flush=True)
                continue
            vertices, faces, colors = load_object_mesh(mesh_path)
            full_triangles = len(faces)
            vertices, faces, colors = simplify(vertices, faces, colors, cli.mesh_max_triangles)
            transform, _, _, _ = mesh_export_transform(item, frame_transform, args)
            world = transform_points(vertices, transform)

            # Take the yaw out so the stored mesh is axis-aligned in its own frame, pivot at the centre of its base.
            rotation = transform[:3, :3]
            yaw = float(np.arctan2(rotation[0, 2], rotation[0, 0]))
            unrotated = world @ yaw_matrix(-yaw).T
            box_min, box_max = unrotated.min(axis=0), unrotated.max(axis=0)
            pivot_local = np.array([(box_min[0] + box_max[0]) / 2.0, box_min[1], (box_min[2] + box_max[2]) / 2.0])
            local = (unrotated - pivot_local).astype("<f4")
            position = yaw_matrix(yaw) @ pivot_local
            size = box_max - box_min

            clean_path = resolve_removal_cloud_path(item, "clean")
            cloud = transform_points(load_npz_points(clean_path), frame_transform)
            cloud_height = float(np.percentile(cloud[:, 1], 99.5)) if len(cloud) else None

            position_bytes = np.ascontiguousarray(local).tobytes()
            color_bytes = np.ascontiguousarray(colors, dtype=np.uint8).tobytes()
            color_bytes += b"\0" * (-len(color_bytes) % 4)
            index_bytes = np.ascontiguousarray(faces, dtype="<u4").tobytes()
            handle.write(position_bytes + color_bytes + index_bytes)
            tape = measured.get(object_name) or {}
            records.append({
                "name": object_name,
                "label": pretty(object_name),
                "kind": item.get("prompt") or object_name.rpartition("_")[0] or object_name,
                "position": [round(float(v), 4) for v in position],
                "yaw": round(yaw, 5),
                "size": [round(float(v), 4) for v in size],  # width (local x), height (y), depth (local z), metres
                "vertices": int(len(local)),
                "triangles": int(len(faces)),
                "source_triangles": int(full_triangles),
                "offset": offset,
                "scale": item.get("scale"),
                "placement_method": item.get("placement_method"),
                "cloud_top_height": cloud_height,
                "tape": {key: value for key, value in tape.items() if isinstance(value, (int, float))} or None,
            })
            offset += len(position_bytes) + len(color_bytes) + len(index_bytes)
            if (index + 1) % 10 == 0 or index + 1 == len(objects):
                print(f"[Editor] meshes {index + 1}/{len(objects)}  ({time.monotonic() - started:.0f} s)", flush=True)

    # Where the photos were taken, in the leveled frame.
    cameras = []
    loaded = vs.load_da3_cameras(da3_dir)
    if loaded is not None:
        intrinsics, extrinsics, _, image_height = loaded
        for view_index in range(len(extrinsics)):
            cam_to_world = np.linalg.inv(extrinsic_to_4x4(extrinsics[view_index]))
            center = transform_points(cam_to_world[:3, 3][None, :], frame_transform)[0]
            forward = frame_transform[:3, :3] @ cam_to_world[:3, 2]
            fov_y = float(np.degrees(2.0 * np.arctan(image_height / (2.0 * float(intrinsics[view_index][1, 1])))))
            cameras.append({"position": [round(float(v), 4) for v in center], "forward": [round(float(v), 4) for v in forward], "fov_y": round(fov_y, 2)})

    # A few input photos for the editor's photo strip.
    photos = []
    images = sorted((p for p in dataset_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=lambda p: (len(p.stem), p.stem))
    if images:
        from PIL import Image, ImageOps

        for stale in (output / "photos").glob("*.jpg"):
            stale.unlink()
        picks = sorted(set(np.linspace(0, len(images) - 1, min(cli.photo_count, len(images))).round().astype(int).tolist()))
        for pick in picks:
            image = ImageOps.exif_transpose(Image.open(images[pick])).convert("RGB")
            image.thumbnail((cli.photo_size, cli.photo_size))
            image.save(output / "photos" / f"{images[pick].stem}.jpg", quality=82)
            photos.append({"file": f"photos/{images[pick].stem}.jpg", "view": pick})

    # The Gaussian-splat background, when the splat stage has run.
    splat_record = None
    splat_path = Path(cli.splat).expanduser() if cli.splat else segments_dir / "background_splat" / "splat.npz"
    if cli.no_splat or not splat_path.exists():
        (output / "splat.bin").unlink(missing_ok=True)
        if cli.splat and not cli.no_splat:
            raise SystemExit(f"No splat at {splat_path}")
    else:
        splat_record = write_splat(splat_path, frame_transform, output, cli.max_splats)
        print(f"[Editor] splat background: {splat_record['count']:,} of {splat_record['trained']:,} Gaussians from {splat_path}", flush=True)

    scene = {
        "format": "roomfit-editor-1",
        "name": name,
        "title": cli.title or pretty(name),
        "dataset": cli.dataset,
        "units": "metres",
        "up": "y",
        "floor_height": 0.0,
        "floor_color": [int(v) for v in floor_color],
        "bounds": {"min": [round(float(v), 3) for v in low], "max": [round(float(v), 3) for v in high]},
        "photo_count": len(images),
        "photos": photos,
        "cameras": cameras,
        "points": {"file": "points.bin", "count": int(len(room_points))},
        "meshes": {"file": "meshes.bin", "bytes": offset},
        "splat": splat_record,
        "objects": records,
        "leveling": {key: value for key, value in (level_info or {}).items() if isinstance(value, (int, float, str, bool))},
        "settings": {key: value for key, value in vars(cli).items() if key not in ("data_root", "output")},
    }
    (output / "scene.json").write_text(json.dumps(scene, indent=1) + "\n")
    megabytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) / 1e6
    print(f"[Editor] wrote {output}  ({len(records)} objects, {len(room_points):,} points, {megabytes:.0f} MB, {time.monotonic() - started:.0f} s)", flush=True)
    print(f"[Editor] open it with:  python serve_editor.py --scene {name}", flush=True)


if __name__ == "__main__":
    main()
