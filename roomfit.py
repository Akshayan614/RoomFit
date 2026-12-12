#!/usr/bin/env python3
"""RoomFit: phone photos of a room -> an editable, true-scale 3D copy of it.

One command runs every stage on one scene. Each stage is its own process, so one GPU
holds one model at a time, and each stage writes files the next one reads, so any
stage can be inspected and rerun alone.

Stages, in order:

  geometry   Depth Anything 3: depth, cameras and the room point cloud for every photo
  inventory  a vision-language model lists the kinds of object in the room and writes the
             SAM3 prompts (skipped when --objects is given; needs an OpenAI key)
  poses      optional (--refine-poses): ICP refinement of DA3's camera poses
  masks      SAM3 masks for every prompt in every photo, cross-view association, one point
             cloud per object. With an inventory, photos where the text missed an object
             the inventory lists there get VLM boxes and a box-prompted SAM3 pass.
  mesh       SAM 3D Objects: one mesh per object from its best photo, mask and DA3 depth
             (runs in the SAM 3D environment)
  register   per-object ICP: stack each object's per-photo copies (--no-register skips it)
  place      RANSAC floor, leveled frame, metric scale (with the floor-to-top candidate),
             yaw and position fit; small objects rest on the tables they sit on
  scene      leveled scene GLB: the room cloud with every object replaced by its mesh
  splat      Gaussian splat of the room without its furniture, trained from the same photos,
             DA3 cameras and DA3 depth (runs in the splat environment; skipped without one,
             and the editor then shows the room as a point cloud)
  measure    tape-measure comparison table (only if measured_dimensions.json exists)
  editor     bundle for the browser editor, written to scenes/<name>/

Then open the result and move the furniture around:

  python serve_editor.py --scene <name>

Examples:
  python roomfit.py --scene hallway                       # photos in data/hallway/, the VLM lists the objects
  python roomfit.py --scene hallway --objects chair       # type the object list instead
  python roomfit.py --scene meeting_room --rest-on-supports table,cabinet --da3-attention-chunk 2048
  python roomfit.py --scene hallway --from-stage place    # rerun from one stage on
  python roomfit.py --scene hallway --only editor         # just rebuild the editor bundle
  python roomfit.py --scene hallway --dry-run             # print the commands

Logs and a run record go to runs/<scene>-<UTC time>/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT / "pipeline"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# The one recipe, the same for every scene. Each value was settled by an evaluate-and-fix
# round against tape measurements (see README.md):
#   masks     filter ablation over 22 variants: 1-pixel erosion, 0.5% trim, depth-band
#             filter; SAM3 confidence 0.7; masks within 0.3 m across photos are one object.
#   place     DA3's world is -Y up; a single floor plane; scale scored in the leveled
#             frame with the floor-to-top candidate; joint yaw and position fit.
#   scene     leveled on the floor, meshes at their placements, room rebuilt from the cache.
RECIPE: dict[str, list[str]] = {
    "geometry": [],
    "inventory": ["--detail", "auto"],
    "poses": ["--global-passes", "2", "--export-glb"],
    "masks": [
        "--eps", "0.3",
        "--sam-confidence", "0.7",
        "--conf-percentile", "10",
        "--min-depth-pixels", "500",
        "--point-cloud-mask-erode-pixels", "1",
        "--point-cloud-depth-edge-percentile", "90",
        "--point-cloud-depth-band-bin", "0.05",
        "--point-cloud-trim-percentile", "0.5",
        "--point-cloud-outlier-neighbors", "16",
        "--point-cloud-outlier-std-ratio", "2.0",
        "--save-raw-point-clouds",
        "--save-debug-segmentations",
    ],
    # SAM 3D: one photo per object (largest mask away from the border), DA3 pointmap on.
    "mesh": [],
    "register": [],
    "place": [
        "--trellis-manifest-name", "sam3d_manifest.json", "--mesh-subdir", "sam3d",  # read the SAM 3D meshes
        "--world-up-axis=-y", "--mesh-up-axis=y",
        "--scale-floor-top",
        "--pose-fit", "joint",
        "--contact-low-percentile", "1.0",
        "--max-support-distance", "0.9",
        "--max-support-planes", "1",
    ],
    "scene": [
        "--level-scene",
        "--mesh-anchor-source", "placement",
        "--scene-source", "da3-cache",
        "--object-removal-cloud", "raw",
        "--object-removal-radius", "0.08",
        "--object-removal-bbox-padding", "0.15",
    ],
    # Splat: furniture masked out of the losses, DA3 depth as a second loss, no needle-shaped Gaussians.
    "splat": ["--steps", "7000", "--max-axis-ratio", "5"],
    "editor": [],
}
STAGES = ["geometry", "inventory", "poses", "masks", "mesh", "register", "place", "scene", "splat", "measure", "editor"]
SCENE_GLB_NAME = "scene_leveled_on_floor.glb"
INVENTORY_NAME = "vlm_inventory.json"
OBJECTS_PLACEHOLDER = "<from vlm_inventory.json>"


def data_root(args: argparse.Namespace) -> Path:
    return Path(args.data_root).expanduser().resolve() if args.data_root else ROOT / "data"


def inventory_path(args: argparse.Namespace) -> Path:
    return data_root(args) / args.scene / "mv_object_segments" / INVENTORY_NAME


def load_inventory(args: argparse.Namespace) -> dict:
    path = inventory_path(args)
    if not path.exists():
        raise SystemExit(f"no --objects given and no inventory at {path}; run the inventory stage or pass --objects")
    inventory = json.loads(path.read_text())
    if not inventory.get("objects_arg"):
        raise SystemExit(f"{path} lists no objects")
    return inventory


def hint_args(args: argparse.Namespace) -> list[str]:
    return ["--hint", args.vlm_hint] if args.vlm_hint else []


def stage_command(stage: str, args: argparse.Namespace) -> list[str] | None:
    """Command for one stage, or None when the stage does not apply to this run."""
    ds = ["--dataset", args.scene]
    segments = data_root(args) / args.scene / "mv_object_segments"
    if stage == "geometry":
        extra = ["--force-da3"] if args.force_geometry else []
        if args.da3_attention_chunk:
            extra += ["--da3-attention-chunk", str(args.da3_attention_chunk)]
        return ["generate_mv_object_segments.py", *ds, "--stage", "da3", "--device", "cuda", *extra, *RECIPE["geometry"]]
    if stage == "inventory":
        if args.objects:
            return None
        force = ["--force"] if args.force_inventory else []
        return ["propose_object_prompts.py", *ds, "--model", args.vlm_model, "--max-images-per-call", str(args.vlm_max_images_per_call), "--image-size", str(args.vlm_image_size), *hint_args(args), *force, *RECIPE["inventory"]]
    if stage == "poses":
        return ["refine_da3_poses.py", *ds, *RECIPE["poses"]] if args.refine_poses else None
    if stage == "masks":
        objects = args.objects or OBJECTS_PLACEHOLDER
        counts = ["--expected-counts", args.expected_counts] if getattr(args, "expected_counts", None) else []
        links = ["--reprojection-links"] if args.reprojection_links else []
        boxes = []
        if args.box_fallback:
            boxes = ["--box-fallback", "--box-fallback-mode", "missing", "--box-fallback-max-calls", str(args.box_fallback_max_calls), "--box-fallback-model", args.vlm_model, "--box-fallback-image-size", str(args.vlm_image_size)]
        return ["generate_mv_object_segments.py", *ds, "--stage", "crops", "--device", "cuda", "--objects", objects, *counts, *RECIPE["masks"], *links, *boxes]
    if stage == "mesh":
        reuse = ["--skip-existing"] if args.reuse_meshes else []
        return ["generate_sam3d_meshes.py", *ds, "--device", "cuda", "--sam3d-root", args.sam3d_root, *reuse, *RECIPE["mesh"]]
    if stage == "register":
        return None if args.no_register else ["register_object_views.py", *ds, *RECIPE["register"]]
    if stage == "place":
        extra: list[str] = []
        if args.rest_on_supports or args.rest_on_scene_points:
            # Objects the VLM saw on a table may rest on the named support objects' meshes or on the room's points.
            path = inventory_path(args)
            if not path.exists():
                raise SystemExit(f"Resting needs the VLM inventory at {path} to know which objects sit on tables")
            supports = {s.strip() for s in (args.rest_on_supports or "").split(",") if s.strip()}
            resting = [o["slug"] for o in json.loads(path.read_text())["objects"] if o.get("support") == "table" and o["slug"] not in supports]
            extra += ["--rest-object-prompts", ",".join(resting)]
            if supports:
                extra += ["--rest-support-prompts", ",".join(sorted(supports))]
            if args.rest_on_scene_points:
                extra += ["--rest-on-scene-points"]
        return ["align_metric_object_meshes.py", *ds, *RECIPE["place"], *extra]
    if stage == "scene":
        return ["export_hybrid_scene_glb.py", *ds, *RECIPE["scene"], "--output", str(segments / "hybrid_scene" / SCENE_GLB_NAME)]
    if stage == "splat":
        if args.no_splat or not Path(args.splat_python).exists():
            return None
        return ["train_background_splat.py", *ds, *RECIPE["splat"]]
    if stage == "measure":
        measured = segments / "metric_alignment" / "measured_dimensions.json"
        return ["measure_object_dimensions.py", *ds, "--measurements", str(measured), "--no-browser"] if measured.exists() else None
    if stage == "editor":
        name = args.editor_name or Path(args.scene).name
        title = ["--title", args.title] if args.title else []
        return ["export_editor_scene.py", *ds, "--name", name, *title, "--mesh-max-triangles", str(args.editor_max_triangles), "--max-scene-points", str(args.editor_max_points), *RECIPE["editor"]]
    raise ValueError(stage)


def stage_python(stage: str, args: argparse.Namespace) -> str:
    """SAM 3D Objects and the splat trainer have their own environments; every other stage runs in this one."""
    return {"mesh": args.sam3d_python, "splat": args.splat_python}.get(stage, sys.executable)


def stage_environment(stage: str, args: argparse.Namespace, env: dict[str, str]) -> dict[str, str]:
    """gsplat compiles its CUDA code on first use: it needs ninja (in the splat environment) and a CUDA toolkit."""
    if stage != "splat":
        return env
    env = dict(env)
    env["PATH"] = str(Path(args.splat_python).parent) + os.pathsep + env.get("PATH", "")
    if not env.get("CUDA_HOME"):
        # The newest toolkit that has a compiler (sorted by version number: cuda-12.2 is newer than cuda-9.0).
        version = lambda path: tuple(int(part) for part in path.name[len("cuda-"):].split(".") if part.isdigit())  # noqa: E731
        toolkits = sorted((path for path in Path("/usr/local").glob("cuda-*") if (path / "bin" / "nvcc").exists()), key=version)
        if toolkits:
            env["CUDA_HOME"] = str(toolkits[-1])
            env["PATH"] = str(toolkits[-1] / "bin") + os.pathsep + env["PATH"]
    return env


SKIP_REASONS = {"inventory": "--objects given", "poses": "off unless --refine-poses", "register": "--no-register", "measure": "no measured_dimensions.json", "splat": "--no-splat, or no splat environment at --splat-python; the editor will show the room as a point cloud"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", "--dataset", dest="scene", required=True, help="Folder name inside the data root holding the photos")
    parser.add_argument("--data-root", default=None, help="Folder holding the scene folders (default: RoomFit/data)")
    parser.add_argument("--objects", default=None, help="SAM3 prompts, e.g. 'chair' or 'plant=plant with pot'. Omit to let the VLM list the objects")
    parser.add_argument("--vlm-model", default="gpt-6.1-sol", help="OpenAI model for the inventory stage")
    parser.add_argument("--vlm-max-images-per-call", type=int, default=30, help="Photos per inventory request")
    parser.add_argument("--vlm-image-size", type=int, default=1024, help="Long side in pixels photos are downscaled to before sending")
    parser.add_argument("--vlm-hint", default=None, help="Free-text note added to every inventory request; changing it needs --force-inventory")
    parser.add_argument("--force-inventory", action="store_true", help="Query the VLM again even if vlm_inventory.json exists")
    parser.add_argument("--no-inventory-retry", action="store_true", help="Do not reword prompts that found nothing and rerun masks")
    parser.add_argument("--no-box-fallback", action="store_true", help="Masks stage: text prompts only, no VLM boxes")
    parser.add_argument("--box-fallback-max-calls", type=int, default=40, help="New VLM box calls allowed per masks run (one per photo)")
    parser.add_argument("--reprojection-links", action="store_true", help="Masks stage: also link masks that agree when projected into each other's photos")
    parser.add_argument("--rest-on-supports", default=None, help="Comma-separated prompts (e.g. 'table') whose meshes carry the objects the VLM puts on a table")
    parser.add_argument("--rest-on-scene-points", action="store_true", help="Rest tabletop objects on the flat layer of room points under them")
    parser.add_argument("--refine-poses", action="store_true", help="Run the optional camera-pose ICP stage")
    parser.add_argument("--no-register", action="store_true", help="Skip per-object registration (when DA3's poses are already good)")
    parser.add_argument("--from-stage", choices=STAGES, default=None, help="Start here; earlier outputs must already exist")
    parser.add_argument("--only", default=None, help="Comma-separated stages to run instead of the full list")
    parser.add_argument("--force-geometry", action="store_true", help="Recompute DA3 even if its cache exists (needed after changing the photos)")
    parser.add_argument("--da3-attention-chunk", type=int, default=0, help="DA3 attention in blocks of this many query tokens (0 = off); lets many photos fit on one GPU, e.g. 2048")
    parser.add_argument("--reuse-meshes", action="store_true", help="Keep existing meshes (only valid if the object list did not change)")
    parser.add_argument("--sam3d-python", default=str(Path.home() / "micromamba" / "envs" / "sam3d-objects" / "bin" / "python"), help="Python of the SAM 3D Objects environment")
    parser.add_argument("--sam3d-root", default=str(Path.home() / "sam3d" / "sam-3d-objects"), help="SAM 3D Objects checkout with checkpoints/hf")
    parser.add_argument("--splat-python", default=str(ROOT / ".venv-splat" / "bin" / "python"), help="Python of the environment with gsplat (see README, Environments)")
    parser.add_argument("--no-splat", action="store_true", help="Skip the Gaussian-splat background; the editor shows the room as a point cloud")
    parser.add_argument("--editor-name", default=None, help="Scene name in the editor (default: the scene folder name)")
    parser.add_argument("--title", default=None, help="Title shown in the editor")
    parser.add_argument("--editor-max-triangles", type=int, default=30_000, help="Triangles per mesh in the editor bundle")
    parser.add_argument("--editor-max-points", type=int, default=2_500_000, help="Room points in the editor bundle")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands and exit")
    args = parser.parse_args()

    stages = STAGES
    if args.only:
        stages = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            parser.error(f"unknown stages {unknown}; choose from {STAGES}")
    elif args.from_stage:
        stages = STAGES[STAGES.index(args.from_stage):]
    uses_inventory = not args.objects and ("inventory" in stages or "masks" in stages)
    if uses_inventory and "inventory" not in stages and not inventory_path(args).exists():
        parser.error(f"--objects is required: no {INVENTORY_NAME} at {inventory_path(args)} and the inventory stage is not in the run")
    has_key = bool(os.environ.get("OPENAI_API_KEY")) or Path("~/.openai_api_key").expanduser().exists()
    needs_vlm_call = uses_inventory and "inventory" in stages and (args.force_inventory or not inventory_path(args).exists())
    if needs_vlm_call and not args.dry_run and not has_key:
        parser.error("the inventory stage needs an OpenAI key: set OPENAI_API_KEY or write it to ~/.openai_api_key (or pass --objects)")
    has_inventory = (uses_inventory and "inventory" in stages) or inventory_path(args).exists()
    # Box fallback is on whenever there is an inventory and a key to do it with.
    args.box_fallback = "masks" in stages and not args.no_box_fallback and has_inventory and (has_key or args.dry_run)
    if "masks" in stages and has_inventory and not args.no_box_fallback and not args.box_fallback:
        print("[RoomFit] masks: no OpenAI key, so no box fallback (text prompts only)", flush=True)
    if "mesh" in stages and not args.dry_run and not Path(args.sam3d_python).exists():
        parser.error(f"SAM 3D environment python not found: {args.sam3d_python} (see --sam3d-python)")

    data = data_root(args) / args.scene
    images = sorted(p for p in data.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES) if data.exists() else []
    if "geometry" in stages and len(images) < 2:
        parser.error(f"Put at least two photos directly in {data}")

    plan = [(stage, stage_command(stage, args)) for stage in stages]
    if args.dry_run:
        for stage, command in plan:
            print(f"# {stage}" + ("" if command else f"  (skipped: {SKIP_REASONS.get(stage, 'not applicable')})"))
            if command:
                print(stage_python(stage, args), " ".join(f"'{c}'" if " " in c or "," in c else c for c in command))
        return

    run_dir = ROOT / "runs" / f"{Path(args.scene).name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir.mkdir(parents=True)
    record = {"scene": args.scene, "photos": len(images), "objects": args.objects, "objects_source": "cli" if args.objects else "vlm_inventory", "vlm_model": None if args.objects else args.vlm_model, "box_fallback": bool(args.box_fallback), "recipe": RECIPE, "stages": [], "status": "running", "python": sys.executable}
    save = lambda: (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")  # noqa: E731
    save()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["ROOMFIT_DATA_ROOT"] = str(data_root(args))
    print(f"[RoomFit] {args.scene}: {len(images)} photos; stages: {', '.join(s for s, c in plan if c)}  (logs in {run_dir})", flush=True)

    def run_stage(stage: str, command: list[str], log_name: str) -> None:
        full = [stage_python(stage, args), "-u", str(PIPELINE / command[0]), *command[1:]]
        start = time.monotonic()
        print(f"[RoomFit] {log_name}: started {datetime.now().strftime('%H:%M:%S')}", flush=True)
        with (run_dir / f"{log_name}.log").open("w") as log:
            log.write("COMMAND: " + " ".join(full) + "\n\n")
            log.flush()
            result = subprocess.run(full, cwd=PIPELINE, env=stage_environment(stage, args, env), stdout=log, stderr=subprocess.STDOUT)
        seconds = round(time.monotonic() - start, 1)
        record["stages"].append({"name": log_name, "command": full, "returncode": result.returncode, "seconds": seconds})
        print(f"[RoomFit] {log_name}: exit {result.returncode} after {seconds} s", flush=True)
        if result.returncode:
            record["status"] = f"failed at {log_name}"
            save()
            print(f"[RoomFit] see {run_dir / (log_name + '.log')}", file=sys.stderr)
            raise SystemExit(result.returncode)
        save()

    for stage, command in plan:
        if command is None:
            print(f"[RoomFit] {stage}: skipped ({SKIP_REASONS.get(stage, 'not applicable')})", flush=True)
            record["stages"].append({"name": stage, "skipped": True})
            save()
            continue
        if stage == "masks" and uses_inventory:
            # The inventory stage (this run or an earlier one) decides the SAM3 prompts.
            inventory = load_inventory(args)
            args.objects = inventory["objects_arg"]
            args.expected_counts = ",".join(f"{o['slug']}={o['expected_count']}" for o in inventory["objects"] if o.get("expected_count"))
            record["objects"] = args.objects
            print(f"[RoomFit] masks: --objects \"{args.objects}\" (from {INVENTORY_NAME}, {inventory.get('model')})", flush=True)
            command = stage_command("masks", args)
        run_stage(stage, command, stage)
        if stage == "masks" and uses_inventory:
            missing = check_masks_against_inventory(args, inventory, run_dir / "masks.log")
            if missing and not args.no_inventory_retry and has_key:
                print(f"[RoomFit] masks: SAM3 found no mask in any photo for {missing}; asking the VLM for new wording", flush=True)
                run_stage("inventory", ["propose_object_prompts.py", "--dataset", args.scene, "--model", args.vlm_model, "--image-size", str(args.vlm_image_size), *hint_args(args), "--rephrase", ",".join(missing)], "inventory-rephrase")
                inventory = load_inventory(args)
                if inventory["objects_arg"] != args.objects:
                    args.objects = inventory["objects_arg"]
                    record["objects"] = args.objects
                    print(f"[RoomFit] masks (retry): --objects \"{args.objects}\"", flush=True)
                    # The masks stage writes into objects/ without clearing it, so the first pass's folders would linger.
                    shutil.rmtree(data / "mv_object_segments" / "objects", ignore_errors=True)
                    run_stage("masks", stage_command("masks", args), "masks-retry")
                    check_masks_against_inventory(args, inventory, run_dir / "masks-retry.log")
                else:
                    print("[RoomFit] masks: the VLM had no alternative wording; keeping the first result", flush=True)
    record["status"] = "done"
    save()
    print(f"[RoomFit] done: {run_dir / 'run.json'}")
    if "editor" in stages:
        print(f"[RoomFit] open the room with:  python serve_editor.py --scene {args.editor_name or Path(args.scene).name}")


def sam3_mask_counts(log_path: Path) -> dict[str, tuple[int, int]]:
    """Per prompt text, (kept masks summed over photos, photos with at least one mask) from a masks log."""
    counts: dict[str, tuple[int, int]] = {}
    current = None
    if not log_path.exists():
        return counts
    for line in log_path.read_text(errors="replace").splitlines():
        head = line.strip()
        if head.startswith("[SAM3] Prompt '") and head.endswith("'"):
            current = head[len("[SAM3] Prompt '"):-1]
            counts.setdefault(current, (0, 0))
        elif current and head.startswith("view ") and "kept masks" in head:
            kept = int(head.split(":")[1].split()[0])
            masks, views = counts[current]
            counts[current] = (masks + kept, views + (1 if kept else 0))
        elif head.startswith("[") and not head.startswith("[SAM3]"):
            current = None
    return counts


def check_masks_against_inventory(args: argparse.Namespace, inventory: dict, masks_log: Path | None = None) -> list[str]:
    """Compare what SAM3 found per prompt with the VLM's estimate. Returns the slugs whose prompt
    produced no mask in any photo (a wording problem); masks filtered out later are only reported."""
    manifest_path = data_root(args) / args.scene / "mv_object_segments" / "manifest.json"
    if not manifest_path.exists():
        return []
    counts: dict[str, int] = {}
    for obj in json.loads(manifest_path.read_text()).get("objects", []):
        counts[obj["prompt"]] = counts.get(obj["prompt"], 0) + 1
    masks = sam3_mask_counts(masks_log) if masks_log else {}
    missing: list[str] = []
    for obj in inventory["objects"]:
        found, expected = counts.get(obj["slug"], 0), obj.get("expected_count", 0)
        kept, views = masks.get(obj["sam3_prompt"], (None, None))
        note = ""
        if found == 0 and kept:
            note = f"  <- {kept} mask(s) in {views} photo(s) but no object survived the filters (small, far or single-photo)"
        elif found == 0:
            note = "  <- no mask in any photo"
            missing.append(obj["slug"])
        elif expected and found > 2 * expected:
            note = "  <- many more than expected (prompt also matches other objects, or split)"
        elif expected and found < expected:
            note = "  <- fewer than expected"
        print(f"[RoomFit] masks: {obj['slug']:18s} '{obj['sam3_prompt']}': {found} object(s), VLM expected {expected}{note}", flush=True)
    return missing


if __name__ == "__main__":
    main()
