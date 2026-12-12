# RoomFit

RoomFit turns phone photos of a room into an editable, true-scale 3D copy of it. Every
piece of furniture becomes its own mesh at its real size, standing where it stands, and
the browser editor lets you move, turn, duplicate and remove pieces to plan a layout, and
add pieces that are not in the room to see whether they fit. The room behind the furniture
is a Gaussian splat trained from the same photos.

CIS 5810 final project, Fall 2026 (Group 57, Akshayan Nagarajah).

```
photos ──► roomfit.py ──► scenes/<name>/ ──► serve_editor.py ──► edit the room in a browser
```

## Quick start

Open a scene that is already built (no GPU needed):

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-editor.txt   # once; open3d 0.18 needs Python 3.11 or older
.venv/bin/python serve_editor.py --scene meeting_room
```

Build a scene from photos (needs a GPU machine; see "Environments"):

```bash
mkdir -p data/my_room && cp /path/to/photos/*.jpg data/my_room/
python roomfit.py --scene my_room          # all stages, about 11 minutes for 7 photos on one V100
python serve_editor.py --scene my_room
```

Nothing is typed about the room: a vision-language model lists the objects. To type the
list yourself, pass `--objects chair` (or `"plant=plant with pot,table"`).

## The pipeline

`roomfit.py` runs the stages in order, each in its own process, so one GPU holds one model
at a time. Each stage writes files the next one reads, so any stage can be rerun alone
(`--only place,scene,editor`, `--from-stage masks`, `--dry-run` to print the commands).

| Stage | What it does | Script in `pipeline/` |
|---|---|---|
| `geometry` | Depth Anything 3 on all photos together: depth, confidence, cameras, room point cloud | `generate_mv_object_segments.py --stage da3` |
| `inventory` | A VLM lists each kind of object: a short SAM3 prompt, expected count, floor or table | `propose_object_prompts.py` |
| `poses` | Optional (`--refine-poses`): ICP refinement of DA3's camera poses | `refine_da3_poses.py` |
| `masks` | SAM3 masks per prompt and photo; masks within 0.3 m across photos become one object; one point cloud per object. Where text finds nothing, the VLM supplies a box | `generate_mv_object_segments.py --stage crops` |
| `mesh` | SAM 3D Objects: one mesh per object from its best photo, mask and DA3 depth | `generate_sam3d_meshes.py` |
| `register` | Per-object ICP so an object's copies from different photos stack (`--no-register` skips) | `register_object_views.py` |
| `place` | RANSAC floor, leveled frame, metric scale (floor-to-top candidate), yaw and position fit; tabletop objects rest on their table | `align_metric_object_meshes.py` |
| `scene` | Leveled scene GLB: room cloud with each object replaced by its mesh | `export_hybrid_scene_glb.py` |
| `splat` | Gaussian splat of the room without its furniture, from the same photos, DA3 cameras and DA3 depth. Skipped when there is no splat environment (`--no-splat` also skips it) | `train_background_splat.py` |
| `measure` | Tape-measure comparison table, if `measured_dimensions.json` exists | `measure_object_dimensions.py` |
| `editor` | Bundle for the browser editor, in `scenes/<name>/` | `export_editor_scene.py` |

The thresholds are one fixed recipe (`RECIPE` in `roomfit.py`), the same for every scene.

Useful flags: `--rest-on-supports table,cabinet` (small objects rest on those meshes),
`--da3-attention-chunk 2048` (many photos on one GPU), `--reuse-meshes`, `--no-box-fallback`,
`--data-root DIR` (scene folders somewhere else).

## The editor

`serve_editor.py` serves the page at http://127.0.0.1:8765 and saves layouts to
`scenes/<name>/layout.json`. Everything is local.

| Action | How |
|---|---|
| Select a piece | Click it, or click its name in the list |
| Move | Drag the selected piece; it slides along the floor. Arrow keys nudge 5 cm |
| Turn | Drag the round handle, or Shift+drag. `Q` / `E` turn 15°. Alt snaps to 15° |
| Remove, duplicate, hide | `Del`, `D`, `H`. Removed pieces can be restored from the list |
| Undo, redo | Cmd/Ctrl+Z, Shift+Cmd/Ctrl+Z |
| Measure | `M`, then click two points. `C` clears |
| Views | `1` overview, `T` top (floor plan). Click an input photo to stand where it was taken |
| Compare | `O` switches between the room as captured and your layout |
| Add a piece | `A` or Add piece: pick a piece from another scene, or import a mesh file with one real dimension; then click the floor. `Q` / `E` turn it while placing, Esc cancels |
| Room background | `B` switches between the Gaussian splat and the point cloud (Display has both, and "Hide walls seen from behind, and streaks") |
| Save, export | Save layout (Cmd/Ctrl+S); Export GLB downloads the edited furniture as one file |

Things on a table move with the table. A piece moved off a table drops to the floor, and
one moved over a table or seat rests on it (Display > "Rest pieces on what is under them").
The inspector shows each piece's width, depth and height, and answers whether it fits where
it stands: it warns when its bounding box overlaps another piece, when it runs into a wall
or a fixed part of the room, and when it stands outside the floor the photos saw; otherwise
it gives the clearance to the nearest wall and the nearest piece.

### Adding a piece that is not in the room

A piece can come from two places. Any piece of any other scene already has its real size,
so it is placed as it is. Any mesh file (`.glb`, `.gltf`, `.obj`, `.ply`, `.stl`), for
example the output of an image-to-3D model or a retailer's model, is imported with one real
dimension typed in (the height on a product page): the importer turns the file's up axis to
+Y, turns the piece so its footprint is axis-aligned, scales it, puts its pivot at the
centre of its base and thins it to 30,000 triangles. Imported pieces are stored in
`library/` and can be placed in every room. From the command line:

```bash
python pipeline/import_piece.py sofa.glb --height 0.84 --label "Store sofa" --kind sofa
```

Added pieces are saved in the layout (`scenes/<name>/layout.json`) with where their mesh
comes from, and are included in Export GLB.

A scene bundle is `scene.json` (pieces with position, yaw and size; bounds; cameras),
`points.bin` (room cloud), `meshes.bin` (one thinned mesh per piece), `splat.bin` (the room
splat, when the splat stage has run) and a few photos. Each
mesh is stored about a pivot at the centre of its base, so a pose is one position and one
angle: `world = Ry(yaw) · local + position`, in metres, +Y up, floor at 0.

## Results

Hallway, 7 photos, 5 chairs, run end to end from this folder on one Tesla V100
(`runs/cluster/hallway-20261206T150102Z`): 515 s in total.

| Stage | geometry | inventory | masks | mesh | register | place | scene | editor |
|---|---|---|---|---|---|---|---|---|
| Seconds | 35 | 20 | 148 | 170 | 7 | 105 | 8 | 22 |

The VLM returned one prompt, `chair`, and the pipeline built exactly 5 chairs. Against a
tape measure (every chair is 0.914 m tall):

| Chair | Mesh height | Error | Base above floor |
|---|---|---|---|
| chair_001 | 0.910 m | -0.5% | +0.8 cm |
| chair_002 | 0.827 m | -9.6% | +1.0 cm |
| chair_003 (one photo, no legs in its cloud) | 0.897 m | -1.9% | -0.5 cm |
| chair_004 | 0.851 m | -7.0% | -3.2 cm |
| chair_005 | 0.868 m | -5.1% | +0.2 cm |

Mean height error is 4.8%, every chair inside the 10% target. Widths are worse: the
largest horizontal dimension is 15 to 42% over tape (mean 28%), because one uniform scale
is set from height and SAM 3D's proportions are not exact. Full table:
`data/hallway/mv_object_segments/metric_alignment/dimension_table.md`.

### The room as a Gaussian splat

The splat stage trains 7,000 steps of 3D Gaussian splatting (gsplat) on the photos with the
furniture masked out, starting from DA3's points and using DA3's cameras and depth. Scored
on room pixels (furniture excluded) against the photos, with the point cloud drawn the way
the editor draws it as the baseline:

| Scene | Scored on | Point cloud PSNR / SSIM | Splat PSNR / SSIM | Room pixels left empty | Training |
|---|---|---|---|---|---|
| Meeting room, 36 frames | 6 held-out frames | 14.1 dB / 0.54 | 20.5 dB / 0.73 | 8.6% -> 1.3% | 147 s |
| Meeting room, 36 frames | 8 training frames | 15.3 dB / 0.62 | 26.1 dB / 0.92 | 3.7% -> 0.0% | 137 s |
| Hallway, 7 photos | 7 training photos | 11.8 dB / 0.54 | 24.8 dB / 0.95 | 18.1% -> 1.7% | 140 s |

Each run writes `data/<scene>/mv_object_segments/background_splat/` (`splat.npz`,
`metrics.json`, and `renders/` with photo, point cloud and splat side by side). With seven
wide-baseline photos (the hallway) most Gaussians are seen by one photo only, so the splat
is faithful from the photographed viewpoints and breaks up away from them; the editor fades
Gaussians that are seen edge-on.

#### The final splat: more frames, corrected cameras, flat Gaussians on planes

The first splat did not hold up in the editor. From above, walls and floor were covered in
streaks, and from the photo positions the walls were smeared. Measured on the meeting room:
each wall and the floor was a slab of Gaussians 6 to 10 cm thick (DA3's depth maps disagree
by that much), only 10% of the Gaussians lay in the surface they belong to, the 36 photos
were 36 to 47 video frames apart, and DA3's cameras were a few centimetres off. The final
recipe answers each:

```bash
# 1. (when there is a video) 114 more sharp frames; the 36 the scene was built from stay first
python pipeline/extract_video_frames.py --video room.mp4 --output data/perch_room_dense --count 150 --keep data/perch_room_new_vlm
# 2. DA3 on all 150, then moved into the frame of the 36-photo reconstruction
python pipeline/generate_mv_object_segments.py --dataset perch_room_dense --stage da3 --da3-attention-chunk 256
python pipeline/extend_da3_views.py --dataset perch_room_new_vlm --dense perch_room_dense
# 3. the splat
python pipeline/train_background_splat.py --dataset perch_room_new_vlm --da3-dataset perch_room_dense \
    --steps 20000 --pose-opt --pose-lr 5e-4 --exposure-opt --surfels --planes --fill-hidden --tag v4
# a scene with photos only (the hallway): step 3 alone
python pipeline/train_background_splat.py --dataset hallway \
    --steps 7000 --pose-opt --pose-lr 5e-4 --exposure-opt --surfels --planes --fill-hidden --tag v4
```

| Flag | What it does |
|---|---|
| `--pose-opt`, `--exposure-opt` | A small correction per camera and a colour gain and offset per photo are learned with the splat (cameras move 2.3 cm and 0.55° on average in the meeting room) |
| `--surfels` | Flat Gaussians (2D Gaussian splatting in gsplat): a disc with an exact normal |
| `--planes` | RANSAC finds the room's large flat surfaces in DA3's points (10 in the meeting room, 7 in the hallway). A Gaussian that starts within `--plane-band` (10 cm) of one is kept within `--plane-slab` (3 cm) of it and turned to its normal after every step |
| `--fill-hidden` | Gaps on a plane that no training photo could have seen (floor under a table, wall behind a cabinet) are filled with Gaussians coloured by inpainting from the gap's border: 9.3 m² in the meeting room, 5.2 m² in the hallway. Gaps some photo did see are left as trained |

`roomfit.py` still runs the first recipe (7,000 steps, no flags) in its `splat` stage; the
commands above are run by hand and their output is given to the editor stage with `--splat`.

**Benchmark.** `evaluation/splat_benchmark.py` collects a comparison of every recipe against
the point cloud, DA3's own feed-forward Gaussians (`evaluation/da3_gaussians.py`) and
standard 3DGS and 2DGS on photos left out of training (`--output-name bench_near|bench_gap`;
see `evaluation/README.md`).

The splats in the editor, trained on all photos and scored on training photos:

| Scene | First splat PSNR / SSIM | Final splat PSNR / SSIM | Behind furniture filled | Gaussians | Training |
|---|---|---|---|---|---|
| Meeting room (36 photos + 114 frames) | 26.1 dB / 0.92 (8 of 36) | 25.7 dB / 0.90 (8 of 150) | 72% -> 92% | 875,223 -> 1,072,460 | 137 s -> 1,349 s |
| Hallway (7 photos) | 24.8 dB / 0.95 | 27.0 dB / 0.97 | 81% -> 94% | 654,899 -> 708,394 | 140 s -> 330 s |

The meeting-room pair is not scored on the same photos; the like-for-like comparison is the
benchmark. Without planes the same recipe scores 26.8 dB on those eight photos: holding
Gaussians on planes costs about 1 dB from the photo positions and is what makes the room
readable from above. Side by side in the editor (point cloud, first splat, final splat):
`evaluation/results/meeting_room_points_first_final.jpg` and
`evaluation/results/hallway_points_first_final.jpg`; `scenes/meeting_room_first_splat` and
`scenes/hallway_first_splat` keep the first splats for comparison.

The editor's "Hide walls seen from behind, and streaks" switch also cuts away splat that is
nearer the camera than 0.7 of the distance to the point the camera orbits. With the final
splat the editor draws the meeting room at 33 frames per second (45 with the first) and the
hallway at 60.

Scenes in `scenes/`:

| Scene | Photos | Pieces | Room background | Source |
|---|---|---|---|---|
| `hallway` | 7 | 5 | final splat, 708,394 Gaussians | Built end to end by `roomfit.py` in this folder; splat retrained with the final recipe |
| `meeting_room` | 36 + 114 for the splat | 43 | final splat, 1,072,460 Gaussians | Editor and splat stages, on the earlier reconstruction (11 objects removed by hand there) |
| `pennovation_floor` | 154 | 125 | point cloud | Editor stage only, on the earlier reconstruction (hand fixes there) |
| `meeting_room_first_splat` | 36 | 43 | first splat, 875,223 Gaussians | `meeting_room` with the first splat, for comparison |
| `hallway_first_splat` | 7 | 5 | first splat, 654,899 Gaussians | `hallway` with the first splat, for comparison |

The two larger scenes were reconstructed earlier with the same stages and hand review
(dropping duplicates and fragments); only the `editor` stage was run on them here:

```bash
python pipeline/export_editor_scene.py --dataset perch_room_new_vlm --data-root ~/SceneAnything/data --name meeting_room \
    --splat data/perch_room_new_vlm/mv_object_segments/background_splat/v4/splat.npz
```

## Environments

- **Laptop (editor stage, `serve_editor.py`):** `requirements-editor.txt`. The editor page
  needs only a browser; three.js is vendored in `editor/vendor/`.
- **GPU stages:** the Depth Anything 3 + SAM3 environment runs `roomfit.py` and every stage
  except `mesh` and `splat`; SAM 3D Objects has its own environment (`--sam3d-python`,
  `--sam3d-root`). The inventory stage needs an OpenAI key (`OPENAI_API_KEY` or
  `~/.openai_api_key`).
- **Splat stage:** an environment with gsplat 1.5.3 on top of the same PyTorch, at
  `.venv-splat` (`--splat-python` points elsewhere). gsplat compiles its CUDA code on first
  use, so the environment needs `ninja` and the machine a CUDA toolkit (`CUDA_HOME`, or
  `/usr/local/cuda-*`). `pipeline/setup_splat_env.sh <python of the DA3 environment>` builds
  it without touching that environment.

On kumarlab01:

```bash
cd ~/RoomFit
CUDA_VISIBLE_DEVICES=1 ~/Real2Sim/real2sim/bin/python roomfit.py --scene hallway
```

## Layout

```
roomfit.py            run the pipeline on one scene
serve_editor.py       open the editor
pipeline/             one script per stage, and import_piece.py
editor/               the browser editor (index.html, app.js, splat.js, style.css, vendor/three.js)
data/<scene>/         photos and every stage's outputs
scenes/<name>/        editor bundles and saved layouts
library/              mesh files imported as pieces
evaluation/           scripts and results behind the numbers for the splat, editor and add-piece rounds
report/               the final report and its figures
runs/                 logs and run records
```

## Known limits

- The final splat holds the room's large flat surfaces on planes, which costs about 1 dB
  of PSNR from the photo positions against the same recipe without planes. Anything that is
  not one of those planes (blinds, glass, door frames, clutter) is trained freely and still
  shows streaks from above. Surface that no photo saw is filled with inpainted flat colour,
  visible as a patch when the piece hiding it is moved. Without the splat stage the room is
  a point cloud with holes where furniture hid the wall or floor.
- `roomfit.py`'s `splat` stage still runs the first recipe; the final recipe (more frames,
  `--pose-opt --exposure-opt --surfels --planes --fill-hidden`) is run by hand as above, and
  takes 22 minutes of training for the meeting room against 2.3.
- The fit check knows only what the photos saw: walls and fixtures as room points, pieces
  as boxes. It cannot see behind furniture, and an imported file's width and depth are only
  as good as the mesh's proportions.
- Larger scenes still need hand review: duplicates and single-photo fragments are removed
  before the editor stage.
- Width and depth are less accurate than height (see Results).
- Pieces move along the floor and turn about the vertical axis; they cannot be tilted.

## Credits

Built on Depth Anything 3, SAM3, SAM 3D Objects and three.js. The pipeline stages come
from the SceneAnything multi-view pipeline; the splat stage (on gsplat), the editor stage,
the editor and the piece importer are new here.
