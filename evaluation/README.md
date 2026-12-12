# Evaluation scripts

The numbers in the final report for iterations 5 to 7 come from these.

| Script | What it measures | Needs |
|---|---|---|
| `pipeline/train_background_splat.py --holdout-every 6` | Splat against the point cloud on held-out photos; `--init-only`, `--depth-weight 0`, `--keep-objects`, `--no-mesh-masks --no-geometric-masks`, `--max-axis-ratio 0`, `--surface-distance 0.1` are the ablations | GPU, splat environment |
| `pipeline/train_background_splat.py --output-name bench_near\|bench_gap` | The splat benchmark: every method on the same photos, cameras, masks and clean-up, scored on held-out photos (near test and gap test; commands in the main README, "The final splat"). `--planes`, `--fill-hidden`, `--surfels`, `--pose-opt`, `--exposure-opt`, `--sh-degree`, `--opacity-reset` select the recipe; `--external-splat` scores Gaussians made elsewhere | GPU, splat environment, `perch_room_dense` |
| `da3_gaussians.py` | DA3's own feed-forward Gaussians (its Gaussian head) on the training photos, with the held-out photos forwarded for their cameras only; scored with `--external-splat` | DA3 environment |
| `splat_benchmark.py` | Collects the benchmark runs into one table, `results/splat_benchmark.json` | the runs above |
| `import_piece_check.py` | What each step of the piece importer does to 20 test files made from the five hallway chairs' raw SAM 3D meshes; width against tape when the height is typed | `data/hallway` |
| `browser/editor_bench.mjs` | Editor load time, frame rate, bundle sizes, and behaviour checks (move, undo, carried pieces, duplicate, remove) | running `serve_editor.py`, Chrome |
| `browser/fit_eval.mjs`, `browser/fit_free.mjs` | The fit check: pieces where they were captured, walls, and the floor under each photo position; first version (`box`) against the current one (`surface`) | same |
| `browser/fit_count.mjs` | How many poses of the Pennovation sofa fit in the meeting room (5 cm and 10 cm grids, two headings) | same |
| `browser/add_flow.mjs` | Add piece end to end: from another scene, from a file, undo, redo, save, reload | same |

The browser scripts drive headless Chrome with puppeteer-core:

```bash
cd evaluation/browser && npm install puppeteer-core
python ../../serve_editor.py --port 8791 --no-browser &
node editor_bench.mjs 8791 ../results/editor_bench.json hallway meeting_room pennovation_floor
node fit_eval.mjs 8791 ../results/fit_eval.json hallway meeting_room pennovation_floor
```

Results from the runs reported are in `results/`. `results/meeting_room_points_first_final.jpg`
and `results/hallway_points_first_final.jpg` are the editor with the point cloud, the first
splat and the final splat from the same viewpoints.
