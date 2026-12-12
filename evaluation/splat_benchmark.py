#!/usr/bin/env python3
"""Collect the splat benchmark: one row per method from the metrics.json each run wrote.

Every run is `pipeline/train_background_splat.py` on the same photos with the same held-out photos,
furniture masks and clean-up; the rows differ in how the Gaussians are made (see README, "Benchmark").

    python evaluation/splat_benchmark.py <segments folder> --output evaluation/results/splat_benchmark.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = [  # tag of the run, label in the tables
    ("points", "Point cloud, as the editor draws it"),
    ("initonly", "DA3 points as Gaussians, no training"),
    ("da3gs", "DA3 feed-forward Gaussians (its Gaussian head, no training)"),
    ("plain3dgs", "3DGS, standard recipe, 30,000 steps"),
    ("plain2dgs", "2DGS, standard recipe, 30,000 steps"),
    ("first", "Iteration-5 first recipe (3D Gaussians, depth loss, shape limits, 7,000 steps)"),
    ("v2", "+ cameras and colour learned, flat Gaussians, 20,000 steps"),
    ("final", "+ planes: final recipe"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("segments", help="<data>/<dataset>/mv_object_segments")
    parser.add_argument("--tests", default="bench_near,bench_gap")
    parser.add_argument("--output", default=None)
    cli = parser.parse_args()
    result = {}
    for test in cli.tests.split(","):
        runs = {path.parent.name.split("_", 2)[-1]: json.loads(path.read_text()) for path in sorted((Path(cli.segments) / test).glob("holdout_*/metrics.json"))}
        if not runs:
            continue
        # The point-cloud row is scored from the scene's own cameras: take it from a run that used them (not an external splat).
        any_run = next((run for tag, run in runs.items() if tag != "da3gs"), next(iter(runs.values())))
        table = {"held_out_views": any_run["holdout_views"], "photos_trained_on": len(any_run["train_views"]), "rows": []}
        for tag, label in ROWS:
            source = any_run if tag == "points" else runs.get(tag)
            if source is None:
                continue
            summary = source["summary"]
            given = summary["points" if tag == "points" else "splat"]
            fitted = None if tag == "points" else summary.get("splat_aligned")
            flat = None if tag == "points" else source.get("flat_surfaces")
            table["rows"].append({
                "tag": tag, "method": label,
                "psnr": round(given["psnr"], 2), "ssim": round(given["ssim"], 3), "lpips": None if given.get("lpips") is None else round(given["lpips"], 3),
                "fitted_psnr": fitted and round(fitted["psnr"], 2), "fitted_ssim": fitted and round(fitted["ssim"], 3), "fitted_lpips": fitted and fitted.get("lpips") and round(fitted["lpips"], 3),
                "empty_room_pixels": round(given["empty_room_pixels"], 4),
                "median_distance_to_plane_cm": flat and round(flat["median_distance_cm"], 2), "rms_distance_to_plane_cm": flat and round(flat["rms_distance_cm"], 2),
                "normals_within_20deg": flat and round(flat["normals_within_20deg"], 3),
                "gaussians": None if tag == "points" else source["final_gaussians"], "steps": None if tag == "points" else source["steps"],
                "train_seconds": None if tag == "points" else source["train_seconds"],
            })
        result[test] = table
        print(f"\n{test}: {table['photos_trained_on']} photos trained on, held out {table['held_out_views']}")
        print(f"{'method':78s} {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} | fitted {'PSNR':>6s} {'SSIM':>6s} {'LPIPS':>6s} | plane cm  normals  Gaussians")
        for row in table["rows"]:
            show = lambda value, form: "     –" if value is None else format(value, form)  # noqa: E731
            print(f"{row['method']:78s} {row['psnr']:6.2f} {row['ssim']:6.3f} {show(row['lpips'], '6.3f')} |        {show(row['fitted_psnr'], '6.2f')} {show(row['fitted_ssim'], '6.3f')} {show(row['fitted_lpips'], '6.3f')} |"
                  f" {show(row['median_distance_to_plane_cm'], '6.2f')}   {show(row['normals_within_20deg'], '6.3f')}  {show(row['gaussians'], '9,d')}")
    if cli.output:
        Path(cli.output).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
