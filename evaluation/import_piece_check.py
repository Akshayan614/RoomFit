#!/usr/bin/env python3
"""Iteration 7 check: what each step of pipeline/import_piece.py does to a mesh file "as found".

The five hallway chairs have tape measurements and raw SAM 3D Objects meshes (arbitrary units,
pivot at the centre of the mesh). Each raw mesh is written out four ways a file can arrive:

    as_is       the generator's own output
    turned_30   turned 30 degrees about the vertical
    z_up        Z-up, the usual OBJ / PLY convention
    cm_offset   in centimetres, with the pivot somewhere else

and prepared with the steps switched on one at a time. Reported per version: height error against
tape, how far the base ends up from the floor, and how much larger the editor's box around the
piece is than the smallest box that holds its footprint.

    python evaluation/import_piece_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from export_editor_scene import load_object_mesh  # noqa: E402
from import_piece import footprint_heading, prepare  # noqa: E402


def rot_y(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


Y_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)   # a Y-up mesh written Z-up
VARIANTS = {
    "as_is": (lambda v: v, "y"),
    "turned_30": (lambda v: v @ rot_y(30).T, "y"),
    "z_up": (lambda v: v @ Y_TO_Z_UP.T, "z"),
    "cm_offset": (lambda v: v * 100.0 + np.array([200.0, 100.0, -300.0]), "y"),
}
# name -> (tell it the up axis, scale from the typed height, pivot at the base, heading)
VERSIONS = {
    "0: file as it is": dict(up=False, scale=False, rebase=False, heading=False),
    "1: + up axis": dict(up=True, scale=False, rebase=False, heading=False),
    "2: + typed height": dict(up=True, scale=True, rebase=False, heading=False),
    "3: + pivot at base": dict(up=True, scale=True, rebase=True, heading=False),
    "4: + heading": dict(up=True, scale=True, rebase=True, heading=True),
}


def tight_area(xz: np.ndarray) -> float:
    angle = footprint_heading(xz)
    c, s = np.cos(-angle), np.sin(-angle)
    turned = xz @ np.array([[c, -s], [s, c]]).T
    return float(np.ptp(turned[:, 0]) * np.ptp(turned[:, 1]))


def main() -> None:
    segments = ROOT / "data" / "hallway" / "mv_object_segments"
    tape = json.loads((segments / "metric_alignment" / "measured_dimensions.json").read_text())["objects"]
    rows: dict[str, list[dict]] = {name: [] for name in VERSIONS}
    widths = []
    for name in sorted(tape):
        vertices, _, _ = load_object_mesh(segments / "objects" / name / "sam3d" / "mesh.glb")
        rng = np.random.default_rng(0)
        vertices = vertices[rng.choice(len(vertices), min(len(vertices), 40_000), replace=False)]
        for variant, (make, up) in VARIANTS.items():
            found = make(vertices)
            for version, on in VERSIONS.items():
                out, _ = prepare(found, up=up if on["up"] else "y", dimension="height" if on["scale"] else None, value_m=tape[name]["height_m"] if on["scale"] else None, align_heading=on["heading"], rebase=on["rebase"])
                extent = np.ptp(out, axis=0)
                rows[version].append({
                    "object": name, "variant": variant,
                    "height_error": abs(extent[1] - tape[name]["height_m"]) / tape[name]["height_m"],
                    "base_offset_m": abs(float(out[:, 1].min())),
                    "pivot_offset_m": float(np.hypot((out[:, 0].min() + out[:, 0].max()) / 2, (out[:, 2].min() + out[:, 2].max()) / 2)),
                    "box_inflation": float(extent[0] * extent[2]) / tight_area(out[:, [0, 2]]) - 1.0,
                })
            if variant == "as_is":
                final, _ = prepare(found, up=up, dimension="height", value_m=tape[name]["height_m"])
                extent = np.ptp(final, axis=0)
                widths.append({"object": name, "width_m": float(max(extent[0], extent[2])), "tape_width_m": tape[name]["width_m"], "error": float(max(extent[0], extent[2]) / tape[name]["width_m"] - 1.0)})

    print(f"{len(tape)} chairs x {len(VARIANTS)} file variants = {len(rows['0: file as it is'])} files\n")
    print(f"{'version':22s} {'height error':>14s} {'base off floor':>16s} {'pivot off centre':>18s} {'box larger than tight':>22s}")
    summary = {}
    for version, items in rows.items():
        mean = lambda key: float(np.mean([item[key] for item in items]))  # noqa: E731
        worst = lambda key: float(np.max([item[key] for item in items]))  # noqa: E731
        summary[version] = {key: {"mean": mean(key), "max": worst(key)} for key in ("height_error", "base_offset_m", "pivot_offset_m", "box_inflation")}
        print(f"{version:22s} {mean('height_error') * 100:9.1f}% mean {mean('base_offset_m') * 100:10.1f} cm mean {mean('pivot_offset_m') * 100:12.1f} cm mean {mean('box_inflation') * 100:11.1f}% mean ({worst('box_inflation') * 100:.0f}% max)")
    print("\nWidth after scaling by the typed (tape) height, against the tape width:")
    for item in widths:
        print(f"  {item['object']}: {item['width_m']:.3f} m vs {item['tape_width_m']:.3f} m  ({item['error'] * 100:+.1f}%)")
    print(f"  mean absolute width error {np.mean([abs(item['error']) for item in widths]) * 100:.1f}%")
    out = ROOT / "evaluation" / "results" / "import_piece_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "widths": widths, "rows": rows}, indent=1) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
