#!/usr/bin/env python3
"""Step 8: compare hand-measured object sizes against the metric-aligned meshes.

Run after the metric alignment stage. The script lists every object the pipeline
detected, asks you for the real object's maximum height and maximum width (as
measured with a tape), and writes a table comparing those numbers with the
metric_aligned mesh of each object.

    python measure_object_dimensions.py --dataset home_plants_v4_eps30

By default this opens a form in your browser. Use `--ui terminal` when there is
no display (for example over SSH), or `--measurements <json>` to rebuild the
table from numbers entered earlier.

Outputs (inside <dataset>/<segments-dir>/metric_alignment/):
    measured_dimensions.json   what you entered, in meters
    dimension_table.html       the comparison table
    dimension_table.md         the same table in Markdown
    dimension_table.csv        the same table as CSV
"""
from __future__ import annotations

import argparse
import os
import csv
import html
import json
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote

import numpy as np
import trimesh

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points

UNIT_TO_METERS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}


# --------------------------------------------------------------------------- #
# Loading pipeline outputs
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def resolve_local_path(raw: str, dataset_dir: Path) -> Path:
    """Map a path recorded on another machine, or before the run folder moved, onto this dataset folder.

    The run folder name is matched anywhere in the path, because local runs can
    sit in group folders (data/best_baseline/<run>, data/experiments/<group>/<run>).
    """
    path = Path(raw)
    if path.exists():
        return path
    marker = f"/{dataset_dir.name}/"
    if marker in raw:
        return dataset_dir / raw.rsplit(marker, 1)[1]
    return path


def axis_to_vector(axis: str) -> np.ndarray:
    sign = -1.0 if axis.startswith("-") else 1.0
    name = axis[1:] if axis.startswith("-") else axis
    vectors = {
        "x": np.array([1.0, 0.0, 0.0]),
        "y": np.array([0.0, 1.0, 0.0]),
        "z": np.array([0.0, 0.0, 1.0]),
    }
    if name not in vectors:
        raise ValueError(f"Unknown axis: {axis}")
    return sign * vectors[name]


def load_mesh_vertices(path: Path) -> np.ndarray:
    loaded = trimesh.load(path, force="scene")
    if isinstance(loaded, trimesh.Scene):
        parts = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geometry = loaded.geometry[geometry_name].copy()
            geometry.apply_transform(transform)
            parts.append(np.asarray(geometry.vertices, dtype=np.float64))
        if not parts:
            raise ValueError(f"No mesh geometry found in {path}")
        return np.concatenate(parts, axis=0)
    return np.asarray(loaded.vertices, dtype=np.float64)


def point_dimensions(points: np.ndarray, up: np.ndarray, trim_percentile: float = 0.0) -> dict[str, float]:
    """Height along the unit vector `up` and yaw-invariant horizontal extents.

    `up` need not be a coordinate axis: object clouds are measured along the
    detected floor normal, because DA3's world axes can be tilted 10-25 degrees
    from vertical when the photos were taken looking down.
    `trim_percentile` drops that fraction from each end of every axis before
    measuring, which keeps a few stray points from inflating a point cloud.
    """
    up = up / np.linalg.norm(up)
    heights = points @ up
    horizontal = points - heights[:, None] * up[None, :]
    horizontal = horizontal - horizontal.mean(axis=0, keepdims=True)
    if len(horizontal) >= 3:
        # Principal axes of the projected points: the two largest lie in the
        # horizontal plane, the third (zero variance) is `up` itself.
        _, basis = np.linalg.eigh(np.cov(horizontal, rowvar=False))
        horizontal = horizontal @ basis[:, 1:]
    else:
        horizontal = horizontal[:, :2]
    low, high = trim_percentile, 100.0 - trim_percentile
    height = float(np.percentile(heights, high) - np.percentile(heights, low))
    extents = np.sort(np.percentile(horizontal, high, axis=0) - np.percentile(horizontal, low, axis=0))
    return {"height": height, "width_min": float(extents[0]), "width_max": float(extents[1])}


def load_support_normals(segments_dir: Path, world_up: np.ndarray) -> dict[str, np.ndarray]:
    """Floor normals from the alignment manifest, oriented to point up."""
    manifest_path = segments_dir / "metric_alignment" / "manifest.json"
    if not manifest_path.exists():
        return {}
    normals = {}
    for plane in load_json(manifest_path).get("support_planes", []):
        normal = np.asarray(plane["normal"], dtype=np.float64)
        if np.dot(normal, world_up) < 0:
            normal = -normal
        normals[plane["name"]] = normal / np.linalg.norm(normal)
    return normals


def load_objects(
    dataset_dir: Path,
    segments_dir: Path,
    object_filter: set[str] | None,
    cloud_kind: str = "clean",
    cloud_trim_percentile: float = 0.0,
) -> list[dict[str, Any]]:
    placements_path = segments_dir / "metric_alignment" / "placements.json"
    if not placements_path.exists():
        raise FileNotFoundError(f"Run align_metric_object_meshes.py first; missing {placements_path}")
    placements = load_json(placements_path)
    mesh_up = axis_to_vector(placements.get("mesh_up_axis", "y"))
    # The object clouds live in DA3 world coordinates; alignment records which
    # axis it treated as up there (DA3 is Y-down, so the correct value is -y).
    # That axis is only roughly vertical, so clouds are measured along the floor
    # plane each object was attached to whenever alignment found one.
    world_up = axis_to_vector(placements.get("world_up_axis", "y"))
    support_normals = load_support_normals(segments_dir, world_up)
    for plane_name, normal in support_normals.items():
        tilt = np.degrees(np.arccos(np.clip(np.dot(normal, world_up), -1.0, 1.0)))
        print(f"[Input] {plane_name}: floor normal is {tilt:.1f} deg from the DA3 up axis; clouds measured along the normal")

    crops_by_name: dict[str, Path] = {}
    segments_manifest = segments_dir / "manifest.json"
    if segments_manifest.exists():
        for item in load_json(segments_manifest).get("objects", []):
            views = item.get("segmented_views") or []
            if views and views[0].get("path"):
                crops_by_name[item["name"]] = resolve_local_path(views[0]["path"], dataset_dir)

    objects = []
    for item in placements.get("objects", []):
        name = item.get("name")
        if not name or (object_filter is not None and name not in object_filter):
            continue
        mesh_path = resolve_local_path(item["aligned_mesh"], dataset_dir)
        if not mesh_path.exists():
            raise FileNotFoundError(f"{name}: metric-aligned mesh not found at {mesh_path}")
        dims = point_dimensions(load_mesh_vertices(mesh_path), mesh_up)

        cloud_path = resolve_local_path(item["point_cloud"], dataset_dir)
        if cloud_kind == "raw":
            cloud_path = cloud_path.with_name("point_cloud_raw.npz")
        cloud_dims = None
        if cloud_path.exists():
            points = np.load(cloud_path)["points"].astype(np.float64)
            if len(points) >= 3:
                cloud_up = support_normals.get(item.get("support_plane"), world_up)
                cloud_dims = point_dimensions(points, cloud_up, cloud_trim_percentile)
        else:
            print(f"[Warn] {name}: {cloud_kind} point cloud not found at {cloud_path}; cloud columns will be empty")

        objects.append(
            {
                "name": name,
                "prompt": item.get("prompt"),
                "aligned_mesh": str(mesh_path),
                "point_cloud": str(cloud_path),
                "crop": str(crops_by_name[name]) if name in crops_by_name else None,
                "mesh": dims,
                "cloud": cloud_dims,
            }
        )
    if not objects:
        raise ValueError(f"No objects found in {placements_path}")
    return objects


# --------------------------------------------------------------------------- #
# Table building
# --------------------------------------------------------------------------- #
def signed_error(mesh_value: float, measured_value: float) -> dict[str, float]:
    delta = mesh_value - measured_value
    return {"delta_m": delta, "percent": 100.0 * delta / measured_value if measured_value > 0 else float("nan")}


def build_rows(objects: list[dict[str, Any]], measurements: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for item in objects:
        measured = measurements.get(item["name"])
        if measured is None:
            continue
        mesh = item["mesh"]
        cloud = item.get("cloud")
        rows.append(
            {
                "object": item["name"],
                "measured_height_m": measured["height_m"],
                "cloud_height_m": None if cloud is None else cloud["height"],
                "cloud_height_error": None if cloud is None else signed_error(cloud["height"], measured["height_m"]),
                "mesh_height_m": mesh["height"],
                "mesh_height_error": signed_error(mesh["height"], measured["height_m"]),
                "measured_width_m": measured["width_m"],
                "cloud_width_min_m": None if cloud is None else cloud["width_min"],
                "cloud_width_max_m": None if cloud is None else cloud["width_max"],
                "cloud_width_error": None if cloud is None else signed_error(cloud["width_max"], measured["width_m"]),
                "mesh_width_min_m": mesh["width_min"],
                "mesh_width_max_m": mesh["width_max"],
                "mesh_width_error": signed_error(mesh["width_max"], measured["width_m"]),
            }
        )
    return rows


def fmt_m(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f} m"


def fmt_dims(low: float | None, high: float | None) -> str:
    return "n/a" if low is None or high is None else f"{low:.3f} × {high:.3f} m"


def fmt_error(error: dict[str, float] | None) -> str:
    return "n/a" if error is None else f"{error['delta_m']:+.3f} m, {error['percent']:+.1f}%"


COLUMNS = [
    "Object",
    "Measured height",
    "Point cloud height",
    "Point cloud height error",
    "Mesh height",
    "Mesh height error",
    "Measured max width",
    "Point cloud horizontal dimensions",
    "Point cloud width error",
    "Mesh horizontal dimensions",
    "Mesh width error",
]
ERROR_COLUMNS = {3, 5, 8, 10}


def row_cells(row: dict[str, Any]) -> list[str]:
    return [
        row["object"],
        fmt_m(row["measured_height_m"]),
        fmt_m(row["cloud_height_m"]),
        fmt_error(row["cloud_height_error"]),
        fmt_m(row["mesh_height_m"]),
        fmt_error(row["mesh_height_error"]),
        fmt_m(row["measured_width_m"]),
        fmt_dims(row["cloud_width_min_m"], row["cloud_width_max_m"]),
        fmt_error(row["cloud_width_error"]),
        fmt_dims(row["mesh_width_min_m"], row["mesh_width_max_m"]),
        fmt_error(row["mesh_width_error"]),
    ]


def table_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row_cells(row)) + " |")
    return "\n".join(lines) + "\n"


def table_html(rows: list[dict[str, Any]], title: str) -> str:
    head = "".join(f"<th>{html.escape(col)}</th>" for col in COLUMNS)
    body = []
    for row in rows:
        cells = row_cells(row)
        rendered = []
        for index, cell in enumerate(cells):
            text = html.escape(cell)
            if index == 0:
                text = f"<code>{text}</code>"
            elif index in ERROR_COLUMNS and ", " in cell:
                delta, percent = cell.split(", ")
                text = f"{html.escape(delta)},<br><b>{html.escape(percent)}</b>"
            rendered.append(f"<td>{text}</td>")
        body.append("<tr>" + "".join(rendered) + "</tr>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  body {{ font-family: Helvetica, Arial, sans-serif; margin: 2rem; color: #111; }}
  h1 {{ text-align: center; font-weight: 400; font-size: 2rem; margin-bottom: 2rem; }}
  table {{ border-collapse: collapse; margin: 0 auto; }}
  th {{ font-size: 0.85rem; padding: 0.6rem 0.8rem; vertical-align: bottom; max-width: 9rem; }}
  td {{ font-size: 1rem; padding: 0.9rem 0.8rem; text-align: center; vertical-align: middle; }}
  td:first-child {{ font-family: Menlo, monospace; font-size: 0.95rem; }}
  tr + tr td {{ border-top: 1px solid #eee; }}
  p.note {{ text-align: center; color: #555; font-size: 0.85rem; margin-top: 2rem; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>
<p class="note">Errors are estimate minus measured. Width errors compare the measured maximum width with the larger horizontal dimension of the point cloud or mesh.</p>
</body></html>
"""


def write_tables(rows: list[dict[str, Any]], output_dir: Path, title: str) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "html": output_dir / "dimension_table.html",
        "md": output_dir / "dimension_table.md",
        "csv": output_dir / "dimension_table.csv",
    }
    paths["html"].write_text(table_html(rows, title), encoding="utf-8")
    paths["md"].write_text(table_markdown(rows), encoding="utf-8")
    with paths["csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow(row_cells(row))
    return paths


# --------------------------------------------------------------------------- #
# Collecting measurements
# --------------------------------------------------------------------------- #
def parse_measurement(raw: str, unit_scale: float) -> float | None:
    raw = raw.strip().replace(",", ".")
    if not raw:
        return None
    value = float(raw)
    if value <= 0:
        raise ValueError("measurements must be positive")
    return round(value * unit_scale, 6)


def collect_terminal(objects: list[dict[str, Any]], units: str) -> dict[str, dict[str, float]]:
    scale = UNIT_TO_METERS[units]
    print(f"Enter the real object's maximum height and maximum width in {units}. Leave blank to skip an object.")
    measurements: dict[str, dict[str, float]] = {}
    for item in objects:
        mesh = item["mesh"]
        print(f"\n{item['name']} (prompt '{item['prompt']}')")
        if item["crop"]:
            print(f"  crop: {item['crop']}")
        print(f"  mesh: height {mesh['height']:.3f} m, horizontal {mesh['width_min']:.3f} × {mesh['width_max']:.3f} m")
        if item.get("cloud"):
            cloud = item["cloud"]
            print(f"  cloud: height {cloud['height']:.3f} m, horizontal {cloud['width_min']:.3f} × {cloud['width_max']:.3f} m")
        while True:
            try:
                height = parse_measurement(input(f"  max height ({units}): "), scale)
                width = parse_measurement(input(f"  max width ({units}): "), scale)
                break
            except ValueError as exc:
                print(f"  invalid value: {exc}")
        if height is None or width is None:
            print("  skipped")
            continue
        measurements[item["name"]] = {"height_m": height, "width_m": width}
    return measurements


FORM_STYLE = """
  body { font-family: Helvetica, Arial, sans-serif; margin: 2rem; color: #111; max-width: 70rem; }
  h1 { font-weight: 400; }
  .obj { display: flex; gap: 1.5rem; align-items: center; border-top: 1px solid #eee; padding: 1rem 0; }
  .obj img { width: 160px; height: 160px; object-fit: contain; background: #f3f3f3; border-radius: 6px; }
  .obj label { display: block; margin: 0.4rem 0; }
  .obj input { width: 7rem; font-size: 1rem; padding: 0.3rem; }
  .mesh { color: #555; font-size: 0.9rem; }
  .units { background: #f3f3f3; border-radius: 6px; padding: 0.6rem 1rem; display: inline-block; margin-bottom: 1rem; }
  .units label { margin-right: 1rem; }
  button { font-size: 1rem; padding: 0.6rem 1.4rem; margin-top: 1.5rem; }
"""

UNIT_LABELS = {"cm": "centimeters", "in": "inches", "m": "meters", "mm": "millimeters"}


def cloud_line(item: dict[str, Any]) -> str:
    cloud = item.get("cloud")
    if not cloud:
        return ""
    return f'<div class="mesh">cloud: height {cloud["height"]:.3f} m, horizontal {cloud["width_min"]:.3f} × {cloud["width_max"]:.3f} m</div>'


def form_html(objects: list[dict[str, Any]], units: str, dataset: str) -> str:
    blocks = []
    for item in objects:
        mesh = item["mesh"]
        image = f'<img src="/crop/{html.escape(item["name"])}" alt="crop">' if item["crop"] else '<div class="noimg"></div>'
        name = html.escape(item["name"])
        blocks.append(
            f"""<div class="obj">{image}<div>
<b>{name}</b> <span class="mesh">(prompt '{html.escape(str(item['prompt']))}')</span>
<div class="mesh">mesh: height {mesh['height']:.3f} m, horizontal {mesh['width_min']:.3f} × {mesh['width_max']:.3f} m</div>
{cloud_line(item)}
<label>max height (<span class="unit">{units}</span>) <input name="{name}.height" type="number" step="any" min="0"></label>
<label>max width (<span class="unit">{units}</span>) <input name="{name}.width" type="number" step="any" min="0"></label>
</div></div>"""
        )
    unit_choices = "".join(
        f'<label><input type="radio" name="units" value="{code}"{" checked" if code == units else ""}> {UNIT_LABELS[code]}</label>'
        for code in ("cm", "in", "m")
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Measure objects: {html.escape(dataset)}</title>
<style>{FORM_STYLE}</style></head><body>
<h1>Measured dimensions for <code>{html.escape(dataset)}</code></h1>
<p>For each object, enter the real object's maximum height and maximum width, measured with a tape.
Leave both boxes empty to skip an object. Values are converted to meters when you submit.</p>
<form method="post" action="/submit">
<div class="units"><b>Units:</b> {unit_choices}</div>
{''.join(blocks)}<button type="submit">Build table</button></form>
<script>
  document.querySelectorAll('input[name="units"]').forEach(function (radio) {{
    radio.addEventListener('change', function () {{
      document.querySelectorAll('.unit').forEach(function (span) {{ span.textContent = radio.value; }});
    }});
  }});
</script>
</body></html>
"""


def collect_web(
    objects: list[dict[str, Any]],
    units: str,
    dataset: str,
    port: int,
    open_browser: bool,
    on_submit,
) -> None:
    crops = {item["name"]: Path(item["crop"]) for item in objects if item["crop"]}
    state: dict[str, Any] = {"done": False}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:  # keep the console quiet
            return

        def _send(self, body: bytes, content_type: str = "text/html; charset=utf-8", status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(form_html(objects, units, dataset).encode("utf-8"))
            elif self.path.startswith("/crop/"):
                name = unquote(self.path[len("/crop/"):])
                if name in crops and crops[name].exists():
                    self._send(crops[name].read_bytes(), "image/png")
                else:
                    self._send(b"not found", "text/plain", 404)
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            fields = parse_qs(self.rfile.read(length).decode("utf-8"))
            chosen_units = fields.get("units", [units])[0]
            if chosen_units not in UNIT_TO_METERS:
                self._send(b"<p>Unknown units.</p><p><a href='/'>Back</a></p>", status=400)
                return
            chosen_scale = UNIT_TO_METERS[chosen_units]
            measurements: dict[str, dict[str, float]] = {}
            problems = []
            for item in objects:
                name = item["name"]
                try:
                    height = parse_measurement(fields.get(f"{name}.height", [""])[0], chosen_scale)
                    width = parse_measurement(fields.get(f"{name}.width", [""])[0], chosen_scale)
                except ValueError as exc:
                    problems.append(f"{name}: {exc}")
                    continue
                if height is None or width is None:
                    continue
                measurements[name] = {"height_m": height, "width_m": width}
            if problems or not measurements:
                message = "<br>".join(html.escape(p) for p in problems) or "Enter at least one object."
                self._send(f"<p>{message}</p><p><a href='/'>Back</a></p>".encode("utf-8"), status=400)
                return
            page = on_submit(measurements, chosen_units)
            self._send(page.encode("utf-8"))
            state["done"] = True
            threading.Thread(target=server.shutdown, daemon=True).start()

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Measurement form: {url}")
    if open_browser:
        webbrowser.open(url)
    else:
        print("Open that address in a browser. Over SSH, forward the port first, e.g.")
        print(f"  ssh -L {server.server_address[1]}:127.0.0.1:{server.server_address[1]} <user>@<host>")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCancelled")
    finally:
        server.server_close()
    if not state["done"]:
        sys.exit(1)


def free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enter hand-measured object dimensions and compare them with the metric-aligned meshes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", required=True, help="Dataset folder name under Real2Sim/data")
    parser.add_argument("--segments-dir", default="mv_object_segments", help="Object segment output folder inside the dataset")
    parser.add_argument("--objects", default=None, help="Optional comma-separated object names to include")
    parser.add_argument("--ui", choices=("web", "terminal"), default="web", help="How to collect measurements")
    parser.add_argument("--units", choices=sorted(UNIT_TO_METERS), default="cm", help="Units for terminal entry, and the preselected choice in the web form")
    parser.add_argument("--measurements", default=None, help="Existing measured_dimensions.json; skips the UI and rebuilds the table")
    parser.add_argument("--port", type=int, default=8765, help="Local port for the web form (falls back to a free port)")
    parser.add_argument("--no-browser", action="store_true", help="Do not try to open the form in a browser")
    parser.add_argument("--title", default="Mesh Scaling Quantitative Results", help="Title shown above the table")
    parser.add_argument("--cloud", choices=("clean", "raw"), default="clean", help="Which per-object DA3 point cloud to compare against")
    parser.add_argument(
        "--cloud-trim-percentile",
        type=float,
        default=0.0,
        help="Percentile trimmed from each end of the point cloud before measuring it. The clean cloud is already "
        "outlier-filtered, so trimming it only removes real extremities; use ~0.5 with --cloud raw",
    )
    args = parser.parse_args()

    dataset_dir = DATA_ROOT / args.dataset
    segments_dir = dataset_dir / args.segments_dir
    output_dir = segments_dir / "metric_alignment"
    object_filter = {name.strip() for name in args.objects.split(",") if name.strip()} if args.objects else None
    objects = load_objects(dataset_dir, segments_dir, object_filter, args.cloud, args.cloud_trim_percentile)
    print(f"[Input] {len(objects)} object(s) with metric-aligned meshes")

    def finish(measurements: dict[str, dict[str, float]], units_entered: str = args.units) -> str:
        write_json(
            output_dir / "measured_dimensions.json",
            {"dataset": args.dataset, "units_entered": units_entered, "objects": measurements},
        )
        rows = build_rows(objects, measurements)
        paths = write_tables(rows, output_dir, args.title)
        print()
        print(table_markdown(rows))
        for kind, path in paths.items():
            print(f"[Done] {kind}: {path}")
        return table_html(rows, args.title)

    if args.measurements:
        saved = load_json(Path(args.measurements))
        finish(saved["objects"], saved.get("units_entered", args.units))
    elif args.ui == "terminal":
        finish(collect_terminal(objects, args.units))
    else:
        collect_web(objects, args.units, args.dataset, free_port(args.port), not args.no_browser, finish)


if __name__ == "__main__":
    main()
