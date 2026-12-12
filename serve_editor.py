#!/usr/bin/env python3
"""Open the RoomFit editor in a browser.

Serves the editor page, the scene bundles under scenes/, and a tiny API that saves the
layout you edit back into the scene's folder. It also serves the pieces that can be added to a
room: every piece of every other scene, and mesh files imported into library/. Everything is
local; nothing is uploaded.

    python serve_editor.py                      # pick a scene in the page
    python serve_editor.py --scene hallway      # open one scene directly
    python serve_editor.py --port 8770 --no-browser

Saved layouts: scenes/<name>/layout.json (the reconstruction itself is never changed).
Imported pieces: library/<id>.bin and .json (see pipeline/import_piece.py).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import tempfile
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
EDITOR = ROOT / "editor"
SCENES = ROOT / "scenes"
LIBRARY = ROOT / "library"
SCENE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
MESH_SUFFIXES = {".glb", ".gltf", ".obj", ".ply", ".stl"}
MAX_IMPORT_BYTES = 300_000_000
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/octet-stream", ".bin")


def list_scenes() -> list[dict]:
    scenes = []
    for path in sorted(SCENES.glob("*/scene.json")):
        try:
            scene = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        scenes.append({
            "name": path.parent.name,
            "title": scene.get("title") or path.parent.name,
            "objects": len(scene.get("objects", [])),
            "photos": scene.get("photo_count"),
            "has_layout": (path.parent / "layout.json").exists(),
        })
    return scenes


def mesh_bytes(record: dict) -> int:
    """Bytes one mesh takes: float32 positions, uint8 colours padded to 4, uint32 triangle indices."""
    vertices = int(record["vertices"])
    return vertices * 12 + vertices * 3 + (-vertices * 3 % 4) + int(record["triangles"]) * 12


def catalog() -> dict:
    """Every piece that can be added to a room: the pieces of each scene, and the imported library."""
    scenes = []
    for path in sorted(SCENES.glob("*/scene.json")):
        try:
            scene = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        keys = ("name", "label", "kind", "size", "vertices", "triangles")
        scenes.append({"name": path.parent.name, "title": scene.get("title") or path.parent.name, "pieces": [{key: record.get(key) for key in keys} for record in scene.get("objects", [])]})
    library = []
    for path in sorted(LIBRARY.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if (LIBRARY / f"{record.get('id')}.bin").exists():
            library.append(record)
    library.sort(key=lambda record: record.get("added_at") or "", reverse=True)
    return {"scenes": scenes, "library": library}


class Handler(BaseHTTPRequestHandler):
    server_version = "RoomFitEditor/1"

    def log_message(self, format: str, *args) -> None:  # quiet: only API calls are worth a line
        if "/api/" in (self.path or "") and self.command == "POST":
            print(f"[Editor] {self.command} {self.path}", flush=True)

    def send_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(404, "Not found")
            return
        size = path.stat().st_size
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with path.open("rb") as handle:
            while chunk := handle.read(1 << 20):
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return

    def scene_dir(self, query: dict) -> Path | None:
        name = (query.get("scene") or [""])[0]
        if not SCENE_NAME.match(name) or not (SCENES / name / "scene.json").exists():
            self.send_json({"error": f"unknown scene {name!r}"}, 404)
            return None
        return SCENES / name

    def send_bytes(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def send_piece(self, query: dict) -> None:
        """One mesh, in the layout of meshes.bin: from the library, or cut out of another scene's meshes.bin."""
        library_id = (query.get("library") or [""])[0]
        if library_id:
            path = LIBRARY / f"{library_id}.bin"
            if not SCENE_NAME.match(library_id) or not path.exists():
                self.send_json({"error": f"no library piece {library_id!r}"}, 404)
                return
            self.send_bytes(path.read_bytes())
            return
        scene_dir = self.scene_dir(query)
        if scene_dir is None:
            return
        name = (query.get("name") or [""])[0]
        scene = json.loads((scene_dir / "scene.json").read_text())
        record = next((item for item in scene.get("objects", []) if item.get("name") == name), None)
        if record is None:
            self.send_json({"error": f"no piece {name!r} in {scene_dir.name}"}, 404)
            return
        with (scene_dir / scene["meshes"]["file"]).open("rb") as handle:
            handle.seek(int(record["offset"]))
            self.send_bytes(handle.read(mesh_bytes(record)))

    def import_piece(self, query: dict) -> None:
        """A mesh file sent from the editor's Add piece panel: prepare it and add it to the library."""
        first = lambda key, default="": (query.get(key) or [default])[0]  # noqa: E731
        filename = Path(first("filename", "piece.glb")).name
        suffix = Path(filename).suffix.lower()
        length = int(self.headers.get("Content-Length") or 0)
        if suffix not in MESH_SUFFIXES:
            self.send_json({"error": f"{suffix or 'this file type'} is not supported; use {', '.join(sorted(MESH_SUFFIXES))}"}, 400)
            return
        if length <= 0 or length > MAX_IMPORT_BYTES:
            self.send_json({"error": "empty or oversized file"}, 400)
            return
        body = self.rfile.read(length)
        dimension = first("dimension") or None
        try:
            value = float(first("value")) if dimension else None
        except ValueError:
            self.send_json({"error": "the real dimension is not a number"}, 400)
            return
        sys.path.insert(0, str(ROOT / "pipeline"))
        try:
            from import_piece import import_mesh

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / f"upload{suffix}"
                path.write_bytes(body)
                record = import_mesh(path, label=first("label") or None, kind=first("kind") or None, up=first("up", "y"), dimension=dimension, value_m=value, library=LIBRARY, source_name=filename)
        except Exception as error:  # a file the loaders cannot read, or a size that makes no sense
            self.send_json({"error": str(error) or type(error).__name__}, 400)
            return
        print(f"[Editor] imported {filename} as {record['id']}: {record['size']}", flush=True)
        self.send_json(record)

    def resolve_static(self, base: Path, relative: str) -> Path | None:
        target = (base / relative).resolve()
        return target if target == base.resolve() or base.resolve() in target.parents else None

    def do_GET(self) -> None:
        url = urlparse(self.path)
        path, query = unquote(url.path), parse_qs(url.query)
        if path == "/api/scenes":
            self.send_json({"scenes": list_scenes()})
        elif path == "/api/layout":
            scene_dir = self.scene_dir(query)
            if scene_dir is not None:
                layout = scene_dir / "layout.json"
                self.send_json(json.loads(layout.read_text()) if layout.exists() else {})
        elif path == "/api/catalog":
            self.send_json(catalog())
        elif path == "/api/piece":
            self.send_piece(query)
        elif path.startswith("/scenes/"):
            target = self.resolve_static(SCENES, path[len("/scenes/"):])
            self.send_file(target) if target else self.send_error(403)
        else:
            target = self.resolve_static(EDITOR, "index.html" if path in ("", "/") else path.lstrip("/"))
            self.send_file(target) if target else self.send_error(403)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/api/import":
            self.import_piece(query)
            return
        if url.path != "/api/layout":
            self.send_error(404)
            return
        scene_dir = self.scene_dir(query)
        if scene_dir is None:
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 20_000_000:
            self.send_json({"error": "empty or oversized layout"}, 400)
            return
        try:
            layout = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self.send_json({"error": "layout is not JSON"}, 400)
            return
        layout["saved_at"] = datetime.now().isoformat(timespec="seconds")
        (scene_dir / "layout.json").write_text(json.dumps(layout, indent=1) + "\n")
        self.send_json({"saved": str(scene_dir / "layout.json"), "saved_at": layout["saved_at"]})

    def do_DELETE(self) -> None:
        url = urlparse(self.path)
        if url.path != "/api/layout":
            self.send_error(404)
            return
        scene_dir = self.scene_dir(parse_qs(url.query))
        if scene_dir is None:
            return
        layout = scene_dir / "layout.json"
        if layout.exists():
            layout.unlink()
        self.send_json({"deleted": True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=None, help="Scene to open (a folder under scenes/)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Serve only; do not open a browser tab")
    args = parser.parse_args()
    scenes = list_scenes()
    if not scenes:
        raise SystemExit(f"No scenes in {SCENES}. Build one with: python roomfit.py --scene <name>")
    if args.scene and args.scene not in {scene["name"] for scene in scenes}:
        raise SystemExit(f"No scene {args.scene!r}; have: {', '.join(scene['name'] for scene in scenes)}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/" + (f"?scene={args.scene}" if args.scene else "")
    print(f"[Editor] {len(scenes)} scene(s): {', '.join(scene['name'] for scene in scenes)}")
    print(f"[Editor] {url}   (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Editor] stopped")


if __name__ == "__main__":
    main()
