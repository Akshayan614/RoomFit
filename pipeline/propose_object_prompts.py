#!/usr/bin/env python3
"""Inventory stage: ask a vision-language model which objects are in a dataset's photos and
write SAM3 prompts for them, so the pipeline no longer needs a hand-written --objects list.

Every photo in the dataset folder is sent (in batches of --max-images-per-call) to an OpenAI
model through the Responses API with a strict JSON schema. The answer is one entry per object
category: a folder slug, a short SAM3 noun phrase, an instance estimate, the support surface,
a typical real-world size and the photos it appears in, plus the objects the model left out on
purpose and what it was unsure about. Only the slug and prompt steer the pipeline today; the
other fields are stored for later use (size priors, support hints) and for auditing misses.

Each answer is checked (overlapping or long prompts, zero counts, no photos, bad sizes). A failed
answer is sent again with the errors listed, up to --max-validation-retries times; after that the
last answer is kept and the errors are stored as validation_warnings. When the photos go out in
several batches, one text-only call merges entries that name the same kind of object differently
(--no-consolidate skips it). --hint adds a free-text note from you to every request.

The crops stage can also call request_view_boxes() here: for one photo it asks for a box around
every instance of the listed objects, used to retry SAM3 in photos where the text prompt missed.

Output: <dataset>/mv_object_segments/vlm_inventory.json with the parsed objects, the ready
`--objects` string, and every request (minus image bytes), raw response and token count, so
reruns are reproducible and free. An existing file is reused unless --force is given.

The key is read from $OPENAI_API_KEY or, failing that, --api-key-file. Photos leave the machine.

    python propose_object_prompts.py --dataset office_chairs_v3b
    python propose_object_prompts.py --dataset ycb/sam3d/ycbv_s56_noposes --model gpt-6.1-sol
    python propose_object_prompts.py --dataset perch_room_new --hint "the tall cabinet is black" --force
    python propose_object_prompts.py --dataset office_chairs_v3b --print-objects   # just the --objects string
    python propose_object_prompts.py --dataset office_chairs_v3b --rephrase chair  # new wording for prompts SAM3 missed
    python propose_object_prompts.py --list-models                                 # check the model id
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("ROOMFIT_DATA_ROOT") or SCRIPT_DIR.parent / "data")  # RoomFit: data lives beside pipeline/, or wherever ROOMFIT_DATA_ROOT points
API_URL = "https://api.openai.com/v1/responses"
MODELS_URL = "https://api.openai.com/v1/models"
IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp")
INVENTORY_NAME = "vlm_inventory.json"
SUPPORTS = ("floor", "table", "other", "unknown")

INSTRUCTIONS = """You build the object list for a photo-to-3D pipeline. You are shown every photo of one real scene,
labelled "Photo 0", "Photo 1", ... in order. Many photos show the same objects from different viewpoints.

List every distinct kind of movable physical object that should become its own 3D asset:
- Include freestanding furniture (chairs, stools, lamps) and every loose object roughly 5 cm or larger
  (boxes, bottles, cans, tools, plants with their pots, bags, electronics).
- If the photos show a room or another enclosed indoor space, list only objects physically inside that room.
  Exclude anything seen through windows, glass walls or partitions, doorways or open doors (objects in
  neighbouring rooms, corridors or outdoors), and anything seen only as a reflection in glass or a mirror.
- Exclude architecture (walls, floor, ceiling, doors, windows, pillars, radiators, built-in fixtures),
  anything mounted on a wall or ceiling, and the large surface the objects rest on (floor, tabletop,
  desk, counter, shelf). Exclude flat clutter such as paper, cables, stickers, mats and shadows. Exclude people.
- Each entry is one object class, named by its plain class noun. All instances that share a class noun
  are ONE entry, even when they differ in colour, material or style: red mesh chairs and white plastic
  chairs together are one "chair" entry whose expected_count is the combined total. Describe the
  variants in notes. Every object still becomes its own 3D asset; the entry only decides the search text.
- Each entry is a whole object, never a part of one: list "chair", never also "chair leg", "wheel" or
  "cushion". Parts that move with the object belong to it: lids, handles, frames, bases, lamp shades, and
  the pot a plant grows in (name such a plant "potted plant", so the search covers the pot too).
- Something that only sits next to or is used with an object is a separate object: a mug beside a kettle,
  a tool beside its case, a loose lid lying next to its box.
- Never make an entry for a group, set or pile ("books", "clutter", "supplies"): name the kind of object
  the members are. Each member still becomes its own 3D asset.

For each entry give:
- slug: short snake_case folder name, unique in the list (e.g. "chair", "monitor").
- sam3_prompt: the text a segmentation model (SAM 3) will search for in every photo. SAM 3 works best with
  a plain common noun of one or two words ("chair", "monitor", "keyboard", "trash bin", "box", "drill").
  It scores descriptive phrases much lower and then misses most instances: in a test, "chair" found 9 to
  17 chairs per photo where "red mesh chair" found 0 to 3. Use a second word only when the bare noun alone
  would be ambiguous ("trash bin", "power drill"). Never add colours, materials or styles, never use brand
  names or text printed on the object, and never write prompts that overlap (never both "can" and "soup can").
- expected_count: number of distinct physical instances across the whole scene (an object seen in five
  photos counts once). Give your best estimate.
- support: what the object rests on: "floor", "table" (any raised surface: desk, counter, shelf), "other"
  (held, hanging, stacked on another object) or "unknown".
- typical_longest_dim_m: typical real-world longest dimension in metres for this kind of object, as a
  low/high range (a cracker box 0.2-0.25, an office chair 0.9-1.2).
- photo_indices: the labels of the photos in which the object is visible.
- notes: one short sentence if something is worth knowing (partially visible, cut off, uncertain), else "".

Also return:
- omitted_entities: each kind of object you saw but left out on purpose, with the reason, e.g. "wall clock:
  mounted on the wall", "chairs behind the glass door: outside the room", "pens: smaller than 5 cm".
- uncertainties: anything you could not settle, e.g. "could not tell if photos 3 and 9 show the same lamp",
  "dark object under the desk may be a bin or a bag".

Be exhaustive: an object missed here is never reconstructed. Do not invent objects you cannot see."""

INVENTORY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scene_description", "objects", "omitted_entities", "uncertainties"],
    "properties": {
        "scene_description": {"type": "string", "description": "One sentence describing the scene."},
        "omitted_entities": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slug", "sam3_prompt", "expected_count", "support", "typical_longest_dim_m", "photo_indices", "notes"],
                "properties": {
                    "slug": {"type": "string"},
                    "sam3_prompt": {"type": "string"},
                    "expected_count": {"type": "integer"},
                    "support": {"type": "string", "enum": list(SUPPORTS)},
                    "typical_longest_dim_m": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["low", "high"],
                        "properties": {"low": {"type": "number"}, "high": {"type": "number"}},
                    },
                    "photo_indices": {"type": "array", "items": {"type": "integer"}},
                    "notes": {"type": "string"},
                },
            },
        },
    },
}

REPHRASE_INSTRUCTIONS = """A segmentation model (SAM 3) was given the text prompt below to find an object in these photos and
found nothing in any of them. Propose a different prompt of one or two words that names the same object in a way a
segmentation model is more likely to recognise: preferably a plainer, more common or more generic noun. SAM 3 scores
plain nouns far higher than descriptive phrases, so avoid colours and materials unless nothing else works. No brand
names, no printed text. If the object is really not visible in any photo, say so."""

REPHRASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["visible", "sam3_prompt", "reason"],
    "properties": {
        "visible": {"type": "boolean"},
        "sam3_prompt": {"type": "string"},
        "reason": {"type": "string"},
    },
}

RETRY_NOTE = """

Your previous answer to this request failed these checks:
{errors}
Return a corrected, complete list (all objects, not only the ones named above)."""

CONSOLIDATE_INSTRUCTIONS = """The object lists below were written separately for different subsets of the photos of one scene and then
combined. Separate subsets can name the same kind of object differently ("mesh chair" in one, "office chair" in
another). Group the entries that are the same kind of object, using the rule the lists were written under: one
entry per object class, named by its plain class noun, with every colour, material or style variant of that class
in the same entry. Entries that are a different kind of object stay in groups of their own; when unsure, keep them
apart.

For each group give the slug and sam3_prompt to keep (one or two plain words, no colours, materials, brands or
printed text, and not overlapping another group's prompt), the input slugs it contains in members, the number of
distinct physical instances in the whole scene, and a short reason. The photo subsets do not overlap, so an object
seen in two subsets was counted in both; use the photo indices and notes to judge whether counts add up or repeat.
Every input slug must appear in exactly one group."""

CONSOLIDATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["groups"],
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["slug", "sam3_prompt", "members", "expected_count", "reason"],
                "properties": {
                    "slug": {"type": "string"},
                    "sam3_prompt": {"type": "string"},
                    "members": {"type": "array", "items": {"type": "string"}},
                    "expected_count": {"type": "integer"},
                    "reason": {"type": "string"},
                },
            },
        },
    },
}

BOXES_INSTRUCTIONS = """You locate objects in one photo for a segmentation model. For each listed kind of object, give a tight box
around every separate instance visible in this photo, including instances that are partly hidden or cut off by the
photo edge. One box per physical object: never one box around a group, never separate boxes for parts of one object.
Box only objects that really are the listed kind as described. Another object that merely looks similar is not one:
the request also names the other kinds of object in this scene, and an object of one of those kinds must not be
boxed. Skip an instance when only a thin sliver of it shows at the photo edge. Do not box anything seen only through
a window, glass wall or doorway, or only as a reflection. Give an empty list for a kind that is not visible in this
photo.

Coordinates are integers from 0 to 1000 relative to the photo's width and height, with the origin at the top-left
corner, x to the right and y down: (x0, y0) is the box's top-left corner and (x1, y1) its bottom-right corner."""

BOX_SCALE = 1000


def boxes_schema(slugs: list[str]) -> dict[str, Any]:
    coordinate = {"type": "integer"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["objects"],
        "properties": {
            "objects": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["slug", "boxes"],
                    "properties": {
                        "slug": {"type": "string", "enum": slugs},
                        "boxes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["x0", "y0", "x1", "y1"],
                                "properties": {"x0": coordinate, "y0": coordinate, "x1": coordinate, "y1": coordinate},
                            },
                        },
                    },
                },
            },
        },
    }


# ----------------------------------------------------------------------------- helpers


def natural_sort_key(path: Path) -> tuple[int, int, str]:
    try:
        return (0, int(path.stem), path.stem)
    except ValueError:
        return (1, 0, path.stem)


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "object"


def clean_prompt(value: str) -> str:
    """The --objects string is comma/equals separated, so the prompt must not contain either."""
    return re.sub(r"\s+", " ", value.replace(",", " ").replace("=", " ")).strip().lower()


def find_images(dataset_dir: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in IMAGE_PATTERNS:
        files.extend(dataset_dir.glob(pattern))
    return sorted(files, key=natural_sort_key)


def encode_image(path: Path, max_side: int, quality: int = 85) -> tuple[str, tuple[int, int]]:
    """Downscale so the long side is at most max_side and return a JPEG data URL."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        scale = min(1.0, max_side / max(width, height))
        if scale < 1.0:
            image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        sent_size = image.size
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"), sent_size


def resolve_api_key(args: argparse.Namespace) -> str:
    key = os.environ.get(args.api_key_env, "").strip()
    if not key and args.api_key_file:
        path = Path(args.api_key_file).expanduser()
        if path.exists():
            key = path.read_text().strip()
    if not key:
        raise SystemExit(f"No API key: set ${args.api_key_env} or put the key in {args.api_key_file}")
    return key


def objects_arg(objects: list[dict[str, Any]]) -> str:
    return ",".join(f"{o['slug']}={o['sam3_prompt']}" for o in objects)


def prompts_overlap(a: str, b: str) -> bool:
    """Equal, or one prompt's words inside the other's ("shoe" next to "blue white sneaker" would make
    SAM3 fire on the same objects twice)."""
    words_a, words_b = set(a.split()), set(b.split())
    return a == b or words_a <= words_b or words_b <= words_a


def validate_objects(raw_objects: list[dict[str, Any]], photo_labels: list[int]) -> list[str]:
    """Problems with one inventory answer, as sentences the model can act on; empty when it passes."""
    if not raw_objects:
        return ["the list is empty; list every movable object you can see"]
    errors: list[str] = []
    labels = set(photo_labels)
    seen_slugs: set[str] = set()
    prompts: list[tuple[str, str]] = []
    for raw in raw_objects:
        prompt = clean_prompt(str(raw.get("sam3_prompt", "")))
        slug = slugify(str(raw.get("slug") or prompt))
        if not prompt:
            errors.append(f"'{slug}': sam3_prompt is empty")
            continue
        if len(prompt.split()) > 2:
            errors.append(f"'{slug}': sam3_prompt '{prompt}' has {len(prompt.split())} words; use one or two plain words")
        if slug in seen_slugs:
            errors.append(f"slug '{slug}' is used by two entries; give each entry its own slug or merge them")
        seen_slugs.add(slug)
        for other_slug, other_prompt in prompts:
            if prompts_overlap(prompt, other_prompt):
                errors.append(
                    f"prompts '{other_prompt}' ({other_slug}) and '{prompt}' ({slug}) overlap, so SAM 3 would find the same "
                    "objects twice; merge them into one entry, or reword one so neither contains the other"
                )
        prompts.append((slug, prompt))
        if int(raw.get("expected_count", 0) or 0) < 1:
            errors.append(f"'{slug}': expected_count must be at least 1")
        if not any(int(i) in labels for i in raw.get("photo_indices", [])):
            errors.append(f"'{slug}': photo_indices must name at least one of the photos shown (Photo {min(labels)} to {max(labels)})")
        dims = raw.get("typical_longest_dim_m") or {}
        low, high = float(dims.get("low", 0) or 0), float(dims.get("high", 0) or 0)
        if not 0 < low <= high:
            errors.append(f"'{slug}': typical_longest_dim_m needs 0 < low <= high (got {low}-{high})")
    return errors


# ----------------------------------------------------------------------------- API


def post_json(url: str, payload: dict[str, Any] | None, api_key: str, timeout: float, attempts: int = 4) -> dict[str, Any]:
    """POST (or GET when payload is None) with retries on rate limits and server errors."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    delay = 5.0
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            text = error.read().decode("utf-8", "replace")
            retryable = error.code == 429 or error.code >= 500
            if not retryable or attempt == attempts:
                raise SystemExit(f"OpenAI API error {error.code}: {text[:2000]}")
            print(f"[VLM] HTTP {error.code}, retrying in {delay:.0f} s ({attempt}/{attempts})", flush=True)
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts:
                raise SystemExit(f"OpenAI API unreachable: {error}")
            print(f"[VLM] {error}, retrying in {delay:.0f} s ({attempt}/{attempts})", flush=True)
        time.sleep(delay)
        delay *= 2
    raise AssertionError("unreachable")


def response_text(response: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in response.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "output_text":
                parts.append(content.get("text", ""))
            elif content.get("type") == "refusal":
                raise SystemExit(f"model refused: {content.get('refusal')}")
    if not parts:
        status = response.get("status")
        reason = response.get("incomplete_details")
        raise SystemExit(f"no text in model response (status={status}, incomplete_details={reason}): {json.dumps(response)[:1500]}")
    return "".join(parts)


def call_model(
    args: argparse.Namespace,
    api_key: str,
    instructions: str,
    user_text: str,
    images: list[tuple[Path, str]],
    schema_name: str,
    schema: dict[str, Any],
    photo_labels: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]:
    """One Responses API call. Returns (parsed JSON, request without image bytes, raw response, seconds)."""
    content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
    labels = photo_labels if photo_labels is not None else list(range(len(images)))
    for label, (_, data_url) in zip(labels, images):
        content.append({"type": "input_text", "text": f"Photo {label}"})
        content.append({"type": "input_image", "image_url": data_url, "detail": args.detail})
    payload: dict[str, Any] = {
        "model": args.model,
        "instructions": instructions,
        "input": [{"role": "user", "content": content}],
        "text": {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
        "max_output_tokens": args.max_output_tokens,
        "store": False,
    }
    if args.reasoning_effort:
        payload["reasoning"] = {"effort": args.reasoning_effort}
    start = time.monotonic()
    response = post_json(API_URL, payload, api_key, args.timeout)
    seconds = round(time.monotonic() - start, 1)
    text = response_text(response)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise SystemExit(f"model returned invalid JSON ({error}): {text[:1500]}")
    logged_request = json.loads(json.dumps(payload))
    for part in logged_request["input"][0]["content"]:
        if part["type"] == "input_image":
            part["image_url"] = "<base64 jpeg omitted>"
    logged_request["images"] = [str(path.name) for path, _ in images]
    return parsed, logged_request, response, seconds


# ----------------------------------------------------------------------------- inventory


def normalise_objects(raw_objects: list[dict[str, Any]], num_images: int) -> list[dict[str, Any]]:
    """Clean slugs and prompts, drop empties and duplicates, clamp indices."""
    seen_slugs: set[str] = set()
    seen_prompts: set[str] = set()
    objects: list[dict[str, Any]] = []
    for raw in raw_objects:
        prompt = clean_prompt(str(raw.get("sam3_prompt", "")))
        if not prompt:
            continue
        slug = slugify(str(raw.get("slug") or prompt))
        base, suffix = slug, 2
        while slug in seen_slugs:
            slug, suffix = f"{base}_{suffix}", suffix + 1
        if prompt in seen_prompts:
            print(f"[VLM] duplicate prompt '{prompt}' dropped (slug {slug})", flush=True)
            continue
        seen_slugs.add(slug)
        seen_prompts.add(prompt)
        dims = raw.get("typical_longest_dim_m") or {}
        low, high = float(dims.get("low", 0.0) or 0.0), float(dims.get("high", 0.0) or 0.0)
        if high < low:
            low, high = high, low
        support = raw.get("support") if raw.get("support") in SUPPORTS else "unknown"
        indices = sorted({int(i) for i in raw.get("photo_indices", []) if 0 <= int(i) < num_images})
        objects.append({
            "slug": slug,
            "sam3_prompt": prompt,
            "expected_count": max(0, int(raw.get("expected_count", 0) or 0)),
            "support": support,
            "typical_longest_dim_m": {"low": low, "high": high},
            "photo_indices": indices,
            "notes": str(raw.get("notes", "") or ""),
        })
    return objects


def merge_batches(batches: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Union the categories of several batches. Same slug or same prompt = same category."""
    merged: list[dict[str, Any]] = []
    for objects in batches:
        for obj in objects:
            match = next((m for m in merged if m["slug"] == obj["slug"] or m["sam3_prompt"] == obj["sam3_prompt"]), None)
            if match is None:
                merged.append(dict(obj))
                continue
            match["expected_count"] = max(match["expected_count"], obj["expected_count"])
            match["photo_indices"] = sorted(set(match["photo_indices"]) | set(obj["photo_indices"]))
            if match["support"] == "unknown":
                match["support"] = obj["support"]
            dims, other = match["typical_longest_dim_m"], obj["typical_longest_dim_m"]
            if other["high"] > 0:
                dims["low"] = min(dims["low"], other["low"]) if dims["high"] > 0 else other["low"]
                dims["high"] = max(dims["high"], other["high"])
            if obj["notes"] and obj["notes"] not in match["notes"]:
                match["notes"] = (match["notes"] + " " + obj["notes"]).strip()
    return merged


def hint_text(args: argparse.Namespace) -> str:
    return f"\n\nNote from the person running the pipeline: {args.hint.strip()}" if getattr(args, "hint", None) else ""


def apply_consolidation(objects: list[dict[str, Any]], groups: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    """Merge entries the model grouped together. Returns (objects, None), or the input unchanged and the
    reason when the grouping does not name every input slug exactly once."""
    by_slug = {o["slug"]: o for o in objects}
    named = [member for group in groups for member in group.get("members", [])]
    if sorted(named) != sorted(by_slug):
        unknown = sorted(set(named) - set(by_slug))
        missing = sorted(set(by_slug) - set(named))
        repeated = sorted({m for m in named if named.count(m) > 1})
        return objects, f"grouping rejected (unknown {unknown}, missing {missing}, repeated {repeated})"
    merged: list[dict[str, Any]] = []
    seen_slugs: set[str] = set()
    for group in groups:
        members = [by_slug[m] for m in group["members"]]
        if not members:
            continue
        first = members[0]
        prompt = clean_prompt(str(group.get("sam3_prompt", ""))) or first["sam3_prompt"]
        slug = base = slugify(str(group.get("slug") or prompt)) if len(members) > 1 else first["slug"]
        suffix = 2
        while slug in seen_slugs:
            slug, suffix = f"{base}_{suffix}", suffix + 1
        seen_slugs.add(slug)
        if len(members) == 1:
            merged.append(dict(first, slug=slug))
            continue
        with_size = [m["typical_longest_dim_m"] for m in members if m["typical_longest_dim_m"]["high"] > 0]
        merged.append({
            "slug": slug,
            "sam3_prompt": prompt,
            # The model sees the counts and photos of every member; never go below the largest member's count.
            "expected_count": max(int(group.get("expected_count", 0) or 0), *(m["expected_count"] for m in members)),
            "support": next((m["support"] for m in members if m["support"] != "unknown"), "unknown"),
            "typical_longest_dim_m": {
                "low": min(d["low"] for d in with_size) if with_size else 0.0,
                "high": max(d["high"] for d in with_size) if with_size else 0.0,
            },
            "photo_indices": sorted({i for m in members for i in m["photo_indices"]}),
            "notes": " ".join(dict.fromkeys(m["notes"] for m in members if m["notes"])),
            "merged_from": [m["slug"] for m in members],
        })
    return merged, None


def consolidate(args: argparse.Namespace, api_key: str, objects: list[dict[str, Any]], calls: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """One text-only call that merges entries separate batches named differently."""
    listing = json.dumps([{k: o[k] for k in ("slug", "sam3_prompt", "expected_count", "photo_indices", "notes")} for o in objects], indent=1)
    user_text = f"Entries from all photo subsets:\n{listing}" + hint_text(args)
    print(f"[VLM] {args.model}: consolidating {len(objects)} categories from separate batches", flush=True)
    parsed, request, response, seconds = call_model(args, api_key, CONSOLIDATE_INSTRUCTIONS, user_text, [], "consolidate_inventory", CONSOLIDATE_SCHEMA)
    merged, problem = apply_consolidation(objects, parsed.get("groups", []))
    calls.append({"kind": "consolidate", "seconds": seconds, "usage": response.get("usage", {}), "request": request, "response_json": parsed, "response_raw": response, "rejected": problem})
    if problem:
        print(f"[VLM] consolidation: {problem}; keeping the batch union", flush=True)
        return objects, [f"consolidation {problem}"]
    for obj in merged:
        if len(obj.get("merged_from", [])) > 1:
            print(f"[VLM] consolidation: {', '.join(obj['merged_from'])} -> {obj['slug']} '{obj['sam3_prompt']}' x{obj['expected_count']}", flush=True)
    return merged, []


def run_inventory(args: argparse.Namespace, dataset_dir: Path, images: list[Path], api_key: str) -> dict[str, Any]:
    encoded = [(path, *encode_image(path, args.image_size)) for path in images]
    batch_size = max(1, args.max_images_per_call)
    batches = [list(range(i, min(i + batch_size, len(images)))) for i in range(0, len(images), batch_size)]
    user_text = (
        f"These are all {len(images)} photos of one scene." if len(batches) == 1 else
        f"These are photos of one scene; the full set has {len(images)} photos and this message holds a subset. List the objects visible in these photos."
    ) + hint_text(args)
    calls: list[dict[str, Any]] = []
    per_batch: list[list[dict[str, Any]]] = []
    warnings: list[str] = []
    omitted: list[str] = []
    uncertainties: list[str] = []
    for number, indices in enumerate(batches, start=1):
        errors: list[str] = []
        for attempt in range(1, max(0, args.max_validation_retries) + 2):
            retry = f" (attempt {attempt})" if attempt > 1 else ""
            print(f"[VLM] {args.model}: batch {number}/{len(batches)}, photos {indices[0]}-{indices[-1]}{retry}", flush=True)
            text = user_text + (RETRY_NOTE.format(errors="\n".join(f"- {e}" for e in errors)) if errors else "")
            parsed, request, response, seconds = call_model(
                args, api_key, INSTRUCTIONS, text, [(encoded[i][0], encoded[i][1]) for i in indices], "scene_inventory", INVENTORY_SCHEMA, photo_labels=indices
            )
            usage = response.get("usage", {})
            errors = validate_objects(parsed.get("objects", []), indices)
            calls.append({"kind": "inventory", "photos": indices, "attempt": attempt, "seconds": seconds, "usage": usage, "validation_errors": errors, "request": request, "response_json": parsed, "response_raw": response})
            print(f"[VLM]   {len(parsed.get('objects', []))} categories, {usage.get('input_tokens', '?')} in / {usage.get('output_tokens', '?')} out tokens, {seconds} s", flush=True)
            for error in errors:
                print(f"[VLM]   check failed: {error}", flush=True)
            if not errors:
                break
        if errors:
            print(f"[VLM]   batch {number} still fails {len(errors)} check(s) after {attempt} attempt(s); keeping the last answer", flush=True)
            warnings += [f"photos {indices[0]}-{indices[-1]}: {e}" for e in errors]
        per_batch.append(normalise_objects(parsed.get("objects", []), len(images)))
        prefix = f"photos {indices[0]}-{indices[-1]}: " if len(batches) > 1 else ""
        omitted += [prefix + str(item) for item in parsed.get("omitted_entities", [])]
        uncertainties += [prefix + str(item) for item in parsed.get("uncertainties", [])]
    objects = merge_batches(per_batch)
    if len(batches) > 1 and len(objects) > 1 and not args.no_consolidate:
        objects, problems = consolidate(args, api_key, objects, calls)
        warnings += problems
        warnings += [f"after merging batches: {e}" for e in validate_objects(objects, list(range(len(images))))]
    usage_in = sum(int(c["usage"].get("input_tokens", 0)) for c in calls)
    usage_out = sum(int(c["usage"].get("output_tokens", 0)) for c in calls)
    description = next((c["response_json"].get("scene_description", "") for c in calls if c["kind"] == "inventory"), "")
    return {
        "dataset": args.dataset,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "detail": args.detail,
        "image_size": args.image_size,
        "hint": args.hint,
        "images": [path.name for path in images],
        "sent_sizes": [list(size) for _, _, size in encoded],
        "scene_description": description,
        "objects": objects,
        "objects_arg": objects_arg(objects),
        "omitted_entities": list(dict.fromkeys(omitted)),
        "uncertainties": list(dict.fromkeys(uncertainties)),
        "validation_warnings": warnings,
        "usage_total": {"input_tokens": usage_in, "output_tokens": usage_out},
        "cost_usd_estimate": round(usage_in * args.price_input / 1e6 + usage_out * args.price_output / 1e6, 5),
        "prices_per_million": {"input": args.price_input, "output": args.price_output},
        "calls": calls,
        "history": [],
    }


def run_rephrase(args: argparse.Namespace, inventory: dict[str, Any], dataset_dir: Path, images: list[Path], api_key: str) -> None:
    """Replace the prompt of each named slug with a new wording from the model (in place)."""
    slugs = [s.strip() for s in args.rephrase.split(",") if s.strip()]
    by_slug = {o["slug"]: o for o in inventory["objects"]}
    for slug in slugs:
        obj = by_slug.get(slug)
        if obj is None:
            print(f"[VLM] rephrase: unknown slug {slug}", flush=True)
            continue
        indices = obj["photo_indices"] or list(range(len(images)))
        indices = indices[: max(1, args.max_images_per_call)]
        encoded = [(images[i], encode_image(images[i], args.image_size)[0]) for i in indices]
        tried = [obj["sam3_prompt"], *[h["old_prompt"] for h in inventory.get("history", []) if h["slug"] == slug]]
        user_text = f"Object: {slug}. Prompt that found nothing: \"{obj['sam3_prompt']}\". Wordings already tried: {', '.join(sorted(set(tried)))}." + hint_text(args)
        parsed, request, response, seconds = call_model(args, api_key, REPHRASE_INSTRUCTIONS, user_text, encoded, "rephrase_prompt", REPHRASE_SCHEMA, photo_labels=indices)
        usage = response.get("usage", {})
        inventory["usage_total"]["input_tokens"] += int(usage.get("input_tokens", 0))
        inventory["usage_total"]["output_tokens"] += int(usage.get("output_tokens", 0))
        inventory["calls"].append({"kind": "rephrase", "slug": slug, "photos": indices, "seconds": seconds, "usage": usage, "request": request, "response_json": parsed, "response_raw": response})
        new_prompt = clean_prompt(str(parsed.get("sam3_prompt", "")))
        # Reject wording that overlaps another category.
        overlapping = any(prompts_overlap(new_prompt, o["sam3_prompt"]) for o in inventory["objects"] if o is not obj)
        if overlapping:
            print(f"[VLM] rephrase {slug}: '{new_prompt}' overlaps another category; rejected", flush=True)
        if not parsed.get("visible", True) or not new_prompt or overlapping or new_prompt in tried:
            print(f"[VLM] rephrase {slug}: no usable alternative ({parsed.get('reason', '')})", flush=True)
            inventory["history"].append({"slug": slug, "old_prompt": obj["sam3_prompt"], "new_prompt": None, "reason": parsed.get("reason", "")})
            continue
        print(f"[VLM] rephrase {slug}: '{obj['sam3_prompt']}' -> '{new_prompt}' ({parsed.get('reason', '')})", flush=True)
        inventory["history"].append({"slug": slug, "old_prompt": obj["sam3_prompt"], "new_prompt": new_prompt, "reason": parsed.get("reason", "")})
        obj["sam3_prompt"] = new_prompt
    inventory["objects_arg"] = objects_arg(inventory["objects"])
    inventory["cost_usd_estimate"] = round(
        inventory["usage_total"]["input_tokens"] * args.price_input / 1e6 + inventory["usage_total"]["output_tokens"] * args.price_output / 1e6, 5
    )


def parse_view_boxes(parsed: dict[str, Any], slugs: list[str]) -> dict[str, list[list[int]]]:
    """Boxes per slug as [x0, y0, x1, y1] in 0-1000 photo coordinates: corners ordered, clamped to the
    photo, and boxes thinner than 0.2% of the photo dropped."""
    boxes: dict[str, list[list[int]]] = {slug: [] for slug in slugs}
    clamp = lambda value: max(0, min(BOX_SCALE, int(value)))  # noqa: E731
    for entry in parsed.get("objects", []):
        if entry.get("slug") not in boxes:
            continue
        for box in entry.get("boxes", []):
            x0, x1 = sorted((clamp(box["x0"]), clamp(box["x1"])))
            y0, y1 = sorted((clamp(box["y0"]), clamp(box["y1"])))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                boxes[entry["slug"]].append([x0, y0, x1, y1])
    return boxes


def request_view_boxes(
    settings: argparse.Namespace, api_key: str, image_path: Path, kinds: list[dict[str, Any]], other_kinds: Sequence[str] = ()
) -> tuple[dict[str, list[list[int]]], dict[str, Any]]:
    """Ask for a box around every instance of each kind ({slug, description, notes}) in one photo.
    `other_kinds` names the scene's remaining kinds, which must not be boxed (tissue box vs wipes container).
    `settings` needs model, image_size, detail, max_output_tokens, reasoning_effort and timeout.
    Returns the boxes per slug and the call record (request without image bytes, raw response)."""
    data_url, sent_size = encode_image(image_path, settings.image_size)
    lines = [f"- {k['slug']}: {k['description']}" + (f" ({k['notes']})" if k.get("notes") else "") for k in kinds]
    user_text = "Kinds of object to box (slug: what it is):\n" + "\n".join(lines)
    if other_kinds:
        user_text += "\n\nOther kinds of object in this scene (do not box these): " + ", ".join(other_kinds)
    slugs = [k["slug"] for k in kinds]
    parsed, request, response, seconds = call_model(
        settings, api_key, BOXES_INSTRUCTIONS, user_text, [(image_path, data_url)], "view_boxes", boxes_schema(slugs)
    )
    record = {"kind": "boxes", "image": image_path.name, "sent_size": list(sent_size), "seconds": seconds, "usage": response.get("usage", {}), "request": request, "response_json": parsed, "response_raw": response}
    return parse_view_boxes(parsed, slugs), record


def print_summary(inventory: dict[str, Any]) -> None:
    print(f"[VLM] scene: {inventory.get('scene_description', '')}")
    print(f"[VLM] {'slug':18s} {'sam3 prompt':24s} {'n':>3s} {'support':8s} {'size m':>11s}  photos")
    for o in inventory["objects"]:
        dims = o["typical_longest_dim_m"]
        print(f"[VLM] {o['slug']:18s} {o['sam3_prompt']:24s} {o['expected_count']:3d} {o['support']:8s} {dims['low']:5.2f}-{dims['high']:<5.2f}  {','.join(map(str, o['photo_indices']))}" + (f"  ({o['notes']})" if o["notes"] else ""))
    for title, key in (("left out", "omitted_entities"), ("unsure", "uncertainties"), ("check failed", "validation_warnings")):
        for item in inventory.get(key, []):
            print(f"[VLM] {title}: {item}")
    usage = inventory["usage_total"]
    print(f"[VLM] tokens {usage['input_tokens']} in / {usage['output_tokens']} out, about ${inventory['cost_usd_estimate']:.4f}")
    print(f"[VLM] --objects \"{inventory['objects_arg']}\"")


# ----------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="Dataset folder under data/ holding the photos")
    parser.add_argument("--output", default=None, help=f"Inventory JSON path (default <dataset>/mv_object_segments/{INVENTORY_NAME})")
    parser.add_argument("--model", default="gpt-6.1-sol", help="OpenAI model id")
    parser.add_argument("--max-images-per-call", type=int, default=30, help="Photos per request. Keep every photo in one request where possible: separate batches name the same object differently (perch_room: 'red seat chair' vs 'mesh chair') and the union then lists it twice")
    parser.add_argument("--image-size", type=int, default=1024, help="Long side in pixels each photo is downscaled to before sending")
    parser.add_argument("--detail", choices=("auto", "low", "high"), default="auto", help="Image detail level requested from the API")
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high"), default=None, help="Reasoning effort, for models that take it (omitted by default)")
    parser.add_argument("--timeout", type=float, default=300.0, help="Seconds to wait for one request")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--api-key-file", default="~/.openai_api_key", help="Read the key from this file when the environment variable is unset")
    parser.add_argument("--price-input", type=float, default=2.0, help="USD per million input tokens, for the cost estimate only")
    parser.add_argument("--price-output", type=float, default=10.0, help="USD per million output tokens, for the cost estimate only")
    parser.add_argument("--hint", default=None, help="Free-text note added to every request, e.g. 'the tall cabinet is black' or 'ignore the furniture outside'")
    parser.add_argument("--max-validation-retries", type=int, default=1, help="Resend a batch whose answer fails the checks (overlapping or long prompts, zero counts, no photos) this many times, with the errors listed; each retry costs a full batch")
    parser.add_argument("--no-consolidate", action="store_true", help="With several batches, keep the plain union instead of asking the model to merge entries that name one kind of object differently")
    parser.add_argument("--force", action="store_true", help="Query the model even if the inventory file exists")
    parser.add_argument("--print-objects", action="store_true", help="Print only the --objects string (from the file if it exists)")
    parser.add_argument("--rephrase", default=None, help="Comma-separated slugs whose prompts found nothing; ask for new wording and update the file")
    parser.add_argument("--list-models", action="store_true", help="List the model ids the key can use and exit")
    args = parser.parse_args()

    if args.list_models:
        models = post_json(MODELS_URL, None, resolve_api_key(args), args.timeout)
        for model in sorted(m["id"] for m in models.get("data", [])):
            print(model)
        return
    if not args.dataset:
        parser.error("--dataset is required")

    dataset_dir = DATA_ROOT / args.dataset
    images = find_images(dataset_dir)
    if not images:
        parser.error(f"no photos found in {dataset_dir}")
    output = Path(args.output) if args.output else dataset_dir / "mv_object_segments" / INVENTORY_NAME

    if args.rephrase:
        if not output.exists():
            parser.error(f"--rephrase needs an existing inventory at {output}")
        inventory = json.loads(output.read_text())
        run_rephrase(args, inventory, dataset_dir, images, resolve_api_key(args))
    elif output.exists() and not args.force:
        inventory = json.loads(output.read_text())
        if inventory.get("images") != [p.name for p in images]:
            print(f"[VLM] warning: photos changed since {output.name} was written; pass --force to redo it", flush=True)
        if (inventory.get("hint") or None) != (args.hint or None):
            print(f"[VLM] warning: {output.name} was written with hint {inventory.get('hint')!r}, not {args.hint!r}; pass --force to redo it", flush=True)
        if args.print_objects:
            print(inventory["objects_arg"])
            return
        print(f"[VLM] reusing {output}", flush=True)
    else:
        inventory = run_inventory(args, dataset_dir, images, resolve_api_key(args))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(inventory, indent=2) + "\n")
    if args.print_objects:
        print(inventory["objects_arg"])
        return
    print_summary(inventory)
    print(f"[VLM] wrote {output}")
    if not inventory["objects"]:
        raise SystemExit("the model listed no objects")


if __name__ == "__main__":
    main()
