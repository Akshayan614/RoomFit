#!/usr/bin/env python3
"""Pick sharp frames from a walk-through video, for a scene that needs more photos than it has.

    python extract_video_frames.py --video room.mp4 --output data/my_room --count 150
    python extract_video_frames.py --video room.mp4 --output data/my_room_dense --count 150 --keep data/my_room

Frames are chosen as the pipeline's earlier scenes were: the video is cut into `count` equal
stretches and the sharpest frame (variance of the Laplacian at 640 px) near the middle of each
is saved as a JPEG.

With `--keep <dataset>`, that dataset's photos are kept first under their own names (0.jpg ...),
and its `source_frames.json` says which video frames they were; new frames are then chosen only
from the gaps between them and numbered on from there. A reconstruction made from the kept
photos can then be extended with the new ones without renumbering anything.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True, help="Dataset folder to write the frames into")
    parser.add_argument("--count", type=int, default=150, help="Photos in the folder when done, kept ones included")
    parser.add_argument("--keep", default=None, help="Existing dataset folder (with source_frames.json) whose photos come first, unchanged")
    parser.add_argument("--window", type=int, default=4, help="The sharpest frame within this many frames of each target is taken")
    parser.add_argument("--min-gap", type=int, default=4, help="New frames are at least this many video frames from every other chosen frame")
    parser.add_argument("--quality", type=int, default=95)
    cli = parser.parse_args()
    import cv2

    output = Path(cli.output)
    output.mkdir(parents=True, exist_ok=True)
    kept: list[int] = []
    kept_names: list[str] = []
    if cli.keep:
        source = json.loads((Path(cli.keep) / "source_frames.json").read_text())
        kept = [int(v) for v in source["frame_indices"]]
        for number in range(len(kept)):
            name = f"{number}.jpg"
            shutil.copy2(Path(cli.keep) / name, output / name)
            kept_names.append(name)

    capture = cv2.VideoCapture(cli.video)
    fps = capture.get(cv2.CAP_PROP_FPS)
    sharpness: list[float] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        sharpness.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
    total = len(sharpness)
    sharp = np.asarray(sharpness)

    wanted = max(cli.count - len(kept), 0)
    picks: list[int] = []
    if not kept:
        for target in (np.arange(wanted) + 0.5) * total / max(wanted, 1):
            low, high = max(int(round(target)) - cli.window, 0), min(int(round(target)) + cli.window, total - 1)
            best = low + int(np.argmax(sharp[low: high + 1]))
            if all(abs(best - other) >= cli.min_gap for other in picks):
                picks.append(best)
    else:
        # Fill the gaps between the kept photos: each new frame goes where the video is farthest from every frame chosen so far.
        pool = sorted({int(round(t)) for t in np.linspace(0, total - 1, wanted * 3)})
        while len(picks) < wanted and pool:
            taken = np.asarray(kept + picks)
            distance = [int(np.abs(taken - t).min()) for t in pool]
            position = int(np.argmax(distance))
            target = pool.pop(position)
            if distance[position] < cli.min_gap:
                break
            low, high = max(target - cli.window, 0), min(target + cli.window, total - 1)
            best = low + int(np.argmax(sharp[low: high + 1]))
            if np.abs(taken - best).min() >= cli.min_gap:
                picks.append(best)
    picks.sort()

    names = list(kept_names)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    wanted_set = {frame: position for position, frame in enumerate(picks)}
    index = 0
    while wanted_set:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted_set:
            name = f"{len(kept) + wanted_set.pop(index)}.jpg"
            cv2.imwrite(str(output / name), frame, [cv2.IMWRITE_JPEG_QUALITY, cli.quality])
        index += 1
    names += [f"{len(kept) + position}.jpg" for position in range(len(picks))]
    all_frames = kept + picks
    gaps = np.diff(np.sort(np.asarray(all_frames)))
    record = {
        "source_video": Path(cli.video).name, "fps": fps, "video_frames": total,
        "frame_indices": all_frames, "kept_from": str(cli.keep) if cli.keep else None, "kept": len(kept),
        "selection": f"sharpest frame (Laplacian variance at 640x360) within +-{cli.window} frames of evenly spaced targets, at least {cli.min_gap} frames apart",
        "gap_frames": {"median": float(np.median(gaps)), "max": int(gaps.max()), "min": int(gaps.min())},
        "sharpness": {"chosen_median": float(np.median(sharp[all_frames])), "video_median": float(np.median(sharp))},
    }
    (output / "source_frames.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"[Frames] {len(all_frames)} photos in {output} ({len(kept)} kept, {len(picks)} new); gaps between chosen frames: median {record['gap_frames']['median']:.0f}, max {record['gap_frames']['max']} of {total} video frames")


if __name__ == "__main__":
    main()
