"""Pull frames at exact times inside each clip.

The source is read once, in order. Each frame's presentation time comes from the
decoder, and a wanted time is served by the first frame whose display interval
contains it, so the saved frame is the one a viewer would see at that moment.
The time of the frame actually saved is recorded with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2


def wanted(clip_rows: list[dict[str, Any]], fractions: list[float]) -> list[tuple[float, str, int]]:
    out = []
    for c in clip_rows:
        for k, f in enumerate(fractions):
            out.append((c["start_s"] + f * c["duration_s"], c["clip_id"], k))
    return sorted(out)


def resize(img: Any, short_side: int) -> Any:
    h, w = img.shape[:2]
    scale = short_side / min(h, w)
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def sample(
    path: Path,
    probe: dict[str, Any],
    clip_rows: list[dict[str, Any]],
    fractions: list[float],
    short_side: int,
    out_dir: Path,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = wanted(clip_rows, fractions)
    frame_s = probe["fps_den"] / probe["fps_num"]
    cap = cv2.VideoCapture(str(path))
    rows: list[dict[str, Any]] = []
    i = 0
    while i < len(targets) and cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        # A microsecond of slack, so a time that falls exactly on a frame
        # boundary goes to the frame that starts there despite float rounding.
        if t + frame_s <= targets[i][0] + 1e-6:
            continue
        ok, img = cap.retrieve()
        if not ok:
            break
        img = resize(img, short_side)
        while i < len(targets) and targets[i][0] < t + frame_s - 1e-6:
            want, clip_id, k = targets[i]
            name = f"{clip_id}_{k}.jpg"
            cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append(
                {
                    "clip_id": clip_id,
                    "k": k,
                    "want_s": round(want, 4),
                    "got_s": round(t, 4),
                    "file": name,
                }
            )
            i += 1
    cap.release()
    return rows
