"""One contact sheet per sampled clip, for first-pass labeling.

The top row is the clip's start, middle and end frames; below are the middle
frames of its neighbour candidates, lettered A, B, C and so on. The sheet shows
no similarity scores and no filter decision, so a labeler judges the pictures only.

    uv run python -m clipforge.sheets RUN OUT
"""

from __future__ import annotations

import argparse
import json
import string
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from clipforge.features import imread
from clipforge.labels import LABELS
from clipforge.pipeline import read_jsonl

W, H, PAD = 320, 240, 8


def tile(path: Path, caption: str) -> Any:
    img = cv2.resize(imread(path), (W, H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (len(caption) * 13 + 12, 30), (0, 0, 0), -1)
    cv2.putText(img, caption, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def sheet(row: dict[str, Any], frames: Path) -> Any:
    top = [
        tile(frames / f"{row['clip_id']}_{k}.jpg", name)
        for k, name in enumerate(("CLIP start", "CLIP middle", "CLIP end"))
    ]
    cands = [
        tile(frames / f"{n['clip_id']}_1.jpg", letter)
        for letter, n in zip(string.ascii_uppercase, row["neighbours"], strict=False)
    ]
    cols = 4
    blank = np.full((H, W, 3), 30, np.uint8)
    rows = [top + [blank] * (cols - 3)]
    for i in range(0, len(cands), cols):
        part = cands[i : i + cols]
        rows.append(part + [blank] * (cols - len(part)))
    gap = np.full((PAD, cols * W + (cols - 1) * PAD, 3), 255, np.uint8)
    lines = []
    for r in rows:
        bar = np.full((H, PAD, 3), 255, np.uint8)
        lines.append(np.hstack([x for t in r for x in (t, bar)][:-1]))
    divider = np.full((PAD * 4, lines[0].shape[1], 3), 255, np.uint8)
    out = [lines[0], divider]
    for line in lines[1:]:
        out += [line, gap]
    return np.vstack(out[:-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(LABELS / "sample.jsonl")
    for r in rows:
        cv2.imwrite(
            str(a.out / f"{r['clip_id']}.jpg"),
            sheet(r, a.run / "frames"),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    letters = {
        r["clip_id"]: {
            string.ascii_uppercase[i]: n["clip_id"] for i, n in enumerate(r["neighbours"])
        }
        for r in rows
    }
    (a.out / "letters.json").write_text(json.dumps(letters, indent=1))
    print(json.dumps({"sheets": len(rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
