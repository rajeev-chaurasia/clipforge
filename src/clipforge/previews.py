"""Short low-resolution previews, with sound, of the clips a reviewer looks at.

uv run python -m clipforge.previews MEDIA RUN
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from clipforge.labels import LABELS, preview_ids
from clipforge.pipeline import read_jsonl


def one(job: tuple[dict[str, Any], Path, Path]) -> str:
    c, media, out = job
    dest = out / f"{c['clip_id']}.mp4"
    if not dest.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{c['start_s']:.3f}",
                "-to",
                f"{c['end_s']:.3f}",
                "-i",
                str(media / f"{c['source_id']}.mp4"),
                "-vf",
                "scale=-2:240",
                "-c:v",
                "libx264",
                "-crf",
                "30",
                "-preset",
                "veryfast",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
    return str(c["clip_id"])


def make(media: Path, run: Path, workers: int) -> dict[str, Any]:
    wanted = set(preview_ids(read_jsonl(LABELS / "sample.jsonl")))
    clips = [c for c in read_jsonl(run / "clips.jsonl") if c["clip_id"] in wanted]
    out = run / "previews"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(one, [(c, media, out) for c in clips]))
    return {"previews": len(done)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("media", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    print(json.dumps(make(a.media, a.run, a.workers)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
