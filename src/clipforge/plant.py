"""Planted duplicates with known answers.

500 candidate clips are copied out of their films with one change each: heavy
re-encoding at a lower resolution, a centre crop, a brightness and contrast
shift, a trim at both ends, or a box covering part of the picture. Each copy
goes through the same probe, frame sampling, hashing and embedding as the
corpus, and the duplicate filter has to find its original among every
candidate clip.

    uv run python -m clipforge.plant make MEDIA RUN [--n 500]
    uv run python -m clipforge.plant features RUN
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from clipforge import config, features, probe, sample
from clipforge.pipeline import read_jsonl, write_jsonl

TRANSFORMS = {
    "reencode": "scale=320:-2,format=yuv420p",
    "crop": "crop=iw*0.85:ih*0.85,scale=iw/0.85:ih/0.85,setsar=1",
    "brightness": "eq=brightness=0.10:contrast=1.15",
    "trim": None,
    "box": "drawbox=x=iw*0.62:y=ih*0.66:w=iw*0.34:h=ih*0.28:color=white@0.85:t=fill",
}


def choose(clips: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    pool = [c for c in clips if c["duration_s"] >= 4.0]
    pool.sort(key=lambda c: hashlib.sha256(f"plant:{c['clip_id']}".encode()).hexdigest())
    return pool[:n]


def make_one(job: tuple[int, dict[str, Any], str, Path, Path]) -> dict[str, Any]:
    i, c, kind, media, out = job
    start, end = c["start_s"], c["end_s"]
    if kind == "trim":
        start, end = start + 0.75, end - 0.75
    vf = TRANSFORMS[kind]
    crf = "40" if kind == "reencode" else "23"
    name = f"plant-{i:04d}"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        str(media / f"{c['source_id']}.mp4"),
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        crf,
        "-preset",
        "veryfast",
    ]
    cmd += (["-vf", vf] if vf else []) + [str(out / f"{name}.mp4")]
    subprocess.run(cmd, check=True)
    return {"id": name, "original": c["clip_id"], "transform": kind}


def make(media: Path, run: Path, n: int, workers: int) -> None:
    clips = read_jsonl(run / "clips.jsonl")
    out = run / "planted"
    out.mkdir(parents=True, exist_ok=True)
    kinds = list(TRANSFORMS)
    jobs = [(i, c, kinds[i % len(kinds)], media, out) for i, c in enumerate(choose(clips, n))]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(make_one, jobs))
    write_jsonl(run / "planted.jsonl", rows)


def frames_of(row: dict[str, Any], run: Path) -> list[dict[str, Any]]:
    cfg = config.load(config.PIPELINE)
    path = run / "planted" / f"{row['id']}.mp4"
    meta = probe.normalize(row["id"], probe.raw(path))
    clip = [
        {
            "clip_id": row["id"],
            "start_s": meta["video_start_s"],
            "duration_s": meta["duration_s"] - 0.05,
        }
    ]
    s = cfg["sampling"]
    return sample.sample(path, meta, clip, s["fractions"], s["short_side"], run / "planted_frames")


def featurize(run: Path, workers: int, batch: int) -> dict[str, Any]:
    rows = read_jsonl(run / "planted.jsonl")
    with ProcessPoolExecutor(workers) as pool:
        frames = list(pool.map(frames_of, rows, [run] * len(rows)))
    k = len(config.load(config.PIPELINE)["sampling"]["fractions"])
    paths = [
        run / "planted_frames" / f["file"]
        for fr in frames
        for f in sorted(fr, key=lambda x: x["k"])
    ]
    if len(paths) != k * len(rows):
        raise ValueError("a planted copy is missing sampled frames")
    vecs, speed = features.embed(paths, batch, features.Embedder())
    ph = np.array([features.phash(features.imread(p)) for p in paths], np.uint64)
    mean = vecs.reshape(len(rows), k, -1).mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    np.save(run / "planted_embeddings.npy", mean.astype(np.float16))
    np.save(run / "planted_phash.npy", ph.reshape(len(rows), k))
    return speed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("media", type=Path)
    m.add_argument("run", type=Path)
    m.add_argument("--n", type=int, default=500)
    m.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("features")
    f.add_argument("run", type=Path)
    f.add_argument("--workers", type=int, default=8)
    f.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(a.media, a.run, a.n, a.workers)
    else:
        print(json.dumps(featurize(a.run, a.workers, a.batch)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
