"""Run sources through the whole pipeline.

    uv run python -m clipforge.pipeline ingest MEDIA RUN [--workers N] [--limit N]
    uv run python -m clipforge.pipeline features RUN [--batch 256]

`ingest` handles each source in its own process: ffprobe, one analysis pass for
cuts and per-frame statistics, clips, sampled frames and audio. A source that
finished is not redone when the run is started again. `features` then embeds
every sampled frame in GPU batches and hashes it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from clipforge import audio, config, features, probe, sample, scenes


def process(source_id: str, media: Path, run: Path) -> dict[str, Any]:
    cfg = config.load(config.PIPELINE)
    out = run / "sources" / source_id
    done = out / "done.json"
    if done.exists():
        cached: dict[str, Any] = json.loads(done.read_text())
        return cached
    out.mkdir(parents=True, exist_ok=True)
    path = media / f"{source_id}.mp4"
    timing: dict[str, float] = {}

    t = time.perf_counter()
    raw = probe.raw(path)
    (out / "probe_raw.json").write_text(json.dumps(raw))
    meta = probe.normalize(source_id, raw)
    timing["probe"] = time.perf_counter() - t

    t = time.perf_counter()
    stats = scenes.analyze(path, meta, cfg["analysis"]["fps"], cfg["analysis"]["width"])
    stats.save(out / "stats.npz")
    rows = scenes.clips(source_id, stats, meta["duration_s"], cfg)
    timing["scenes"] = time.perf_counter() - t

    t = time.perf_counter()
    s = cfg["sampling"]
    samples = sample.sample(path, meta, rows, s["fractions"], s["short_side"], run / "frames")
    timing["sample"] = time.perf_counter() - t

    t = time.perf_counter()
    a = cfg["audio"]
    wav = run / "audio" / f"{source_id}.wav"
    has_audio = meta["audio_codec"] is not None and audio.extract(path, wav, a["rate"])
    db = audio.levels(*audio.read(wav), a["window_ms"]) if has_audio else np.zeros(0, np.float32)
    for c in rows:
        c.update(features.summarize(stats, c["start_s"], c["end_s"]))
        c.update(audio.clip_audio(db, a["window_ms"], c["start_s"], c["end_s"], a["silence_dbfs"]))
    timing["audio"] = time.perf_counter() - t

    result = {
        "probe": meta,
        "clips": rows,
        "samples": samples,
        "has_audio": has_audio,
        "timing": {k: round(v, 3) for k, v in timing.items()},
    }
    done.write_text(json.dumps(result))
    return result


def ingest(media: Path, run: Path, ids: list[str], workers: int) -> dict[str, Any]:
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    failed = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {pool.submit(process, sid, media, run): sid for sid in ids}
        for fut in as_completed(jobs):
            sid = jobs[fut]
            try:
                results[sid] = fut.result()
                print(f"done {sid}: {len(results[sid]['clips'])} clips", file=sys.stderr)
            except Exception as e:
                failed.append(sid)
                print(f"failed {sid}: {e}", file=sys.stderr)
    wall = time.perf_counter() - t0
    order = [sid for sid in ids if sid in results]
    write_jsonl(run / "probes.jsonl", [results[s]["probe"] for s in order])
    write_jsonl(run / "clips.jsonl", [c for s in order for c in results[s]["clips"]])
    write_jsonl(run / "samples.jsonl", [x for s in order for x in results[s]["samples"]])
    hours = sum(results[s]["probe"]["duration_s"] for s in order) / 3600
    summary = {
        "sources": len(order),
        "failed": failed,
        "workers": workers,
        "wall_s": round(wall, 1),
        "video_hours": round(hours, 3),
        "stage_s": {
            k: round(sum(results[s]["timing"][k] for s in order), 1)
            for k in ("probe", "scenes", "sample", "audio")
        },
    }
    (run / f"ingest-{workers}w.json").write_text(json.dumps(summary, indent=1))
    return summary


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def featurize(run: Path, batch: int) -> dict[str, Any]:
    clips = read_jsonl(run / "clips.jsonl")
    samples = read_jsonl(run / "samples.jsonl")
    k = max(s["k"] for s in samples) + 1
    index = {c["clip_id"]: i for i, c in enumerate(clips)}
    paths = [run / "frames" / s["file"] for s in samples]
    vecs, speed = features.embed(paths, batch, features.Embedder())
    hashes = np.array([features.phash(features.imread(p)) for p in paths], np.uint64)
    emb = np.zeros((len(clips), k, 512), np.float32)
    ph = np.zeros((len(clips), k), np.uint64)
    seen = np.zeros((len(clips), k), bool)
    for s, v, h in zip(samples, vecs, hashes, strict=True):
        i = index[s["clip_id"]]
        emb[i, s["k"]], ph[i, s["k"]], seen[i, s["k"]] = v, h, True
    if not seen.all():
        raise ValueError(f"{int((~seen).sum())} frames were never sampled")
    mean = emb.mean(axis=1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    np.save(run / "embeddings.npy", mean.astype(np.float16))
    np.save(run / "frame_embeddings.npy", emb.astype(np.float16))
    np.save(run / "phash.npy", ph)
    (run / "embed-speed.json").write_text(json.dumps(speed, indent=1))
    return speed


def bench(run: Path, n: int) -> list[dict[str, Any]]:
    """Embedding speed on the same frames at several batch sizes, and on the CPU."""
    import torch

    paths = [run / "frames" / s["file"] for s in read_jsonl(run / "samples.jsonl")[:n]]
    gpu = features.Embedder()
    rows = [features.embed(paths[:256], 64, gpu)[1]]  # warm-up, not reported
    rows = [features.embed(paths, b, gpu)[1] for b in (1, 16, 64, 256)]
    cpu = features.Embedder(torch.device("cpu"))
    rows.append(features.embed(paths[: n // 4], 64, cpu)[1])
    (run / "embed-bench.json").write_text(json.dumps(rows, indent=1))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest")
    i.add_argument("media", type=Path)
    i.add_argument("run", type=Path)
    i.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    i.add_argument("--limit", type=int, default=0)
    i.add_argument("--ids", default="")
    b = sub.add_parser("bench")
    b.add_argument("run", type=Path)
    b.add_argument("--frames", type=int, default=4096)
    f = sub.add_parser("features")
    f.add_argument("run", type=Path)
    f.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    if a.cmd == "ingest":
        rows = read_jsonl(Path("data/sources.jsonl"))
        ids = [r["id"] for r in rows if (a.media / f"{r['id']}.mp4").exists()]
        if a.ids:
            ids = [x for x in ids if x in a.ids.split(",")]
        ids = ids[: a.limit or None]
        print(json.dumps(ingest(a.media, a.run, ids, a.workers)))
    elif a.cmd == "bench":
        print(json.dumps(bench(a.run, a.frames)))
    else:
        print(json.dumps(featurize(a.run, a.batch)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
