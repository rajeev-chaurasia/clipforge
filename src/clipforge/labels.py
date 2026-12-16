"""The 300 clips held out for labeling, and what a reviewer sees for each.

The clips are drawn uniformly at random from all candidates, before any filter
runs, so the sample says nothing about which clips the filters flag. The first
100 are for tuning thresholds; the other 200 are held out. For each one the
review screen offers its nearest neighbours by CLIP and by perceptual hash, a
list that depends on no threshold.

    uv run python -m clipforge.labels choose RUN
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from clipforge.features import hamming
from clipforge.pipeline import read_jsonl, write_jsonl

LABELS = Path("data/labels")
N, DEV, NEIGHBOURS = 300, 100, 5


def choose(clips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked = sorted(
        clips, key=lambda c: hashlib.sha256(f"label:{c['clip_id']}".encode()).hexdigest()
    )
    return [
        {"clip_id": c["clip_id"], "set": "dev" if i < DEV else "test"}
        for i, c in enumerate(ranked[:N])
    ]


def neighbours(i: int, emb: Any, ph: Any) -> list[dict[str, Any]]:
    cos = emb.astype(np.float32) @ emb[i].astype(np.float32)
    cos[i] = -2
    dist = hamming(ph[:, :, None], ph[i][None, None, :]).min(axis=(1, 2))
    dist[i] = 999
    out: dict[int, dict[str, Any]] = {}
    for j in np.argsort(-cos)[:NEIGHBOURS]:
        out[int(j)] = {"by": ["clip"]}
    for j in np.argsort(dist, kind="stable")[:NEIGHBOURS]:
        out.setdefault(int(j), {"by": []})["by"].append("phash")
    return [
        {"index": j, "cosine": round(float(cos[j]), 4), "phash_distance": int(dist[j]), **v}
        for j, v in out.items()
    ]


def build(run: Path) -> dict[str, Any]:
    clips = read_jsonl(run / "clips.jsonl")
    emb, ph = np.load(run / "embeddings.npy"), np.load(run / "phash.npy")
    index = {c["clip_id"]: i for i, c in enumerate(clips)}
    chosen = choose(clips)
    rows = []
    for c in chosen:
        near = neighbours(index[c["clip_id"]], emb, ph)
        rows.append(
            {**c, "neighbours": [{"clip_id": clips[n.pop("index")]["clip_id"], **n} for n in near]}
        )
    LABELS.mkdir(parents=True, exist_ok=True)
    write_jsonl(LABELS / "sample.jsonl", rows)
    return {"chosen": len(rows), "to_preview": len(preview_ids(rows))}


def preview_ids(rows: list[dict[str, Any]]) -> list[str]:
    ids = {r["clip_id"] for r in rows} | {n["clip_id"] for r in rows for n in r["neighbours"]}
    return sorted(ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["choose"])
    ap.add_argument("run", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.run)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
