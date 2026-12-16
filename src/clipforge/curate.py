"""Apply the filters, split the kept clips and write the manifest.

uv run python -m clipforge.curate RUN [--out RUN/manifest.parquet]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from clipforge import config, filters, manifest, split
from clipforge.pipeline import read_jsonl


def load(run: Path) -> tuple[list[dict[str, Any]], Any, Any]:
    clips = read_jsonl(run / "clips.jsonl")
    return clips, np.load(run / "embeddings.npy"), np.load(run / "phash.npy")


def curate(run: Path, out: Path) -> dict[str, Any]:
    clips, emb, ph = load(run)
    cfg = config.load(config.FILTERS)
    decisions = filters.decide(clips, emb, ph, cfg)
    kept = [c for c, d in zip(clips, decisions, strict=True) if d["decision"] == "keep"]
    where = split.assign(clips, decisions, {c["clip_id"] for c in kept})
    probes = {p["id"]: p for p in read_jsonl(run / "probes.jsonl")}
    sources = {s["id"]: s for s in read_jsonl(Path("data/sources.jsonl"))}
    t = manifest.table(
        clips, decisions, read_jsonl(run / "samples.jsonl"), probes, sources, emb, ph, where
    )
    manifest.write(t, out)
    hours: Counter[str] = Counter()
    for c in kept:
        hours[where[c["clip_id"]]] += c["duration_s"] / 3600
    return {
        "candidates": len(clips),
        "decisions": dict(Counter(d["decision"] for d in decisions)),
        "split_hours": {k: round(v, 2) for k, v in sorted(hours.items())},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(curate(a.run, a.out or a.run / "manifest.parquet")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
