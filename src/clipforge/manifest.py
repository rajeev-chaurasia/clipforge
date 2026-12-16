"""Write the dataset manifest as Parquet: one row per candidate clip with its
source, exact timestamps, sampled frames, features, filter decision and split."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

SCHEMA = pa.schema(
    [
        pa.field(name, kind)
        for name, kind in [
            ("clip_id", pa.string()),
            ("source_id", pa.string()),
            ("source_title", pa.string()),
            ("license", pa.string()),
            ("start_s", pa.float64()),
            ("end_s", pa.float64()),
            ("duration_s", pa.float64()),
            ("fps", pa.float64()),
            ("width", pa.int32()),
            ("height", pa.int32()),
            ("frame_times_s", pa.list_(pa.float64())),
            ("frame_files", pa.list_(pa.string())),
            ("audio_file", pa.string()),
            ("brightness", pa.float32()),
            ("contrast", pa.float32()),
            ("sharpness", pa.float32()),
            ("motion", pa.float32()),
            ("blank_frac", pa.float32()),
            ("loudness_db", pa.float32()),
            ("silence_ratio", pa.float32()),
            ("phash", pa.list_(pa.uint64())),
            ("embedding", pa.list_(pa.float16(), 512)),
            ("decision", pa.string()),
            ("reasons", pa.list_(pa.string())),
            ("duplicate_of", pa.string()),
            ("duplicate_group", pa.string()),
            ("split", pa.string()),
        ]
    ]
)


def table(
    clips: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    probes: dict[str, dict[str, Any]],
    sources: dict[str, dict[str, Any]],
    emb: NDArray[np.float16],
    ph: NDArray[np.uint64],
    split: dict[str, str],
) -> pa.Table:
    frames: dict[str, list[dict[str, Any]]] = {}
    for s in samples:
        frames.setdefault(s["clip_id"], []).append(s)
    rows: dict[str, list[Any]] = {f.name: [] for f in SCHEMA}
    for i, (c, d) in enumerate(zip(clips, decisions, strict=True)):
        p, src = probes[c["source_id"]], sources[c["source_id"]]
        fr = sorted(frames[c["clip_id"]], key=lambda s: s["k"])
        values = {
            **{
                k: c[k]
                for k in (
                    "clip_id",
                    "source_id",
                    "start_s",
                    "end_s",
                    "duration_s",
                    "brightness",
                    "contrast",
                    "sharpness",
                    "motion",
                    "blank_frac",
                    "loudness_db",
                    "silence_ratio",
                )
            },
            "source_title": src["title"],
            "license": src["license"],
            "fps": p["fps"],
            "width": p["display_width"],
            "height": p["display_height"],
            "frame_times_s": [s["got_s"] for s in fr],
            "frame_files": [f"frames/{s['file']}" for s in fr],
            "audio_file": f"audio/{c['source_id']}.wav",
            "phash": [int(x) for x in ph[i]],
            "embedding": emb[i],
            "decision": d["decision"],
            "reasons": d["reasons"],
            "duplicate_of": d["duplicate_of"],
            "duplicate_group": d["group"],
            "split": split.get(c["clip_id"]),
        }
        for k, v in values.items():
            rows[k].append(v)
    return pa.Table.from_pydict(rows, schema=SCHEMA)


def write(t: pa.Table, path: Path) -> None:
    pq.write_table(t, path, compression="zstd")
