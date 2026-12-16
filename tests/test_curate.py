from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow.parquet as pq

from clipforge import filters, manifest, split

FILTERS: dict[str, Any] = {
    "duplicates": {"signals": ["phash", "clip"], "phash_max_distance": 4, "clip_min_cosine": 0.95},
    "low_information": {
        "rules": ["blank", "blurry", "static_silent"],
        "blank_min_fraction": 0.6,
        "blurry_max_sharpness": 50,
        "static_max_motion": 0.05,
        "silent_min_ratio": 0.9,
    },
}


def clip(i: int, source: str, **kw: Any) -> dict[str, Any]:
    base = {
        "clip_id": f"{source}-{i:04d}",
        "source_id": source,
        "start_s": i * 5.0,
        "end_s": i * 5.0 + 5,
        "duration_s": 5.0,
        "brightness": 0.4,
        "contrast": 0.2,
        "sharpness": 500.0,
        "motion": 0.5,
        "blank_frac": 0.0,
        "loudness_db": -20.0,
        "silence_ratio": 0.0,
    }
    return {**base, **kw}


def world() -> tuple[list[dict[str, Any]], Any, Any]:
    clips = [
        clip(0, "a"),
        clip(1, "a", sharpness=900.0),
        clip(2, "b"),
        clip(3, "b"),
        clip(4, "c", blank_frac=0.9),
        clip(5, "c", motion=0.01, silence_ratio=1.0),
        clip(6, "d"),
    ]
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(7, 512)).astype(np.float32)
    emb[1] = emb[0] + 0.05 * rng.normal(size=512)  # a-0001 looks like a-0000 to CLIP only
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ph = rng.integers(0, 2**63, size=(7, 3), dtype=np.uint64)
    ph[3, 1] = ph[2, 0] ^ np.uint64(0b101)  # b-0003 shares a frame with b-0002, 2 bits off
    return clips, emb.astype(np.float16), ph


def test_decisions_name_one_keeper_per_group_and_every_reason() -> None:
    clips, emb, ph = world()
    d = {x["clip_id"]: x for x in filters.decide(clips, emb, ph, FILTERS)}
    # a-0000 and a-0001 match by CLIP; the sharper one is kept.
    assert d["a-0001"]["decision"] == "keep" and d["a-0000"]["duplicate_of"] == "a-0001"
    # b-0002 and b-0003 match only by hash (2 bits apart).
    assert d["b-0003"]["decision"] == "duplicate" or d["b-0002"]["decision"] == "duplicate"
    assert d["c-0004"]["reasons"] == ["blank"] and d["c-0005"]["reasons"] == ["static_silent"]
    assert d["d-0006"]["decision"] == "keep" and d["d-0006"]["group_size"] == 1


def test_each_signal_alone_finds_only_its_own_pairs() -> None:
    _clips, emb, ph = world()
    only_hash = {**FILTERS["duplicates"], "signals": ["phash"]}
    only_clip = {**FILTERS["duplicates"], "signals": ["clip"]}
    assert filters.duplicate_pairs(emb, ph, only_hash) == {(2, 3)}
    assert filters.duplicate_pairs(emb, ph, only_clip) == {(0, 1)}


def test_source_aware_split_never_divides_a_film_or_a_duplicate_group() -> None:
    clips = [clip(i, f"film{i % 12}") for i in range(120)]
    decisions = [{"clip_id": c["clip_id"], "group": c["clip_id"]} for c in clips]
    # film0 and film1 share footage, so they must land together.
    decisions[1]["group"] = clips[0]["clip_id"]
    where = split.assign(clips, decisions, {c["clip_id"] for c in clips})
    pairs = [(clips[0]["clip_id"], clips[1]["clip_id"])]
    assert split.leaks(where, clips, pairs) == {
        "duplicate_pairs_across_splits": 0,
        "films_in_several_splits": 0,
    }
    assert set(where.values()) == {"train", "val", "test"}
    control = split.random_split([c["clip_id"] for c in clips])
    assert split.leaks(control, clips, pairs)["films_in_several_splits"] > 0


def test_manifest_round_trips_with_its_schema(tmp_path: Any) -> None:
    clips, emb, ph = world()
    decisions = filters.decide(clips, emb, ph, FILTERS)
    samples = [
        {
            "clip_id": c["clip_id"],
            "k": k,
            "got_s": c["start_s"] + k,
            "file": f"{c['clip_id']}_{k}.jpg",
        }
        for c in clips
        for k in range(3)
    ]
    probes = {s: {"fps": 25.0, "display_width": 320, "display_height": 240} for s in "abcd"}
    sources = {s: {"title": s.upper(), "license": "public domain"} for s in "abcd"}
    t = manifest.table(clips, decisions, samples, probes, sources, emb, ph, {"d-0006": "train"})
    manifest.write(t, tmp_path / "m.parquet")
    back = pq.read_table(tmp_path / "m.parquet")
    assert back.schema.equals(manifest.SCHEMA) and back.num_rows == 7
    row = back.to_pylist()[6]
    assert row["split"] == "train" and len(row["embedding"]) == 512 and len(row["phash"]) == 3
