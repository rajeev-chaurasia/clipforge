"""The review console's API: the dataset overview, every candidate clip with its
frames and decision, and the labeling queue.

    CLIPFORGE_RUN=var/run-full uv run uvicorn clipforge.api:app --port 8000
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from clipforge.labels import LABELS
from clipforge.pipeline import read_jsonl, write_jsonl

RUN = Path(os.environ.get("CLIPFORGE_RUN", "var/run-full"))
FINAL = LABELS / "labels.jsonl"
app = FastAPI(title="ClipForge")
lock = threading.Lock()
app.mount("/media/frames", StaticFiles(directory=RUN / "frames", check_dir=False), name="frames")
app.mount(
    "/media/previews", StaticFiles(directory=RUN / "previews", check_dir=False), name="previews"
)

FIELDS = (
    "clip_id",
    "source_id",
    "source_title",
    "start_s",
    "end_s",
    "duration_s",
    "frame_times_s",
    "brightness",
    "contrast",
    "sharpness",
    "motion",
    "blank_frac",
    "loudness_db",
    "silence_ratio",
    "decision",
    "reasons",
    "duplicate_of",
    "duplicate_group",
    "split",
)


@cache
def table() -> list[dict[str, Any]]:
    path = RUN / "manifest.parquet"
    if not path.exists():
        raise HTTPException(503, "the manifest has not been written yet")
    rows: list[dict[str, Any]] = pq.read_table(path, columns=list(FIELDS)).to_pylist()
    return rows


@cache
def by_id() -> dict[str, dict[str, Any]]:
    return {r["clip_id"]: r for r in table()}


def card(r: dict[str, Any]) -> dict[str, Any]:
    return {
        **r,
        "thumb": f"/media/frames/{r['clip_id']}_1.jpg",
        "frames": [f"/media/frames/{r['clip_id']}_{k}.jpg" for k in range(3)],
        "preview": f"/media/previews/{r['clip_id']}.mp4"
        if (RUN / "previews" / f"{r['clip_id']}.mp4").exists()
        else None,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    rows = table()
    films = {r["source_id"] for r in rows}
    hours: Counter[str] = Counter()
    for r in rows:
        if r["split"]:
            hours[r["split"]] += r["duration_s"] / 3600
    probes = read_jsonl(RUN / "probes.jsonl")
    reasons = Counter(x for r in rows for x in r["reasons"])
    return {
        "films": len(films),
        "hours": round(sum(p["duration_s"] for p in probes) / 3600, 2),
        "candidates": len(rows),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "reasons": dict(reasons),
        "split_hours": {k: round(v, 2) for k, v in hours.items()},
        "reviewed": len(read_jsonl(FINAL)) if FINAL.exists() else 0,
        "to_review": len(read_jsonl(LABELS / "sample.jsonl")),
    }


@app.get("/api/clips")
def clips(decision: str = "", q: str = "", offset: int = 0, limit: int = 60) -> dict[str, Any]:
    rows = [
        r
        for r in table()
        if (not decision or r["decision"] == decision)
        and (not q or q.lower() in r["source_title"].lower())
    ]
    return {"total": len(rows), "clips": [card(r) for r in rows[offset : offset + limit]]}


@app.get("/api/clips/{clip_id}")
def clip(clip_id: str) -> dict[str, Any]:
    r = by_id().get(clip_id)
    if r is None:
        raise HTTPException(404, "no such clip")
    group = [card(x) for x in table() if x["duplicate_group"] == r["duplicate_group"]]
    return {**card(r), "group": group if len(group) > 1 else []}


def merged() -> list[dict[str, Any]]:
    final = {x["clip_id"]: x for x in read_jsonl(FINAL)} if FINAL.exists() else {}
    pre = (
        {x["clip_id"]: x for x in read_jsonl(LABELS / "prelabels.jsonl")}
        if (LABELS / "prelabels.jsonl").exists()
        else {}
    )
    out = []
    for s in read_jsonl(LABELS / "sample.jsonl"):
        cid = s["clip_id"]
        r = by_id()[cid]
        out.append(
            {
                **card(r),
                "set": s["set"],
                "suggested": pre.get(cid),
                "label": final.get(cid),
                "neighbours": [
                    {
                        **card(by_id()[n["clip_id"]]),
                        "cosine": n["cosine"],
                        "phash_distance": n["phash_distance"],
                    }
                    for n in s["neighbours"]
                ],
            }
        )
    return out


@app.get("/api/review")
def review() -> list[dict[str, Any]]:
    return merged()


class Label(BaseModel):
    label: str
    same_footage: list[str] = []
    low_reason: str | None = None


@app.post("/api/review/{clip_id}")
def save(clip_id: str, body: Label) -> dict[str, Any]:
    if body.label not in ("keep", "duplicate", "low_information"):
        raise HTTPException(400, "label must be keep, duplicate or low_information")
    sample = {s["clip_id"]: s for s in read_jsonl(LABELS / "sample.jsonl")}
    if clip_id not in sample:
        raise HTTPException(404, "that clip is not in the labeling sample")
    allowed = {n["clip_id"] for n in sample[clip_id]["neighbours"]}
    if body.label == "duplicate" and (not body.same_footage or set(body.same_footage) - allowed):
        raise HTTPException(400, "a duplicate names one or more of the shown candidates")
    pre = (
        {x["clip_id"]: x for x in read_jsonl(LABELS / "prelabels.jsonl")}
        if (LABELS / "prelabels.jsonl").exists()
        else {}
    )
    suggested = pre.get(clip_id)
    row = {
        "clip_id": clip_id,
        "set": sample[clip_id]["set"],
        "label": body.label,
        "same_footage": sorted(body.same_footage) if body.label == "duplicate" else [],
        "low_reason": body.low_reason if body.label == "low_information" else None,
        "by": "reviewer",
        "changed_suggestion": None
        if suggested is None
        else (
            suggested["label"] != body.label
            or sorted(suggested["same_footage"]) != sorted(body.same_footage)
        ),
    }
    with lock:
        rows = {x["clip_id"]: x for x in read_jsonl(FINAL)} if FINAL.exists() else {}
        rows[clip_id] = row
        write_jsonl(FINAL, [rows[k] for k in sorted(rows)])
    return row


@app.get("/api/run")
def run_info() -> dict[str, Any]:
    out: dict[str, Any] = (
        json.loads((RUN / "vm.json").read_text()) if (RUN / "vm.json").exists() else {}
    )
    return out
