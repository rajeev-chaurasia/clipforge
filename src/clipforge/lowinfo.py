"""A second, larger check of the low-information filter.

Low-information clips are rare (about one in twenty), so a uniform sample says
little about them. This round draws 300 new clips, none from the first round:
for each of dev and test, 100 from a "suspect" stratum fixed before labeling
(any frame-statistics hint of blankness, blur or stillness) and 50 from the
rest. Every estimate weights each clip by its stratum's population over its
sample size, so precision and recall describe the whole candidate set.

    uv run python -m clipforge.lowinfo choose RUN
    uv run python -m clipforge.lowinfo sheets RUN OUT
    uv run python -m clipforge.lowinfo merge ANSWERS...
    uv run python -m clipforge.lowinfo tune RUN
    uv run python -m clipforge.lowinfo score RUN [--evidence evidence]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from clipforge import config
from clipforge.filters import low_information
from clipforge.labels import LABELS as FIRST
from clipforge.pipeline import read_jsonl, write_jsonl
from clipforge.sheets import tile

LABELS = Path("data/labels-2")
PER_SET = {"suspect": 100, "rest": 50}
FEATURES = ("blank_frac", "sharpness", "motion", "silence_ratio", "brightness", "contrast")


def thresholds(clips: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "sharpness_p10": float(np.percentile([c["sharpness"] for c in clips], 10)),
        "motion_p10": float(np.percentile([c["motion"] for c in clips], 10)),
    }


def suspect(c: dict[str, Any], t: dict[str, float]) -> bool:
    return bool(
        c["blank_frac"] >= 0.2
        or c["sharpness"] <= t["sharpness_p10"]
        or c["motion"] <= t["motion_p10"]
    )


def choose(run: Path) -> dict[str, Any]:
    clips = read_jsonl(run / "clips.jsonl")
    t = thresholds(clips)
    used = {r["clip_id"] for r in read_jsonl(FIRST / "sample.jsonl")}
    strata: dict[str, list[dict[str, Any]]] = {"suspect": [], "rest": []}
    for c in clips:
        strata["suspect" if suspect(c, t) else "rest"].append(c)
    rows = []
    for name, members in strata.items():
        pool = sorted(
            (c for c in members if c["clip_id"] not in used),
            key=lambda c: hashlib.sha256(f"low:{c['clip_id']}".encode()).hexdigest(),
        )
        n = PER_SET[name]
        for split, part in (("dev", pool[:n]), ("test", pool[n : 2 * n])):
            # Each set is its own sample of the full population.
            w = len(members) / n
            rows += [
                {"clip_id": c["clip_id"], "set": split, "stratum": name, "weight": w} for c in part
            ]
    rows.sort(key=lambda r: hashlib.sha256(f"order:{r['clip_id']}".encode()).hexdigest())
    LABELS.mkdir(parents=True, exist_ok=True)
    write_jsonl(LABELS / "sample.jsonl", rows)
    meta = {**t, "population": {k: len(v) for k, v in strata.items()}}
    (LABELS / "strata.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return {"chosen": len(rows), **meta}


def sheets(run: Path, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(LABELS / "sample.jsonl")
    bar = np.full((240, 8, 3), 255, np.uint8)
    for r in rows:
        tiles = [
            tile(run / "frames" / f"{r['clip_id']}_{k}.jpg", name)
            for k, name in enumerate(("start", "middle", "end"))
        ]
        cv2.imwrite(
            str(out / f"{r['clip_id']}.jpg"),
            np.hstack([tiles[0], bar, tiles[1], bar, tiles[2]]),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    return {"sheets": len(rows)}


def merge(paths: list[Path]) -> dict[str, Any]:
    sample = {r["clip_id"]: r for r in read_jsonl(LABELS / "sample.jsonl")}
    out = []
    for p in paths:
        for a in read_jsonl(p):
            low = bool(a["low_information"])
            out.append(
                {
                    **sample[a["clip_id"]],
                    "by": "labeling model",
                    "label": "low_information" if low else "ok",
                    "low_reason": a.get("low_reason") if low else None,
                }
            )
    if sorted(r["clip_id"] for r in out) != sorted(sample):
        raise ValueError("the answers do not cover every sampled clip exactly once")
    write_jsonl(LABELS / "labels.jsonl", sorted(out, key=lambda r: r["clip_id"]))
    return {"labels": len(out)}


def wscores(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    """Precision and recall over the whole candidate set, from a stratified sample."""
    tp = fp = fn = 0.0
    raw = {"tp": 0, "fp": 0, "fn": 0}
    for r in rows:
        t, p = r["label"] == "low_information", bool(low_information(r, cfg))
        if t and p:
            tp += r["weight"]
            raw["tp"] += 1
        elif p:
            fp += r["weight"]
            raw["fp"] += 1
        elif t:
            fn += r["weight"]
            raw["fn"] += 1
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {
        "n": len(rows),
        **raw,
        "positives": raw["tp"] + raw["fn"],
        "precision": None if prec is None else round(prec, 4),
        "recall": None if rec is None else round(rec, 4),
        "f1": round(f1, 4),
    }


def labeled(run: Path) -> list[dict[str, Any]]:
    feats = {c["clip_id"]: c for c in read_jsonl(run / "clips.jsonl")}
    return [
        {**r, **{k: feats[r["clip_id"]][k] for k in FEATURES}}
        for r in read_jsonl(LABELS / "labels.jsonl")
    ]


def grid() -> list[dict[str, Any]]:
    t = json.loads((LABELS / "strata.json").read_text())
    sharp = [0.0, 25.0, 50.0, 100.0, round(t["sharpness_p10"] / 2, 1)]
    out = []
    for b, s, m in itertools.product(
        [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01],
        sharp,
        [0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2],
    ):
        for still in ("still", "static_silent"):
            out.append(
                {
                    "rules": ["blank", "blurry", still],
                    "blank_min_fraction": b,
                    "blurry_max_sharpness": s,
                    "static_max_motion": m,
                    "still_max_motion": m,
                    "silent_min_ratio": 0.9,
                }
            )
    return out


def tune(run: Path) -> dict[str, Any]:
    dev = [r for r in labeled(run) if r["set"] == "dev"]
    best = max(grid(), key=lambda c: (wscores(dev, c)["f1"], wscores(dev, c)["precision"] or 0))
    cfg = config.load(config.FILTERS)
    cfg["low_information"] = best
    header = (
        "# Written by the evaluation from development labels only: duplicate\n"
        "# thresholds from the first label set, low-information thresholds from the\n"
        "# second. Neither set's held-out clips informed them.\n"
    )
    config.FILTERS.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return {"dev": wscores(dev, best), "config": best}


def score(run: Path, evidence: Path) -> dict[str, Any]:
    cfg = config.load(config.FILTERS)["low_information"]
    rows = labeled(run)
    for r in rows:
        r["predicted"] = low_information(r, cfg)
    ev, lb = evidence / "eval-2", evidence / "labels-2"
    for d in (ev, lb):
        d.mkdir(parents=True, exist_ok=True)
    write_jsonl(ev / "labeled.jsonl", rows)
    shutil.copy(config.FILTERS, ev / "filters.yaml")
    for name in ("sample.jsonl", "labels.jsonl", "strata.json"):
        shutil.copy(LABELS / name, lb / name)
    return {s: wscores([r for r in rows if r["set"] == s], cfg) for s in ("dev", "test")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["choose", "sheets", "merge", "tune", "score"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--evidence", type=Path, default=Path("evidence"))
    a = ap.parse_args(argv)
    if a.cmd == "choose":
        out = choose(Path(a.args[0]))
    elif a.cmd == "sheets":
        out = sheets(Path(a.args[0]), Path(a.args[1]))
    elif a.cmd == "merge":
        out = merge([Path(x) for x in a.args])
    elif a.cmd == "tune":
        out = tune(Path(a.args[0]))
    else:
        out = score(Path(a.args[0]), a.evidence)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
