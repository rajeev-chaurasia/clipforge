"""Score the filters against the labeled clips and the planted copies.

For each labeled clip we record its closest perceptual-hash distance and its
highest CLIP cosine to any other candidate, plus its quality features. A filter
setting then predicts from those numbers alone, so thresholds can be tuned on
the 100 dev labels and scored once on the 200 held-out ones, and the validator
can recompute every prediction from the committed rows.

    uv run python -m clipforge.evaluate tune RUN       (dev labels -> config/filters.yaml)
    uv run python -m clipforge.evaluate score RUN      (rows for evidence/eval, planted, labels)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from clipforge import config
from clipforge.features import hamming
from clipforge.filters import low_information
from clipforge.labels import LABELS
from clipforge.pipeline import read_jsonl, write_jsonl

LOW_FEATURES = ("blank_frac", "sharpness", "motion", "silence_ratio")
PHASH_GRID = list(range(0, 21, 2))
COSINE_GRID = [round(float(x), 2) for x in np.arange(0.86, 1.0, 0.01)]
SIGNALS = (("phash",), ("clip",), ("phash", "clip"))


def closest(run: Path, ids: list[str]) -> dict[str, dict[str, Any]]:
    clips = read_jsonl(run / "clips.jsonl")
    index = {c["clip_id"]: i for i, c in enumerate(clips)}
    emb = np.load(run / "embeddings.npy").astype(np.float32)
    ph = np.load(run / "phash.npy")
    flat = ph.reshape(-1)
    owner = np.repeat(np.arange(len(clips)), ph.shape[1])
    out = {}
    for cid in ids:
        i = index[cid]
        cos = emb @ emb[i]
        cos[i] = -2
        d = hamming(ph[i][:, None], flat[None, :]).min(axis=0)
        d[owner == i] = 999
        j = int(np.argmax(cos))
        out[cid] = {
            "max_cosine": round(float(cos[j]), 4),
            "cosine_partner": clips[j]["clip_id"],
            "min_phash": int(d.min()),
            "phash_partner": clips[int(owner[int(np.argmin(d))])]["clip_id"],
            **{k: clips[i][k] for k in LOW_FEATURES},
        }
    return out


def has_duplicate(r: dict[str, Any], cfg: dict[str, Any]) -> bool:
    return ("phash" in cfg["signals"] and r["min_phash"] <= cfg["phash_max_distance"]) or (
        "clip" in cfg["signals"] and r["max_cosine"] >= cfg["clip_min_cosine"]
    )


def predict(r: dict[str, Any], cfg: dict[str, Any]) -> str:
    if low_information(r, cfg["low_information"]):
        return "low_information"
    return "duplicate" if has_duplicate(r, cfg["duplicates"]) else "keep"


def wilson(k: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    p, z = k / n, 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(mid - half, 4), round(mid + half, 4)]


def scores(truth: list[bool], pred: list[bool]) -> dict[str, Any]:
    tp = sum(t and p for t, p in zip(truth, pred, strict=True))
    fp = sum(p and not t for t, p in zip(truth, pred, strict=True))
    fn = sum(t and not p for t, p in zip(truth, pred, strict=True))
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n": len(truth),
        "precision": None if prec is None else round(prec, 4),
        "recall": None if rec is None else round(rec, 4),
        "f1": round(f1, 4),
        "precision_ci": wilson(tp, tp + fp),
        "recall_ci": wilson(tp, tp + fn),
    }


def dup_scores(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    # A low-information clip is dropped before duplicates are considered.
    rows = [r for r in rows if r["label"] != "low_information"]
    return scores([r["label"] == "duplicate" for r in rows], [has_duplicate(r, cfg) for r in rows])


def low_scores(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    return scores(
        [r["label"] == "low_information" for r in rows],
        [bool(low_information(r, cfg)) for r in rows],
    )


def best_dup(rows: list[dict[str, Any]], signals: tuple[str, ...]) -> dict[str, Any]:
    best: tuple[float, float, dict[str, Any]] | None = None
    for d, c in itertools.product(PHASH_GRID, COSINE_GRID):
        cfg = {"signals": list(signals), "phash_max_distance": d, "clip_min_cosine": c}
        s = dup_scores(rows, cfg)
        key = (s["f1"], s["precision"] or 0.0)
        if best is None or key > best[:2]:
            best = (*key, cfg)
    assert best is not None
    return best[2]


def low_grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = {k: sorted({r[k] for r in rows}) for k in ("blank_frac", "sharpness", "motion")}
    grid = itertools.product(
        [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [round(float(np.quantile(values["sharpness"], q)), 1) for q in (0, 0.02, 0.05, 0.1)],
        [0.0, 0.02, 0.05, 0.08, 0.12, 0.2],
    )
    return [
        {
            "rules": ["blank", "blurry", "static_silent"],
            "blank_min_fraction": b,
            "blurry_max_sharpness": s,
            "static_max_motion": m,
            "silent_min_ratio": 0.9,
        }
        for b, s, m in grid
    ]


def best_low(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        low_grid(rows),
        key=lambda c: (low_scores(rows, c)["f1"], low_scores(rows, c)["precision"] or 0),
    )


def labeled(run: Path) -> list[dict[str, Any]]:
    labels = read_jsonl(LABELS / "labels.jsonl")
    near = closest(run, [x["clip_id"] for x in labels])
    return [{**x, **near[x["clip_id"]]} for x in labels]


def tune(run: Path) -> dict[str, Any]:
    dev = [r for r in labeled(run) if r["set"] == "dev"]
    dup = best_dup(dev, ("phash", "clip"))
    low = best_low(dev)
    cfg = {"duplicates": dup, "low_information": low}
    header = (
        "# Written by `python -m clipforge.evaluate tune` from the 100 dev labels only;\n"
        "# the 200 held-out labels never informed these thresholds.\n"
    )
    config.FILTERS.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return {
        "dev": len(dev),
        "duplicates": dup_scores(dev, dup),
        "low_information": low_scores(dev, low),
        "config": cfg,
    }


def planted(run: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    clips = read_jsonl(run / "clips.jsonl")
    index = {c["clip_id"]: i for i, c in enumerate(clips)}
    emb, ph = np.load(run / "embeddings.npy").astype(np.float32), np.load(run / "phash.npy")
    pe = np.load(run / "planted_embeddings.npy").astype(np.float32)
    pp = np.load(run / "planted_phash.npy")
    rows = []
    for i, p in enumerate(read_jsonl(run / "planted.jsonl")):
        o = index[p["original"]]
        cos = emb @ pe[i]
        rows.append(
            {
                **p,
                "cosine": round(float(cos[o]), 4),
                "phash": int(hamming(pp[i][:, None], ph[o][None, :]).min()),
                "top1_is_original": int(np.argmax(cos)) == o,
            }
        )
    return rows


def found(r: dict[str, Any], cfg: dict[str, Any], signals: tuple[str, ...]) -> bool:
    return ("phash" in signals and r["phash"] <= cfg["phash_max_distance"]) or (
        "clip" in signals and r["cosine"] >= cfg["clip_min_cosine"]
    )


def score(run: Path, evidence: Path) -> dict[str, Any]:
    """Write the measured rows the validator scores: labeled clips, planted copies,
    the labels themselves and the thresholds in force."""
    cfg = config.load(config.FILTERS)
    rows = labeled(run)
    for r in rows:
        r["predicted"] = predict(r, cfg)
    ev, pl, lb = evidence / "eval", evidence / "planted", evidence / "labels"
    for d in (ev, pl, lb):
        d.mkdir(parents=True, exist_ok=True)
    write_jsonl(ev / "labeled.jsonl", rows)
    write_jsonl(pl / "planted.jsonl", planted(run, cfg["duplicates"]))
    for d in (ev, pl):
        shutil.copy(config.FILTERS, d / "filters.yaml")
    for name in ("sample.jsonl", "prelabels.jsonl", "labels.jsonl"):
        shutil.copy(LABELS / name, lb / name)
    dev = [r for r in rows if r["set"] == "dev"]
    # Each signal alone, tuned on dev the same way, for the ablation rows.
    alone = {"+".join(s): best_dup(dev, s) for s in SIGNALS}
    (ev / "ablations.json").write_text(json.dumps(alone, indent=1, sort_keys=True) + "\n")
    return {"labeled": len(rows), "test": sum(r["set"] == "test" for r in rows)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("run", type=Path)
    s = sub.add_parser("score")
    s.add_argument("run", type=Path)
    s.add_argument("--evidence", type=Path, default=Path("evidence"))
    a = ap.parse_args(argv)
    print(json.dumps(tune(a.run) if a.cmd == "tune" else score(a.run, a.evidence), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
