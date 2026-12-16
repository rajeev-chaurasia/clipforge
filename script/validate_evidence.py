"""Compute each evidence directory's summary from its raw files, and check that
the committed summaries and manifests still match.

    uv run python -m script.validate_evidence summarize evidence/eval
    uv run python -m script.validate_evidence check evidence/*/

Hours come from the raw ffprobe output, clip and frame counts from the
committed rows, and every precision, recall and planted-copy number is
recomputed from per-clip measurements and the committed filter thresholds.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from clipforge import config, split
from clipforge.evaluate import dup_scores, found, low_scores, predict

RAW = (
    "run.json",
    "probes.jsonl",
    "probes_raw.jsonl.gz",
    "scale-1w.json",
    "scale-8w.json",
    "ingest-8w.json",
    "vm.json",
    "samples.jsonl.gz",
    "clips.jsonl.gz",
    "embed-bench.json",
    "embed-speed.json",
    "planted.jsonl",
    "sample.jsonl",
    "prelabels.jsonl",
    "labels.jsonl",
    "labeled.jsonl",
    "ablations.json",
    "manifest.parquet",
    "filters.yaml",
    "leftovers.txt",
    "strata.json",
)
NEAR = 0.90  # cosine at which two kept clips count as near-duplicates for the split check


def lines(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def r4(x: float) -> float:
    return round(float(x), 4)


def corpus(d: Path) -> dict[str, Any]:
    if sha256(Path("data/sources.jsonl")) != load(d / "run.json")["sources_sha256"]:
        raise ValueError("data/sources.jsonl is not the list this run fetched")
    sources = lines(Path("data/sources.jsonl"))
    raw = lines(d / "probes_raw.jsonl.gz")
    seconds = sum(float(r["probe"]["format"]["duration"]) for r in raw)
    licenses = Counter(s["license"] for s in sources)
    if {r["id"] for r in raw} != {s["id"] for s in sources}:
        raise ValueError("probes do not cover exactly the listed films")
    return {
        "films": len(raw),
        "hours": round(seconds / 3600, 2),
        "gigabytes": round(sum(s["bytes"] for s in sources) / 1e9, 2),
        "public_domain": sum(n for k, n in licenses.items() if "publicdomain" in k),
    }


def ingest(d: Path) -> dict[str, Any]:
    one, eight, full = (load(d / n) for n in ("scale-1w.json", "scale-8w.json", "ingest-8w.json"))
    probes = {p["id"]: p for p in lines(Path("evidence/corpus/probes.jsonl"))}
    clips = {c["clip_id"]: c["source_id"] for c in lines(Path("evidence/clips/clips.jsonl.gz"))}
    errs, within = [], 0
    for s in lines(d / "samples.jsonl.gz"):
        p = probes[clips[s["clip_id"]]]
        frame = p["fps_den"] / p["fps_num"]
        e = s["want_s"] - s["got_s"]
        errs.append(abs(e))
        # Times are stored to 0.1 ms, so a boundary is checked to that precision.
        within += -1e-4 <= e < frame + 1e-4
    return {
        "full_run": {
            "workers": full["workers"],
            "wall_minutes": round(full["wall_s"] / 60, 1),
            "video_hours": full["video_hours"],
            "times_realtime": round(full["video_hours"] * 3600 / full["wall_s"], 1),
        },
        "scaling": {
            "films": one["sources"],
            "one_worker_s": one["wall_s"],
            "eight_workers_s": eight["wall_s"],
            "speedup": round(one["wall_s"] / eight["wall_s"], 2),
        },
        "frames": {
            "sampled": len(errs),
            "inside_the_requested_frame": within,
            "max_offset_ms": round(1000 * max(errs), 1),
        },
        "machine": load(d / "vm.json"),
    }


def clips(d: Path) -> dict[str, Any]:
    rows = lines(d / "clips.jsonl.gz")
    dur = [c["duration_s"] for c in rows]
    return {
        "clips": len(rows),
        "films": len({c["source_id"] for c in rows}),
        "mean_seconds": round(float(np.mean(dur)), 2),
        "hours": round(sum(dur) / 3600, 2),
    }


def embed(d: Path) -> dict[str, Any]:
    bench = load(d / "embed-bench.json")
    return {
        "full_run": load(d / "embed-speed.json"),
        "by_batch": {f"{b['device']}-{b['batch']}": b["frames_per_s"] for b in bench},
    }


def same_duplicates(d: Path) -> None:
    """A run scored with earlier thresholds still speaks for the current duplicate filter."""
    if config.load(d / "filters.yaml")["duplicates"] != config.load(config.FILTERS)["duplicates"]:
        raise ValueError(f"{d} was scored with other duplicate thresholds")


def planted(d: Path) -> dict[str, Any]:
    same_duplicates(d)
    cfg = config.load(Path(d / "filters.yaml"))["duplicates"]
    rows = lines(d / "planted.jsonl")
    out: dict[str, Any] = {"copies": len(rows)}
    for name, signals in (("phash", ("phash",)), ("clip", ("clip",)), ("both", ("phash", "clip"))):
        hits = [found(r, cfg, signals) for r in rows]
        by = Counter(r["transform"] for r, h in zip(rows, hits, strict=True) if h)
        out[name] = {
            "found": sum(hits),
            "recall": r4(sum(hits) / len(rows)),
            "by_transform": {t: by[t] for t in sorted({r["transform"] for r in rows})},
        }
    out["nearest_is_original"] = sum(r["top1_is_original"] for r in rows)
    return out


def labels(d: Path) -> dict[str, Any]:
    final, pre = lines(d / "labels.jsonl"), {r["clip_id"]: r for r in lines(d / "prelabels.jsonl")}
    sample = lines(d / "sample.jsonl")
    if {r["clip_id"] for r in final} != {r["clip_id"] for r in sample}:
        raise ValueError("not every sampled clip has a final label")
    return {
        "clips": len(final),
        "by": dict(Counter(r["by"] for r in final)),
        "sets": dict(Counter(r["set"] for r in final)),
        "labels": dict(Counter(r["label"] for r in final)),
        "first_pass_changed": sum(bool(r.get("changed_suggestion")) for r in final),
        "first_pass_labels": len(pre),
    }


def eval_(d: Path) -> dict[str, Any]:
    same_duplicates(d)
    cfg = config.load(d / "filters.yaml")
    rows = lines(d / "labeled.jsonl")
    for r in rows:
        if predict(r, cfg) != r["predicted"]:
            raise ValueError(f"{r['clip_id']}: prediction does not follow from its measurements")
    out: dict[str, Any] = {}
    for s in ("dev", "test"):
        part = [r for r in rows if r["set"] == s]
        truth = [r["label"] for r in part]
        out[s] = {
            "clips": len(part),
            "duplicates": dup_scores(part, cfg["duplicates"]),
            "low_information": low_scores(part, cfg["low_information"]),
            "decision_accuracy": r4(
                np.mean([r["predicted"] == t for r, t in zip(part, truth, strict=True)])
            ),
        }
    test = [r for r in rows if r["set"] == "test"]
    out["test_by_signal"] = {k: dup_scores(test, v) for k, v in load(d / "ablations.json").items()}
    return out


def manifest(d: Path) -> dict[str, Any]:
    t = pq.read_table(d / "manifest.parquet").to_pylist()
    kept = [r for r in t if r["decision"] == "keep"]
    hours: Counter[str] = Counter()
    for r in kept:
        hours[r["split"]] += r["duration_s"] / 3600
    # Float64, so the count at the threshold is the same on every platform's BLAS.
    emb = np.array([r["embedding"] for r in kept], np.float64)
    pairs = []
    for a in range(0, len(kept), 2048):
        s = emb[a : a + 2048] @ emb.T
        for i, j in zip(*np.nonzero(s >= NEAR), strict=True):
            if a + i < j:
                pairs.append((kept[a + i]["clip_id"], kept[j]["clip_id"]))
    rows = [{"clip_id": r["clip_id"], "source_id": r["source_id"]} for r in kept]
    aware = {r["clip_id"]: r["split"] for r in kept}
    control = split.random_split([r["clip_id"] for r in kept])
    return {
        "candidates": len(t),
        "decisions": dict(Counter(r["decision"] for r in t)),
        "reasons": dict(Counter(x for r in t for x in r["reasons"])),
        "kept_hours": round(sum(hours.values()), 2),
        "split_hours": {k: round(v, 2) for k, v in sorted(hours.items())},
        "near_duplicate_pairs_kept": len(pairs),
        "source_aware": split.leaks(aware, rows, pairs),
        "random_control": split.leaks(control, rows, pairs),
    }


def labels2(d: Path) -> dict[str, Any]:
    from clipforge.lowinfo import suspect

    rows, sample = lines(d / "labels.jsonl"), lines(d / "sample.jsonl")
    if sorted(r["clip_id"] for r in rows) != sorted(r["clip_id"] for r in sample):
        raise ValueError("not every sampled clip has a label")
    first = {r["clip_id"] for r in lines(Path("evidence/labels/sample.jsonl"))}
    if first & {r["clip_id"] for r in rows}:
        raise ValueError("the second label set reuses clips from the first")
    strata = load(d / "strata.json")
    clips = lines(Path("evidence/clips/clips.jsonl.gz"))
    counts = Counter("suspect" if suspect(c, strata) else "rest" for c in clips)
    if dict(counts) != strata["population"]:
        raise ValueError("the strata do not follow from the clips")
    return {
        "clips": len(rows),
        "by": dict(Counter(r["by"] for r in rows)),
        "sets": dict(Counter(r["set"] for r in rows)),
        "strata": dict(Counter(r["stratum"] for r in rows)),
        "low_information": sum(r["label"] == "low_information" for r in rows),
        "population": strata["population"],
    }


def eval2(d: Path) -> dict[str, Any]:
    from clipforge.filters import low_information
    from clipforge.lowinfo import wscores

    if (d / "filters.yaml").read_text() != config.FILTERS.read_text():
        raise ValueError("the second label set was scored with other thresholds")
    cfg = config.load(d / "filters.yaml")["low_information"]
    rows = lines(d / "labeled.jsonl")
    for r in rows:
        if low_information(r, cfg) != r["predicted"]:
            raise ValueError(f"{r['clip_id']}: prediction does not follow from its measurements")
    return {s: wscores([r for r in rows if r["set"] == s], cfg) for s in ("dev", "test")}


def cloud(d: Path) -> dict[str, Any]:
    text = (d / "leftovers.txt").read_text().splitlines()
    left = [x for x in text if x.startswith("LEFT:")]
    if (text[-1] == "project clean") == bool(left):
        raise ValueError("leftovers.txt contradicts itself")
    return {"checks": sum(x.startswith(("none:", "LEFT:")) for x in text), "left": len(left)}


def summarize(d: Path) -> dict[str, Any]:
    phase = d.name
    fn = {
        "corpus": corpus,
        "ingest": ingest,
        "clips": clips,
        "embed": embed,
        "planted": planted,
        "labels": labels,
        "eval": eval_,
        "manifest": manifest,
        "cloud": cloud,
        "labels-2": labels2,
        "eval-2": eval2,
    }[phase]
    return {"phase": phase, phase: fn(d)}


def manifest_of(d: Path) -> str:
    out = []
    for root, _, files in sorted(os.walk(d)):
        for name in sorted(files):
            if name in RAW:
                p = Path(root) / name
                out.append(f"{sha256(p)}  {p.relative_to(d)}\n")
    return "".join(out)


def render(s: dict[str, Any]) -> str:
    return json.dumps(s, indent=2, sort_keys=True) + "\n"


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("summarize", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    failed = False
    for name in argv[2:]:
        d = Path(name)
        summary, sums = render(summarize(d)), manifest_of(d)
        if argv[1] == "summarize":
            (d / "summary.json").write_text(summary)
            (d / "SHA256SUMS").write_text(sums)
            print(f"{d}: summarized")
            continue
        ok = all(
            (d / n).read_text() == want
            for n, want in (("summary.json", summary), ("SHA256SUMS", sums))
        )
        print(
            f"{d}: {'ok' if ok else 'does not match its raw files'}",
            file=sys.stdout if ok else sys.stderr,
        )
        failed = failed or not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
