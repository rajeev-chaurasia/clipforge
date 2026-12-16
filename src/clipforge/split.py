"""Assign kept clips to train, val and test so that no source film and no group
of near-duplicates spans two splits.

Films that share near-duplicate footage are joined first, then whole components
are dealt out by hours. A random clip-level split of the same clips is the
control: it counts the duplicate pairs and films it would have split.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

SHARES = {"train": 0.8, "val": 0.1, "test": 0.1}


def components(clips: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> dict[str, str]:
    """Source id to the id of its component of films joined by shared footage."""
    parent: dict[str, str] = {c["source_id"]: c["source_id"] for c in clips}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    src = {c["clip_id"]: c["source_id"] for c in clips}
    for d in decisions:
        a, b = find(src[d["clip_id"]]), find(src[d["group"]])
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {s: find(s) for s in parent}


def assign(
    clips: list[dict[str, Any]], decisions: list[dict[str, Any]], keep: set[str]
) -> dict[str, str]:
    """Splits for the kept clips. Every candidate, kept or not, links films."""
    comp = components(clips, decisions)
    clips = [c for c in clips if c["clip_id"] in keep]
    hours: dict[str, float] = {}
    for c in clips:
        hours[comp[c["source_id"]]] = hours.get(comp[c["source_id"]], 0) + c["duration_s"]
    total = sum(hours.values())
    # Largest components first, each to the split furthest below its share.
    have = dict.fromkeys(SHARES, 0.0)
    where: dict[str, str] = {}
    key = lambda k: (-hours[k], hashlib.sha256(k.encode()).hexdigest())  # noqa: E731
    for k in sorted(hours, key=key):
        split = min(SHARES, key=lambda s: have[s] / total - SHARES[s])
        where[k] = split
        have[split] += hours[k]
    return {c["clip_id"]: where[comp[c["source_id"]]] for c in clips}


def random_split(clip_ids: list[str], seed: int = 7) -> dict[str, str]:
    rng = random.Random(seed)
    names = list(SHARES)
    weights = [SHARES[n] for n in names]
    return {c: rng.choices(names, weights)[0] for c in clip_ids}


def leaks(
    split: dict[str, str], clips: list[dict[str, Any]], pairs: list[tuple[str, str]]
) -> dict[str, int]:
    """Duplicate pairs and source films that end up in more than one split."""
    films: dict[str, set[str]] = {}
    for c in clips:
        if c["clip_id"] in split:
            films.setdefault(c["source_id"], set()).add(split[c["clip_id"]])
    crossing = sum(1 for a, b in pairs if a in split and b in split and split[a] != split[b])
    return {
        "duplicate_pairs_across_splits": crossing,
        "films_in_several_splits": sum(len(v) > 1 for v in films.values()),
    }
