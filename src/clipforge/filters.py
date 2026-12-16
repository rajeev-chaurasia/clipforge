"""Flag duplicate and low-information clips.

Duplicate pairs come from perceptual hashes (any pair of sampled frames within a
Hamming distance) and from CLIP (mean-embedding cosine). Pairs are grouped with
union-find, and each group keeps its best clip. Low-information rules each name
the reason a clip was dropped. Every threshold lives in config/filters.yaml.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from clipforge.features import hamming

Pairs = set[tuple[int, int]]


def phash_pairs(ph: NDArray[np.uint64], max_distance: int, chunk: int = 512) -> Pairs:
    """Clip pairs whose closest sampled frames differ by at most max_distance bits."""
    n, k = ph.shape
    flat = ph.reshape(-1)
    owner = np.repeat(np.arange(n), k)
    out: Pairs = set()
    for a in range(0, len(flat), chunk):
        d = hamming(flat[a : a + chunk, None], flat[None, :])
        rows, cols = np.nonzero(d <= max_distance)
        for r, c in zip(owner[a + rows], owner[cols], strict=True):
            if r < c:
                out.add((int(r), int(c)))
    return out


def clip_pairs(emb: NDArray[np.float16], min_cosine: float, chunk: int = 2048) -> Pairs:
    e = emb.astype(np.float32)
    out: Pairs = set()
    for a in range(0, len(e), chunk):
        s = e[a : a + chunk] @ e.T
        rows, cols = np.nonzero(s >= min_cosine)
        for r, c in zip(rows + a, cols, strict=True):
            if r < c:
                out.add((int(r), int(c)))
    return out


def groups(n: int, pairs: Pairs) -> NDArray[np.int64]:
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def low_information(c: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    reasons = []
    rules = cfg["rules"]
    if "blank" in rules and c["blank_frac"] >= cfg["blank_min_fraction"]:
        reasons.append("blank")
    if "blurry" in rules and c["sharpness"] <= cfg["blurry_max_sharpness"]:
        reasons.append("blurry")
    if (
        "static_silent" in rules
        and c["motion"] <= cfg["static_max_motion"]
        and c["silence_ratio"] >= cfg["silent_min_ratio"]
    ):
        reasons.append("static_silent")
    # A still picture is still with or without a narrator over it.
    if "still" in rules and c["motion"] <= cfg["still_max_motion"]:
        reasons.append("still")
    return reasons


def quality(c: dict[str, Any]) -> float:
    """Which clip of a duplicate group to keep: sharp, moving, long, not blank."""
    return float(
        np.log1p(c["sharpness"])
        + 2 * min(c["motion"], 2.0)
        + 0.1 * c["duration_s"]
        - 5 * c["blank_frac"]
    )


def duplicate_pairs(emb: NDArray[np.float16], ph: NDArray[np.uint64], cfg: dict[str, Any]) -> Pairs:
    pairs: Pairs = set()
    if "phash" in cfg["signals"]:
        pairs |= phash_pairs(ph, cfg["phash_max_distance"])
    if "clip" in cfg["signals"]:
        pairs |= clip_pairs(emb, cfg["clip_min_cosine"])
    return pairs


def decide(
    clips: list[dict[str, Any]],
    emb: NDArray[np.float16],
    ph: NDArray[np.uint64],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """One decision per clip: keep, duplicate or low_information, with reasons."""
    low = [low_information(c, cfg["low_information"]) for c in clips]
    group = groups(len(clips), duplicate_pairs(emb, ph, cfg["duplicates"]))
    members: dict[int, list[int]] = {}
    for i, g in enumerate(group):
        members.setdefault(int(g), []).append(i)
    out = []
    for i, c in enumerate(clips):
        mates = [j for j in members[int(group[i])] if not low[j]]
        best = max(mates, key=lambda j: quality(clips[j])) if mates else i
        if low[i]:
            decision, of = "low_information", None
        elif best != i:
            decision, of = "duplicate", clips[best]["clip_id"]
        else:
            decision, of = "keep", None
        out.append(
            {
                "clip_id": c["clip_id"],
                "decision": decision,
                "reasons": low[i],
                "duplicate_of": of,
                "group": clips[int(group[i])]["clip_id"],
                "group_size": len(members[int(group[i])]),
            }
        )
    return out
