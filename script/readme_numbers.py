"""Render the README results from evidence/*/summary.json.

uv run python -m script.readme_numbers [--check]
"""

from __future__ import annotations

import glob
import json
import sys
from typing import Any

START = "<!-- results:start -->"
END = "<!-- results:end -->"
TRANSFORMS = ("reencode", "crop", "brightness", "trim", "box")


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def ci(x: list[float] | None) -> str:
    return "" if not x else f" ({100 * x[0]:.0f} to {100 * x[1]:.0f})"


def table() -> str:
    s: dict[str, Any] = {}
    for path in sorted(glob.glob("evidence/*/summary.json")):
        with open(path, encoding="utf-8") as f:
            x = json.load(f)
        s[x["phase"]] = x[x["phase"]]
    out = [START]
    if {"corpus", "ingest", "clips", "embed"} <= s.keys():
        c, i, k, e = s["corpus"], s["ingest"], s["clips"], s["embed"]
        g = e["by_batch"]
        run, scale = i["full_run"], i["scaling"]
        out += [
            "| Pipeline | Result |",
            "|---|---|",
            f"| Corpus | {c['films']} public-domain films, **{c['hours']} hours**,"
            f" {c['gigabytes']} GB |",
            f"| Candidate clips | **{k['clips']:,}** clips from scene cuts,"
            f" {k['mean_seconds']} s on average |",
            f"| Ingestion | {run['wall_minutes']} minutes for {run['video_hours']} hours on"
            f" {run['workers']} workers ({run['times_realtime']}x real time); {scale['speedup']}x"
            f" faster than one worker on the same {scale['films']} films |",
            f"| Frame sampling | {i['frames']['inside_the_requested_frame']:,} of"
            f" {i['frames']['sampled']:,} frames are the one on screen at the requested time |",
            f"| CLIP embeddings on an {i['machine']['gpu']} | {g['cuda-256']:,.0f} frames/s at"
            f" batch 256, {g['cuda-1']:,.0f} at batch 1, {g['cpu-64']:,.0f} on the CPU |",
        ]
    if "eval" in s:
        t = s["eval"]["test"]
        d, lo = t["duplicates"], t["low_information"]
        out += [
            "",
            f"| On the {t['clips']} held-out labeled clips | Precision | Recall | F1 |",
            "|---|---|---|---|",
            f"| Duplicate detection | {pct(d['precision'])}{ci(d['precision_ci'])} |"
            f" {pct(d['recall'])}{ci(d['recall_ci'])} | {pct(d['f1'])} |",
        ]
        names = {
            "phash": "Duplicates, perceptual hash only",
            "clip": "Duplicates, CLIP only",
            "phash+clip": "Duplicates, hash or CLIP",
        }
        for k, v in s["eval"]["test_by_signal"].items():
            out.append(
                f"| {names[k]} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |"
            )
        if "eval-2" in s:
            w = s["eval-2"]["test"]
            out.append(
                f"| Low-information detection, on {w['n']} more held-out clips"
                f" ({w['positives']} low-information) | {pct(w['precision'])} |"
                f" {pct(w['recall'])} | {pct(w['f1'])} |"
            )
        out.append(
            f"| Low-information detection, first version ({lo['tp'] + lo['fn']} low-information"
            f" clips) | {pct(lo['precision'])} | {pct(lo['recall'])} | {pct(lo['f1'])} |"
        )
        out.append("")
        out.append(
            "Brackets are 95% Wilson intervals. The second low-information set over-samples"
            " clips whose frame statistics look suspect, and weights each clip back to the full"
            " candidate set."
        )
    if "planted" in s:
        p = s["planted"]
        head = " | ".join(TRANSFORMS)
        out += [
            "",
            f"| Planted copies found ({p['copies']}) | All | {head} |",
            "|---|---|" + "---|" * len(TRANSFORMS),
        ]
        for k, label in (("phash", "Perceptual hash"), ("clip", "CLIP"), ("both", "**Either**")):
            row = " | ".join(str(p[k]["by_transform"].get(t, 0)) for t in TRANSFORMS)
            out.append(f"| {label} | {pct(p[k]['recall'])} | {row} |")
    if "manifest" in s and "labels" in s:
        m, lb = s["manifest"], s["labels"]
        a, r = m["source_aware"], m["random_control"]
        out += [
            "",
            "| Dataset | Result |",
            "|---|---|",
            f"| Kept | {m['decisions'].get('keep', 0):,} clips, {m['kept_hours']} hours;"
            f" {m['decisions'].get('duplicate', 0):,} duplicates and"
            f" {m['decisions'].get('low_information', 0):,} low-information clips dropped |",
            "| Splits | " + ", ".join(f"{k} {v} h" for k, v in m["split_hours"].items()) + " |",
            f"| Split leakage | **{a['films_in_several_splits']} films** in more than one split"
            f" ({r['films_in_several_splits']} with a random clip-level split);"
            f" {a['duplicate_pairs_across_splits']:,} look-alike pairs (CLIP cosine of 0.90 or"
            f" more) across splits ({r['duplicate_pairs_across_splits']:,} with a random split) |",
            f"| Labels | {lb['clips']} clips ({lb['sets'].get('dev', 0)} dev,"
            f" {lb['sets'].get('test', 0)} held out), labeled by a model from contact sheets |",
        ]
    out += [
        "",
        "Rendered by `uv run python -m script.readme_numbers` from"
        " `evidence/*/summary.json`; CI fails if these tables and the evidence disagree.",
        END,
    ]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    with open("README.md", encoding="utf-8") as f:
        readme = f.read()
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    updated = head + table() + tail
    if "--check" in argv[1:]:
        if updated != readme:
            print("README.md results do not match the evidence", file=sys.stderr)
            return 1
        return 0
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(updated)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
