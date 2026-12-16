"""Turn the labelers' answers (letters on a contact sheet) into labels keyed by
clip id: data/labels/prelabels.jsonl, and labels.jsonl for every clip not yet
reviewed in the console.

    uv run python -m clipforge.merge_labels SHEETS ANSWERS...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from clipforge.labels import LABELS
from clipforge.pipeline import read_jsonl, write_jsonl

BY = "labeling model"


def main(argv: list[str]) -> int:
    letters = json.loads((Path(argv[1]) / "letters.json").read_text())
    sets = {r["clip_id"]: r["set"] for r in read_jsonl(LABELS / "sample.jsonl")}
    pre = []
    for path in argv[2:]:
        for a in read_jsonl(Path(path)):
            cid = a["clip_id"]
            same = sorted(letters[cid][x] for x in a["same_footage"] if x in letters[cid])
            low = bool(a["low_information"])
            pre.append(
                {
                    "clip_id": cid,
                    "set": sets[cid],
                    "by": BY,
                    "label": "low_information" if low else ("duplicate" if same else "keep"),
                    "low_reason": a["low_reason"] if low else None,
                    "same_footage": [] if low else same,
                }
            )
    if sorted(p["clip_id"] for p in pre) != sorted(sets):
        raise ValueError("the answers do not cover every sampled clip exactly once")
    pre.sort(key=lambda r: r["clip_id"])
    write_jsonl(LABELS / "prelabels.jsonl", pre)
    final = LABELS / "labels.jsonl"
    reviewed = (
        {r["clip_id"]: r for r in read_jsonl(final) if r["by"] == "reviewer"}
        if final.exists()
        else {}
    )
    write_jsonl(final, [reviewed.get(p["clip_id"], {**p, "changed_suggestion": None}) for p in pre])
    print(json.dumps({"labels": len(pre), "reviewed_by_hand": len(reviewed)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
