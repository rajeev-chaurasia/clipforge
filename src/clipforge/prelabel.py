"""First-pass labels for the 300 sampled clips from Gemini, which sees the
frames and nothing the filters compute. A reviewer then accepts or corrects
each one in the console.

For each clip the model gets its three sampled frames and the middle frame of
every neighbour candidate, and answers two questions: is the clip low in
information, and which candidates show the same footage.

    uv run --group label python -m clipforge.prelabel RUN [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import string
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from clipforge.labels import LABELS
from clipforge.pipeline import read_jsonl

MODEL = "gemini-3.8-flash"
PRICE_IN, PRICE_OUT = 0.75, 3.75  # USD per million tokens through 2026-12-31
OUT = LABELS / "prelabels.jsonl"

PROMPT = """You are labeling clips for a video training dataset.

The first three images are frames from the start, middle and end of one clip.
Answer two questions about it.

1. Is the clip low in information? Say yes only if a viewer would learn almost
nothing from it: black, white or flat frames; a film leader, countdown or blank
card; a picture too blurred to make out; or a still image with nothing moving
between the three frames. A title card with readable text is NOT low in
information. Ordinary footage, even if dull, is not.

2. The images after those are single frames from other clips, labelled {letters}.
Which of them show the same footage as the clip: the same shot from the same
camera setup, even if re-encoded, cropped, brighter or darker, or taken a few
seconds earlier or later in that shot? A different shot of the same place or
person is NOT the same footage.

Reply with JSON only: {{"low_information": true or false, "low_reason": "blank",
"leader", "blurry", "still" or null, "same_footage": [letters]}}"""


def client() -> Any:
    from google import genai
    from google.genai import types

    return genai.Client(
        vertexai=True,
        project=os.environ["CLIPFORGE_PROJECT"],
        location="global",
        http_options=types.HttpOptions(timeout=120_000),
    )


def ask(c: Any, row: dict[str, Any], run: Path) -> dict[str, Any]:
    from google.genai import types

    letters = string.ascii_uppercase[: len(row["neighbours"])]
    parts: list[Any] = [types.Part.from_text(text=PROMPT.format(letters=", ".join(letters)))]
    for k in range(3):
        parts.append(
            types.Part.from_bytes(
                data=(run / "frames" / f"{row['clip_id']}_{k}.jpg").read_bytes(),
                mime_type="image/jpeg",
            )
        )
    for letter, n in zip(letters, row["neighbours"], strict=True):
        parts.append(types.Part.from_text(text=f"Candidate {letter}:"))
        parts.append(
            types.Part.from_bytes(
                data=(run / "frames" / f"{n['clip_id']}_1.jpg").read_bytes(), mime_type="image/jpeg"
            )
        )
    cfg = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    for _ in range(4):
        r = c.models.generate_content(model=MODEL, contents=parts, config=cfg)
        try:
            answer = json.loads(r.text)
            break
        except (json.JSONDecodeError, TypeError):
            continue
    else:
        raise ValueError(f"{row['clip_id']}: no valid JSON")
    same = [
        row["neighbours"][letters.index(x)]["clip_id"]
        for x in answer.get("same_footage", [])
        if x in letters
    ]
    low = bool(answer.get("low_information"))
    u = r.usage_metadata
    return {
        "clip_id": row["clip_id"],
        "set": row["set"],
        "label": "low_information" if low else ("duplicate" if same else "keep"),
        "low_reason": answer.get("low_reason") if low else None,
        "same_footage": same,
        "by": MODEL,
        "tokens": [
            u.prompt_token_count or 0,
            (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    rows = read_jsonl(LABELS / "sample.jsonl")[: a.limit or None]
    done = {r["clip_id"] for r in read_jsonl(OUT)} if OUT.exists() else set()
    c = client()
    with OUT.open("a") as f, ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(ask, c, r, a.run) for r in rows if r["clip_id"] not in done]
        for fut in as_completed(jobs):
            try:
                f.write(json.dumps(fut.result(), sort_keys=True) + "\n")
                f.flush()
            except Exception as e:
                print(f"not labeled: {e}", file=sys.stderr)
    final = sorted(read_jsonl(OUT), key=lambda r: r["clip_id"])
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in final))
    tin, tout = (sum(r["tokens"][i] for r in final) for i in (0, 1))
    usd = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    print(json.dumps({"labeled": len(final), "of": len(rows), "usd": round(usd, 3)}))
    return 0 if len(final) >= len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
