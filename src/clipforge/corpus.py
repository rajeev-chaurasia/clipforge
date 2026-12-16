"""Choose and fetch the source films.

`plan` picks public-domain films from the Internet Archive's Prelinger collection
in a fixed seeded order until their running time passes the target, and records
each file's URL, size, length and SHA-1 as the archive lists them. `fetch`
downloads them, resuming partial files, and refuses any file whose SHA-1 differs.

    uv run python -m clipforge.corpus plan [--hours 40]
    uv run python -m clipforge.corpus fetch MEDIA_DIR [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

SOURCES = Path("data/sources.jsonl")
SEARCH = "https://archive.org/advancedsearch.php"
QUERY = "collection:prelinger AND mediatype:movies AND licenseurl:*publicdomain*"
# The archive's own encodes, best first: 480p H.264, then 240p MPEG-4.
FORMATS = ("h.264", "512Kb MPEG4")
MIN_S, MAX_S = 180.0, 45 * 60.0


def order(identifier: str) -> str:
    """A fixed shuffle, so the corpus does not lean on one part of the alphabet."""
    return hashlib.sha256(f"clipforge:{identifier}".encode()).hexdigest()


def candidates(http: httpx.Client) -> list[str]:
    params: dict[str, str | int] = {
        "q": QUERY,
        "fl[]": "identifier",
        "rows": 20000,
        "output": "json",
    }
    docs = http.get(SEARCH, params=params).json()["response"]["docs"]
    return sorted((d["identifier"] for d in docs), key=order)


def pick(meta: dict[str, Any]) -> dict[str, Any] | None:
    files = meta.get("files", [])
    for fmt in FORMATS:
        for f in files:
            if f.get("format") == fmt and f["name"].endswith(".mp4") and f.get("length"):
                length = float(f["length"])
                if MIN_S <= length <= MAX_S and f.get("sha1") and f.get("size"):
                    found: dict[str, Any] = f
                    return found
    return None


def plan(hours: float) -> None:
    rows, total = [], 0.0
    with httpx.Client(timeout=60, follow_redirects=True) as http:
        for ident in candidates(http):
            meta = http.get(f"https://archive.org/metadata/{ident}").json()
            f = pick(meta)
            if f is None:
                continue
            m = meta["metadata"]
            rows.append(
                {
                    "id": ident,
                    "title": m.get("title", ident),
                    "date": m.get("date") or m.get("year") or "",
                    "license": m.get("licenseurl", ""),
                    "file": f["name"],
                    "format": f["format"],
                    "url": f"https://archive.org/download/{ident}/{f['name']}",
                    "bytes": int(f["size"]),
                    "length_s": round(float(f["length"]), 2),
                    "sha1": f["sha1"],
                }
            )
            total += float(f["length"])
            print(f"{len(rows):4d} {total / 3600:6.2f} h  {ident}", file=sys.stderr)
            if total >= hours * 3600:
                break
    SOURCES.parent.mkdir(exist_ok=True)
    SOURCES.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    gb = sum(r["bytes"] for r in rows) / 1e9
    print(json.dumps({"films": len(rows), "hours": round(total / 3600, 2), "gb": round(gb, 2)}))


def sources() -> list[dict[str, Any]]:
    return [json.loads(line) for line in SOURCES.read_text().splitlines()]


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(row: dict[str, Any], media: Path) -> str:
    out = media / f"{row['id']}.mp4"
    if out.exists() and out.stat().st_size == row["bytes"]:
        return "present"
    part = out.with_suffix(".part")
    for _ in range(6):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with httpx.stream(
                "GET", row["url"], headers=headers, timeout=120, follow_redirects=True
            ) as r:
                if have and r.status_code != 206:
                    part.unlink()
                    continue
                r.raise_for_status()
                with part.open("ab") as f:
                    for chunk in r.iter_bytes(1 << 20):
                        f.write(chunk)
        except httpx.HTTPError:
            continue
        if part.stat().st_size >= row["bytes"]:
            break
    if sha1(part) != row["sha1"]:
        part.unlink()
        raise ValueError(f"{row['id']}: SHA-1 does not match the archive's")
    part.rename(out)
    return "fetched"


def fetch(media: Path, workers: int, limit: int) -> int:
    media.mkdir(parents=True, exist_ok=True)
    rows = sources()[: limit or None]
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch_one, r, media): r["id"] for r in rows}
        for fut in as_completed(jobs):
            try:
                print(f"{fut.result():8s} {jobs[fut]}", file=sys.stderr)
            except Exception as e:
                failed += 1
                print(f"failed   {jobs[fut]}: {e}", file=sys.stderr)
    print(json.dumps({"films": len(rows), "failed": failed}))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--hours", type=float, default=40.0)
    f = sub.add_parser("fetch")
    f.add_argument("media", type=Path)
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        plan(a.hours)
        return 0
    return fetch(a.media, a.workers, a.limit)


if __name__ == "__main__":
    sys.exit(main())
