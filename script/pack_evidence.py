"""Copy a finished run's raw results into evidence/, compressed where large.

uv run python -m script.pack_evidence RUN
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

E = Path("evidence")


def gz(rows: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the file byte-identical when its content is.
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write("".join(rows).encode())


def lines(p: Path) -> list[str]:
    return [x + "\n" for x in p.read_text().splitlines() if x.strip()]


def main(run: Path) -> None:
    corpus = E / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    raw = []
    for p in sorted((run / "sources").glob("*/probe_raw.json")):
        raw.append(
            json.dumps({"id": p.parent.name, "probe": json.loads(p.read_text())}, sort_keys=True)
            + "\n"
        )
    gz(raw, corpus / "probes_raw.jsonl.gz")
    shutil.copy(run / "probes.jsonl", corpus / "probes.jsonl")
    sha = hashlib.sha256(Path("data/sources.jsonl").read_bytes()).hexdigest()
    (corpus / "run.json").write_text(json.dumps({"sources_sha256": sha}, indent=1) + "\n")

    ingest = E / "ingest"
    ingest.mkdir(exist_ok=True)
    for name in ("scale-1w.json", "scale-8w.json", "ingest-8w.json", "vm.json"):
        shutil.copy(run / name, ingest / name)
    gz(lines(run / "samples.jsonl"), ingest / "samples.jsonl.gz")

    gz(lines(run / "clips.jsonl"), E / "clips" / "clips.jsonl.gz")

    embed = E / "embed"
    embed.mkdir(exist_ok=True)
    for name in ("embed-bench.json", "embed-speed.json"):
        shutil.copy(run / name, embed / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
