from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PIPELINE = Path("config/pipeline.yaml")
FILTERS = Path("config/filters.yaml")


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        out: dict[str, Any] = yaml.safe_load(f)
    return out
