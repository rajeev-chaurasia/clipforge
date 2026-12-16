"""Extract each source's sound as 16 kHz mono WAV and measure every clip's
loudness and how much of it is silent."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def extract(path: Path, out: Path, rate: int) -> bool:
    """False when the source has no sound at all."""
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-c:a",
            "pcm_s16le",
            str(out),
        ],
        capture_output=True,
    )
    return r.returncode == 0 and out.exists()


def read(path: Path) -> tuple[NDArray[np.float32], int]:
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return pcm.astype(np.float32) / 32768.0, rate


def levels(pcm: NDArray[np.float32], rate: int, window_ms: int) -> NDArray[np.float32]:
    """dBFS of each window."""
    n = rate * window_ms // 1000
    usable = len(pcm) // n * n
    if usable == 0:
        return np.zeros(0, np.float32)
    rms = np.sqrt(np.mean(pcm[:usable].reshape(-1, n) ** 2, axis=1))
    return (20 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)


def clip_audio(
    db: NDArray[np.float32], window_ms: int, start: float, end: float, silence_dbfs: float
) -> dict[str, Any]:
    a, b = int(start * 1000 / window_ms), int(end * 1000 / window_ms)
    part = db[a:b]
    if len(part) == 0:
        return {"loudness_db": -120.0, "silence_ratio": 1.0}
    return {
        "loudness_db": round(float(np.median(part)), 2),
        "silence_ratio": round(float(np.mean(part < silence_dbfs)), 4),
    }
