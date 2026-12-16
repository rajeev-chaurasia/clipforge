"""Find shot boundaries and per-frame statistics in one decoding pass.

FFmpeg decodes the source at a fixed analysis rate, so frame k is at exactly
start + k / fps. For each frame we keep an HSV histogram distance to the frame
before (the cut signal), brightness, contrast, sharpness and optical-flow motion.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass
class Stats:
    t: NDArray[np.float64]
    cut: NDArray[np.float32]
    brightness: NDArray[np.float32]
    contrast: NDArray[np.float32]
    sharpness: NDArray[np.float32]
    motion: NDArray[np.float32]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> Stats:
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})


def frames(path: Path, fps: int, width: int, height: int) -> Any:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-an",
        "-vf",
        f"fps={fps},scale={width}:{height}:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * 3
    assert proc.stdout is not None
    while chunk := proc.stdout.read(size):
        if len(chunk) < size:
            break
        yield np.frombuffer(chunk, np.uint8).reshape(height, width, 3)
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}")


def analysis_size(probe: dict[str, Any], width: int) -> tuple[int, int]:
    h = round(width * probe["display_height"] / probe["display_width"] / 2) * 2
    return width, max(h, 2)


def analyze(path: Path, probe: dict[str, Any], fps: int, width: int) -> Stats:
    w, h = analysis_size(probe, width)
    cuts, bright, contrast, sharp, motion = [], [], [], [], []
    prev_hist = prev_gray = None
    for img in frames(path, fps, w, h):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cuts.append(
            0.0
            if prev_hist is None
            else cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
        )
        bright.append(gray.mean() / 255)
        contrast.append(gray.std() / 255)
        sharp.append(cv2.Laplacian(gray, cv2.CV_32F).var())
        if prev_gray is None:
            motion.append(0.0)
        else:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            # Pixels per analysis frame at the analysis width, so sources of any
            # resolution are on one scale.
            motion.append(float(np.linalg.norm(flow, axis=2).mean()))
        prev_hist, prev_gray = hist, gray
    n = len(cuts)
    return Stats(
        t=probe["video_start_s"] + np.arange(n, dtype=np.float64) / fps,
        cut=np.array(cuts, np.float32),
        brightness=np.array(bright, np.float32),
        contrast=np.array(contrast, np.float32),
        sharpness=np.array(sharp, np.float32),
        motion=np.array(motion, np.float32),
    )


def boundaries(
    cut: NDArray[np.float32], hard: float, soft: float, contrast: float, window: int
) -> list[int]:
    """Frame indices where a new shot starts."""
    out: list[int] = []
    for k in range(1, len(cut)):
        lo, hi = max(1, k - window), min(len(cut), k + window + 1)
        around = np.concatenate([cut[lo:k], cut[k + 1 : hi]])
        local = float(np.median(around)) if len(around) else 0.0
        is_cut = cut[k] >= hard or (cut[k] >= soft and cut[k] >= contrast * max(local, 0.02))
        # One cut per transition: skip a frame that follows a cut.
        if is_cut and (not out or k - out[-1] > 1):
            out.append(k)
    return out


def clips(
    source_id: str, stats: Stats, duration: float, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Shots between boundaries, short ones dropped and long ones cut into windows."""
    fps = cfg["analysis"]["fps"]
    lo_s, hi_s = cfg["clips"]["min_seconds"], cfg["clips"]["max_seconds"]
    sc = cfg["scenes"]
    edges = boundaries(stats.cut, sc["hard_cut"], sc["soft_cut"], sc["contrast"], sc["window"])
    start0 = float(stats.t[0]) if len(stats.t) else 0.0
    starts = [start0] + [start0 + k / fps for k in edges]
    ends = [*starts[1:], start0 + duration]
    out: list[dict[str, Any]] = []
    for shot, (a, b) in enumerate(zip(starts, ends, strict=True)):
        length = b - a
        if length < lo_s:
            continue
        n = int(np.ceil(length / hi_s))
        for i in range(n):
            s, e = a + length * i / n, a + length * (i + 1) / n
            out.append(
                {
                    "clip_id": f"{source_id}-{len(out):04d}",
                    "source_id": source_id,
                    "shot": shot,
                    "start_s": round(s, 3),
                    "end_s": round(e, 3),
                    "duration_s": round(e - s, 3),
                }
            )
    return out
