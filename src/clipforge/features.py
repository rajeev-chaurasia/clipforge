"""Per-clip features: CLIP image embeddings computed in GPU batches, a 64-bit
perceptual hash of every sampled frame, and summaries of the per-frame
statistics (brightness, contrast, sharpness, motion) over the clip."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from clipforge.scenes import Stats

MODEL = "openai/clip-vit-base-patch32"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
BLANK_CONTRAST, DARK, BRIGHT = 0.04, 0.06, 0.94


def summarize(stats: Stats, start: float, end: float) -> dict[str, float]:
    inside = (stats.t >= start) & (stats.t < end)
    idx = np.flatnonzero(inside)
    if len(idx) == 0:
        return {
            "brightness": 0.0,
            "contrast": 0.0,
            "sharpness": 0.0,
            "motion": 0.0,
            "blank_frac": 1.0,
        }
    b, c = stats.brightness[idx], stats.contrast[idx]
    blank = (c < BLANK_CONTRAST) | (b < DARK) | (b > BRIGHT)
    # The first frame's flow is measured across the cut into this clip.
    m = stats.motion[idx[1:]] if len(idx) > 1 else stats.motion[idx]
    return {
        "brightness": round(float(b.mean()), 4),
        "contrast": round(float(c.mean()), 4),
        "sharpness": round(float(np.median(stats.sharpness[idx])), 2),
        "motion": round(float(m.mean()), 4),
        "blank_frac": round(float(blank.mean()), 4),
    }


def imread(path: Path) -> NDArray[np.uint8]:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read {path}")
    return np.asarray(img, np.uint8)


def phash(img: NDArray[np.uint8]) -> int:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int(np.packbits(bits).view(">u8")[0])


def hamming(a: NDArray[np.uint64], b: NDArray[np.uint64]) -> NDArray[np.int64]:
    out: NDArray[np.int64] = np.bitwise_count(np.bitwise_xor(a, b)).astype(np.int64)
    return out


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Embedder:
    def __init__(self, dev: torch.device | None = None) -> None:
        from transformers import CLIPModel

        self.dev = dev or device()
        self.half = self.dev.type == "cuda"
        model: Any = CLIPModel.from_pretrained(MODEL)
        model.train(False)
        model = model.to(self.dev)
        self.model = model.half() if self.half else model
        self.mean = torch.tensor(MEAN, device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.dev).view(1, 3, 1, 1)

    def tensor(self, imgs: list[NDArray[np.uint8]]) -> torch.Tensor:
        crops = []
        for img in imgs:
            h, w = img.shape[:2]
            s = 224 / min(h, w)
            if s != 1:
                size = (round(w * s), round(h * s))
                img = np.asarray(cv2.resize(img, size, interpolation=cv2.INTER_AREA), np.uint8)
                h, w = img.shape[:2]
            y, x = (h - 224) // 2, (w - 224) // 2
            crops.append(img[y : y + 224, x : x + 224, ::-1])
        batch = torch.from_numpy(np.ascontiguousarray(np.stack(crops))).to(self.dev)
        x = batch.permute(0, 3, 1, 2).float().div(255).sub(self.mean).div(self.std)
        return x.half() if self.half else x

    @torch.inference_mode()
    def __call__(self, imgs: list[NDArray[np.uint8]]) -> NDArray[np.float32]:
        out = self.model.get_image_features(pixel_values=self.tensor(imgs))
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
        out = torch.nn.functional.normalize(out.float(), dim=-1)
        result: NDArray[np.float32] = out.cpu().numpy()
        return result


def batches(paths: list[Path], size: int) -> Iterator[list[NDArray[np.uint8]]]:
    for i in range(0, len(paths), size):
        yield [imread(p) for p in paths[i : i + size]]


def embed(
    paths: list[Path], batch: int, emb: Embedder
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Embeddings for every frame, in order, and how fast the model ran."""
    out, model_s, t0 = [], 0.0, time.perf_counter()
    for imgs in batches(paths, batch):
        t = time.perf_counter()
        out.append(emb(imgs))
        if emb.dev.type == "cuda":
            torch.cuda.synchronize()
        model_s += time.perf_counter() - t
    total = time.perf_counter() - t0
    vecs = np.concatenate(out) if out else np.zeros((0, 512), np.float32)
    return vecs, {
        "frames": len(paths),
        "batch": batch,
        "device": emb.dev.type,
        "seconds": round(total, 2),
        "model_seconds": round(model_s, 2),
        "frames_per_s": round(len(paths) / total, 1) if total else 0.0,
    }
