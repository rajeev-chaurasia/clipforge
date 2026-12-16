"""Read each source's container and stream metadata with ffprobe and reduce it to
one schema, whatever the file's quirks: frame rate as an exact fraction, display
size after rotation and pixel aspect, and timestamps relative to the first frame."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any


def raw(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data: dict[str, Any] = json.loads(out)
    return data


def rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return int(side["rotation"]) % 360
    return int(stream.get("tags", {}).get("rotate", 0)) % 360


def normalize(source_id: str, data: dict[str, Any]) -> dict[str, Any]:
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    rate = Fraction(video.get("avg_frame_rate") or video["r_frame_rate"])
    if rate == 0:
        rate = Fraction(video["r_frame_rate"])
    sar = Fraction(video.get("sample_aspect_ratio", "1:1").replace(":", "/") or "1")
    sar = sar if sar > 0 else Fraction(1)
    w, h = int(video["width"]), int(video["height"])
    rot = rotation(video)
    shown_w, shown_h = round(w * sar), h
    if rot in (90, 270):
        shown_w, shown_h = shown_h, shown_w
    start = float(video.get("start_time") or data["format"].get("start_time") or 0.0)
    duration = float(video.get("duration") or data["format"]["duration"])
    return {
        "id": source_id,
        "duration_s": round(duration, 3),
        "video_start_s": round(start, 3),
        "fps_num": rate.numerator,
        "fps_den": rate.denominator,
        "fps": round(float(rate), 4),
        "width": w,
        "height": h,
        "display_width": shown_w,
        "display_height": shown_h,
        "rotation": rot,
        "video_codec": video["codec_name"],
        "pixel_format": video.get("pix_fmt", ""),
        "audio_codec": audio["codec_name"] if audio else None,
        "audio_rate": int(audio["sample_rate"]) if audio else None,
        "audio_channels": int(audio["channels"]) if audio else 0,
        "bytes": int(data["format"]["size"]),
    }
