from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

# Segments of a generated film: (seconds, video source, has sound). The cuts are
# where one segment ends and the next begins, so scene detection has exact answers.
SEGMENTS = [
    (4.0, "testsrc2=size=320x240:rate=25", True),
    (5.0, "smptebars=size=320x240:rate=25", True),
    (3.0, "color=c=black:size=320x240:rate=25", False),
    (2.0, "mandelbrot=size=320x240:rate=25", True),
    (26.0, "testsrc=size=320x240:rate=25", False),
]
CUTS = [4.0, 9.0, 12.0, 14.0]


@pytest.fixture(scope="session")
def film(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("media") / "synthetic.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for secs, src, _ in SEGMENTS:
        cmd += ["-f", "lavfi", "-t", str(secs), "-i", src]
    for secs, _, sound in SEGMENTS:
        tone = "sine=frequency=440:sample_rate=44100" if sound else "anullsrc=r=44100:cl=mono"
        cmd += ["-f", "lavfi", "-t", str(secs), "-i", tone]
    n = len(SEGMENTS)
    chain = "".join(f"[{i}:v][{n + i}:a]" for i in range(n))
    cmd += [
        "-filter_complex",
        f"{chain}concat=n={n}:v=1:a=1[v][a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-c:v",
        "libx264",
        "-g",
        "50",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out),
    ]
    subprocess.run(cmd, check=True)
    return out
