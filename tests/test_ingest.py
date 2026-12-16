from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clipforge import audio, config, features, pipeline, probe, scenes
from tests.conftest import CUTS


def test_probe_reads_exact_rate_and_display_size(film: Path) -> None:
    meta = probe.normalize("synthetic", probe.raw(film))
    assert (meta["fps_num"], meta["fps_den"]) == (25, 1)
    assert (meta["display_width"], meta["display_height"]) == (320, 240)
    assert abs(meta["duration_s"] - 40.0) < 0.1
    assert meta["audio_codec"] == "aac"


def test_rotation_and_pixel_aspect_change_the_displayed_size() -> None:
    data = {
        "format": {"duration": "10", "size": "1"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 720,
                "height": 480,
                "avg_frame_rate": "30000/1001",
                "sample_aspect_ratio": "32:27",
                "side_data_list": [{"rotation": -90}],
            }
        ],
    }
    meta = probe.normalize("x", data)
    assert (meta["display_width"], meta["display_height"]) == (480, 853)
    assert meta["rotation"] == 270 and meta["fps"] == 29.97 and meta["audio_channels"] == 0


def test_every_cut_is_found_within_one_analysis_frame(film: Path) -> None:
    cfg = config.load(config.PIPELINE)
    meta = probe.normalize("synthetic", probe.raw(film))
    stats = scenes.analyze(film, meta, cfg["analysis"]["fps"], cfg["analysis"]["width"])
    sc = cfg["scenes"]
    found = [
        stats.t[k]
        for k in scenes.boundaries(
            stats.cut, sc["hard_cut"], sc["soft_cut"], sc["contrast"], sc["window"]
        )
    ]
    step = 1 / cfg["analysis"]["fps"]
    assert len(found) == len(CUTS)
    assert all(abs(f - c) <= step + 1e-6 for f, c in zip(found, CUTS, strict=True))


def test_clip_rules(film: Path, tmp_path: Path) -> None:
    summary = pipeline.ingest(film.parent, tmp_path, ["synthetic"], workers=1)
    assert summary["sources"] == 1 and not summary["failed"]
    clips = pipeline.read_jsonl(tmp_path / "clips.jsonl")
    # The 2 s shot is dropped and the 26 s shot becomes three windows of 8.67 s.
    assert [round(c["duration_s"], 2) for c in clips] == [4.0, 5.0, 3.0, 8.67, 8.67, 8.67]
    black = clips[2]
    assert black["blank_frac"] == 1.0 and black["silence_ratio"] == 1.0
    assert clips[0]["silence_ratio"] == 0.0 and clips[0]["motion"] > 0
    assert clips[3]["silence_ratio"] == 1.0


def test_sampled_frames_are_the_ones_shown_at_the_requested_time(
    film: Path, tmp_path: Path
) -> None:
    pipeline.ingest(film.parent, tmp_path, ["synthetic"], workers=1)
    samples = pipeline.read_jsonl(tmp_path / "samples.jsonl")
    assert len(samples) == 6 * 3
    for s in samples:
        assert s["got_s"] <= s["want_s"] + 1e-6 < s["got_s"] + 1 / 25
        assert (tmp_path / "frames" / s["file"]).exists()


def test_a_finished_source_is_not_redone(film: Path, tmp_path: Path) -> None:
    pipeline.ingest(film.parent, tmp_path, ["synthetic"], workers=1)
    done = tmp_path / "sources" / "synthetic" / "done.json"
    marked = json.loads(done.read_text())
    marked["clips"] = marked["clips"][:1]
    done.write_text(json.dumps(marked))
    pipeline.ingest(film.parent, tmp_path, ["synthetic"], workers=1)
    assert len(pipeline.read_jsonl(tmp_path / "clips.jsonl")) == 1


def test_audio_levels_find_silence() -> None:
    rate = 16000
    pcm = np.concatenate([0.5 * np.sin(np.arange(rate) * 0.3), np.zeros(rate)]).astype(np.float32)
    db = audio.levels(pcm, rate, 50)
    assert audio.clip_audio(db, 50, 0, 1, -45)["silence_ratio"] == 0.0
    assert audio.clip_audio(db, 50, 1, 2, -45)["silence_ratio"] == 1.0


def test_phash_survives_brightness_but_not_a_different_picture() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((240, 320, 3)) * 255).astype(np.uint8)
    img = np.ascontiguousarray(np.repeat(np.repeat(img[::16, ::16], 16, 0), 16, 1))
    brighter = np.clip(img.astype(int) + 25, 0, 255).astype(np.uint8)
    other = np.ascontiguousarray(img[::-1, ::-1])
    a, b, c = (np.array([features.phash(x)], np.uint64) for x in (img, brighter, other))
    assert features.hamming(a, b)[0] <= 4 < 20 <= features.hamming(a, c)[0]
