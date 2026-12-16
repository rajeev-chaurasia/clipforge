from __future__ import annotations

from typing import Any

from clipforge.evaluate import best_dup, dup_scores, has_duplicate, predict, scores, wilson

LOW: dict[str, Any] = {
    "rules": ["blank", "blurry", "static_silent"],
    "blank_min_fraction": 0.6,
    "blurry_max_sharpness": 50,
    "static_max_motion": 0.05,
    "silent_min_ratio": 0.9,
}
DUP: dict[str, Any] = {
    "signals": ["phash", "clip"],
    "phash_max_distance": 6,
    "clip_min_cosine": 0.95,
}


def row(label: str, min_phash: int = 30, max_cosine: float = 0.5, **kw: Any) -> dict[str, Any]:
    base = {
        "label": label,
        "min_phash": min_phash,
        "max_cosine": max_cosine,
        "blank_frac": 0.0,
        "sharpness": 500.0,
        "motion": 0.5,
        "silence_ratio": 0.0,
    }
    return {**base, **kw}


def test_scores_and_intervals() -> None:
    s = scores([True, True, False, False], [True, False, True, False])
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == 0.5
    lo, hi = wilson(8, 10) or [0, 0]
    assert 0.49 < lo < 0.5 and 0.94 < hi < 0.95
    assert wilson(0, 0) is None


def test_a_low_information_clip_is_left_out_of_duplicate_scoring() -> None:
    rows = [row("low_information", min_phash=0), row("duplicate", min_phash=2), row("keep")]
    s = dup_scores(rows, DUP)
    assert (s["tp"], s["fp"], s["fn"], s["n"]) == (1, 0, 0, 2)


def test_predictions_follow_the_filter_order() -> None:
    cfg = {"duplicates": DUP, "low_information": LOW}
    assert predict(row("x", min_phash=0, blank_frac=0.9), cfg) == "low_information"
    assert predict(row("x", max_cosine=0.97), cfg) == "duplicate"
    assert predict(row("x"), cfg) == "keep"
    assert not has_duplicate(row("x", max_cosine=0.97), {**DUP, "signals": ["phash"]})


def test_tuning_finds_the_threshold_that_separates_the_dev_labels() -> None:
    rows = [
        row("duplicate", max_cosine=0.97),
        row("duplicate", max_cosine=0.96),
        row("keep", max_cosine=0.92),
        row("keep", max_cosine=0.90),
    ]
    cfg = best_dup(rows, ("clip",))
    assert 0.92 < cfg["clip_min_cosine"] <= 0.96
    assert dup_scores(rows, cfg)["f1"] == 1.0


def test_the_still_rule_ignores_sound_and_weights_scale_estimates() -> None:
    from clipforge.filters import low_information
    from clipforge.lowinfo import wscores

    cfg = {**LOW, "rules": ["still"], "still_max_motion": 0.05}
    narrated = row("x", motion=0.01, silence_ratio=0.0)
    assert low_information(narrated, cfg) == ["still"]
    assert low_information(narrated, LOW) == []
    rows = [
        {**row("low_information", motion=0.01), "weight": 10.0},
        {**row("ok", motion=0.01), "weight": 1.0},
        {**row("low_information"), "weight": 30.0},
    ]
    s = wscores(rows, cfg)
    assert s["precision"] == round(10 / 11, 4) and s["recall"] == 0.25
