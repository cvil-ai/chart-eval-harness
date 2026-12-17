"""Unit and integrity tests for `chart-eval-harness`."""
from __future__ import annotations

import json
from pathlib import Path

from chart_eval_harness.of190.chartinfo import continuous_score
from chart_eval_harness.of190.evaluate import evaluate_predictions_file, sha256_file
from chart_eval_harness.of190.parser_adapters import parse_table_to_series

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"


def test_of190_manifest_integrity_and_counts() -> None:
    of_dir = DATA / "of190"
    manifest = json.loads((of_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 190
    assert len(manifest["charts"]) == 190
    assert manifest["license"] == "CC-BY-4.0"

    for entry in manifest["charts"]:
        img = of_dir / entry["image_file"]
        gt = of_dir / entry["ground_truth_file"]
        assert img.is_file(), f"Missing image: {img}"
        assert gt.is_file(), f"Missing GT: {gt}"
        assert sha256_file(img) == entry["image_sha256"]
        assert sha256_file(gt) == entry["ground_truth_sha256"]


def test_parsebench2_blind_artifacts_present() -> None:
    pb_dir = DATA / "parsebench2"
    blind = json.loads((pb_dir / "pure_line_blind_inputs.json").read_text(encoding="utf-8"))
    assert len(blind["pages"]) == 121
    comp = json.loads((pb_dir / "competitors_baseline_121.json").read_text(encoding="utf-8"))
    assert len(comp["competitors"]) == 9
    lines = [ln for ln in (pb_dir / "deepchart_7978a05_results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 121


def test_chartinfo_perfect_match_and_table_parser() -> None:
    pts = [[0.0, 1.0], [1.0, 3.0], [2.0, 5.0]]
    res = continuous_score(pts, pts)
    assert res["score"] == 1.0

    md = "| Year | Revenue |\n| --- | --- |\n| 2023 | 10.5 |\n| 2024 | 15.2 |\n"
    parsed = parse_table_to_series(md)
    assert len(parsed["series"]) == 1
    assert parsed["series"][0]["label"] == "Revenue"
    assert parsed["series"][0]["segments"][0] == [{"x": 2023.0, "y": 10.5}, {"x": 2024.0, "y": 15.2}]


def test_of190_subset_reproduces_cleanly() -> None:
    # Fast smoke check on first 5 charts via evaluate_predictions_file
    of_dir = DATA / "of190"
    manifest = json.loads((of_dir / "manifest.json").read_text(encoding="utf-8"))
    subset_dir = REPO / ".cache" / "test_subset_of5"
    subset_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "ground_truth"):
        target = subset_dir / sub
        if not target.exists():
            target.symlink_to(of_dir / sub)
    (subset_dir / "manifest.json").write_text(
        json.dumps({**manifest, "count": 5, "charts": manifest["charts"][:5]}),
        encoding="utf-8",
    )
    pred_path = of_dir / "predictions" / "deepchart_7978a05.json.gz"
    report = evaluate_predictions_file(subset_dir, pred_path, workers=1, verify_hashes=True)
    assert report["valid"] == 5
    assert report["summary"]["chartinfo_pct_mean"] > 90.0
