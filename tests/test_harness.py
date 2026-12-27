"""Unit and integrity tests for `chart-eval-harness`."""
from __future__ import annotations

import json
from pathlib import Path

from chart_eval_harness.of190.chartinfo import continuous_score
from chart_eval_harness.of190.evaluate import evaluate_predictions_file, sha256_file
from chart_eval_harness.of190.parser_adapters import parse_table_to_series, reducto_chart_data_to_series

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
    lines = [ln for ln in (pb_dir / "deepchart_results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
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
    pred_path = of_dir / "predictions" / "deepchart.json.gz"
    report = evaluate_predictions_file(subset_dir, pred_path, workers=1, verify_hashes=True)
    assert report["valid"] == 5
    assert report["summary"]["chartinfo_pct_mean"] > 90.0


def test_fair_parser_adapters_calendar_tidy_and_html_tables() -> None:
    # 1. Calendar MM:SS anchored strictly to parser's own origin header (zero GT peeking)
    mmss_html = (
        "<figure type='chart'><caption>Time (UTC; origin 2025-01-06 09:30:00)</caption>"
        "<data><table><thead><tr><th>Time</th><th>Disp (mm)</th></tr></thead>"
        "<tbody><tr><td>30:00</td><td>1.0</td></tr><tr><td>30:02</td><td>-0.25</td></tr></tbody></table></data>"
        "</figure>"
        "<table><tr><td>Stray legend</td><td>Ignored</td></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    res_mmss = parse_table_to_series(mmss_html)
    assert len(res_mmss["series"]) == 1
    assert res_mmss["series"][0]["segments"][0] == [
        {"x": "2025-01-06T09:30:00+00:00", "y": 1.0},
        {"x": "2025-01-06T09:30:02+00:00", "y": -0.25},
    ]

    # 2. Long/tidy format `Series | X | Y | Notes` + European decimal comma
    long_html = (
        "<table><thead><tr><th>Series</th><th>Prob</th><th>Density</th><th>Notes</th></tr></thead>"
        "<tbody>"
        "<tr><th>Alpha</th><td>0,1</td><td>3.2</td><td>peak</td></tr>"
        "<tr><th>Alpha</th><td>0,2</td><td>1.7</td><td>decay</td></tr>"
        "</tbody></table>"
    )
    res_long = parse_table_to_series(long_html)
    assert len(res_long["series"]) == 1
    assert res_long["series"][0]["label"] == "Alpha"
    assert res_long["series"][0]["segments"][0] == [{"x": 0.1, "y": 3.2}, {"x": 0.2, "y": 1.7}]

    # 3. Multi-row HTML thead with colspan/rowspan + X | Series | Y + DD Mon YYYY
    span_html = (
        "<table><thead>"
        "<tr><th rowspan='2'>X</th><th colspan='2'>Acc (%)</th></tr>"
        "<tr><th>S1</th><th>S2</th></tr></thead>"
        "<tbody><tr><td>1</td><td>10</td><td>20</td></tr><tr><td>2</td><td>30</td><td>40</td></tr></tbody></table>"
    )
    res_span = parse_table_to_series(span_html)
    assert len(res_span["series"]) == 2

    xsy_html = (
        "<table><thead><tr><th>Date</th><th>Series</th><th>Rate</th></tr></thead>"
        "<tbody>"
        "<tr><td>≈ 6 Jan 2025</td><td>65% transmission reduction</td><td>20.4</td></tr>"
        "<tr><td>≈ 21 Jan 2025</td><td>65% transmission reduction</td><td>19.6</td></tr>"
        "</tbody></table>"
    )
    res_xsy = parse_table_to_series(xsy_html)
    assert len(res_xsy["series"]) == 1
    assert res_xsy["series"][0]["label"] == "65% transmission reduction"
    assert res_xsy["series"][0]["segments"][0][0]["x"] == "2025-01-06T00:00:00+00:00"

    # 4. Header scale multiplier `(RMS error, e-03)` & right-axis `y2` hint
    dual_html = (
        "<table><thead><tr><th>Time (UTC; origin 2025-01-06 09:30:00)</th>"
        "<th>Flow, left axis</th><th>Rain, right axis</th></tr></thead>"
        "<tbody><tr><td>Mon 18:00</td><td>3.0</td><td>1.0</td></tr>"
        "<tr><td>Tue 00:00</td><td>6.5</td><td>4.0</td></tr></tbody></table>"
    )
    res_dual = parse_table_to_series(dual_html)
    assert [s["axis"] for s in res_dual["series"]] == ["y", "y2"]
    assert res_dual["series"][0]["segments"][0][0]["x"] == "2025-01-06T18:00:00+00:00"
    assert res_dual["series"][0]["segments"][0][1]["x"] == "2025-01-07T00:00:00+00:00"

    # 5. Reducto R-1 Advanced Chart Agent `chart_data` JSON payload (incl. primary/secondary y and calendar origin)
    cd = [
        {
            "chart_title": "",
            "axes": {"x": {"label": "Time (UTC; origin 2025-01-06 09:30:00)"}},
            "series": [
                {"label": "Flow", "corresponding_y": "primary", "data": [{"x": "09:30:00", "value": 3.0}, {"x": "09:30:05", "value": 4.2}]},
                {"label": "Rain", "corresponding_y": "secondary", "data": [{"x": "09:30:00", "value": 0.0}, {"x": "09:30:05", "value": 7.5}]},
            ],
        }
    ]
    res_red = reducto_chart_data_to_series(cd)
    assert len(res_red["series"]) == 2
    assert [s["axis"] for s in res_red["series"]] == ["y", "y2"]
    assert res_red["series"][0]["segments"][0][1] == {"x": "2025-01-06T09:30:05+00:00", "y": 4.2}


def test_competitor_parsers_leaderboard_and_archives_present() -> None:
    of_dir = DATA / "of190"
    lb = json.loads((of_dir / "parsers_leaderboard.json").read_text(encoding="utf-8"))
    providers = [s["provider"] for s in lb["systems"]]
    assert providers == ["deepchart", "reducto", "llamaparse", "extend", "pulse"]
    for sys_entry in lb["systems"]:
        p = of_dir / sys_entry["predictions_file"]
        assert p.is_file(), f"Missing archived predictions: {p}"
        assert sys_entry["n_charts"] == 190


def test_official_scorer_rejects_tampered_cache(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from chart_eval_harness.parsebench2 import official_scorer

    scorer_dir = tmp_path / "official_scorer"
    scorer_dir.mkdir()
    marker = tmp_path / "pwned.txt"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('pwned')\n"
    for fname in official_scorer.EXPECTED_SCORER_SHA256:
        (scorer_dir / fname).write_text(payload, encoding="utf-8")

    monkeypatch.setattr(official_scorer, "_LOADED_CHART_NEXT", None)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        official_scorer.load_official_chart_next(scorer_dir)
    assert not marker.exists(), "Tampered cached scorer file must never be executed"

    # Also verify _download_cached rejects a poisoned pre-existing cache file.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        official_scorer._download_cached(
            "https://example.invalid/chart_next.py",
            scorer_dir / "chart_next.py",
            official_scorer.EXPECTED_SCORER_SHA256["chart_next.py"],
        )


def test_no_confidential_internal_leaks() -> None:
    import gzip

    forbidden = [
        "cogs_usd_per_image",
        "measured_cogs_usd_per_image",
        "0.000386",
        "0.00039",
        "0.00047",
        "0.00288",
        "haiku_guide",
        "_viterbi_fast",
        "ocr_small_server",
        "layout_onnx_model",
        "c4d-standard-16",
        "pure-cpu",
        "pure cpu",
        "gemini-2.5-flash",
        "deepchart_sprint5",
        "7978a05",
        "router_cost_usd",
        "deepchart_api_cost_usd",
        "api_cost_usd",
        "router_model",
        "omp_threads",
        "http_concurrency",
        "20261117",
        "20261124",
        "20261127",
        "20261203",
    ]
    targets = [
        REPO / "data",
        REPO / "README.md",
        REPO / "submissions",
        REPO / "src",
        REPO / ".github",
    ]
    text_exts = {".py", ".md", ".json", ".jsonl", ".yml", ".yaml", ".txt"}
    checked = 0
    for target in targets:
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        for p in files:
            if any(part in {"__pycache__", "images", "ground_truth"} for part in p.parts):
                continue
            if p.suffix == ".gz":
                doc = json.loads(gzip.open(p, "rt", encoding="utf-8").read())
                meta_low = json.dumps({k: v for k, v in doc.items() if k != "predictions"}).lower()
                for token in forbidden:
                    assert token not in meta_low, f"Confidential token {token!r} leaked in {p.relative_to(REPO)} metadata"
                full_low = json.dumps(doc.get("predictions")).lower()
                for token in forbidden:
                    if not token.startswith("0.00"):
                        assert token not in full_low, f"Confidential token {token!r} leaked in {p.relative_to(REPO)} predictions"
            elif p.suffix in text_exts:
                low = p.read_text(encoding="utf-8").lower()
                for token in forbidden:
                    assert token not in low, f"Confidential token {token!r} leaked in {p.relative_to(REPO)}"
            else:
                continue
            checked += 1
            assert all(
                t not in p.name.lower() for t in ("7978a05", "deepchart_sprint5")
            ), f"Confidential token in filename {p.relative_to(REPO)}"
    assert checked > 10
