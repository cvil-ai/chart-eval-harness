"""Reproduce DeepChart 9/Dec (7978a05) #2 ParseBench 2 pure-line score in 1 command."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from chart_eval_harness.parsebench2.official_scorer import (
    DATA_REV,
    SCORER_REV,
    ensure_upstream_assets,
    evaluate_predictions,
    extract_markdown_from_record,
    load_ground_truth,
    load_official_chart_next,
)


def reproduce_parsebench2(
    data_dir: Path,
    *,
    results_jsonl: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    cache = cache_dir or (data_dir.parents[1] / ".cache" / "parsebench2")
    scorer_dir, gt_jsonl = ensure_upstream_assets(cache)
    cn = load_official_chart_next(scorer_dir)
    gt_by_id = load_ground_truth(gt_jsonl, cn)

    blind_inputs = json.loads((data_dir / "pure_line_blind_inputs.json").read_text(encoding="utf-8"))
    page_ids = [row["page_id"] for row in blind_inputs["pages"]]

    res_path = results_jsonl or (data_dir / "deepchart_7978a05_results.jsonl")
    preds_by_id: dict[str, str] = {}
    for line in res_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = (
            rec.get("id")
            or rec.get("page_id")
            or (rec.get("request") or {}).get("example_id")
            or (rec.get("output") or {}).get("example_id")
        )
        if pid:
            preds_by_id[pid] = extract_markdown_from_record(rec)

    scored = evaluate_predictions(preds_by_id, gt_by_id, page_ids, cn)
    competitors = json.loads((data_dir / "competitors_baseline_121.json").read_text(encoding="utf-8"))
    run_summary = json.loads((data_dir / "deepchart_7978a05_run_summary.json").read_text(encoding="utf-8"))

    leaderboard = [
        {
            "system": "DeepChart 9/Dec (7978a05)",
            "pure_line_121": scored["scores"]["pure_line_121"]["mean"],
            "single_line_71": scored["scores"]["single_line_71"]["mean"],
            "single_unlab_line_63": scored["scores"]["single_unlab_line_63"]["mean"],
            "multi_line_50": scored["scores"]["multi_line_50"]["mean"],
            "median_latency_s": run_summary["page_latency_s"]["median"],
            "cost_per_page_usd": run_summary["api_cost_usd"]["mean_per_page"],
        }
    ]
    for name, cdata in competitors["competitors"].items():
        sc = cdata["scores"]
        leaderboard.append(
            {
                "system": name,
                "pure_line_121": sc["pure_line_121"]["mean"],
                "single_line_71": sc["single_line_71"]["mean"],
                "single_unlab_line_63": sc["single_unlab_line_63"]["mean"],
                "multi_line_50": sc["multi_line_50"]["mean"],
                "median_latency_s": round(cdata["latency_s"]["median"], 2),
                "cost_per_page_usd": round(cdata["cost_usd"]["mean"], 4),
            }
        )
    leaderboard.sort(key=lambda r: r["pure_line_121"], reverse=True)

    return {
        "benchmark": "parsebench-2-pure-line-121",
        "data_revision": DATA_REV,
        "scorer_commit": SCORER_REV,
        "deepchart_scores": scored["scores"],
        "top_events": scored["top_events"],
        "leaderboard": leaderboard,
        "per_page": scored["per_page"],
    }
