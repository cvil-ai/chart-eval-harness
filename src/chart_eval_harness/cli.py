"""Command-line entry point for `chart-eval-harness` (CVIL / DeepChart)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from chart_eval_harness.of190.evaluate import (
    EXPECTED_7978A05,
    evaluate_predictions_file,
    run_live_deepchart_of190,
)
from chart_eval_harness.of190.parser_adapters import reparse_raw_dir, run_provider_of190
from chart_eval_harness.parsebench2.reproduce import reproduce_parsebench2
from chart_eval_harness.parsebench2.run_live import run_live_parsebench2


def _default_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        if (parent / "data" / "of190" / "manifest.json").is_file():
            return parent
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chart-eval",
        description="Reproducible evaluation harness for DeepChart by CVIL (ParseBench 2 pure-line + Scientific Styles of190).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to the harness data/ directory (auto-detected from repository root).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_of = sub.add_parser("reproduce-of190", help="Score saved or custom predictions on Scientific Styles of190.")
    p_of.add_argument("--predictions", type=Path, default=None, help="Prediction JSON file (default: DeepChart 9/Dec 7978a05).")
    p_of.add_argument("--workers", type=int, default=4)
    p_of.add_argument("--json-out", type=Path, default=None)
    p_of.add_argument("--assert-expected", action="store_true", help="Exit non-zero if DeepChart 7978a05 scores drift.")

    p_pb = sub.add_parser("reproduce-pb2", help="Score DeepChart 7978a05 (or custom JSONL) on ParseBench 2 pure_line_121 using unmodified chart_next.py.")
    p_pb.add_argument("--results", type=Path, default=None, help="Predictions JSONL (default: DeepChart 9/Dec 7978a05).")
    p_pb.add_argument("--cache-dir", type=Path, default=None)
    p_pb.add_argument("--json-out", type=Path, default=None)
    p_pb.add_argument("--assert-expected", action="store_true", help="Exit non-zero if DeepChart 7978a05 score differs from 88.23.")

    p_live_of = sub.add_parser("run-live-of190", help="Run live POST https://api.cvil.ai/v1/extract on of190 PNGs.")
    p_live_of.add_argument("--out", type=Path, required=True)
    p_live_of.add_argument("--api-base", default="https://api.cvil.ai")
    p_live_of.add_argument("--api-key", default=None)
    p_live_of.add_argument("--limit", type=int, default=None)

    p_live_pb = sub.add_parser("run-live-pb2", help="Run live POST https://api.cvil.ai/v1/extract/pdf on ParseBench-2 pure-line PDFs.")
    p_live_pb.add_argument("--out", type=Path, required=True)
    p_live_pb.add_argument("--api-base", default="https://api.cvil.ai")
    p_live_pb.add_argument("--api-key", default=None)
    p_live_pb.add_argument("--limit", type=int, default=None)

    p_parser = sub.add_parser("run-parser-of190", help="Run a competitor parser (reducto, llamaparse, extend, pulse, graph2table) on of190.")
    p_parser.add_argument("--provider", required=True, choices=["reducto", "llamaparse", "extend", "pulse", "graph2table"])
    p_parser.add_argument("--out", type=Path, required=True)
    p_parser.add_argument("--limit", type=int, default=None)
    p_parser.add_argument("--concurrency", type=int, default=6)
    p_parser.add_argument("--raw-dir", type=Path, default=None)

    p_reparse = sub.add_parser("reparse-parser-of190", help="Offline re-parse saved raw vendor responses into harness predictions JSON.")
    p_reparse.add_argument("--provider", required=True, choices=["reducto", "llamaparse", "extend", "pulse", "graph2table"])
    p_reparse.add_argument("--raw-dir", type=Path, required=True)
    p_reparse.add_argument("--out", type=Path, required=True)

    p_rep_parsers = sub.add_parser("reproduce-parsers-of190", help="Reproduce all committed live document parser runs on of190 (LlamaParse, Extend, Pulse).")
    p_rep_parsers.add_argument("--workers", type=int, default=4)
    p_rep_parsers.add_argument("--assert-expected", action="store_true", help="Exit non-zero if any parser score drifts from parsers_leaderboard.json.")

    args = parser.parse_args(argv)
    data_root = args.data_root or (_default_repo_root() / "data")

    if args.command == "reproduce-of190":
        of_dir = data_root / "of190"
        default_pred = of_dir / "predictions" / "deepchart_7978a05.json.gz"
        if not default_pred.is_file():
            default_pred = of_dir / "predictions" / "deepchart_7978a05.json"
        pred_path = args.predictions or default_pred
        report = evaluate_predictions_file(of_dir, pred_path, workers=args.workers)
        s = report["summary"]
        print("=== Scientific Styles of190 (190 charts, CC BY 4.0) ===")
        print(f"Predictions:        {pred_path.name}")
        print(f"Valid charts:       {report['valid']} / {report['charts']}")
        print(f"ChartInfo mean:     {s['chartinfo_pct_mean']:.2f}% (median {s['chartinfo_pct_median']:.2f}%)")
        print(f"Continuous F1 h=5:  {s['f1_h5_pct_mean']:.2f}%")
        print(f"Continuous F1 h=10: {s['f1_h10_pct_mean']:.2f}%")
        print(f"Penalized NMAE:     {s['nmae_penalized_pct_mean']:.3f}% (coverage {s['coverage_pct_mean']:.2f}%)")
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.assert_expected:
            for k, expected in EXPECTED_7978A05.items():
                actual = s[k]
                if abs(actual - expected) > 0.02:
                    print(f"ASSERTION FAILED: {k}={actual} != expected {expected}", file=sys.stderr)
                    return 1
            print("EXPECTED_7978A05_PARITY: OK")
        return 0

    if args.command == "reproduce-pb2":
        pb_dir = data_root / "parsebench2"
        report = reproduce_parsebench2(pb_dir, results_jsonl=args.results, cache_dir=args.cache_dir)
        print("=== ParseBench 2 pure_line_121 (121 PDFs, official chart_next.py) ===")
        print(f"{'Rank':>4}  {'System':30s}  {'All121':>7}  {'Single71':>8}  {'Multi50':>7}  {'Med(s)':>6}  {'USD/pg':>8}")
        for rank, row in enumerate(report["leaderboard"], 1):
            print(
                f"{rank:4d}  {row['system']:30s}  {row['pure_line_121']:7.2f}  "
                f"{row['single_line_71']:8.2f}  {row['multi_line_50']:7.2f}  "
                f"{row['median_latency_s']:6.2f}  ${row['cost_per_page_usd']:7.4f}"
            )
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.assert_expected:
            actual = report["deepchart_scores"]["pure_line_121"]["mean"]
            if abs(actual - 88.23) > 0.02:
                print(f"ASSERTION FAILED: pure_line_121={actual} != 88.23", file=sys.stderr)
                return 1
            print("EXPECTED_PB2_7978A05_PARITY: OK")
        return 0

    if args.command == "run-live-of190":
        api_key = args.api_key or os.environ.get("DEEPCHART_API_KEY")
        run_live_deepchart_of190(data_root / "of190", args.out, api_base=args.api_base, api_key=api_key, limit=args.limit)
        return 0

    if args.command == "run-live-pb2":
        api_key = args.api_key or os.environ.get("DEEPCHART_API_KEY")
        run_live_parsebench2(data_root / "parsebench2", args.out, api_base=args.api_base, api_key=api_key, limit=args.limit)
        return 0

    if args.command == "run-parser-of190":
        run_provider_of190(
            args.provider,
            data_root / "of190",
            args.out,
            limit=args.limit,
            concurrency=args.concurrency,
            raw_dir=args.raw_dir,
        )
        return 0

    if args.command == "reparse-parser-of190":
        doc = reparse_raw_dir(args.provider, data_root / "of190", args.raw_dir, args.out)
        print(f"Reparsed {args.provider}: {doc['n_charts']} charts ({doc['n_errors']} errors, {doc['n_empty_series']} empty) -> {args.out}")
        return 0

    if args.command == "reproduce-parsers-of190":
        of_dir = data_root / "of190"
        lb = json.loads((of_dir / "parsers_leaderboard.json").read_text(encoding="utf-8"))
        print("=== Document Parsers on Scientific Styles of190 (190 charts, CC BY 4.0) ===")
        print(f"{'System':44s}  {'Valid':>7}  {'CI':>6}  {'Med':>6}  {'F1@5':>6}  {'F1@10':>6}  {'NMAE':>7}  {'Lat':>6}  {'List$':>7}")
        for entry in lb["systems"]:
            if entry["provider"] == "deepchart":
                continue
            pred_path = of_dir / entry["predictions_file"]
            report = evaluate_predictions_file(of_dir, pred_path, workers=args.workers, verify_hashes=False)
            s = report["summary"]
            print(
                f"{entry['label']:44s}  {report['valid']:3d}/190  {s['chartinfo_pct_mean']:5.2f}%  "
                f"{s['chartinfo_pct_median']:5.2f}%  {s['f1_h5_pct_mean']:5.2f}%  {s['f1_h10_pct_mean']:5.2f}%  "
                f"{s['nmae_penalized_pct_mean']:6.3f}%  {entry['mean_latency_s']:5.2f}s  ${entry['list_usd_per_image']:.4f}"
            )
            if args.assert_expected:
                for k in ("chartinfo_pct_mean", "chartinfo_pct_median", "f1_h5_pct_mean", "f1_h10_pct_mean", "nmae_penalized_pct_mean"):
                    if abs(s[k] - entry[k]) > 0.02:
                        print(f"ASSERTION FAILED ({entry['provider']}): {k}={s[k]} != expected {entry[k]}", file=sys.stderr)
                        return 1
        if args.assert_expected:
            print("EXPECTED_PARSERS_OF190_PARITY: OK")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
