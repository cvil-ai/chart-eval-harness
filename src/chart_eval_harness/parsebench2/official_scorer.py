"""Pinned upstream ParseBench-2 `chart_next.py` loader & evaluator.

Fetches unmodified `chart_next.py`, `table_parsing.py`, and `utils.py` from
`run-llama/ParseBench@0725051c78b078a533d6c9c1382e70900185ec7e` and `charts.jsonl`
from `llamaindex/ParseBench-2@66b3830444683607d68ac247b4b0295e101dcc4c` with strict
SHA-256 verification.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import statistics
import sys
import types
from pathlib import Path
from typing import Any

import httpx

DATA_REV = "66b3830444683607d68ac247b4b0295e101dcc4c"
SCORER_REV = "0725051c78b078a533d6c9c1382e70900185ec7e"
EXPECTED_CHARTS_JSONL_SHA256 = "6a99cc08b826bdd2e83f3fde64ff55dcd68d1515bbd40d83021b22a36a6af508"
EXPECTED_SCORER_SHA256 = {
    "chart_next.py": "b9606483157c039ae626013410b9455d86f5870ffc68630c6ba04beea91b359f",
    "table_parsing.py": "49ced6b8428ed2bc04d1eb355ecba2882dbe69c39b7c3f5c49d83b90ccda0d83",
    "utils.py": "330431f2d62cba5fcb5b034033a07f1a630227225437830a4049379e81ebaa77",
}

SCORER_URLS = {
    "chart_next.py": f"https://raw.githubusercontent.com/run-llama/ParseBench/{SCORER_REV}/src/parse_bench/evaluation/metrics/parse/chart_next.py",
    "table_parsing.py": f"https://raw.githubusercontent.com/run-llama/ParseBench/{SCORER_REV}/src/parse_bench/evaluation/metrics/parse/table_parsing.py",
    "utils.py": f"https://raw.githubusercontent.com/run-llama/ParseBench/{SCORER_REV}/src/parse_bench/evaluation/metrics/parse/utils.py",
}
CHARTS_JSONL_URL = f"https://huggingface.co/datasets/llamaindex/ParseBench-2/resolve/{DATA_REV}/charts.jsonl"


@dataclass
class MetricValue:
    metric_name: str
    value: float
    metadata: dict[str, Any] | None = None


_LOADED_CHART_NEXT = None


def _download_cached(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    downloaded = False
    if not dest.is_file() or dest.stat().st_size == 0:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            r = client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
            downloaded = True
    if expected_sha256:
        actual = hashlib.sha256(dest.read_bytes()).hexdigest()
        if actual != expected_sha256:
            if downloaded:
                dest.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: {actual} != {expected_sha256}")
    return dest


def _verify_file_sha256(file_path: Path, expected_sha256: str) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing pinned scorer file: {file_path}")
    actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {file_path.name}: {actual} != {expected_sha256}")


def ensure_upstream_assets(cache_dir: Path) -> tuple[Path, Path]:
    scorer_dir = cache_dir / "official_scorer"
    for fname, url in SCORER_URLS.items():
        _download_cached(url, scorer_dir / fname, EXPECTED_SCORER_SHA256[fname])
    gt_jsonl = _download_cached(CHARTS_JSONL_URL, cache_dir / "charts.jsonl", EXPECTED_CHARTS_JSONL_SHA256)
    return scorer_dir, gt_jsonl


def load_official_chart_next(scorer_dir: Path):
    global _LOADED_CHART_NEXT
    if _LOADED_CHART_NEXT is not None:
        return _LOADED_CHART_NEXT

    # Verify SHA-256 of every scorer module BEFORE executing any Python code from cache.
    for fname, expected in EXPECTED_SCORER_SHA256.items():
        _verify_file_sha256(scorer_dir / fname, expected)

    for pkg_name in [
        "parse_bench",
        "parse_bench.schemas",
        "parse_bench.schemas.evaluation",
        "parse_bench.evaluation",
        "parse_bench.evaluation.metrics",
        "parse_bench.evaluation.metrics.parse",
        "parse_bench.evaluation.metrics.parse.rules_chart",
    ]:
        if pkg_name not in sys.modules:
            m = types.ModuleType(pkg_name)
            m.__path__ = []
            sys.modules[pkg_name] = m

    sys.modules["parse_bench.schemas.evaluation"].MetricValue = MetricValue

    def _load(mod_name: str, file_path: Path):
        expected = EXPECTED_SCORER_SHA256.get(file_path.name)
        if not expected:
            raise ValueError(f"Unpinned scorer module rejected: {file_path.name}")
        _verify_file_sha256(file_path, expected)
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("parse_bench.evaluation.metrics.parse.utils", scorer_dir / "utils.py")
    tp_mod = _load("parse_bench.evaluation.metrics.parse.table_parsing", scorer_dir / "table_parsing.py")

    def parse_chart_tables(content: str):
        return [*tp_mod.parse_markdown_tables(content), *tp_mod.parse_html_tables(content)]

    rc_mod = sys.modules["parse_bench.evaluation.metrics.parse.rules_chart"]
    rc_mod.parse_chart_tables = parse_chart_tables
    rc_mod.ChartDataPointRule = object

    cn_mod = _load("parse_bench.evaluation.metrics.parse.chart_next", scorer_dir / "chart_next.py")
    _LOADED_CHART_NEXT = cn_mod
    return cn_mod


def extract_markdown_from_record(rec: dict[str, Any]) -> str:
    out = rec.get("output") or {}
    md = out.get("markdown") or out.get("md")
    if not md:
        lp = out.get("layout_pages") or []
        md = "\n\n".join(x.get("md") or x.get("markdown") or "" for x in lp)
    if not md:
        ps = out.get("pages") or []
        md = "\n\n".join(x.get("markdown") or x.get("md") or "" for x in ps)
    return md or ""


def load_ground_truth(gt_jsonl: Path, chart_next_mod) -> dict[str, tuple[list, list, dict]]:
    gt = {}
    for line in gt_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        meta = json.loads(p["metadata"]) if isinstance(p["metadata"], str) else (p["metadata"] or {})
        rules = json.loads(p["test_rules"]) if isinstance(p.get("test_rules"), str) else (p.get("test_rules") or [])
        specs = chart_next_mod.chart_tables_of(meta)
        gt[p["id"]] = (specs, rules, meta)
    return gt


def evaluate_predictions(
    preds_by_id: dict[str, str],
    gt_by_id: dict[str, tuple[list, list, dict]],
    page_ids: list[str],
    chart_next_mod,
) -> dict[str, Any]:
    buckets: dict[str, list[float]] = defaultdict(list)
    per_chart_isolated: dict[str, list[float]] = defaultdict(list)
    per_page: dict[str, dict[str, Any]] = {}
    event_counts: dict[str, int] = defaultdict(int)

    for pid in page_ids:
        specs, rules, _meta = gt_by_id[pid]
        md = preds_by_id.get(pid, "")
        res = chart_next_mod.score_chart_next(md, specs, rules)
        sc = float(res.score) if res is not None else 0.0
        md_info = res.metadata() if res is not None else {}
        ev_kinds = md_info.get("event_kinds", {}) if isinstance(md_info, dict) else {}
        for k, cnt in (ev_kinds or {}).items():
            event_counts[str(k)] += int(cnt)

        ctypes = [s.chart_type for s in specs]
        dls = [s.data_labels_shown for s in specs]
        is_pure_line = all(t == "line" for t in ctypes)
        is_all_unlab = all(not d for d in dls)
        is_single = len(specs) == 1

        buckets["all"].append(sc)
        if is_pure_line:
            buckets["pure_line_121"].append(sc)
            if is_all_unlab:
                buckets["pure_unlab_line_107"].append(sc)
                if is_single:
                    buckets["single_unlab_line_63"].append(sc)
            if is_single:
                buckets["single_line_71"].append(sc)
            if not is_single:
                buckets["multi_line_50"].append(sc)

        for s in specs:
            if s.chart_type == "line":
                r1 = chart_next_mod.score_chart_next(md, [s], [])
                s1 = float(r1.score) if r1 is not None else 0.0
                per_chart_isolated["line_unlab" if not s.data_labels_shown else "line_lab"].append(s1)

        per_page[pid] = {
            "score": round(sc * 100.0, 2),
            "n_charts": len(specs),
            "all_unlabeled": is_all_unlab,
            "single_chart": is_single,
        }

    def _mean(xs: list[float]) -> float:
        return round(100.0 * sum(xs) / len(xs), 2) if xs else 0.0

    return {
        "n_pages": len(page_ids),
        "scores": {k: {"n": len(v), "mean": _mean(v)} for k, v in buckets.items()},
        "per_chart_isolated": {k: {"n": len(v), "mean": _mean(v)} for k, v in per_chart_isolated.items()},
        "top_events": dict(sorted(event_counts.items(), key=lambda kv: -kv[1])[:12]),
        "per_page": per_page,
    }
