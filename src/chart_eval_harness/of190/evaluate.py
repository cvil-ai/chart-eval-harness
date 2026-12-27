"""Parallel evaluator and live API runner for the Scientific Styles `of190` benchmark."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from chart_eval_harness.of190 import chartinfo, continuous, numeric
from chart_eval_harness.of190.quality import evaluated_prediction, iso_date_encoding, normalized_quality

EXPECTED_DEEPCHART = {
    "chartinfo_pct_mean": 96.40,
    "chartinfo_pct_median": 99.28,
    "f1_h5_pct_mean": 94.68,
    "f1_h10_pct_mean": 97.46,
    "nmae_penalized_pct_mean": 0.684,
    "coverage_pct_mean": 99.80,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _score_one(args: tuple[str, str, dict[str, Any] | None]) -> dict[str, Any]:
    cid, gt_path_s, raw_pred = args
    scene = json.loads(Path(gt_path_s).read_text(encoding="utf-8"))
    eval_err = ""
    if raw_pred is not None:
        try:
            points, base, _, _ = evaluated_prediction(scene, raw_pred, iso_date_encoding(scene))
        except Exception as exc:
            eval_err = str(exc)
            points, base = [], normalized_quality(scene, [])
    else:
        eval_err = "missing_prediction"
        points, base = [], normalized_quality(scene, [])

    assignments = base["normalized_series"]
    cont = continuous.score_chart(scene, points, assignments)
    ci = chartinfo.score_chart(scene, points)
    num = numeric.score_chart(scene, points, assignments)
    fn = num.get("function") or {}

    return {
        "chart_id": cid,
        "valid": not eval_err,
        "eval_error": eval_err,
        "chartinfo_pct": float(ci["score_pct"]) if ci.get("score_pct") is not None else 0.0,
        "f1_h5_pct": float(cont["continuous_f1_h5"]),
        "f1_h10_pct": float(cont["continuous_f1_h10"]),
        "nmae_penalized_pct": float(fn["nmae_penalized_pct"]) if fn.get("nmae_penalized_pct") is not None else 100.0,
        "nmae_observed_pct": float(fn["nmae_observed_pct"]) if fn.get("nmae_observed_pct") is not None else None,
        "coverage_pct": float(fn["coverage_pct"]) if fn.get("coverage_pct") is not None else 0.0,
    }


def _read_json_maybe_gz(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_predictions_file(
    data_dir: Path,
    predictions_path: Path,
    *,
    workers: int = 4,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    preds_doc = _read_json_maybe_gz(predictions_path)
    preds_by_id: dict[str, Any] = preds_doc.get("predictions") or preds_doc

    gt_dir = data_dir / "ground_truth"
    img_dir = data_dir / "images"
    tasks: list[tuple[str, str, dict[str, Any] | None]] = []

    for entry in manifest["charts"]:
        cid = entry["chart_id"]
        gt_p = gt_dir / f"{cid}.json"
        if verify_hashes:
            img_p = img_dir / f"{cid}.png"
            if img_p.is_file():
                actual_img = sha256_file(img_p)
                if actual_img != entry["image_sha256"]:
                    raise ValueError(f"Image SHA-256 mismatch for {cid}: {actual_img} != {entry['image_sha256']}")
            actual_gt = sha256_file(gt_p)
            if actual_gt != entry["ground_truth_sha256"]:
                raise ValueError(f"Ground truth SHA-256 mismatch for {cid}: {actual_gt} != {entry['ground_truth_sha256']}")
        tasks.append((cid, str(gt_p), preds_by_id.get(cid)))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_score_one, tasks))
    else:
        rows = [_score_one(t) for t in tasks]

    cis = [r["chartinfo_pct"] for r in rows]
    f5s = [r["f1_h5_pct"] for r in rows]
    f10s = [r["f1_h10_pct"] for r in rows]
    nmaes = [r["nmae_penalized_pct"] for r in rows]
    obs_nmaes = [r["nmae_observed_pct"] for r in rows if r["nmae_observed_pct"] is not None]
    covs = [r["coverage_pct"] for r in rows]

    return {
        "benchmark": "scientific-styles-of190",
        "charts": len(rows),
        "valid": sum(1 for r in rows if r["valid"]),
        "summary": {
            "chartinfo_pct_mean": round(statistics.mean(cis), 4),
            "chartinfo_pct_median": round(statistics.median(cis), 4),
            "f1_h5_pct_mean": round(statistics.mean(f5s), 4),
            "f1_h10_pct_mean": round(statistics.mean(f10s), 4),
            "nmae_penalized_pct_mean": round(statistics.mean(nmaes), 4),
            "nmae_observed_pct_mean": round(statistics.mean(obs_nmaes), 4) if obs_nmaes else None,
            "coverage_pct_mean": round(statistics.mean(covs), 4),
        },
        "worst_5": sorted(rows, key=lambda r: r["chartinfo_pct"])[:5],
        "per_chart": rows,
    }


def api_result_to_harness_prediction(api_response: dict[str, Any]) -> dict[str, Any]:
    """Convert a live `POST https://api.cvil.ai/v1/extract` response to harness prediction format."""
    series_out = []
    for s in api_response.get("series") or []:
        pts = [{"x": p["x"], "y": float(p["y"])} for p in (s.get("points") or []) if p.get("y") is not None]
        if len(pts) >= 2:
            series_out.append(
                {
                    "label": str(s.get("name") or ""),
                    "axis": "y2" if s.get("axis") == "y2" else "y",
                    "segments": [pts],
                }
            )
    return {"series": series_out}


def run_live_deepchart_of190(
    data_dir: Path,
    out_path: Path,
    *,
    api_base: str = "https://api.cvil.ai",
    api_key: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run live `POST /v1/extract` against `of190` PNGs and save predictions + latency/cost logs."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    charts = manifest["charts"][:limit] if limit else manifest["charts"]
    img_dir = data_dir / "images"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    predictions: dict[str, Any] = {}
    latencies: list[float] = []
    billed_total = 0

    with httpx.Client(base_url=api_base.rstrip("/"), timeout=120.0, headers=headers) as client:
        for idx, entry in enumerate(charts, 1):
            cid = entry["chart_id"]
            png_bytes = (img_dir / f"{cid}.png").read_bytes()
            t0 = time.perf_counter()
            resp = client.post(
                "/v1/extract",
                files={"file": (f"{cid}.png", png_bytes, "image/png")},
                data={"formats": "json", "include_audit": "true"},
            )
            elapsed = time.perf_counter() - t0
            resp.raise_for_status()
            payload = resp.json()
            predictions[cid] = api_result_to_harness_prediction(payload)
            latencies.append(elapsed)
            billed_total += int((payload.get("meta") or {}).get("billed_images") or 0)
            print(f"[{idx}/{len(charts)}] {cid}: status={payload.get('status')} series={len(predictions[cid]['series'])} ({elapsed:.2f}s)")

    out_doc = {
        "model": "deepchart-live",
        "api_base": api_base,
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_charts": len(charts),
        "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else None,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "billed_images": billed_total,
        "predictions": predictions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
    return out_doc
