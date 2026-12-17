"""Normalized plot-space curve projection, parsing, and Hungarian series assignment."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from chart_eval_harness.of190.units import UnitConversion, unit_interpretations

REFERENCE_SIZE = 1000.0
SAMPLE_STEP = 0.25
TOLERANCES = (1, 2, 5)
PASS_FRACTION = 0.95


def iso_date_encoding(scene: dict[str, Any]) -> str:
    axis = scene["axes"]["x"]
    if (
        axis.get("label") == "Year (synthetic timeline)"
        and axis.get("tick_domain") == "integer"
        and scene.get("presentation", {}).get("x_time_format") == "numeric"
    ):
        return "calendar_year"
    return "unix_seconds"


def _numeric_x(value: Any, date_encoding: str = "unix_seconds", conversion: UnitConversion | None = None) -> float:
    if isinstance(value, str):
        value = value.strip()
        try:
            value = float(value)
        except ValueError:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                raise ValueError("Calendar coordinates need an explicit UTC offset")
            if date_encoding == "calendar_year":
                dt = dt.astimezone(timezone.utc)
                start = datetime(dt.year, 1, 1, tzinfo=timezone.utc)
                end = datetime(dt.year + 1, 1, 1, tzinfo=timezone.utc)
                return dt.year + (dt - start).total_seconds() / (end - start).total_seconds()
            return dt.timestamp()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Invalid x coordinate")
    return conversion.apply(float(value)) if conversion else float(value)


def parse_prediction(
    value: dict[str, Any],
    *,
    date_encoding: str = "unix_seconds",
    conversions: dict[str, UnitConversion] | None = None,
) -> list[dict[str, Any]]:
    if date_encoding not in {"unix_seconds", "calendar_year"}:
        raise ValueError("Unknown ISO date encoding")
    if not isinstance(value, dict) or set(value) != {"series"} or not isinstance(value["series"], list):
        raise ValueError("Expected {series: [...]} only")
    if len(value["series"]) > 32:
        raise ValueError("More than 32 predicted series")
    conversions = conversions or {}
    series = []
    total = 0
    for item in value["series"]:
        if not isinstance(item, dict) or set(item) != {"label", "axis", "segments"}:
            raise ValueError("Invalid series fields")
        if not isinstance(item["label"], str) or item["axis"] not in {"y", "y2"}:
            raise ValueError("Invalid series label/axis")
        if not isinstance(item["segments"], list) or not item["segments"]:
            raise ValueError("A predicted series needs at least one segment")
        segments = []
        for segment in item["segments"]:
            if not isinstance(segment, list) or len(segment) < 2:
                raise ValueError("A curve segment needs at least two ordered points")
            points = []
            for p in segment:
                if not isinstance(p, dict) or set(p) != {"x", "y"}:
                    raise ValueError("Each point needs x and y")
                if isinstance(p["y"], bool) or not isinstance(p["y"], (int, float)):
                    raise ValueError("Invalid y coordinate")
                y = float(p["y"])
                if conversion := conversions.get(item["axis"]):
                    y = conversion.apply(y)
                pair = (_numeric_x(p["x"], date_encoding, conversions.get("x")), y)
                if not np.isfinite(pair).all():
                    raise ValueError("Coordinates must be finite")
                points.append(pair)
            total += len(points)
            if total > 100_000:
                raise ValueError("Prediction exceeds 100,000 points")
            segments.append(points)
        series.append({**item, "segments": segments})
    return series


def project_points(scene: dict[str, Any], points: Any, axis: str = "y") -> np.ndarray:
    if axis not in scene["axes"]:
        raise ValueError(f"Predicted axis {axis} does not exist")
    p = np.asarray(points, dtype=float)
    result = np.empty_like(p)
    left, top, right, bottom = scene["plot_box"]
    for j, name, start, end in [(0, "x", left, right), (1, axis, bottom, top)]:
        a = scene["axes"][name]
        lo, hi = a["limits"]
        v = p[:, j]
        if a["scale"] == "log":
            if np.any(v <= 0):
                raise ValueError("Nonpositive prediction on logarithmic axis")
            lo, hi = np.log10([lo, hi])
            v = np.log10(v)
        elif a["scale"] != "linear":
            raise ValueError(f"Unsupported scale: {a['scale']}")
        result[:, j] = start + (v - lo) / (hi - lo) * (end - start)
    if not np.isfinite(result).all() or np.abs(result).max(initial=0) > 1e8:
        raise ValueError("Projection exceeds evaluation coordinate limits")
    return result


def clip_edge(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Liang-Barsky clipping to [0, REFERENCE_SIZE]^2."""
    delta = b - a
    lower, upper = 0.0, 1.0
    for j in (0, 1):
        if abs(delta[j]) < 1e-15:
            if a[j] < 0 or a[j] > REFERENCE_SIZE:
                return None
            continue
        near, far = sorted(((0 - a[j]) / delta[j], (REFERENCE_SIZE - a[j]) / delta[j]))
        lower, upper = max(lower, near), min(upper, far)
        if lower > upper:
            return None
    return a + lower * delta, a + upper * delta


def sample_curve(scene: dict[str, Any], segments: list[Any], axis: str) -> tuple[np.ndarray, np.ndarray]:
    left, top, right, bottom = scene["plot_box"]
    origin = np.array([left, top])
    size = np.array([right - left, bottom - top])
    if np.any(size <= 0):
        raise ValueError("Invalid plot rectangle")
    points, weights = [], []
    count = 0
    for segment in segments:
        normalized = (project_points(scene, segment, axis) - origin) / size * REFERENCE_SIZE
        for a, b in zip(normalized[:-1], normalized[1:]):
            clipped = clip_edge(a, b)
            if clipped is None:
                continue
            a, b = clipped
            length = float(np.linalg.norm(b - a))
            if length <= 1e-12:
                continue
            n = max(1, int(np.ceil(length / SAMPLE_STEP)))
            count += n
            if count > 2_000_000:
                raise ValueError("Curve exceeds normalized evaluation sampling limit")
            alpha = (np.arange(n) + 0.5) / n
            points.append(a + alpha[:, None] * (b - a))
            weights.append(np.full(n, length / n))
    if not points:
        return np.empty((0, 2)), np.empty(0)
    return np.concatenate(points), np.concatenate(weights)


def failed_series_metrics() -> dict[str, float]:
    result = {"mean_distance_refpx": float(np.sqrt(2) * REFERENCE_SIZE)}
    for tolerance in TOLERANCES:
        result.update(
            {
                f"precision_at_{tolerance}": 0.0,
                f"recall_at_{tolerance}": 0.0,
                f"f1_pct_at_{tolerance}": 0.0,
            }
        )
    return result


def sampled_pair_metrics(
    truth: tuple[np.ndarray, np.ndarray],
    prediction: tuple[np.ndarray, np.ndarray],
    truth_tree: cKDTree | None = None,
    prediction_tree: cKDTree | None = None,
) -> dict[str, float]:
    gt, gw = truth
    pred, pw = prediction
    if not len(gt) or not len(pred):
        return failed_series_metrics()
    truth_tree = truth_tree if truth_tree is not None else cKDTree(gt)
    prediction_tree = prediction_tree if prediction_tree is not None else cKDTree(pred)
    recall_distance = prediction_tree.query(gt)[0]
    precision_distance = truth_tree.query(pred)[0]
    result = {
        "mean_distance_refpx": float(
            (np.average(recall_distance, weights=gw) + np.average(precision_distance, weights=pw)) / 2
        )
    }
    for tolerance in TOLERANCES:
        recall = float(np.average(recall_distance <= tolerance, weights=gw))
        precision = float(np.average(precision_distance <= tolerance, weights=pw))
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result.update(
            {
                f"precision_at_{tolerance}": precision,
                f"recall_at_{tolerance}": recall,
                f"f1_pct_at_{tolerance}": 100 * f1,
            }
        )
    return result


def normalized_quality(scene: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    truths = [o for o in scene["objects"] if o["role"] == "ordered_curve"]
    matches, pair_metrics = {}, {}
    if predictions:
        gt = [sample_curve(scene, [o["data"]], o.get("axis", "y")) for o in truths]
        pred = [sample_curve(scene, p["segments"], p["axis"]) for p in predictions]
        gt_trees = [cKDTree(s[0]) if len(s[0]) else None for s in gt]
        pred_trees = [cKDTree(s[0]) if len(s[0]) else None for s in pred]
        cost = np.full((len(truths), len(predictions)), 3.0)
        for t, truth in enumerate(truths):
            for p, prediction in enumerate(predictions):
                if truth.get("axis", "y") != prediction["axis"]:
                    continue
                metrics = sampled_pair_metrics(gt[t], pred[p], gt_trees[t], pred_trees[p])
                pair_metrics[t, p] = metrics
                cost[t, p] = (
                    1
                    - metrics["f1_pct_at_2"] / 100
                    + 1e-6 * metrics["mean_distance_refpx"] / (np.sqrt(2) * REFERENCE_SIZE)
                )
        ti, pi = linear_sum_assignment(cost)
        matches = {int(t): int(p) for t, p in zip(ti, pi) if (t, p) in pair_metrics}
    rows = []
    for t in range(len(truths)):
        p = matches.get(t)
        rows.append(
            {
                "truth_index": t,
                "prediction_index": p,
                "kind": "matched" if p is not None else "missing",
                **(pair_metrics[t, p] if p is not None else failed_series_metrics()),
            }
        )
    for p in range(len(predictions)):
        if p not in matches.values():
            rows.append(
                {
                    "truth_index": None,
                    "prediction_index": p,
                    "kind": "extra",
                    **failed_series_metrics(),
                }
            )
    result: dict[str, Any] = {
        "normalized_series": rows,
        "geometry_mean_distance_refpx": float(np.mean([r["mean_distance_refpx"] for r in rows])),
        "chart_pass": bool(
            rows
            and all(
                r["kind"] == "matched"
                and r["precision_at_2"] >= PASS_FRACTION
                and r["recall_at_2"] >= PASS_FRACTION
                for r in rows
            )
        ),
    }
    for tolerance in TOLERANCES:
        result[f"curve_f1_pct_at_{tolerance}"] = float(np.mean([r[f"f1_pct_at_{tolerance}"] for r in rows]))
    result["curve_f1_pct"] = result["curve_f1_pct_at_2"]
    return result


def evaluated_prediction(
    scene: dict[str, Any],
    raw: dict[str, Any],
    date_encoding: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], float | None]:
    literal = parse_prediction(raw, date_encoding=date_encoding)
    axes = {"x", *(series["axis"] for series in literal)}
    best = None
    literal_score = None
    last_error = None
    for conversions in unit_interpretations(scene, axes):
        try:
            points = (
                parse_prediction(raw, date_encoding=date_encoding, conversions=conversions)
                if conversions
                else literal
            )
            quality = normalized_quality(scene, points)
        except (ValueError, KeyError, OSError, OverflowError) as exc:
            last_error = exc
            continue
        score = quality["curve_f1_pct"]
        if not conversions:
            literal_score = score
        if best is None or score > best[1]["curve_f1_pct"] + 1e-10:
            best = points, quality, {name: asdict(unit) for name, unit in conversions.items()}
        if score == 100:
            break
    if best is None:
        raise ValueError(f"No valid projection in the declared axis units: {last_error}")
    points, quality, applied = best
    return points, quality, applied, literal_score
