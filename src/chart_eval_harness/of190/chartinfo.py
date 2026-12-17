"""ChartInfo Task 6b continuous-data score matching upstream metric6b.py (beta1=1)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from chart_eval_harness.of190.numeric import clip_paths, is_function, projected_paths


def points_array(points: Any) -> np.ndarray:
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(array).all():
        raise ValueError("ChartInfo requires finite numerical points")
    return array[np.argsort(array[:, 0], kind="stable")]


def recall_score(source: np.ndarray, target: np.ndarray, epsilon: float) -> float:
    xs, ys = target[:, 0], target[:, 1]
    if len(xs) == 1:
        weights = np.ones(1)
    else:
        weights = np.empty(len(xs))
        weights[0] = (xs[1] - xs[0]) / 2
        weights[-1] = (xs[-1] - xs[-2]) / 2
        weights[1:-1] = (xs[2:] - xs[:-2]) / 2
    total = weights.sum()
    if total == 0:
        return 0.0
    interpolated = np.interp(xs, source[:, 0], source[:, 1])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        errors = np.fmin(1.0, np.abs((ys - interpolated) / (np.abs(ys) + epsilon)))
    return float(np.sum((1 - errors) * weights) / total)


def continuous_score(prediction: Any, truth: Any) -> dict[str, float | None]:
    prediction_arr, truth_arr = points_array(prediction), points_array(truth)
    if not len(truth_arr) or not len(prediction_arr):
        score = float(not len(truth_arr) and not len(prediction_arr))
        return {"score": score, "precision": score, "recall": score, "epsilon": None}
    y = truth_arr[:, 1]
    epsilon = float(max((y.max() - y.min()) / 100, np.abs(y).mean() / 100))
    recall = recall_score(prediction_arr, truth_arr, epsilon)
    precision = recall_score(truth_arr, prediction_arr, epsilon)
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"score": score, "precision": precision, "recall": recall, "epsilon": epsilon}


def reference_metadata(scene: dict[str, Any]) -> dict[str, Any]:
    curves = [o for o in scene["objects"] if o["role"] == "ordered_curve"]
    if not curves:
        raise ValueError("An evaluated chart must have at least one reference series")
    functions = [
        is_function(clip_paths(projected_paths(scene, [c["data"]], c.get("axis", "y"))))
        for c in curves
    ]
    return {
        "applicable": all(functions),
        "reference_series": len(curves),
        "nonfunctional_reference_series": sum(not value for value in functions),
        "reference_points": sum(len(c["data"]) for c in curves),
        "log_x": scene["axes"]["x"]["scale"] == "log",
        "log_y": any(scene["axes"][c.get("axis", "y")]["scale"] == "log" for c in curves),
        "multiple_y_axes": len({c.get("axis", "y") for c in curves}) > 1,
    }


def score_chart(scene: dict[str, Any], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    metadata = reference_metadata(scene)
    base = {
        **metadata,
        "predicted_series": len(predictions),
        "multisegment_predictions": sum(len(p["segments"]) > 1 for p in predictions),
    }
    if not metadata["applicable"]:
        return {**base, "score": None, "score_pct": None}
    curves = [o for o in scene["objects"] if o["role"] == "ordered_curve"]
    predicted = [np.concatenate(p["segments"]) for p in predictions]
    pairs = [[continuous_score(p, c["data"]) for c in curves] for p in predicted]
    n, m = len(predictions), len(curves)
    k = max(n, m)
    cost = np.ones((k, k))
    if n:
        cost[:n, :m] = 1 - np.array([[r["score"] for r in row] for row in pairs])
    rows, columns = linear_sum_assignment(cost)
    score = float(1 - cost[rows, columns].sum() / k)
    return {
        **base,
        "score": score,
        "score_pct": 100.0 * score,
        "series_denominator": k,
        "missing_series": max(m - n, 0),
        "extra_series": max(n - m, 0),
    }
