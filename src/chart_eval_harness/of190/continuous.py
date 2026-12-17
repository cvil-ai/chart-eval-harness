"""Continuous F1 (h=5, h=10 reference units in 1000x1000 normalized plot space)."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from chart_eval_harness.of190.quality import sample_curve

HALF_CREDIT = (5, 10)


def score_pair(
    original: tuple[np.ndarray, np.ndarray],
    extracted: tuple[np.ndarray, np.ndarray],
) -> dict[str, float]:
    truth, truth_weights = original
    pred, pred_weights = extracted
    if not len(truth) or not len(pred):
        return {f"continuous_f1_h{h}": 0.0 for h in HALF_CREDIT}
    recall_distances = cKDTree(pred).query(truth)[0]
    precision_distances = cKDTree(truth).query(pred)[0]
    scores: dict[str, float] = {}
    for h in HALF_CREDIT:
        recall = np.average(1 / (1 + (recall_distances / h) ** 2), weights=truth_weights)
        precision = np.average(1 / (1 + (precision_distances / h) ** 2), weights=pred_weights)
        scores[f"continuous_f1_h{h}"] = float(100 * 2 * precision * recall / (precision + recall))
    return scores


def score_chart(
    scene: dict[str, Any],
    predictions: list[dict[str, Any]],
    assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    curves = [o for o in scene["objects"] if o["role"] == "ordered_curve"]
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = defaultdict(list)
    rows = []
    for pair in assignments:
        ti, pi = pair["truth_index"], pair["prediction_index"]
        representative = pair.get("visible_truth_index", ti)
        row: dict[str, Any] = {
            "truth_index": ti,
            "prediction_index": pi,
            "visible_truth_index": representative,
            "kind": pair["kind"],
        }
        if pair["kind"] == "matched":
            reference, prediction = curves[ti], predictions[pi]
            axis = reference.get("axis", "y")
            if axis != prediction["axis"]:
                raise ValueError("Incompatible axes in series assignment")
            row.update(
                score_pair(
                    sample_curve(scene, [reference["data"]], axis),
                    sample_curve(scene, prediction["segments"], axis),
                )
            )
        else:
            row.update({f"continuous_f1_h{h}": 0.0 for h in HALF_CREDIT})
        rows.append(row)
        key = ("extra", pi) if ti is None else ("visible", representative)
        groups[key].append(row)
    result: dict[str, Any] = {"series": rows}
    for h in HALF_CREDIT:
        field = f"continuous_f1_h{h}"
        result[field] = float(np.mean([np.mean([r[field] for r in group]) for group in groups.values()]))
    return result
