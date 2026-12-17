"""Fixed-X penalized/observed NMAE, coverage, and portable discrete Frechet distance."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from chart_eval_harness.of190.quality import clip_edge, project_points

X_STEP = 1 / 2048
FRECHET_STEP = 0.002


def discrete_frechet(a: np.ndarray, b: np.ndarray) -> float:
    row = np.full(len(b), np.inf)
    for i, point in enumerate(a):
        diagonal = np.inf
        for j, other in enumerate(b):
            above = row[j]
            before = min(above, diagonal, row[j - 1] if j else np.inf)
            if i == j == 0:
                before = 0.0
            row[j] = max(float(np.linalg.norm(point - other)), before)
            diagonal = above
    return float(row[-1])


def projected_paths(scene: dict[str, Any], segments: list[Any], axis: str) -> list[np.ndarray]:
    box = np.asarray(scene["plot_box"], float)
    return [(project_points(scene, p, axis) - box[:2]) / (box[2:] - box[:2]) for p in segments]


def clip_paths(paths: list[np.ndarray]) -> list[np.ndarray]:
    result = []
    for path in paths:
        current: list[np.ndarray] = []
        for a, b in zip(path[:-1], path[1:]):
            clipped = clip_edge(a * 1000, b * 1000)
            if clipped is None:
                if len(current) > 1:
                    result.append(np.asarray(current))
                current = []
                continue
            left, right = (p / 1000 for p in clipped)
            if np.linalg.norm(right - left) < 1e-14:
                continue
            if current and np.linalg.norm(current[-1] - left) > 1e-10:
                result.append(np.asarray(current))
                current = []
            if not current:
                current.append(left)
            current.append(right)
        if len(current) > 1:
            result.append(np.asarray(current))
    return result


def is_function(paths: list[np.ndarray]) -> bool:
    intervals = []
    for p in paths:
        dx = np.diff(p[:, 0])
        if not (np.all(dx >= -1e-12) or np.all(dx <= 1e-12)) or np.ptp(p[:, 0]) <= 1e-12:
            return False
        intervals.append((float(p[:, 0].min()), float(p[:, 0].max())))
    intervals.sort()
    return bool(intervals) and all(a[1] <= b[0] + 1e-12 for a, b in zip(intervals, intervals[1:]))


def monotone_runs(paths: list[np.ndarray]) -> list[np.ndarray]:
    result = []
    for path in paths:
        start, direction = 0, 0
        for i, delta in enumerate(np.diff(path[:, 0])):
            sign = int(np.sign(delta)) if abs(delta) > 1e-12 else 0
            if sign and direction and sign != direction:
                part = path[start : i + 1]
                result.append(part if direction > 0 else part[::-1])
                start = i
            if sign:
                direction = sign
        part = path[start:]
        if direction and len(part) > 1:
            result.append(part if direction > 0 else part[::-1])
    return result


def values_at(runs: list[np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.full(len(x), np.nan)
    present = np.zeros(len(x), bool)
    ambiguous = np.zeros(len(x), bool)
    for path in runs:
        mask = (x > path[0, 0]) & (x < path[-1, 0])
        y = np.interp(x[mask], path[:, 0], path[:, 1])
        ambiguous[mask] |= present[mask] & (np.abs(values[mask] - y) > 1e-10)
        values[mask] = y
        present[mask] = True
    return values, present, ambiguous


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float = 0.95) -> float | None:
    if not len(values) or weights.sum() <= 0:
        return None
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = min(int(np.searchsorted(cumulative, quantile * cumulative[-1])), len(values) - 1)
    return float(values[order[index]])


def _y_data(axis: dict[str, Any], normalized: np.ndarray) -> np.ndarray:
    lo, hi = axis["limits"]
    if axis["scale"] == "log":
        return np.exp(np.log(lo) + (1 - normalized) * (np.log(hi) - np.log(lo)))
    return lo + (1 - normalized) * (hi - lo)


def _grid(paths: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    knots = np.unique(np.concatenate([p[:, 0] for p in paths] + [np.array([0.0, 1.0])]))
    knots = knots[(knots >= 0) & (knots <= 1)]
    a, b = knots[:-1], knots[1:]
    keep = b - a > 1e-14
    a, b = a[keep], b[keep]
    subdivisions = np.maximum(1, np.ceil((b - a) / X_STEP).astype(int))
    starts = np.repeat(a, subdivisions)
    widths = np.repeat((b - a) / subdivisions, subdivisions)
    positions = np.arange(len(starts)) - np.repeat(np.cumsum(subdivisions) - subdivisions, subdivisions)
    starts += positions * widths
    nodes, weights = np.polynomial.legendre.leggauss(4)
    return (
        (starts[:, None] + widths[:, None] * (nodes + 1) / 2).ravel(),
        (widths[:, None] * weights / 2).ravel(),
    )


def fixed_x_metrics(
    scene: dict[str, Any],
    truth: list[np.ndarray],
    prediction: list[np.ndarray],
    axis_name: str,
) -> dict[str, float | None]:
    x, weights = _grid(truth + prediction)
    gt, required, truth_ambiguous = values_at(monotone_runs(truth), x)
    pred, supplied, ambiguous = values_at(monotone_runs(prediction), x)
    if truth_ambiguous.any() or not required.any():
        raise ValueError("Fixed-X reference must be single-valued with nonzero support")
    comparable = required & supplied & ~ambiguous
    support = required | supplied
    axis = scene["axes"][axis_name]
    span = abs(axis["limits"][1] - axis["limits"][0])
    errors = np.full(len(x), 100.0)
    axis_errors = errors.copy()
    actual = _y_data(axis, gt[comparable])
    extracted = _y_data(axis, pred[comparable])
    absolute = np.abs(extracted - actual)
    normalized = 100 * (absolute / span)
    errors[comparable] = np.minimum(normalized, 100)
    axis_errors[comparable] = np.minimum(100 * np.abs(pred[comparable] - gt[comparable]), 100)
    reference_weight = weights[required].sum()
    result: dict[str, float | None] = {
        "nmae_penalized_pct": float(np.average(errors[support], weights=weights[support])),
        "p95_penalized_pct": weighted_quantile(errors[support], weights[support]),
        "axis_mae_penalized_pct": float(np.average(axis_errors[support], weights=weights[support])),
        "coverage_pct": float(100 * weights[comparable].sum() / reference_weight),
        "missing_x_pct": float(100 * weights[required & ~supplied].sum() / reference_weight),
        "ambiguous_x_pct": float(100 * weights[required & supplied & ambiguous].sum() / reference_weight),
        "extra_x_pct_of_reference": float(100 * weights[supplied & ~required].sum() / reference_weight),
        "capped_x_pct": float(100 * weights[comparable][normalized > 100].sum() / reference_weight),
        "nmae_observed_pct": None,
        "p95_observed_pct": None,
    }
    if comparable.any():
        w = weights[comparable]
        result.update(
            nmae_observed_pct=float(np.average(normalized, weights=w)),
            p95_observed_pct=weighted_quantile(normalized, w),
        )
    return result


FUNCTION_FIELDS = (
    "nmae_penalized_pct",
    "p95_penalized_pct",
    "axis_mae_penalized_pct",
    "coverage_pct",
    "missing_x_pct",
    "ambiguous_x_pct",
    "extra_x_pct_of_reference",
    "capped_x_pct",
    "nmae_observed_pct",
    "p95_observed_pct",
)


def score_chart(
    scene: dict[str, Any],
    predictions: list[dict[str, Any]],
    assignments: list[dict[str, Any]],
) -> dict[str, Any]:
    curves = [o for o in scene["objects"] if o["role"] == "ordered_curve"]
    reference = [clip_paths(projected_paths(scene, [o["data"]], o.get("axis", "y"))) for o in curves]
    families = ["function" if is_function(p) else "path" for p in reference]
    rows, groups = [], defaultdict(list)
    for pair in assignments:
        ti, pi = pair["truth_index"], pair["prediction_index"]
        group = pair.get("visible_truth_index", ti)
        family = families[ti] if ti is not None else "extra"
        row: dict[str, Any] = {
            "truth_index": ti,
            "prediction_index": pi,
            "visible_truth_index": group,
            "kind": pair["kind"],
            "family": family,
        }
        if pair["kind"] == "matched":
            axis = curves[ti].get("axis", "y")
            if axis != predictions[pi]["axis"]:
                raise ValueError("Frozen assignment crosses Y axes")
            try:
                predicted = projected_paths(scene, predictions[pi]["segments"], axis)
            except ValueError as exc:
                predicted = []
                row["invalid_projection"] = str(exc)
            if family == "function":
                row.update(fixed_x_metrics(scene, reference[ti], predicted, axis))
        else:
            row.update({k: None for k in FUNCTION_FIELDS})
            row.update(
                nmae_penalized_pct=100.0,
                p95_penalized_pct=100.0,
                axis_mae_penalized_pct=100.0,
                coverage_pct=0.0,
                missing_x_pct=100.0 if ti is not None else 0.0,
                ambiguous_x_pct=0.0,
                extra_x_pct_of_reference=0.0,
                capped_x_pct=0.0,
            )
        rows.append(row)
        groups[("extra", pi) if ti is None else ("visible", group)].append(row)

    output: dict[str, Any] = {
        "series": rows,
        "reference_function_series": families.count("function"),
        "missing_series": sum(r["kind"] == "missing" for r in rows),
        "extra_series": sum(r["kind"] == "extra" for r in rows),
    }
    if "function" in families:
        eligible = [g for g in groups.values() if g[0]["family"] in ("function", "extra")]
        summary: dict[str, Any] = {"visible_groups_including_extras": len(eligible)}
        for field in FUNCTION_FIELDS:
            measured = eligible
            if field in {
                "coverage_pct",
                "missing_x_pct",
                "ambiguous_x_pct",
                "extra_x_pct_of_reference",
                "capped_x_pct",
            }:
                measured = [g for g in eligible if g[0]["family"] != "extra"]
            means = [
                np.mean([r[field] for r in g if r.get(field) is not None])
                for g in measured
                if any(r.get(field) is not None for r in g)
            ]
            summary[field] = float(np.mean(means)) if means else None
        output["function"] = summary
    else:
        output["function"] = None
    return output
