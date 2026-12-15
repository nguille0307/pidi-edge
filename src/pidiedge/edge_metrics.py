"""Boundary-aware metrics for sparse Neural Edge masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class BoundaryScore:
    precision: float
    recall: float
    f1: float


def boundary_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    tolerance: int,
) -> BoundaryScore:
    predicted = np.asarray(prediction, dtype=bool)
    truth = np.asarray(target, dtype=bool)
    if predicted.shape != truth.shape:
        raise ValueError("prediction and target shapes differ")
    if tolerance < 0:
        raise ValueError("tolerance cannot be negative")
    if tolerance:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (tolerance * 2 + 1, tolerance * 2 + 1)
        )
        truth_area = cv2.dilate(truth.astype(np.uint8), kernel) > 0
        predicted_area = cv2.dilate(predicted.astype(np.uint8), kernel) > 0
    else:
        truth_area = truth
        predicted_area = predicted
    predicted_count = int(predicted.sum())
    truth_count = int(truth.sum())
    precision = (
        float((predicted & truth_area).sum()) / predicted_count
        if predicted_count else (1.0 if truth_count == 0 else 0.0)
    )
    recall = (
        float((truth & predicted_area).sum()) / truth_count
        if truth_count else (1.0 if predicted_count == 0 else 0.0)
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BoundaryScore(precision, recall, f1)


def threshold_metrics(
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    *,
    tolerance: int = 2,
    thresholds: tuple[float, ...] = tuple(np.linspace(0.05, 0.95, 19)),
) -> dict[str, object]:
    if not probabilities or len(probabilities) != len(targets):
        raise ValueError("probabilities and targets must be non-empty and aligned")
    curve: list[dict[str, float]] = []
    per_image: list[list[float]] = [[] for _ in probabilities]
    for threshold in thresholds:
        scores = [
            boundary_score(probability >= threshold, target, tolerance=tolerance)
            for probability, target in zip(probabilities, targets)
        ]
        precision = float(np.mean([score.precision for score in scores]))
        recall = float(np.mean([score.recall for score in scores]))
        f1 = float(np.mean([score.f1 for score in scores]))
        curve.append({
            "threshold": float(threshold),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
        for index, score in enumerate(scores):
            per_image[index].append(score.f1)
    best = max(curve, key=lambda row: row["f1"])
    ois = float(np.mean([max(values) for values in per_image]))
    ordered = sorted(curve, key=lambda row: row["recall"])
    recalls = np.asarray([row["recall"] for row in ordered], np.float64)
    precisions = np.asarray([row["precision"] for row in ordered], np.float64)
    if len(precisions):
        precisions = np.maximum.accumulate(precisions[::-1])[::-1]
    ap = float(np.trapezoid(precisions, recalls)) if len(recalls) > 1 else 0.0
    return {
        "ods_f1": best["f1"],
        "ods_threshold": best["threshold"],
        "ois_f1": ois,
        "average_precision": max(0.0, min(1.0, ap)),
        "curve": curve,
    }


__all__ = ["BoundaryScore", "boundary_score", "threshold_metrics"]
