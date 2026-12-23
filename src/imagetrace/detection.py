"""Validation-only threshold calibration and match decisions."""

import math

import numpy as np


def _top_candidates(ranked):
    top = {}
    for row in ranked:
        if row["rank"] == 1:
            top[row["query_id"]] = row
    return top


def calibrate_threshold(validation_predictions, ground_truth):
    if any(row["split"] != "validation" for row in ground_truth):
        raise ValueError("Thresholds must be calibrated only on validation labels")
    top = _top_candidates(validation_predictions)
    scores = []
    positive_count = 0
    for row in ground_truth:
        label = int(row["match_exists"])
        positive_count += label
        candidate = top.get(row["query_id"])
        if candidate is not None:
            scores.append((float(candidate["score"]), label))
    if not scores:
        return 2.0
    scores.sort(reverse=True)
    best_threshold = float(np.nextafter(np.float32(scores[0][0]), np.float32(np.inf)))
    best_f1 = 0.0
    tp = 0
    fp = 0
    position = 0
    while position < len(scores):
        threshold = scores[position][0]
        # Accept every query tied at this score before evaluating the threshold.
        while position < len(scores) and scores[position][0] == threshold:
            label = scores[position][1]
            tp += label
            fp += 1 - label
            position += 1
        fn = positive_count - tp
        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold


def predict_matches(search_results, threshold, statuses=None):
    top = _top_candidates(search_results)
    if statuses is None:
        statuses = list(top.values())
    decisions = []
    for status in statuses:
        query_id = status["query_id"]
        candidate = top.get(query_id)
        score = candidate["score"] if candidate else None
        accepted = score is not None and math.isfinite(score) and score >= threshold
        decisions.append({"query_id": query_id,
                          "predicted_reference_id": candidate["reference_id"] if accepted else None,
                          "match_predicted": int(accepted), "confidence_score": score,
                          "threshold": threshold, "method": status["method"]})
    return decisions
