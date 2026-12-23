import pytest

from imagetrace.detection import calibrate_threshold, predict_matches
from imagetrace.evaluation import evaluate_detection, evaluate_retrieval


def test_calibration_and_detection_include_missing_queries():
    truth = [
        {"query_id": "Q1", "reference_id": "R1", "match_exists": 1, "split": "validation"},
        {"query_id": "Q2", "reference_id": "R2", "match_exists": 1, "split": "validation"},
        {"query_id": "Q3", "reference_id": None, "match_exists": 0, "split": "validation"},
        {"query_id": "Q4", "reference_id": None, "match_exists": 0, "split": "validation"},
    ]
    ranked = [
        {"query_id": "Q1", "reference_id": "R1", "rank": 1, "score": .9, "method": "phash"},
        {"query_id": "Q2", "reference_id": "R3", "rank": 1, "score": .6, "method": "phash"},
        {"query_id": "Q3", "reference_id": "R3", "rank": 1, "score": .7, "method": "phash"},
    ]
    statuses = [{"query_id": row["query_id"], "method": "phash"} for row in truth]
    threshold = calibrate_threshold(ranked, truth)
    assert threshold == .6
    decisions = predict_matches(ranked, threshold, statuses)
    assert len(decisions) == 4 and decisions[-1]["confidence_score"] is None
    result = evaluate_detection(decisions, truth)
    assert result["tp"] == 2 and result["fp"] == 1 and result["tn"] == 1
    assert result["f1"] == pytest.approx(.8)
    assert result["correct_identity_rate"] == .5
    assert evaluate_retrieval(ranked, truth, 5) == .5
    trial = [dict(row, split="test") for row in truth]
    with pytest.raises(ValueError, match="validation"):
        calibrate_threshold(ranked, trial)
