"""Ground-truth joined retrieval and detection evaluation."""

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from imagetrace.dataset import _write_json, _write_parquet
from imagetrace.detection import calibrate_threshold, predict_matches
from imagetrace.schemas import DECISIONS_SCHEMA, METHODS


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate_retrieval(predictions, ground_truth, k):
    candidates = {}
    for row in predictions:
        if row["rank"] <= k:
            candidates.setdefault(row["query_id"], set()).add(row["reference_id"])
    positives = 0
    correct = 0
    for row in ground_truth:
        if int(row["match_exists"]) == 1:
            positives += 1
            if row["reference_id"] in candidates.get(row["query_id"], set()):
                correct += 1
    return _ratio(correct, positives)


def evaluate_detection(predictions, ground_truth):
    decisions = {row["query_id"]: row for row in predictions}
    tp = fp = tn = fn = correct_identity = 0
    for row in ground_truth:
        decision = decisions.get(row["query_id"])
        accepted = bool(decision and decision["match_predicted"])
        positive = int(row["match_exists"]) == 1
        if positive and accepted:
            tp += 1
            if decision["predicted_reference_id"] == row["reference_id"]:
                correct_identity += 1
        elif positive:
            fn += 1
        elif accepted:
            fp += 1
        else:
            tn += 1
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {"precision": precision, "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall),
            "false_positive_rate": _ratio(fp, fp + tn),
            "correct_identity_rate": _ratio(correct_identity, tp + fn),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def load_truth(path, split):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def run_calibration(truth_path, prediction_dir, output_path, methods=METHODS):
    truth = load_truth(truth_path, "validation")
    thresholds = {}
    for method in methods:
        run = Path(prediction_dir) / f"{method}_validation"
        ranked = pq.read_table(run / "ranked.parquet").to_pylist()
        status = pq.read_table(run / "status.parquet").to_pylist()
        threshold = calibrate_threshold(ranked, truth)
        decisions = predict_matches(ranked, threshold, status)
        scores = evaluate_detection(decisions, truth)
        thresholds[method] = {"threshold": threshold, "validation_f1": scores["f1"]}
    report = {"split": "validation", "thresholds": thresholds}
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(report, output)
    return report


def run_evaluation(truth_path, prediction_dir, thresholds_path, output_path, split, methods=METHODS):
    truth = load_truth(truth_path, split)
    frozen = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    if frozen["split"] != "validation":
        raise ValueError("Evaluation requires thresholds frozen on validation")
    reports = []
    for method in methods:
        run = Path(prediction_dir) / f"{method}_{split}"
        ranked = pq.read_table(run / "ranked.parquet").to_pylist()
        status = pq.read_table(run / "status.parquet").to_pylist()
        threshold = frozen["thresholds"][method]["threshold"]
        decisions = predict_matches(ranked, threshold, status)
        _write_parquet(decisions, DECISIONS_SCHEMA, run / "decisions.parquet")
        timing = json.loads((run / "search_report.json").read_text(encoding="utf-8"))
        for transformation in ("all", "crop", "resize", "rotate", "jpeg"):
            selected = truth
            if transformation != "all":
                selected = [row for row in truth if row["transformation"] == transformation]
            selected_ids = {row["query_id"] for row in selected}
            metrics = evaluate_detection(decisions, selected)
            report = {"method": method, "split": split, "transformation": transformation,
                      "reference_size": timing["reference_size"], "query_count": len(selected),
                      "recall_at_1": evaluate_retrieval(ranked, selected, 1),
                      "recall_at_5": evaluate_retrieval(ranked, selected, 5),
                      "threshold": threshold, "search_seconds": timing["search_seconds"],
                      "index_seconds": timing.get("index_seconds", 0),
                      "candidate_count": sum(row["candidate_count"] for row in status
                                             if row["query_id"] in selected_ids)}
            report.update(metrics)
            reports.append(report)
        decisions_by_id = {row["query_id"]: row for row in decisions}
        with (run / "per_query.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = ["query_id", "reference_id", "match_exists", "transformation",
                      "predicted_reference_id", "match_predicted", "confidence_score"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in truth:
                decision = decisions_by_id.get(row["query_id"], {})
                writer.writerow({key: row.get(key, decision.get(key)) for key in fields})
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    return reports
