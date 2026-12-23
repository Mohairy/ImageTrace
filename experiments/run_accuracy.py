"""Calibrate thresholds, evaluate frozen test predictions and make figures."""

from imagetrace.benchmarking import generate_figures
from imagetrace.evaluation import run_calibration, run_evaluation


def main():
    truth = "data/manifests/ground_truth.csv"
    predictions = "results/predictions"
    thresholds = "results/metrics/thresholds.json"
    run_calibration(truth, predictions, thresholds)
    run_evaluation(truth, predictions, thresholds, "results/metrics/accuracy.csv", "test")
    generate_figures("results/metrics", "results/figures")


if __name__ == "__main__":
    main()
