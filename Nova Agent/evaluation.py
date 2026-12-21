# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Evaluation helpers for Nova's unusual-movement detector.

The evaluator accepts externally labelled observations so results do not depend
on the detector's own injected demo anomaly. Labels can come from a reviewed
historical CSV, a subject-matter expert, or a user-test scenario.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def evaluate_anomaly_detection(
    report: Mapping[str, Any],
    labels: Mapping[tuple[str, str], bool],
) -> dict[str, Any]:
    """Compare report flags with independent ``(ticker, date)`` labels.

    Returns confusion-matrix counts and standard classification metrics. Only
    labelled rows are scored; unlabelled report rows are intentionally ignored.
    """
    predictions = {
        (str(row.get("ticker", "")).upper(), str(row.get("date", ""))): bool(row.get("unusual"))
        for row in report.get("results", [])
    }
    normalized_labels = {
        (str(ticker).upper(), str(date)): bool(label)
        for (ticker, date), label in labels.items()
    }
    scored = [(key, predictions[key], expected) for key, expected in normalized_labels.items() if key in predictions]
    if not scored:
        raise ValueError("No labelled observations matched the report.")

    true_positive = sum(predicted and expected for _, predicted, expected in scored)
    true_negative = sum(not predicted and not expected for _, predicted, expected in scored)
    false_positive = sum(predicted and not expected for _, predicted, expected in scored)
    false_negative = sum(not predicted and expected for _, predicted, expected in scored)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    accuracy = (true_positive + true_negative) / len(scored)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "labelled": len(scored),
        "unlabelled": len(normalized_labels) - len(scored),
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def format_evaluation(metrics: Mapping[str, Any]) -> str:
    """Create a presentation-ready summary without overstating results."""
    return (
        f"Evaluated {metrics['labelled']} independently labelled observations: "
        f"accuracy {metrics['accuracy']:.1%}, precision {metrics['precision']:.1%}, "
        f"recall {metrics['recall']:.1%}, and F1 {metrics['f1']:.1%}."
    )
