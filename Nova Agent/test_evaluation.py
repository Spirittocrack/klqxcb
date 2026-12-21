# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run with: python -m unittest test_evaluation.py"""
import unittest

from evaluation import evaluate_anomaly_detection, format_evaluation


class EvaluationTests(unittest.TestCase):
    def test_scores_independent_labels(self):
        report = {
            "results": [
                {"ticker": "AAA", "date": "2026-12-11", "unusual": True},
                {"ticker": "BBB", "date": "2026-12-11", "unusual": False},
                {"ticker": "CCC", "date": "2026-12-11", "unusual": True},
                {"ticker": "DDD", "date": "2026-12-11", "unusual": False},
            ]
        }
        labels = {
            ("AAA", "2026-12-11"): True,
            ("BBB", "2026-12-11"): False,
            ("CCC", "2026-12-11"): False,
            ("DDD", "2026-12-11"): True,
        }
        metrics = evaluate_anomaly_detection(report, labels)
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertIn("precision 50.0%", format_evaluation(metrics))

    def test_unmatched_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_anomaly_detection(
                {"results": []}, {("AAA", "2026-12-11"): True}
            )


if __name__ == "__main__":
    unittest.main()
