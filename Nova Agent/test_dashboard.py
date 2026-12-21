# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Run with: python -m unittest test_dashboard.py"""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import dashboard


class DashboardIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "as_of": "2026-12-11",
            "results": [
                {"ticker": "AAA", "date": "2026-12-11", "change_pct": 4.25,
                 "volatility_pct": 18.0, "max_drawdown_pct": -8.0, "risk": "Low",
                 "unusual": False, "unusual_reasons": [], "volume_ratio": 1.1},
                {"ticker": "BBB", "date": "2026-12-11", "change_pct": -6.5,
                 "volatility_pct": 55.0, "max_drawdown_pct": -35.0, "risk": "High",
                 "unusual": True, "unusual_reasons": ["volume is 3.0x its average"], "volume_ratio": 3.0},
            ],
            "summary": {"analyzed": 2, "increased": 1, "decreased": 1},
        }

    def test_normalize_common_csv_columns(self):
        frame = pd.DataFrame({"Date": ["2026-12-10", "2026-12-11"], "Symbol": ["aaa", "aaa"],
                              "Adj Close": [10, 11], "Volume": [100, 120]})
        normalized = dashboard.normalize_market_data(frame)
        self.assertEqual(list(normalized.columns), ["date", "ticker", "close", "volume"])
        self.assertEqual(normalized["ticker"].iloc[0], "AAA")

    def test_single_ticker_csv_default(self):
        frame = pd.DataFrame({"Date": ["2026-12-10"], "Close": [10]})
        normalized = dashboard.normalize_market_data(frame, "aaa")
        self.assertEqual(normalized["ticker"].iloc[0], "AAA")

    def test_summary_and_question_answers_use_report_evidence(self):
        summary = dashboard.make_market_summary(self.report)
        self.assertIn("AAA (+4.25%)", summary)
        self.assertIn("BBB (-6.50%)", summary)
        self.assertIn("do not establish why", summary)
        self.assertIn("BBB -6.50%", dashboard.answer_market_question("worst decliners", self.report))
        answer = dashboard.answer_market_question("Why did BBB fall?", self.report)
        self.assertIn("-6.50%", answer)
        self.assertIn("3.00x", answer)
        self.assertIn("cannot establish the cause", answer)

    def test_report_and_query_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sqlite3"
            report_id = dashboard.save_report(self.report, "uploaded CSV", path)
            dashboard.save_query("What happened to BBB?", "Observed decline", report_id, path, ["get_stock_analysis"])
            self.assertEqual(dashboard.load_report(report_id, path), self.report)
            self.assertEqual(dashboard.recent_reports(path=path)[0]["source"], "uploaded CSV")
            query = dashboard.recent_queries_for_report(report_id, path=path)[0]
            self.assertEqual(query["question"], "What happened to BBB?")
            self.assertEqual(query["report_id"], report_id)
            self.assertEqual(query["tools_used"], ["get_stock_analysis"])

    def test_autonomous_alerts_are_generated_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sqlite3"
            report_id = dashboard.save_report(self.report, "uploaded CSV", path)
            alerts = dashboard.save_autonomous_alerts(report_id, self.report, path)
            self.assertEqual(len(alerts), 2)
            saved = dashboard.recent_alerts(report_id, path=path)
            self.assertEqual({item["alert_type"] for item in saved}, {"high_risk", "unusual_movement"})


if __name__ == "__main__":
    unittest.main()
