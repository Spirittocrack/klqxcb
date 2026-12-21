# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run with: python -m unittest test_data_collection.py"""
import unittest

import pandas as pd

import data_collection


class DataCollectionTests(unittest.TestCase):
    def test_clean_aliases_and_prefer_adjusted_close(self):
        frame = pd.DataFrame({
            "Date": ["2026-12-10", "2026-12-11", "not-a-date"],
            "Symbol": ["aaa", " aaa ", "BAD"],
            "Adj Close": [10.0, 11.0, 12.0],
            "Close": [20.0, 22.0, 24.0],
            "Volume": [100, 120, 140],
        })
        cleaned = data_collection.clean_market_data(frame)
        self.assertEqual(cleaned["ticker"].tolist(), ["AAA", "AAA"])
        self.assertEqual(cleaned["close"].tolist(), [10.0, 11.0])
        self.assertEqual(cleaned.columns.tolist(), ["date", "ticker", "close", "volume"])

    def test_default_ticker_for_single_symbol_csv(self):
        frame = pd.DataFrame({"Date": ["2026-12-10"], "Close": [10.0]})
        cleaned = data_collection.clean_market_data(frame, "aaa")
        self.assertEqual(cleaned["ticker"].iloc[0], "AAA")

    def test_rejects_missing_schema(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            data_collection.clean_market_data(pd.DataFrame({"close": [1.0]}))

    def test_normalizes_and_deduplicates_tickers(self):
        self.assertEqual(data_collection.normalize_tickers([" aapl ", "AAPL", "msft", ""]), ["AAPL", "MSFT"])
        with self.assertRaises(ValueError):
            data_collection.normalize_tickers(["not a ticker"])

    def test_extracts_yahoo_multiindex_for_either_level_order(self):
        dates = pd.date_range("2026-12-10", periods=2)
        grouped_by_ticker = pd.DataFrame(
            [[10, 100, 20, 200], [11, 110, 18, 210]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([
                ("AAA", "Close"), ("AAA", "Volume"),
                ("BBB", "Close"), ("BBB", "Volume"),
            ]),
        )
        rows = data_collection._download_to_rows(grouped_by_ticker, ["AAA", "BBB"])
        self.assertEqual(rows.groupby("ticker").size().to_dict(), {"AAA": 2, "BBB": 2})
        self.assertEqual(data_collection.clean_market_data(rows)["ticker"].unique().tolist(), ["AAA", "BBB"])

        grouped_by_field = grouped_by_ticker.copy()
        grouped_by_field.columns = pd.MultiIndex.from_tuples([(field, ticker) for ticker, field in grouped_by_ticker.columns])
        rows = data_collection._download_to_rows(grouped_by_field, ["AAA", "BBB"])
        self.assertEqual(rows.groupby("ticker").size().to_dict(), {"AAA": 2, "BBB": 2})

    def test_latest_movers_use_latest_common_date(self):
        frame = pd.DataFrame({
            "date": ["2026-12-10", "2026-12-11", "2026-12-10", "2026-12-11", "2026-12-10"],
            "ticker": ["AAA", "AAA", "BBB", "BBB", "OLD"],
            "close": [100, 110, 100, 90, 10],
        })
        report = data_collection.latest_daily_movers(frame, limit=1)
        self.assertEqual(report["as_of"], "2026-12-11")
        self.assertEqual(report["top_gainers"][0]["ticker"], "AAA")
        self.assertEqual(report["top_losers"][0]["ticker"], "BBB")
        self.assertAlmostEqual(report["top_gainers"][0]["change_pct"], 10.0)


if __name__ == "__main__":
    unittest.main()
