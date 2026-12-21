# free signals: https://194-242-56-10.sslip.io/m/gh
"""Run with:  python test_stock_analysis.py"""
import numpy as np
import pandas as pd

import stock_analysis as sa


def frame(ticker, prices):
    dates = pd.bdate_range(end="2026-12-11", periods=len(prices))
    return pd.DataFrame({"date": dates, "ticker": ticker, "close": prices})


# daily change: 100 -> 110 -> 99 is +10% then -10%
r = sa.daily_returns(pd.Series([100.0, 110.0, 99.0]))
assert np.allclose(r.values, [0.10, -0.10])

# volatility: sample std of (+0.1, -0.1) is sqrt(0.02), then * sqrt(252)
assert np.isclose(sa.annualized_volatility(r), np.sqrt(0.02) * np.sqrt(252))

# max drawdown: peak 120, trough 90 -> -25%
assert np.isclose(sa.max_drawdown(pd.Series([100.0, 120.0, 90.0, 130.0, 117.0])), -0.25)
assert sa.max_drawdown(pd.Series([1.0, 2.0, 3.0])) == 0.0

# risk rules
cfg = sa.Config()
assert sa.classify_risk(0.10, -0.05, cfg) == "Low"
assert sa.classify_risk(0.30, -0.05, cfg) == "Medium"
assert sa.classify_risk(0.10, -0.40, cfg) == "High"
assert sa.classify_risk(0.50, -0.05, cfg) == "High"

# unusual move is detected; short history is skipped; bad rows are removed
calm = [100 + (i % 2) for i in range(80)]
crash = calm[:-1] + [80]
data = pd.concat([frame("CALM", calm), frame("CRASH", crash), frame("NEW", [10, 11, 12])])
data = pd.concat([data, data.tail(1), pd.DataFrame([{"date": "2026-12-11", "ticker": "CALM", "close": None}])])
report = sa.analyze_market(data)
assert sa.get_stock(report, "crash")["unusual"]
assert sa.get_stock(report, "CRASH")["direction"] == "Decreased"
assert not sa.get_stock(report, "CALM")["unusual"]
assert [s["ticker"] for s in report["skipped"]] == ["NEW"]

# stale data lowers confidence
stale = sa.analyze_market(pd.concat([frame("A", calm), frame("B", calm).iloc[:-3]]))
assert sa.get_stock(stale, "B")["confidence_score"] < sa.get_stock(stale, "A")["confidence_score"]

# empty input and missing columns
assert sa.analyze_market(data.iloc[0:0])["results"] == []
try:
    sa.analyze_market(pd.DataFrame({"date": []}))
    raise AssertionError("should have failed")
except ValueError:
    pass

print("All tests passed")
