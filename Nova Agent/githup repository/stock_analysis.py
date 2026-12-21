# free signals: https://194-242-56-10.sslip.io/m/gh
"""
Member 2 - Stock Analysis & Risk Agent

INPUT (from Member 1): a pandas DataFrame with one row per stock per trading day
    date    : trading date
    ticker  : stock symbol, e.g. "AAPL"
    close   : closing price (use the split/dividend ADJUSTED close)
    volume  : shares traded (optional)

OUTPUT (for Members 3 and 4):
    analyze_market(df) -> {"as_of", "results", "skipped", "summary"}

Requires: pandas, numpy
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class Config:
    """All tunable numbers live here. They are design choices, not market standards."""
    vol_window: int = 60            # returns used for volatility and the z-score
    recent_window: int = 20         # short window, to see if volatility is changing
    drawdown_window: int = 252      # prices used for max drawdown (about 1 year)
    min_returns: int = 20           # fewer than this: stock is skipped

    low_vol: float = 0.25           # annualised volatility
    high_vol: float = 0.45
    low_drawdown: float = -0.15     # drawdowns are negative numbers
    high_drawdown: float = -0.30

    z_threshold: float = 2.0        # unusual compared with the stock's own past
    peer_threshold: float = 3.5     # unusual compared with the other stocks today
    volume_threshold: float = 2.0   # today's volume / average volume
    flat_tolerance: float = 0.00005 # moves under 0.005% count as "Unchanged"


# ---------------------------------------------------------------- core maths

def daily_returns(prices: pd.Series) -> pd.Series:
    """r_t = P_t / P_(t-1) - 1"""
    return (prices / prices.shift(1) - 1).dropna()


def annualized_volatility(returns: pd.Series) -> float:
    """sample standard deviation of daily returns * sqrt(252)"""
    if len(returns) < 2:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(prices: pd.Series) -> float:
    """Worst fall from a running peak: min(P_t / max(P_0..P_t) - 1). Always <= 0."""
    if prices.empty:
        return float("nan")
    return float((prices / prices.cummax() - 1).min())


def z_score(today: float, history: pd.Series) -> float | None:
    """How many standard deviations today's return is from its recent average."""
    if len(history) < 2:
        return None
    std = history.std(ddof=1)
    if not np.isfinite(std) or std < 1e-12:
        return None
    return float((today - history.mean()) / std)


def robust_peer_scores(changes: pd.Series) -> pd.Series:
    """
    Modified z-score across stocks: 0.6745 * (x - median) / MAD.
    Median and MAD are used because one extreme stock barely moves them.
    """
    empty = pd.Series(np.nan, index=changes.index)
    if len(changes) < 5:
        return empty
    median = changes.median()
    mad = (changes - median).abs().median()
    if mad < 1e-12:
        return empty
    return 0.6745 * (changes - median) / mad


# ---------------------------------------------------------------- decisions

def classify_risk(volatility: float, drawdown: float, cfg: Config) -> str:
    """High if EITHER measure is bad. Low only if BOTH are good. Else Medium."""
    if volatility >= cfg.high_vol or drawdown <= cfg.high_drawdown:
        return "High"
    if volatility < cfg.low_vol and drawdown > cfg.low_drawdown:
        return "Low"
    return "Medium"


def confidence_score(n_returns: int, missing_fraction: float, is_stale: bool,
                     recent_vol: float, full_vol: float,
                     cfg: Config) -> tuple[int, str, list[str]]:
    """
    How much to TRUST the measurements (data quality and stability).
    It is NOT the probability that the price will rise or fall.
    """
    score = 100.0
    reasons: list[str] = []

    if n_returns < cfg.vol_window:
        score -= 40 * (1 - n_returns / cfg.vol_window)
        reasons.append(f"short history ({n_returns} returns)")
    if missing_fraction > 0:
        score -= min(30.0, 100 * missing_fraction)
        reasons.append(f"{missing_fraction:.1%} of trading days missing")
    if is_stale:
        score -= 40
        reasons.append("latest price is out of date")
    if full_vol > 1e-12:
        ratio = recent_vol / full_vol
        if ratio > 1.5 or ratio < 0.67:
            score -= 15
            reasons.append("volatility has changed recently")

    final = int(round(max(score, 0)))
    label = "High" if final >= 80 else "Medium" if final >= 50 else "Low"
    return final, label, reasons


# ---------------------------------------------------------------- pipeline

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the input, without changing the caller's DataFrame."""
    missing = {"date", "ticker", "close"} - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["date", "ticker", "close"])
    data = data[np.isfinite(data["close"]) & (data["close"] > 0)]
    data = data.drop_duplicates(subset=["ticker", "date"], keep="last")
    return data.sort_values(["ticker", "date"]).reset_index(drop=True)


def _analyze_one(ticker: str, group: pd.DataFrame, market_dates: pd.DatetimeIndex,
                 cfg: Config) -> dict:
    prices = group.set_index("date")["close"]
    returns = daily_returns(prices)
    today = float(returns.iloc[-1])

    vol = annualized_volatility(returns.tail(cfg.vol_window))
    recent_vol = annualized_volatility(returns.tail(cfg.recent_window))
    dd_prices = prices.tail(cfg.drawdown_window)
    mdd = max_drawdown(dd_prices)

    # Baseline EXCLUDES today, so a big move cannot hide itself.
    z = z_score(today, returns.iloc[:-1].tail(cfg.vol_window))

    volume_ratio = None
    if "volume" in group.columns:
        volume = pd.to_numeric(group.set_index("date")["volume"], errors="coerce")
        average = volume.iloc[:-1].tail(cfg.recent_window).mean()
        if pd.notna(volume.iloc[-1]) and pd.notna(average) and average > 0:
            volume_ratio = float(volume.iloc[-1] / average)

    # Data quality, measured over the same period as the drawdown.
    expected = market_dates[market_dates >= dd_prices.index[0]]
    missing_fraction = 1 - len(dd_prices) / len(expected)
    is_stale = prices.index[-1] < market_dates[-1]

    score, label, reasons = confidence_score(
        len(returns), missing_fraction, is_stale, recent_vol, vol, cfg)

    if today > cfg.flat_tolerance:
        direction = "Increased"
    elif today < -cfg.flat_tolerance:
        direction = "Decreased"
    else:
        direction = "Unchanged"

    flags = []
    if z is not None and abs(z) >= cfg.z_threshold:
        flags.append(f"move is {abs(z):.1f} standard deviations from its usual")
    if volume_ratio is not None and volume_ratio >= cfg.volume_threshold:
        flags.append(f"volume is {volume_ratio:.1f}x its average")

    return {
        "ticker": ticker,
        "date": prices.index[-1].date().isoformat(),
        "previous_date": prices.index[-2].date().isoformat(),
        "close": round(float(prices.iloc[-1]), 4),
        "previous_close": round(float(prices.iloc[-2]), 4),
        "change_pct": round(today * 100, 2),
        "direction": direction,
        "volatility_pct": round(vol * 100, 2),
        "max_drawdown_pct": round(mdd * 100, 2),
        "risk": classify_risk(vol, mdd, cfg),
        "z_score": None if z is None else round(z, 2),
        "volume_ratio": None if volume_ratio is None else round(volume_ratio, 2),
        "unusual": bool(flags),
        "unusual_reasons": flags,
        "confidence_score": score,
        "confidence": label,
        "confidence_reasons": reasons,
    }


def analyze_market(df: pd.DataFrame, cfg: Config = Config()) -> dict:
    """Main entry point. Analyses every ticker and compares them with each other."""
    data = prepare(df)
    if data.empty:
        return {"as_of": None, "results": [], "skipped": [], "summary": {}}

    market_dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    results, skipped = [], []

    for ticker, group in data.groupby("ticker"):
        if len(group) < cfg.min_returns + 1:
            skipped.append({"ticker": ticker,
                            "reason": f"only {len(group)} valid prices, "
                                      f"need {cfg.min_returns + 1}"})
            continue
        results.append(_analyze_one(ticker, group, market_dates, cfg))

    # Peer comparison, only between stocks that traded on the latest date.
    as_of = market_dates[-1].date().isoformat()
    current = {r["ticker"]: r["change_pct"] for r in results if r["date"] == as_of}
    peers = robust_peer_scores(pd.Series(current, dtype=float))
    for r in results:
        score = peers.get(r["ticker"], np.nan)
        r["peer_score"] = None if pd.isna(score) else round(float(score), 2)
        if pd.notna(score) and abs(score) >= cfg.peer_threshold:
            r["unusual"] = True
            r["unusual_reasons"].append("moved very differently from the other stocks")

    results.sort(key=lambda r: r["change_pct"], reverse=True)

    fresh = [r for r in results if r["date"] == as_of]
    summary = {
        "analyzed": len(results),
        "increased": sum(r["direction"] == "Increased" for r in fresh),
        "decreased": sum(r["direction"] == "Decreased" for r in fresh),
        "high_risk": [r["ticker"] for r in results if r["risk"] == "High"],
        "unusual": [r["ticker"] for r in results if r["unusual"]],
        "best": fresh[0]["ticker"] if fresh else None,
        "worst": fresh[-1]["ticker"] if fresh else None,
    }
    return {"as_of": as_of, "results": results, "skipped": skipped, "summary": summary}


# ---------------------------------------------------------------- helpers for the team

def to_table(report: dict) -> pd.DataFrame:
    """For Member 4: a flat table for Streamlit."""
    columns = ["ticker", "date", "close", "change_pct", "direction", "volatility_pct",
               "max_drawdown_pct", "risk", "unusual", "confidence", "confidence_score"]
    return pd.DataFrame(report["results"], columns=columns)


def top_movers(report: dict, n: int = 10) -> list[dict]:
    """The n stocks with the largest move in either direction on the latest date."""
    fresh = [r for r in report["results"] if r["date"] == report["as_of"]]
    return sorted(fresh, key=lambda r: abs(r["change_pct"]), reverse=True)[:n]


def get_stock(report: dict, ticker: str) -> dict | None:
    """For Member 3: a tool the reasoning agent can call for one stock."""
    wanted = ticker.strip().upper()
    return next((r for r in report["results"] if r["ticker"].upper() == wanted), None)


# ---------------------------------------------------------------- demo

def make_sample_data(n_days: int = 260, seed: int = 42) -> pd.DataFrame:
    """SIMULATED prices with invented tickers. For testing only, not real market data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-11", periods=n_days)
    daily_vols = [0.008, 0.010, 0.012, 0.013, 0.015, 0.018, 0.020, 0.024, 0.028, 0.035,
                  0.011, 0.016]
    frames = []
    for i, sigma in enumerate(daily_vols, start=1):
        returns = rng.normal(0.0003, sigma, n_days)
        volume = rng.integers(800_000, 1_200_000, n_days).astype(float)
        if i == 2:                      # inject one unusual day to detect
            returns[-1], volume[-1] = -0.09, 4_000_000
        frames.append(pd.DataFrame({
            "date": dates, "ticker": f"DEMO{i:02d}",
            "close": 100 * np.cumprod(1 + returns), "volume": volume}))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    report = analyze_market(make_sample_data())
    print(f"SIMULATED DATA - as of {report['as_of']}\n")
    print(to_table(report).to_string(index=False))
    print("\nSummary:", report["summary"])
