# free signals: https://194-242-56-10.sslip.io/m/gh
"""Market data collection and normalization for Nova.

Yahoo Finance access is provided by the optional yfinance package. CSV input can
be normalized with ``clean_market_data`` without making a network request.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO",
    "JPM", "LLY", "V", "XOM", "COST", "WMT", "UNH", "ORCL", "HD",
    "MA", "NFLX", "AMD",
]
VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}


def clean_market_data(frame: pd.DataFrame, default_ticker: str | None = None) -> pd.DataFrame:
    """Validate, normalize, and clean price rows for the analysis module.

    Accepted column aliases include ``symbol`` for ticker and ``adj_close`` or
    ``adjusted_close`` for adjusted close. Adjusted close takes precedence over
    unadjusted close when both are present.
    """
    if frame.empty:
        raise ValueError("The selected data source returned no rows.")

    data = frame.copy()
    columns = {str(column).strip().lower().replace(" ", "_"): column for column in data.columns}
    aliases = {
        "date": ("date", "datetime", "timestamp"),
        "ticker": ("ticker", "symbol", "stock", "stock_symbol"),
        "close": ("adj_close", "adjusted_close", "close", "price"),
        "volume": ("volume", "shares_traded"),
    }
    rename: dict[Any, str] = {}
    for destination, candidates in aliases.items():
        original = next((columns[name] for name in candidates if name in columns), None)
        if original is not None:
            rename[original] = destination
    data = data.rename(columns=rename)

    if "ticker" not in data.columns and default_ticker:
        symbol = default_ticker.strip().upper()
        if not symbol:
            raise ValueError("The default ticker cannot be blank.")
        data["ticker"] = symbol
    missing = {"date", "ticker", "close"} - set(data.columns)
    if missing:
        raise ValueError(f"Price data is missing required columns: {', '.join(sorted(missing))}.")

    data["date"] = pd.to_datetime(data["date"], errors="coerce", utc=True).dt.tz_localize(None)
    data["ticker"] = data["ticker"].astype("string").str.strip().str.upper()
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data = data.dropna(subset=["date", "ticker", "close"])
    data = data[(data["ticker"] != "") & np.isfinite(data["close"]) & (data["close"] > 0)]
    if "volume" in data.columns:
        data["volume"] = pd.to_numeric(data["volume"], errors="coerce")
        data = data[(data["volume"].isna()) | (np.isfinite(data["volume"]) & (data["volume"] >= 0))]
    data = data.drop_duplicates(["ticker", "date"], keep="last")
    if data.empty:
        raise ValueError("No valid price rows remain after cleaning the input.")
    output_columns = ["date", "ticker", "close"]
    if "volume" in data.columns:
        output_columns.append("volume")
    return data.loc[:, output_columns].sort_values(["ticker", "date"]).reset_index(drop=True)


def fetch_historical_prices(
    tickers: list[str] | None = None,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch auto-adjusted historical OHLCV data for the selected stock universe."""
    symbols = normalize_tickers(tickers or DEFAULT_UNIVERSE)
    if not symbols:
        raise ValueError("Select at least one ticker symbol.")
    if period not in VALID_PERIODS:
        raise ValueError(f"Unsupported history period: {period}.")
    if interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("Use a daily, weekly, or monthly interval.")
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Yahoo Finance support requires yfinance; install requirements.txt.") from exc

    downloaded = yf.download(
        symbols,
        period=period,
        interval=interval,
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=False,
        actions=False,
    )
    if downloaded is None or downloaded.empty:
        raise ValueError("Yahoo Finance returned no history for the selected tickers.")
    return clean_market_data(_download_to_rows(downloaded, symbols))


def _download_to_rows(downloaded: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    if isinstance(downloaded.columns, pd.MultiIndex):
        level0 = set(downloaded.columns.get_level_values(0))
        level1 = set(downloaded.columns.get_level_values(1))
        for symbol in symbols:
            if symbol in level0:
                stock_frame = downloaded.xs(symbol, axis=1, level=0, drop_level=True)
            elif symbol in level1:
                stock_frame = downloaded.xs(symbol, axis=1, level=1, drop_level=True)
            else:
                continue
            part = _single_ticker_rows(stock_frame, symbol)
            if not part.empty:
                parts.append(part)
    elif len(symbols) == 1:
        parts.append(_single_ticker_rows(downloaded, symbols[0]))
    else:
        raise ValueError("Yahoo Finance returned an unexpected price-table format.")

    if not parts:
        raise ValueError("Yahoo Finance returned no usable adjusted close prices.")
    return pd.concat(parts, ignore_index=True)


def _single_ticker_rows(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    columns = {str(column).strip().lower(): column for column in frame.columns}
    close_column = columns.get("close") or columns.get("adj close")
    if close_column is None:
        return pd.DataFrame()
    rows = pd.DataFrame({"date": frame.index, "ticker": ticker, "close": frame[close_column].to_numpy()})
    volume_column = columns.get("volume")
    if volume_column is not None:
        rows["volume"] = frame[volume_column].to_numpy()
    return rows


def normalize_tickers(tickers: list[str]) -> list[str]:
    """Trim, uppercase, deduplicate, and validate ticker input."""
    normalized: list[str] = []
    for raw in tickers:
        ticker = str(raw).strip().upper()
        if not ticker:
            continue
        if len(ticker) > 20 or any(character.isspace() for character in ticker):
            raise ValueError(f"Invalid ticker symbol: {raw!r}.")
        if ticker not in normalized:
            normalized.append(ticker)
    return normalized


def latest_daily_movers(frame: pd.DataFrame, limit: int = 5) -> dict[str, Any]:
    """Return latest per-ticker daily returns as separate top gainer/loser lists."""
    if limit < 1:
        raise ValueError("The mover limit must be at least 1.")
    data = clean_market_data(frame)
    rows: list[dict[str, Any]] = []
    for ticker, group in data.groupby("ticker", sort=True):
        closes = group.sort_values("date").tail(2)
        if len(closes) < 2:
            continue
        previous, latest = closes.iloc[0], closes.iloc[1]
        rows.append({
            "ticker": ticker,
            "date": latest["date"].date().isoformat(),
            "previous_close": float(previous["close"]),
            "close": float(latest["close"]),
            "change_pct": float((latest["close"] / previous["close"] - 1) * 100),
        })
    if not rows:
        return {"as_of": None, "top_gainers": [], "top_losers": []}
    as_of = max(item["date"] for item in rows)
    current = [item for item in rows if item["date"] == as_of]
    return {
        "as_of": as_of,
        "top_gainers": sorted(current, key=lambda item: item["change_pct"], reverse=True)[:limit],
        "top_losers": sorted(current, key=lambda item: item["change_pct"])[:limit],
    }


def fetch_company_news(ticker: str, limit: int = 5) -> list[dict[str, str]]:
    """Fetch recent Yahoo Finance headlines for one ticker, when available.

    Headlines are contextual leads, not proof that a particular event caused a
    price move. The reasoning agent labels them accordingly.
    """
    symbol = normalize_tickers([ticker])
    if not symbol:
        return []
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("News lookup requires yfinance; install requirements.txt.") from exc

    try:
        articles = yf.Ticker(symbol[0]).news or []
    except Exception:
        return []

    normalized: list[dict[str, str]] = []
    for article in articles[:max(0, limit)]:
        content = article.get("content") or article
        title = content.get("title")
        if not title:
            continue
        provider = content.get("provider") or content.get("publisher") or {}
        if isinstance(provider, dict):
            publisher = provider.get("displayName") or provider.get("name") or "Unknown publisher"
        else:
            publisher = str(provider)
        link = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        if isinstance(link, dict):
            url = link.get("url", "")
        else:
            url = str(link)
        published = content.get("pubDate") or content.get("providerPublishTime") or ""
        normalized.append({
            "ticker": symbol[0],
            "title": str(title).strip(),
            "publisher": publisher,
            "published_at": str(published),
            "url": url,
        })
    return normalized
