# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Integration helpers for the Nova stock-market dashboard."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

import data_collection
import reasoning_agent

DEFAULT_DB_PATH = Path(__file__).with_name("nova_market.sqlite3")


@contextmanager
def _database(path: str | Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def normalize_market_data(frame: pd.DataFrame, default_ticker: str | None = None) -> pd.DataFrame:
    """Compatibility wrapper around Member 1's normalization pipeline."""
    return data_collection.clean_market_data(frame, default_ticker)


def fetch_yahoo_history(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """Compatibility wrapper around Member 1's Yahoo Finance collector."""
    return data_collection.fetch_historical_prices(tickers, period)


def make_market_summary(report: dict[str, Any]) -> str:
    """Create a concise, evidence-only market summary from analyzer output."""
    results = _current_results(report)
    summary = report.get("summary", {})
    if not results:
        return "There is not enough recent price history to summarize the market."

    best = max(results, key=lambda item: item["change_pct"])
    worst = min(results, key=lambda item: item["change_pct"])
    lines = [
        (
            f"Market snapshot for {report.get('as_of') or 'the latest available date'}: "
            f"{summary.get('analyzed', len(results))} stocks analyzed, "
            f"{summary.get('increased', 0)} up and {summary.get('decreased', 0)} down."
        ),
        (
            f"Top gainer: {best['ticker']} ({best['change_pct']:+.2f}%). "
            f"Largest decline: {worst['ticker']} ({worst['change_pct']:+.2f}%)."
        ),
    ]
    unusual = [item for item in results if item.get("unusual")]
    if unusual:
        lines.append("Unusual moves flagged: " + ", ".join(item["ticker"] for item in unusual[:8]) + ".")
    else:
        lines.append("No unusual moves were flagged in the available comparison.")
    lines.append("These price-based indicators describe observed movements; they do not establish why a stock moved.")
    return "\n\n".join(lines)


def answer_market_question(question: str, report: dict[str, Any]) -> str:
    """Compatibility wrapper for local deterministic agent answers."""
    response = reasoning_agent.MarketReasoningAgent(use_llm=False).answer(question, report)
    return response.answer


def _current_results(report: dict[str, Any]) -> list[dict[str, Any]]:
    results = report.get("results", [])
    as_of = report.get("as_of")
    return [item for item in results if not as_of or item.get("date") == as_of]


def initialize_database(path: str | Path = DEFAULT_DB_PATH) -> None:
    with _database(path) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            as_of TEXT,
            source TEXT NOT NULL,
            payload TEXT NOT NULL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS queries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id INTEGER,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            tools_used TEXT NOT NULL DEFAULT '[]',
            FOREIGN KEY(report_id) REFERENCES reports(id) ON DELETE SET NULL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            message TEXT NOT NULL,
            FOREIGN KEY(report_id) REFERENCES reports(id) ON DELETE CASCADE
        )""")
        query_columns = {row[1] for row in connection.execute("PRAGMA table_info(queries)")}
        if "tools_used" not in query_columns:
            connection.execute("ALTER TABLE queries ADD COLUMN tools_used TEXT NOT NULL DEFAULT '[]'")
        connection.commit()


def save_report(report: dict[str, Any], source: str, path: str | Path = DEFAULT_DB_PATH) -> int:
    initialize_database(path)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(path) as connection:
        cursor = connection.execute(
            "INSERT INTO reports (created_at, as_of, source, payload) VALUES (?, ?, ?, ?)",
            (created_at, report.get("as_of"), source, json.dumps(report, ensure_ascii=False)),
        )
        connection.commit()
        return int(cursor.lastrowid or 0)


def save_query(
    question: str,
    answer: str,
    report_id: int | None,
    path: str | Path = DEFAULT_DB_PATH,
    tools_used: list[str] | None = None,
) -> None:
    initialize_database(path)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(path) as connection:
        connection.execute(
            "INSERT INTO queries (report_id, created_at, question, answer, tools_used) VALUES (?, ?, ?, ?, ?)",
            (report_id, created_at, question, answer, json.dumps(tools_used or [])),
        )
        connection.commit()


def recent_reports(limit: int = 10, path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    initialize_database(path)
    with _database(path) as connection:
        rows = connection.execute(
            "SELECT id, created_at, as_of, source FROM reports ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [{"id": row[0], "created_at": row[1], "as_of": row[2], "source": row[3]} for row in rows]


def load_report(report_id: int, path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    initialize_database(path)
    with _database(path) as connection:
        row = connection.execute("SELECT payload FROM reports WHERE id = ?", (report_id,)).fetchone()
    return json.loads(row[0]) if row else None


def recent_queries(limit: int = 20, path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    initialize_database(path)
    with _database(path) as connection:
        rows = connection.execute(
            "SELECT id, report_id, created_at, question, answer, tools_used FROM queries ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {
            "id": row[0], "report_id": row[1], "created_at": row[2], "question": row[3],
            "answer": row[4], "tools_used": json.loads(row[5] or "[]"),
        }
        for row in rows
    ]


def recent_queries_for_report(
    report_id: int | None, limit: int = 20, path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Return memory belonging to the active report, newest first."""
    if report_id is None:
        return []
    return [item for item in recent_queries(limit=limit, path=path) if item.get("report_id") == report_id]


def build_autonomous_alerts(report: dict[str, Any]) -> list[dict[str, str]]:
    """Generate monitoring actions automatically from each completed report."""
    alerts: list[dict[str, str]] = []
    as_of = report.get("as_of") or "the latest available date"
    for item in report.get("results", []):
        if item.get("date") != report.get("as_of"):
            continue
        ticker = str(item.get("ticker", ""))
        if item.get("risk") == "High":
            alerts.append({
                "ticker": ticker,
                "alert_type": "high_risk",
                "message": f"{ticker} is classified as High risk as of {as_of}.",
            })
        if item.get("unusual"):
            reasons = "; ".join(item.get("unusual_reasons", [])) or "statistical outlier"
            alerts.append({
                "ticker": ticker,
                "alert_type": "unusual_movement",
                "message": f"{ticker} triggered an unusual-movement alert: {reasons}.",
            })
    return alerts


def save_autonomous_alerts(
    report_id: int, report: dict[str, Any], path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, str]]:
    """Persist alerts produced automatically when a report is analyzed."""
    initialize_database(path)
    alerts = build_autonomous_alerts(report)
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    with _database(path) as connection:
        connection.executemany(
            "INSERT INTO alerts (report_id, created_at, ticker, alert_type, message) VALUES (?, ?, ?, ?, ?)",
            [(report_id, created_at, item["ticker"], item["alert_type"], item["message"]) for item in alerts],
        )
        connection.commit()
    return alerts


def recent_alerts(
    report_id: int | None = None, limit: int = 20, path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    """Read autonomous alert history for the selected report or across reports."""
    initialize_database(path)
    with _database(path) as connection:
        if report_id is None:
            rows = connection.execute(
                "SELECT id, report_id, created_at, ticker, alert_type, message "
                "FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT id, report_id, created_at, ticker, alert_type, message "
                "FROM alerts WHERE report_id = ? ORDER BY id DESC LIMIT ?", (report_id, limit)
            ).fetchall()
    return [
        {"id": row[0], "report_id": row[1], "created_at": row[2], "ticker": row[3],
         "alert_type": row[4], "message": row[5]}
        for row in rows
    ]
