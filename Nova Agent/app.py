"""Streamlit interface for the Nova stock-market analysis project."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard
import reasoning_agent
import stock_analysis

st.set_page_config(page_title="Nova Market Monitor", page_icon="📈", layout="wide")
dashboard.initialize_database()

st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {background: #f4f7fb; border: 1px solid #d9e2ee; padding: 1rem; border-radius: 14px;}
    .nova-kicker {color: #8aa4c2; text-transform: uppercase; letter-spacing: .14em; font-size: .76rem; font-weight: 700;}
    .nova-note {color: #9aa9bb; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "report" not in st.session_state:
    st.session_state.report = None
if "report_id" not in st.session_state:
    st.session_state.report_id = None
if "prices" not in st.session_state:
    st.session_state.prices = None
if "source" not in st.session_state:
    st.session_state.source = None

with st.sidebar:
    st.title("Nova")
    st.caption("Market data · performance · risk")
    st.divider()
    source_mode = st.radio(
        "Data source",
        ["Demo data", "Upload CSV", "Yahoo Finance"],
        help="Demo prices are synthetic. Yahoo Finance downloads adjusted daily history via yfinance.",
    )
    uploaded_file = None
    symbols_text = "AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA"
    period = "1y"
    default_ticker = "AAPL"
    if source_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Price history CSV", type=["csv"])
        default_ticker = st.text_input(
            "Default ticker (only if CSV has no ticker column)", value="AAPL"
        )
        st.caption("Required: date, ticker, close. Adjusted close is preferred; volume is optional.")
    elif source_mode == "Yahoo Finance":
        symbols_text = st.text_input("Ticker symbols", value=symbols_text)
        period = st.selectbox("History window", ["3mo", "6mo", "1y", "2y", "5y"], index=2)
        st.caption("Requires an internet connection. Data is retrieved from Yahoo Finance.")
    run_analysis = st.button("Load data and analyze", type="primary", use_container_width=True)

    if run_analysis:
        try:
            with st.spinner("Loading market history and calculating risk..."):
                if source_mode == "Demo data":
                    prices = stock_analysis.make_sample_data()
                    selected_source = "Simulated demo"
                elif source_mode == "Upload CSV":
                    if uploaded_file is None:
                        raise ValueError("Choose a CSV file first.")
                    prices = dashboard.normalize_market_data(
                        pd.read_csv(uploaded_file), default_ticker=default_ticker
                    )
                    selected_source = f"CSV upload: {uploaded_file.name}"
                else:
                    symbols = [symbol.strip() for symbol in symbols_text.split(",") if symbol.strip()]
                    prices = dashboard.fetch_yahoo_history(symbols, period)
                    selected_source = f"Yahoo Finance ({period})"
                report = stock_analysis.analyze_market(prices)
                report_id = dashboard.save_report(report, selected_source)
                dashboard.save_autonomous_alerts(report_id, report)
                st.session_state.report = report
                st.session_state.last_answer = None
                st.session_state.report_id = report_id
                st.session_state.prices = prices
                st.session_state.source = selected_source
            st.success("Analysis saved to local report history.")
        except Exception as error:
            st.error(str(error))

    st.divider()
    st.subheader("Saved reports")
    saved = dashboard.recent_reports(limit=10)
    if saved:
        report_labels = {
            item["id"]: f"#{item['id']} · {item['as_of'] or 'No date'} · {item['source']}"
            for item in saved
        }
        selected_report = st.selectbox(
            "Load a previous report", options=list(report_labels), format_func=report_labels.get
        )
        if st.button("Open saved report", use_container_width=True):
            loaded = dashboard.load_report(selected_report)
            if loaded:
                st.session_state.report = loaded
                st.session_state.last_answer = None
                st.session_state.report_id = selected_report
                st.session_state.prices = None
                st.session_state.source = report_labels[selected_report].split(" · ", 2)[-1]
                st.rerun()
    else:
        st.caption("Reports will appear here after the first analysis.")

st.title("Nova Market Monitor")
st.markdown(
    '<p class="nova-kicker">A data-grounded view of market movement and risk</p>',
    unsafe_allow_html=True,
)
st.caption("Review performance, historical risk, unusual activity, and saved conversations.")

report = st.session_state.report
if report is None:
    st.info("Choose a data source and select **Load data and analyze** to get started.")
    st.markdown(
        "Start with **Demo data** to preview the dashboard. Demo tickers and prices are synthetic "
        "and must not be treated as real market information."
    )
else:
    summary = report.get("summary", {})
    results = [
        row for row in report.get("results", [])
        if not report.get("as_of") or row.get("date") == report.get("as_of")
    ]
    st.caption(
        f"As of {report.get('as_of') or 'N/A'} · Source: {st.session_state.source or 'saved report'} · "
        "Historical indicators are descriptive, not forecasts or investment advice."
    )
    if not results:
        st.warning("No stocks had enough valid history for analysis. Check the input data and required columns.")
    else:
        best = max(results, key=lambda row: row["change_pct"])
        worst = min(results, key=lambda row: row["change_pct"])
        metric_cols = st.columns(5)
        metric_cols[0].metric("Stocks analyzed", summary.get("analyzed", len(report.get("results", []))))
        metric_cols[1].metric("Up", summary.get("increased", 0))
        metric_cols[2].metric("Down", summary.get("decreased", 0))
        metric_cols[3].metric("Top gainer", best["ticker"], f"{best['change_pct']:+.2f}%")
        metric_cols[4].metric("Largest decline", worst["ticker"], f"{worst['change_pct']:+.2f}%")

        st.subheader("Market snapshot")
        st.write(dashboard.make_market_summary(report))

        movers_col, risk_col = st.columns([1.25, 1])
        with movers_col:
            st.subheader("Today's movers")
            movers = sorted(results, key=lambda row: abs(row["change_pct"]), reverse=True)[:10]
            mover_frame = pd.DataFrame(movers)[["ticker", "change_pct"]].set_index("ticker")
            st.bar_chart(mover_frame, color="#42c7a5")
        with risk_col:
            st.subheader("Risk and unusual activity")
            risk_groups = {
                level: [row["ticker"] for row in results if row.get("risk") == level]
                for level in ("High", "Medium", "Low")
            }
            for level, tickers in risk_groups.items():
                st.write(f"**{level} risk:** {', '.join(tickers) if tickers else 'None'}")
            unusual = [row for row in results if row.get("unusual")]
            if unusual:
                st.write("**Unusual moves:** " + ", ".join(row["ticker"] for row in unusual))
                with st.expander("Evidence flags"):
                    for row in unusual:
                        st.write(f"**{row['ticker']}:** " + "; ".join(row.get("unusual_reasons", [])))
            else:
                st.write("**Unusual moves:** None flagged")

        st.subheader("Autonomous monitoring alerts")
        alerts = dashboard.recent_alerts(report_id=st.session_state.report_id, limit=20)
        if alerts:
            st.success(f"Nova automatically generated {len(alerts)} alert(s) from this report.")
            for alert in alerts:
                st.warning(alert["message"])
        else:
            st.info("Nova monitored the report automatically and found no alert conditions.")

        prices = st.session_state.prices
        if prices is not None and not prices.empty:
            st.subheader("Adjusted closing prices")
            chosen = st.multiselect(
                "Stocks to chart", sorted(prices["ticker"].astype(str).unique()),
                default=sorted(prices["ticker"].astype(str).unique())[:6],
            )
            if chosen:
                price_chart = prices[prices["ticker"].isin(chosen)].pivot(
                    index="date", columns="ticker", values="close"
                ).sort_index()
                st.line_chart(price_chart, y_label="Adjusted close")
            else:
                st.caption("Select one or more tickers to display the price chart.")
        else:
            st.caption("Historical price series are not included in archived reports; load data again to view charts.")

        with st.expander("Full performance and risk table", expanded=True):
            table = stock_analysis.to_table(report)
            if not table.empty:
                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "change_pct": st.column_config.NumberColumn("Daily change (%)", format="%.2f%%"),
                        "volatility_pct": st.column_config.NumberColumn("Annualized volatility (%)", format="%.2f%%"),
                        "max_drawdown_pct": st.column_config.NumberColumn("Max drawdown (%)", format="%.2f%%"),
                        "confidence_score": st.column_config.ProgressColumn("Data confidence", min_value=0, max_value=100),
                    },
                )
            skipped = report.get("skipped", [])
            if skipped:
                st.warning("Skipped for insufficient history: " + "; ".join(
                    f"{item['ticker']} ({item['reason']})" for item in skipped
                ))

        st.divider()
        st.subheader("Ask Nova about this report")
        st.caption(
            "Nova routes questions to stock, risk, mover, comparison, and (for ‘why’ questions) headline tools. "
            "Headlines are context, not proof of cause."
        )
        agent = reasoning_agent.MarketReasoningAgent()
        if agent.provider == "gemini":
            st.caption("Gemini is enabled. Your question and selected report evidence are sent to Google; free-tier limits and data-use terms apply.")
        elif agent.provider == "openai":
            st.caption("OpenAI is enabled. Your question and selected report evidence are sent to OpenAI; usage may incur charges.")
        else:
            st.caption("Local tool-based reasoning is active. Set GEMINI_API_KEY or OPENAI_API_KEY for model wording.")
        with st.form("market-chat", clear_on_submit=True):
            question = st.text_input(
                "Question", placeholder="Why was NVDA's move unusual? Which stocks had the highest risk?"
            )
            submitted = st.form_submit_button("Ask", type="primary")
        if submitted:
            memory = dashboard.recent_queries_for_report(st.session_state.report_id, limit=8)
            response = agent.answer(question, report, conversation_history=memory)
            answer = response.answer
            dashboard.save_query(
                question, answer, st.session_state.report_id, tools_used=response.tools_used
            )
            st.session_state.last_answer = (question, answer, response.tools_used, response.mode)
        last_answer = st.session_state.get("last_answer")
        if isinstance(last_answer, tuple) and len(last_answer) >= 2:
            previous_question, previous_answer = last_answer[:2]
            st.markdown(f"**You:** {previous_question}")
            st.markdown(f"**Nova:** {previous_answer}")
            if len(last_answer) >= 4:
                st.caption(f"Tools: {', '.join(last_answer[2]) or 'none'} · Response mode: {last_answer[3]}")

        history = dashboard.recent_queries_for_report(st.session_state.report_id, limit=8)
        if history:
            with st.expander("Recent questions and answers"):
                for item in history:
                    st.markdown(f"**{item['question']}**")
                    st.write(item["answer"])
                    if item.get("tools_used"):
                        st.caption("Tools: " + ", ".join(item["tools_used"]))
                    st.caption(item["created_at"])
                    st.divider()

st.divider()
st.caption(
    "Data source limitations: demo data is synthetic; uploaded data depends on its provider; "
    "Yahoo Finance availability and terms may change. This tool is educational and is not investment advice."
)
