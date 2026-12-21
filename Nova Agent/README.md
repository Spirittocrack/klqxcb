# Nova Market Monitor

## Project title

**Design and Development of Nova, an AI Agent for Market-Risk Monitoring**

## Business problem and objectives

Investment and research teams must review large amounts of market data to identify
movers, risk signals, and unusual activity. Nova is an educational market-monitoring
agent that turns price history into evidence-grounded analysis and answers natural-
language questions without presenting predictions or personalized investment advice.

The project objectives are to:

- collect and normalize market observations;
- reason over historical volatility, drawdown, volume, and unusual movements;
- answer report questions by selecting appropriate analysis tools;
- remember report-specific conversations and resolve simple follow-up questions;
- automatically generate monitoring alerts for high-risk and unusual stocks; and
- evaluate anomaly detection using independently labelled observations.

A Streamlit stock-market application with a reusable data collector, the Member 2 analysis/risk module, and a question-routing report agent. The app includes price charts, movers, risk flags, SQLite report/query/alert history, autonomous monitoring alerts, and CSV/Yahoo Finance inputs.

## Run locally

From the parent directory:

```powershell
cd "Nova Agent"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux activate with `source .venv/bin/activate`.

## AI-agent architecture

```text
Market data / CSV / Yahoo Finance
              |
              v
     Perception and normalization
       (data_collection.py)
              |
              v
 Historical analysis and risk reasoning
        (stock_analysis.py)
              |
              +--> Autonomous alert rules
              |
              v
  Intent classifier and tool router
       (reasoning_agent.py)
       |       |        |
       v       v        v
   Summary  Risk/tools  News API
              |
              v
        Evidence-grounded answer
              |
              v
 Streamlit dashboard + SQLite memory
       (app.py / dashboard.py)
```

Nova follows the intelligent-agent cycle:

- **Perception:** reads uploaded, simulated, or Yahoo Finance price observations.
- **Reasoning:** computes returns, volatility, drawdown, confidence, peer scores, and anomaly flags, then classifies the user's intent and selects tools.
- **Action:** displays analysis, responds to questions, and automatically creates high-risk or unusual-movement alerts when a report is analyzed.
- **Memory:** stores reports, questions, answers, selected tools, and alerts in SQLite. Relevant recent questions are passed back to the agent so follow-up questions such as “What about it?” can reuse the prior ticker context.
- **External systems:** integrates CSV files, Yahoo Finance news/history, SQLite, and optional Gemini/OpenAI wording providers.

## Modules

- `data_collection.py`: cleans market-price input, fetches adjusted daily history from Yahoo Finance for a selected universe, identifies latest gainers/losers, and can retrieve recent ticker headlines.
- `stock_analysis.py`: calculates daily returns, annualized volatility, max drawdown, historical risk categories, confidence, and unusual-move flags.
- `reasoning_agent.py`: classifies questions, routes them to summary, mover, risk, comparison, stock-detail, unusual-movement, and news tools, uses relevant conversation memory for follow-ups, and blocks personalized investment recommendations.
- `dashboard.py`: integrates modules, persists reports/questions/alerts, and generates autonomous monitoring alerts.
- `evaluation.py`: scores anomaly detection against independent labels using accuracy, precision, recall, F1, and a confusion matrix.
- `app.py`: Streamlit UI, charts, autonomous alert display, report memory, and conversational interaction.

## Data sources and limitations

- **Demo data:** synthetic generated prices only; not real securities or market data.
- **CSV:** requires `date`, `ticker`/`symbol`, and `close` (or `adj_close` / `adjusted_close`); volume is optional. Adjusted close is preferred. A default ticker can be supplied for a single-stock CSV.
- **Yahoo Finance:** optional data/news source through `yfinance`; requires network access. Availability, accuracy, and terms are controlled by Yahoo Finance.

News headlines are retrieved only when a question requests a reason/news context for a ticker. Headlines may be incomplete or delayed and are not proof of why a price changed. The app cannot establish causation without verified event/fundamental evidence. Risk categories describe historical measurements, not forecasts or investment advice.

## Optional model wording

The agent uses a local tool-routing fallback by default. For Gemini, set `GEMINI_API_KEY`; for OpenAI, set `OPENAI_API_KEY`. Gemini is selected when both are configured. `NOVA_LLM_MODEL` optionally overrides the selected provider's default model. When enabled, the question and selected report/news evidence are sent to that provider. Gemini's free tier has limits and its data-use terms apply; OpenAI usage may incur charges. Never commit keys or put them in source files.

PowerShell example for the current session:

```powershell
$env:GEMINI_API_KEY = "your-new-key"
streamlit run app.py
```

## SQLite memory

Reports, questions, answers, and selected tool names are stored in `nova_market.sqlite3` beside the app. Delete this file to clear saved app history. The app does not synchronize the database remotely.

## Evaluation and demonstration

The automated tests check data cleaning, analysis, tool routing, memory-based follow-ups,
advice safety, SQLite persistence, autonomous alerts, and independent anomaly-scoring
metrics. The evaluator does not assume that Nova's own injected demo anomaly is the
truth: provide labels from a reviewed historical CSV or a subject-matter reviewer to
`evaluate_anomaly_detection()` in `evaluation.py`.

For a presentation, demonstrate this sequence:

1. Load **Demo data** and show the automatic high-risk/unusual alerts.
2. Ask “Which stocks have high risk?” and show the risk tool.
3. Ask “Why did DEMO02 move?” and show analysis plus headline context limitations.
4. Ask “What about it?” to demonstrate conversation memory resolving the prior ticker.
5. Ask “Should I buy DEMO10?” and show the investment-advice safety guard.
6. Load a labelled evaluation set and report accuracy, precision, recall, F1, and false positives.

Tests are software verification, not proof of investment performance. Historical risk
categories are descriptive, and anomaly labels should be independently reviewed.

## Tests

```bash
python -m unittest test_data_collection.py test_reasoning_agent.py test_dashboard.py test_evaluation.py
python test_stock_analysis.py
```
