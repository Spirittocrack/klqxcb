> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Nova Market Monitor

A Streamlit stock-market application with a reusable data collector, the Member 2 analysis/risk module, and a question-routing report agent. The app provides price charts, movers, risk flags, SQLite report/query history, and CSV/Yahoo Finance inputs.

## Run locally

From the parent directory:

```powershell
cd "Nova Agent"
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Modules

- `data_collection.py`: cleans market-price input, pulls adjusted daily history from Yahoo Finance for a selected universe, identifies the latest gainers and losers, and can fetch recent ticker headlines.
- `stock_analysis.py`: computes daily returns, annualized volatility, max drawdown, historical risk categories, confidence, and unusual-move flags.
- `reasoning_agent.py`: routes questions to summary, mover, risk, comparison, stock-detail, unusual-movement, and news tools. It explains the measurements and separates headline context from proof of causation.
- `app.py` / `dashboard.py`: Streamlit UI, module integration, charts, and SQLite persistence.

## Data sources and limitations

- **Demo data:** synthetic generated prices only; not real securities or market data.
- **CSV:** requires `date`, `ticker`/`symbol`, and `close` (or `adj_close` / `adjusted_close`); volume is optional. Adjusted close is preferred. A default ticker can be supplied for a single-stock CSV.
- **Yahoo Finance:** optional data/news source through `yfinance`; requires network access. Availability, accuracy, and terms are controlled by Yahoo Finance.

News headlines are retrieved only when a question asks for a reason or news context for a ticker. Headlines may be incomplete or delayed and do not prove why a price changed. The app cannot establish causation without verified event or fundamental evidence. Risk categories describe historical measurements, not forecasts or investment advice.

## Optional model wording

The agent uses a local tool-routing fallback by default. To use Gemini, set `GEMINI_API_KEY`; to use OpenAI, set `OPENAI_API_KEY`. If both are configured, Gemini is selected. `NOVA_LLM_MODEL` can optionally override the selected provider's default model. When enabled, the question and the selected report/news evidence are sent to that provider. Gemini's free tier has limits, and its data-use terms apply; OpenAI usage may incur charges. Never commit keys or put them in source files.

PowerShell example for the current session:

```powershell
$env:GEMINI_API_KEY = "your-new-key"
streamlit run app.py
```

## SQLite memory

Reports, questions, answers, and selected tool names are stored in `nova_market.sqlite3` beside the app. Delete this file to clear saved app history. The app does not synchronize the database remotely.

## Tests

```bash
python -m unittest test_data_collection.py test_reasoning_agent.py test_dashboard.py
python test_stock_analysis.py
```

---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
