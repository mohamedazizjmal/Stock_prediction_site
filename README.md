# Stock Market Analysis and Prediction Dashboard

Interactive end-to-end data science project that fetches market data, runs exploratory analysis, trains multiple forecasting models, and presents results in a Streamlit product UI.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14+-orange?logo=tensorflow)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-green?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-1f9d55)

## Why This Project Is Portfolio-Ready

- Uses three model families: linear baseline, boosted trees, and sequence deep learning.
- Evaluates models with MAE, RMSE, MAPE, and R2 on out-of-sample data.
- Includes an interactive UI with clear next-day forecast outputs.
- Handles real-world integration issues (data availability, runtime fallbacks, environment differences).
- Includes tests and CI to demonstrate engineering discipline.

## Features

- Live Yahoo Finance ingestion with cached fetches.
- EDA views: trend, volatility, returns behavior, and diagnostics.
- Forecast models: Linear Regression, XGBoost, and LSTM.
- Auto model selection using MAE or MAPE.
- Next-trading-day forecast summary.
- Top picks overview cards using live market snapshots.

## Tech Stack

| Category | Technologies |
|----------|-------------|
| Language | Python 3.9+ |
| App/UI | Streamlit, Plotly |
| Data | pandas, NumPy, yfinance |
| ML | scikit-learn, XGBoost, TensorFlow/Keras |
| Testing | pytest |
| CI | GitHub Actions |

## Project Structure

```text
stock_p_project/
|- app.py
|- components/
|- src/
|  |- data_fetcher.py
|  |- feature_engineering.py
|  |- evaluation.py
|  |- models/
|     |- linear_regression.py
|     |- xgboost_model.py
|     |- lstm_model.py
|- tests/
|- docs/
|  |- METHODOLOGY.md
|  |- MODEL_CARD.md
|- .github/workflows/ci.yml
|- requirements.txt
`- README.md
```

## Quick Start

1. Clone and enter the project.

```bash
git clone https://github.com/yourusername/stock-market-analysis.git
cd stock-market-analysis
```

2. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Run the app.

```bash
streamlit run app.py
```

## Evaluation Protocol

- Forecast horizon: one trading day ahead.
- Split style: train/test split from historical sequence (out-of-sample testing).
- Primary metrics: MAE and MAPE.
- Secondary metrics: RMSE and R2.

For details, see docs/METHODOLOGY.md.

## Model Governance

This project is educational and research-oriented.

- Not financial advice.
- No guarantee of returns or prediction accuracy.
- Performance can degrade under regime shifts and market shocks.

For assumptions, limitations, and ethical use, see docs/MODEL_CARD.md.

## Testing and CI

- Run tests locally:

```bash
pytest -q
```

- CI automatically runs tests on push and pull requests via GitHub Actions.

## Roadmap

- Rolling-window backtesting and regime-based error analysis.
- Probability/confidence intervals for forecasts.
- Explainability dashboard with feature contribution comparisons.
- Persistent experiment tracking (MLflow or equivalent).

##  Demo video

https://github.com/user-attachments/assets/ecd0a015-fce7-4e59-acde-01af4cfef903



## License

MIT License. See LICENSE.
