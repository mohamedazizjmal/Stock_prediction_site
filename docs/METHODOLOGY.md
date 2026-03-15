# Methodology

## Objective

Forecast the next trading-day close price for a selected ticker and compare model behavior across different algorithms.

## Data Source

- Provider: Yahoo Finance via yfinance.
- Frequency: Daily OHLCV.
- Universe: User-selected ticker and date range.

## Data Preparation

1. Drop rows with missing close values.
2. Forward-fill remaining missing values.
3. Ensure datetime index consistency and remove timezone variance.
4. Build engineered features for tabular models.
5. Build rolling sequences for LSTM model.

## Feature Engineering (Tabular)

Typical features include:

- Lagged close values.
- Return-based features.
- Technical indicators (for example moving averages and momentum).

## Modeling

- Linear Regression: fast baseline with standardized tabular features.
- XGBoost: nonlinear boosted trees for tabular interactions.
- LSTM: sequence model for temporal signal extraction.

## Validation and Metrics

- Holdout out-of-sample evaluation on historical data.
- Metrics:
  - MAE
  - RMSE
  - MAPE
  - R2

Auto-select mode chooses the model with the lowest MAE or MAPE based on user preference.

## Forecast Output Semantics

- Dashboard metrics evaluate historical holdout predictions.
- Next-day forecast cards represent forward prediction for the next trading session.

## Reproducibility Notes

- Results vary by date range and market conditions.
- Data provider revisions can change fetched history.
- Randomness in deep learning can introduce small run-to-run variance.

## Known Constraints

- No transaction cost model.
- No slippage or liquidity assumptions.
- No portfolio optimization layer.
- Not intended for direct live trading automation.
