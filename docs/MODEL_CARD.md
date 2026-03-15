# Model Card

## Project

Stock Market Analysis and Prediction Dashboard

## Intended Use

Educational and exploratory analysis of one-day-ahead stock forecasting behavior.

## Out-of-Scope Use

- Financial advice.
- Guaranteed return generation.
- Unsupervised autonomous trading without human risk controls.

## Model Families

- Linear Regression
- XGBoost Regressor
- LSTM (Keras)

## Inputs

- Historical OHLCV data.
- Engineered technical and lag features for tabular models.
- Sliding close-price windows for sequence model.

## Outputs

- Holdout prediction metrics: MAE, RMSE, MAPE, R2.
- Next trading-day point forecast.
- Relative model comparison.

## Key Risks

- Non-stationary market dynamics.
- Regime shifts that invalidate historical patterns.
- Overfitting to recent windows.
- Data quality dependency on external provider.

## Ethical and Safety Considerations

- Predictions can influence financial decisions and risk behavior.
- Users should combine outputs with independent analysis and risk limits.
- Communicate uncertainty explicitly; avoid certainty language.

## Monitoring Recommendations

- Track rolling MAE and MAPE by ticker.
- Compare model drift across calm vs volatile regimes.
- Log model selection outcomes in auto mode.

## Improvement Opportunities

- Add uncertainty intervals.
- Add regime detection and conditional modeling.
- Add walk-forward backtesting and transaction-cost-aware evaluation.
