import pytest
import pandas as pd
import numpy as np


def _make_sample_df(n=200):
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    np.random.seed(42)
    close = 150 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame(
        {
            "Open": close - np.random.rand(n),
            "High": close + np.abs(np.random.randn(n)),
            "Low": close - np.abs(np.random.randn(n)),
            "Close": close,
            "Volume": np.random.randint(1_000_000, 10_000_000, n),
        },
        index=dates,
    )


class TestFeatureEngineering:
    def test_create_features_adds_columns(self):
        from src.feature_engineering import create_features

        df = _make_sample_df()
        result = create_features(df)
        expected_cols = [
            "Close_Lag_1", "Close_Lag_5", "Close_Lag_10",
            "SMA_20", "SMA_50", "EMA_20", "RSI_14",
            "MACD", "MACD_Signal", "BB_Upper", "BB_Lower",
            "ATR_14", "Next_Close",
        ]
        for col in expected_cols:
            assert col in result.columns, f"Missing column: {col}"

    def test_create_features_preserves_original(self):
        from src.feature_engineering import create_features

        df = _make_sample_df()
        original_len = len(df)
        result = create_features(df)
        assert len(result) == original_len

    def test_prepare_train_test_split(self):
        from src.feature_engineering import create_features, prepare_train_test

        df = create_features(_make_sample_df())
        X_train, X_test, y_train, y_test, cols = prepare_train_test(df, test_ratio=0.2)
        total = len(X_train) + len(X_test)
        assert len(X_test) == pytest.approx(total * 0.2, abs=2)
        assert len(X_train) > len(X_test)

    def test_prepare_lstm_data_shapes(self):
        from src.feature_engineering import prepare_lstm_data

        df = _make_sample_df(300)
        lookback = 60
        X_train, X_test, y_train, y_test, scaler, dates = prepare_lstm_data(df, lookback=lookback)
        assert X_train.shape[1] == lookback
        assert X_train.shape[2] == 1
        assert len(y_train) == len(X_train)
