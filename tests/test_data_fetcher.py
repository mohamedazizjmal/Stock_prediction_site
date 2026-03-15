import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock


def _make_sample_df(n=100):
    """Create a sample OHLCV DataFrame for testing."""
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


class TestDataFetcher:
    def test_clean_data_removes_nan(self):
        from src.data_fetcher import _clean_data

        df = _make_sample_df()
        df.iloc[5, df.columns.get_loc("Close")] = np.nan
        cleaned = _clean_data(df)
        assert cleaned["Close"].isna().sum() == 0

    def test_clean_data_preserves_shape(self):
        from src.data_fetcher import _clean_data

        df = _make_sample_df()
        cleaned = _clean_data(df)
        assert len(cleaned) == len(df)
        assert list(cleaned.columns) == list(df.columns)

    def test_clean_data_removes_timezone(self):
        from src.data_fetcher import _clean_data

        df = _make_sample_df()
        df.index = df.index.tz_localize("US/Eastern")
        cleaned = _clean_data(df)
        assert cleaned.index.tz is None
