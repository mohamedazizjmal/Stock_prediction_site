import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create technical indicator features for ML models."""
    df = df.copy()

    # --- Lag features ---
    for lag in [1, 5, 10]:
        df[f"Close_Lag_{lag}"] = df["Close"].shift(lag)

    # --- Rolling statistics ---
    df["Rolling_Mean_20"] = df["Close"].rolling(20).mean()
    df["Rolling_Std_20"] = df["Close"].rolling(20).std()
    df["Pct_Change"] = df["Close"].pct_change()
    df["Volume_Change"] = df["Volume"].pct_change()

    # --- Simple Moving Averages ---
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()

    # --- Exponential Moving Average ---
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()

    # --- RSI (14-period) ---
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # --- MACD ---
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # --- Bollinger Bands ---
    df["BB_Upper"] = df["SMA_20"] + 2 * df["Rolling_Std_20"]
    df["BB_Lower"] = df["SMA_20"] - 2 * df["Rolling_Std_20"]

    # --- Average True Range (ATR) ---
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(14).mean()

    # --- Target: next day's close ---
    df["Next_Close"] = df["Close"].shift(-1)

    return df


def prepare_train_test(df: pd.DataFrame, test_ratio: float = 0.2):
    """Split feature-engineered data into train/test for linear model."""
    df = df.copy()
    df.dropna(inplace=True)

    feature_cols = [
        "Close_Lag_1", "Close_Lag_5", "Close_Lag_10",
        "Rolling_Mean_20", "Rolling_Std_20", "Pct_Change", "Volume_Change",
        "SMA_20", "SMA_50", "EMA_20", "RSI_14",
        "MACD", "MACD_Signal", "BB_Upper", "BB_Lower", "ATR_14",
        "Open", "High", "Low", "Close", "Volume",
    ]
    # Only keep columns that exist
    feature_cols = [c for c in feature_cols if c in df.columns]
    target_col = "Next_Close"

    X = df[feature_cols]
    y = df[target_col]

    split_idx = int(len(X) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    return X_train, X_test, y_train, y_test, feature_cols


def scale_features(X_train, X_test):
    """Scale features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, scaler


def prepare_lstm_data(df: pd.DataFrame, lookback: int = 60, test_ratio: float = 0.2):
    """Prepare data specifically for LSTM: scale close prices, create sequences."""
    df = df.sort_index().dropna(subset=["Close"])
    close_prices = df["Close"].astype(float).values.reshape(-1, 1)

    # We build sequences of length `lookback`, so the number of sequences is len(close_prices) - lookback.
    # Split is done on sequences (not raw points) to keep train/test aligned.
    n_sequences = max(len(close_prices) - lookback, 0)
    split_seq_idx = int(n_sequences * (1 - test_ratio))

    # IMPORTANT: Fit scaler on training portion only to avoid test leakage.
    # Training targets correspond to indices [lookback, lookback + split_seq_idx).
    train_end_in_series = min(lookback + split_seq_idx, len(close_prices))
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(close_prices[:train_end_in_series])
    scaled_data = scaler.transform(close_prices)

    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback: i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)

    # Reshape to (samples, timesteps, features) for LSTM
    X = X.reshape(X.shape[0], X.shape[1], 1)

    split_idx = split_seq_idx
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # Get date indices for plotting (aligned with test data)
    dates = df.index[lookback:]
    test_dates = dates[split_idx:]

    return X_train, X_test, y_train, y_test, scaler, test_dates
