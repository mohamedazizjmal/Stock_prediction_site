import yfinance as yf
import pandas as pd
import streamlit as st


@st.cache_data(ttl=3600, show_spinner="Fetching stock data...")
def fetch_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Fetch historical stock data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    df = stock.history(start=start, end=end)
    if df.empty:
        return pd.DataFrame()
    df = _clean_data(df)
    return df


def validate_ticker(ticker: str) -> bool:
    """Check if a ticker symbol is valid."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return info.get("regularMarketPrice") is not None or info.get("currentPrice") is not None
    except Exception:
        return False


@st.cache_data(ttl=3600)
def get_company_info(ticker: str) -> dict:
    """Get company metadata."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "description": info.get("longBusinessSummary", "No description available."),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
        }
    except Exception:
        return {
            "name": ticker,
            "sector": "N/A",
            "industry": "N/A",
            "market_cap": 0,
            "description": "Unable to fetch company info.",
            "currency": "USD",
            "exchange": "N/A",
        }


@st.cache_data(ttl=900, show_spinner=False)
def get_market_snapshots(tickers: list[str], period: str = "1mo") -> dict:
    """Fetch compact market snapshots for a list of tickers."""
    snapshots = {}
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period, interval="1d")
            if hist.empty or len(hist) < 2:
                continue

            hist = _clean_data(hist)
            if hist.empty or len(hist) < 2:
                continue

            closes = hist["Close"].tail(20)
            last_close = float(closes.iloc[-1])
            prev_close = float(closes.iloc[-2])
            pct_change = ((last_close - prev_close) / prev_close * 100.0) if prev_close else 0.0

            info = stock.info or {}
            snapshots[ticker] = {
                "ticker": ticker,
                "company": info.get("shortName") or info.get("longName") or ticker,
                "price": last_close,
                "pct_change": float(pct_change),
                "history": [float(v) for v in closes.tolist()],
                "target_low": info.get("targetLowPrice"),
                "target_high": info.get("targetHighPrice"),
                "target_mean": info.get("targetMeanPrice"),
            }
        except Exception:
            continue

    return snapshots


def _clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare raw stock data."""
    df = df.copy()
    # Drop rows where Close is NaN
    df.dropna(subset=["Close"], inplace=True)
    # Forward-fill remaining NaN values
    df.ffill(inplace=True)
    # Remove any remaining NaN rows
    df.dropna(inplace=True)
    # Ensure index is datetime
    df.index = pd.to_datetime(df.index)
    # Remove timezone info for consistency
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df
