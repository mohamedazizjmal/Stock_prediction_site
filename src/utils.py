"""Shared constants and helper functions."""

# Popular tickers for the selector dropdown
POPULAR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA",
    "META", "NVDA", "JPM", "V", "JNJ",
    "WMT", "PG", "MA", "UNH", "HD",
    "DIS", "BAC", "NFLX", "ADBE", "CRM",
]

# Company names for ticker display in the UI
TICKER_DISPLAY_NAMES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "META": "Meta",
    "NVDA": "NVIDIA",
    "JPM": "JPMorgan Chase",
    "V": "Visa",
    "JNJ": "Johnson & Johnson",
    "WMT": "Walmart",
    "PG": "Procter & Gamble",
    "MA": "Mastercard",
    "UNH": "UnitedHealth",
    "HD": "Home Depot",
    "DIS": "Disney",
    "BAC": "Bank of America",
    "NFLX": "Netflix",
    "ADBE": "Adobe",
    "CRM": "Salesforce",
}


def format_market_cap(value: float) -> str:
    """Format market cap to human-readable string."""
    if value >= 1e12:
        return f"${value / 1e12:.2f}T"
    if value >= 1e9:
        return f"${value / 1e9:.2f}B"
    if value >= 1e6:
        return f"${value / 1e6:.2f}M"
    return f"${value:,.0f}"


def format_number(value: float, decimals: int = 2) -> str:
    """Format a number with commas and decimal places."""
    return f"{value:,.{decimals}f}"
