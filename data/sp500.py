import datetime
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_data(years: int = 5, ticker: str = "^GSPC") -> pd.DataFrame:
    """Download adjusted closing prices for the given ticker."""
    end = datetime.date.today()
    start = end.replace(year=end.year - years)

    raw = yf.download(ticker, start=str(start), end=str(end), auto_adjust=True, progress=False)

    # yfinance may return MultiIndex columns
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Close"]].rename(columns={"Close": "Price"})
    df.index.name = "Date"
    df.index = pd.to_datetime(df.index)
    return df.dropna()


def train_test_split(data: pd.DataFrame, train_ratio: float = 0.7):
    """Split into chronological train / test DataFrames."""
    split = int(len(data) * train_ratio)
    return data.iloc[:split].copy(), data.iloc[split:].copy()


def compute_log_returns(prices: pd.Series) -> np.ndarray:
    """Daily log returns, NaNs dropped."""
    return np.log(prices / prices.shift(1)).dropna().values
