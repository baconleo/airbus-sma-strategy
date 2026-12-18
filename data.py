import pandas as pd
import yfinance as yf


def fetch_prices(symbol: str, start: str, end: str|None=None) -> pd.DataFrame:
    df=yf.download(symbol, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns=df.columns.get_level_values(0)
    df.columns = df.columns.str.lower()
    return df


def clean_prices(df : pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("DataFrame vide")
    df=df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if "close"  not in df.columns:
        raise KeyError("Pas de close")
    df=df.dropna(subset=["close"])
    df=df[df["close"]>0]
    return df 