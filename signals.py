import pandas as pd
import numpy as np


def add_moving_averages(df: pd.DataFrame, 
                        fast_window: int = 20, 
                        slow_window: int = 50) ->pd.DataFrame:
    df=df.copy()
    df["ma_fast"]=df["close"].rolling(window=fast_window,min_periods=fast_window).mean()
    df["ma_slow"]=df["close"].rolling(window=slow_window,min_periods=slow_window).mean()
    return df




def add_positions(df: pd.DataFrame) -> pd.DataFrame:
    df=df.copy()
    df["position"]=np.where(df["ma_fast"]>df["ma_slow"],1,0)
    df["position"]=df["position"].shift(1)
    df["position"]=df["position"].fillna(0).astype(int)
    return df

